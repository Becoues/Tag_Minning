"""Vocabulary builder: orchestrates extraction, filtering, merging, and output."""
import logging

import pandas as pd
from typing import Dict

from src.common.text import iter_project_texts, is_english_only
from src.common.filters import build_stopwords, build_banlists
from src.common.embeddings import load_sentence_model
from src.utils import project_root, stable_hash, load_config, ensure_dir, setup_logging
from src.slugify import tag_to_slug
from src.vocab.extract import extract_candidates
from src.vocab.statistics import (
    compute_document_frequency, compute_candidate_scores,
    compute_tfidf_filtered_df, compute_auto_min_df, filter_candidates,
)
from src.vocab.merge import (
    string_similarity, merge_string_variants, merge_semantic_variants,
)

logger = logging.getLogger(__name__)


def build_vocabulary(config: Dict) -> pd.DataFrame:
    """Main pipeline: build a controlled tag vocabulary from project texts."""
    data_dir = project_root() / "data"
    input_csv = config.get('input_csv', 'data/interim/tag_dataset.csv')
    input_path = project_root() / input_csv
    version_dir = data_dir / "processed" / f"v{config['version']}"
    output_path = version_dir / "tag_vocabulary.csv"
    ensure_dir(output_path.parent)
    en_threshold = config.get('english_threshold_vocab', 0.85)

    logger.info("Loading project texts (streaming)...")
    chunksize = int(config.get('csv_chunksize', 5000))
    stopwords = build_stopwords(config)
    ban_phrases, ban_regex = build_banlists(config)

    # 1. Extract candidates and compute df
    texts = iter_project_texts(input_path, chunksize)
    df_dict, n_projects, word_df = compute_document_frequency(
        texts, config, stopwords, ban_phrases, ban_regex)
    logger.info("Projects: %d", n_projects)

    # 1.5. TF-IDF top-K filtering (optional)
    if int(config.get('tfidf_topk_per_doc', 0) or 0) > 0:
        candidate_scores = compute_candidate_scores(df_dict, word_df, n_projects)
        texts = iter_project_texts(input_path, chunksize)
        df_dict = compute_tfidf_filtered_df(
            texts, df_dict, n_projects, config, stopwords, ban_phrases, ban_regex, candidate_scores)

    # 2. Filter candidates
    if config.get('auto_min_df', False):
        auto_min_df = compute_auto_min_df(df_dict, n_projects, config, word_df, stopwords, ban_phrases, ban_regex)
        logger.info("Auto min_df: %d", auto_min_df)
        config['min_df'] = auto_min_df
    candidates = filter_candidates(df_dict, n_projects, config, word_df, stopwords, ban_phrases, ban_regex)

    # 3. String-level merging
    string_merged = merge_string_variants(candidates, config['string_sim_threshold'])

    # 4. Semantic-level merging
    logger.info("Loading embedding model...")
    model = load_sentence_model(config)
    canonicals_after_string = list(string_merged.keys())
    semantic_merged = merge_semantic_variants(canonicals_after_string, model, df_dict, n_projects, config)

    # 5. Combine both merge layers
    final_canonicals = set()
    variant_map = {}

    for canonical, variants in string_merged.items():
        merged_to = None
        for sem_can, sem_vars in semantic_merged.items():
            if canonical in [sem_can] + sem_vars:
                merged_to = sem_can
                break

        if merged_to:
            if merged_to not in final_canonicals:
                final_canonicals.add(merged_to)
                variant_map[merged_to] = []
            variant_map[merged_to].extend(variants)
        else:
            final_canonicals.add(canonical)
            variant_map[canonical] = variants

    # 6. Compute final df and scores
    final_df_dict = {}
    for canonical in final_canonicals:
        all_forms = [canonical] + variant_map.get(canonical, [])
        df_sum = sum(df_dict.get(f, 0) for f in all_forms)
        final_df_dict[canonical] = df_sum

    # 7. Generate output table (final English filter + clean bad variants)
    rows = []
    for canonical in sorted(final_canonicals, key=lambda x: -final_df_dict.get(x, 0)):
        if not is_english_only(canonical, threshold=en_threshold):
            continue

        raw_variants = variant_map.get(canonical, [])
        filtered_variants = []
        canonical_words = set(canonical.split())

        for v in raw_variants:
            if not is_english_only(v, threshold=en_threshold):
                continue
            v_words = set(v.split())
            if canonical_words & v_words:
                filtered_variants.append(v)
            elif len(canonical_words) == 1 and len(v_words) == 1:
                if string_similarity(canonical, v) >= 0.90:
                    filtered_variants.append(v)
            elif canonical in v or v in canonical:
                filtered_variants.append(v)

        tag_id = stable_hash(canonical)
        tag_slug = tag_to_slug(canonical)
        df = final_df_dict.get(canonical, 0)
        score = df / n_projects

        rows.append({
            'tag_id': tag_id,
            'tag': canonical,
            'tag_slug': tag_slug,
            'df': df,
            'score': score,
            'parent_tag_id': '',
            'variants': ';'.join(filtered_variants),
            'status': 'active',
            'version': config['version'],
            'updated_at': pd.Timestamp.now().isoformat()
        })

    vocab_df = pd.DataFrame(rows)

    if len(vocab_df) > config['target_vocab_size']:
        logger.warning("Vocab size %d > target %d. Consider raising min_df.",
                        len(vocab_df), config['target_vocab_size'])

    vocab_df.to_csv(output_path, index=False)
    logger.info("Vocabulary saved: %s (%d tags)", output_path, len(vocab_df))
    return vocab_df


if __name__ == '__main__':
    config = load_config()
    setup_logging(config)
    build_vocabulary(config)
