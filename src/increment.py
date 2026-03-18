"""Incremental tagging pipeline: expand vocabulary, tag new projects, generate dashboard."""
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

from src.common.text import iter_project_texts, is_english_only
from src.common.filters import build_stopwords, build_banlists
from src.common.embeddings import load_sentence_model
from src.utils import project_root, stable_hash, load_config, ensure_dir, setup_logging
from src.utils.io import read_csv, write_csv
from src.slugify import tag_to_slug
from src.vocab.statistics import (
    compute_document_frequency, compute_candidate_scores,
    compute_tfidf_filtered_df, filter_candidates,
)
from src.vocab.merge import (
    string_similarity, merge_string_variants, merge_semantic_variants,
)
from src.tagger.runner import tag_projects
from src.dashboard.report import generate_html_dashboard

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1: Incremental vocabulary expansion
# ---------------------------------------------------------------------------

def _build_existing_lookup(existing_vocab: pd.DataFrame) -> Tuple[Dict, Set[str], Dict]:
    """Build lookup structures from existing vocabulary."""
    # tag text (lower) -> row index
    tag_to_idx = {}
    # all known forms (tag + variants)
    all_known_forms: Set[str] = set()
    # first-word bucket -> list of tag texts (for fast string sim check)
    buckets: Dict[str, List[str]] = {}

    for idx, row in existing_vocab.iterrows():
        tag = str(row['tag']).lower()
        tag_to_idx[tag] = idx
        all_known_forms.add(tag)

        variants_str = str(row.get('variants', ''))
        if variants_str and variants_str != 'nan':
            for v in variants_str.split(';'):
                v = v.strip().lower()
                if v:
                    all_known_forms.add(v)

        # Bucket by first word (for multi-word) or first 3 chars (for unigram)
        words = tag.split()
        if len(words) > 1:
            for w in words:
                buckets.setdefault(w, []).append(tag)
        else:
            key = tag[:3] if len(tag) >= 3 else tag
            buckets.setdefault(key, []).append(tag)

    return tag_to_idx, all_known_forms, buckets


def expand_vocabulary(config: Dict) -> pd.DataFrame:
    """Expand existing vocabulary with candidates from incremental data."""
    prev_version = config['previous_version']
    data_dir = project_root() / "data"
    prev_vocab_path = data_dir / "processed" / f"v{prev_version}" / "tag_vocabulary.csv"
    prev_tags_path = data_dir / "processed" / f"v{prev_version}" / "project_tags.csv"
    version_dir = data_dir / "processed" / f"v{config['version']}"
    output_path = version_dir / "tag_vocabulary.csv"
    ensure_dir(version_dir)

    increment_csv = config.get('increment_input_csv', 'data/interim/tag_increment.csv')
    increment_path = project_root() / increment_csv
    en_threshold = config.get('english_threshold_vocab', 0.85)
    chunksize = int(config.get('csv_chunksize', 5000))
    sim_threshold = float(config.get('string_sim_threshold', 0.95))

    # Load existing vocabulary
    existing_vocab = pd.read_csv(prev_vocab_path)
    logger.info("Loaded existing vocabulary: %d tags from v%s", len(existing_vocab), prev_version)

    # Count old projects
    n_old_projects = sum(1 for _ in open(prev_tags_path)) - 1  # minus header
    logger.info("Old projects: %d", n_old_projects)

    # Build lookup structures
    tag_to_idx, all_known_forms, buckets = _build_existing_lookup(existing_vocab)

    stopwords = build_stopwords(config)
    ban_phrases, ban_regex = build_banlists(config)

    # Extract candidates from incremental data
    logger.info("Extracting candidates from incremental data...")
    texts = iter_project_texts(increment_path, chunksize)
    new_df_dict, n_new_projects, new_word_df = compute_document_frequency(
        texts, config, stopwords, ban_phrases, ban_regex)
    logger.info("New projects: %d, raw candidates: %d", n_new_projects, len(new_df_dict))

    combined_n_projects = n_old_projects + n_new_projects

    # TF-IDF filtering (optional)
    if int(config.get('tfidf_topk_per_doc', 0) or 0) > 0:
        candidate_scores = compute_candidate_scores(new_df_dict, new_word_df, n_new_projects)
        texts = iter_project_texts(increment_path, chunksize)
        new_df_dict = compute_tfidf_filtered_df(
            texts, new_df_dict, n_new_projects, config,
            stopwords, ban_phrases, ban_regex, candidate_scores)

    # Separate existing vs novel candidates
    existing_updates: Dict[str, int] = {}  # tag_lower -> additional df from new data
    novel_df_dict: Dict[str, int] = {}

    for phrase, df in new_df_dict.items():
        phrase_lower = phrase.lower()
        if phrase_lower in all_known_forms:
            # Find the canonical tag this form belongs to
            if phrase_lower in tag_to_idx:
                existing_updates[phrase_lower] = existing_updates.get(phrase_lower, 0) + df
            else:
                # It's a variant; find the canonical
                for idx, row in existing_vocab.iterrows():
                    variants_str = str(row.get('variants', ''))
                    if phrase_lower in [v.strip().lower() for v in variants_str.split(';') if v.strip()]:
                        tag_lower = str(row['tag']).lower()
                        existing_updates[tag_lower] = existing_updates.get(tag_lower, 0) + df
                        break
        else:
            novel_df_dict[phrase] = df

    logger.info("Existing tag DF updates: %d, novel candidates: %d",
                len(existing_updates), len(novel_df_dict))

    # String similarity dedup: check novel candidates against existing vocab
    truly_novel: Dict[str, int] = {}
    variant_additions: Dict[str, List[str]] = {}  # existing_tag -> [new_variants]

    for phrase, df in novel_df_dict.items():
        matched = False
        phrase_lower = phrase.lower()
        words = phrase_lower.split()

        # Check buckets for potential matches
        check_keys = words if len(words) > 1 else [phrase_lower[:3] if len(phrase_lower) >= 3 else phrase_lower]
        for key in check_keys:
            for existing_tag in buckets.get(key, []):
                if string_similarity(phrase_lower, existing_tag) >= sim_threshold:
                    existing_updates[existing_tag] = existing_updates.get(existing_tag, 0) + df
                    variant_additions.setdefault(existing_tag, []).append(phrase_lower)
                    matched = True
                    break
            if matched:
                break

        if not matched:
            truly_novel[phrase] = df

    logger.info("After string sim dedup: %d truly novel candidates", len(truly_novel))

    # Filter novel candidates
    if truly_novel:
        novel_candidates = filter_candidates(
            truly_novel, n_new_projects, config, new_word_df,
            stopwords, ban_phrases, ban_regex)
        logger.info("After filtering: %d novel candidates", len(novel_candidates))

        # String merge among novel candidates
        if novel_candidates:
            string_merged = merge_string_variants(novel_candidates, sim_threshold)

            # Semantic merge among novel candidates
            model = load_sentence_model(config)
            canonicals_after_string = list(string_merged.keys())
            semantic_merged = merge_semantic_variants(
                canonicals_after_string, model, truly_novel, n_new_projects, config)

            # Combine merge layers (same logic as builder.py)
            novel_final = set()
            novel_variant_map = {}
            for canonical, variants in string_merged.items():
                merged_to = None
                for sem_can, sem_vars in semantic_merged.items():
                    if canonical in [sem_can] + sem_vars:
                        merged_to = sem_can
                        break
                if merged_to:
                    if merged_to not in novel_final:
                        novel_final.add(merged_to)
                        novel_variant_map[merged_to] = []
                    novel_variant_map[merged_to].extend(variants)
                else:
                    novel_final.add(canonical)
                    novel_variant_map[canonical] = variants
        else:
            novel_final = set()
            novel_variant_map = {}
    else:
        novel_final = set()
        novel_variant_map = {}

    # Build output: update existing vocab + append novel tags
    now = pd.Timestamp.now().isoformat()
    rows = []

    # 1. Existing tags with updated DF
    for _, row in existing_vocab.iterrows():
        tag_lower = str(row['tag']).lower()
        additional_df = existing_updates.get(tag_lower, 0)
        new_df = int(row['df']) + additional_df
        new_score = new_df / combined_n_projects

        # Append any new variants
        variants_str = str(row.get('variants', ''))
        existing_variants = [v.strip() for v in variants_str.split(';') if v.strip()] if variants_str and variants_str != 'nan' else []
        new_vars = variant_additions.get(tag_lower, [])
        all_variants = list(dict.fromkeys(existing_variants + new_vars))  # dedup preserving order

        rows.append({
            'tag_id': row['tag_id'],
            'tag': row['tag'],
            'tag_slug': row['tag_slug'],
            'df': new_df,
            'score': round(new_score, 6),
            'parent_tag_id': row.get('parent_tag_id', ''),
            'variants': ';'.join(all_variants),
            'status': 'active',
            'version': config['version'],
            'updated_at': now,
        })

    # 2. Novel tags
    for canonical in sorted(novel_final, key=lambda x: -truly_novel.get(x, 0)):
        if not is_english_only(canonical, threshold=en_threshold):
            continue

        raw_variants = novel_variant_map.get(canonical, [])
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

        all_forms = [canonical] + raw_variants
        df_sum = sum(truly_novel.get(f, 0) for f in all_forms)

        rows.append({
            'tag_id': stable_hash(canonical),
            'tag': canonical,
            'tag_slug': tag_to_slug(canonical),
            'df': df_sum,
            'score': round(df_sum / combined_n_projects, 6),
            'parent_tag_id': '',
            'variants': ';'.join(filtered_variants),
            'status': 'active',
            'version': config['version'],
            'updated_at': now,
        })

    vocab_df = pd.DataFrame(rows)
    vocab_df.to_csv(output_path, index=False)
    n_new = len(novel_final)
    logger.info("Vocabulary saved: %s (%d total, %d new tags)",
                output_path, len(vocab_df), n_new)
    return vocab_df


# ---------------------------------------------------------------------------
# Step 2: Incremental tagging
# ---------------------------------------------------------------------------

def tag_increment(config: Dict) -> None:
    """Tag incremental projects and merge with previous results."""
    prev_version = config['previous_version']
    data_dir = project_root() / "data"
    version_dir = data_dir / "processed" / f"v{config['version']}"
    prev_tags_path = data_dir / "processed" / f"v{prev_version}" / "project_tags.csv"
    increment_tags_path = version_dir / "project_tags_increment.csv"
    merged_tags_path = version_dir / "project_tags.csv"
    counts_path = version_dir / "tag_project_counts.csv"

    # Tag only the incremental projects using existing tag_projects()
    tag_config = config.copy()
    tag_config['input_csv'] = config['increment_input_csv']
    tag_projects(tag_config)

    # The output is at version_dir/project_tags.csv — rename to increment
    temp_output = version_dir / "project_tags.csv"
    temp_output.rename(increment_tags_path)
    logger.info("Increment tags: %s", increment_tags_path)

    # Merge old + new
    old_tags = pd.read_csv(prev_tags_path)
    new_tags = pd.read_csv(increment_tags_path)
    old_tags['version'] = str(config['version'])
    merged = pd.concat([old_tags, new_tags], ignore_index=True)
    merged = merged.drop_duplicates(subset='project_id', keep='last')
    merged.to_csv(merged_tags_path, index=False)
    logger.info("Merged tags: %s (%d projects)", merged_tags_path, len(merged))

    # Rebuild tag_project_counts from merged
    tag_counts: Counter = Counter()
    for _, row in merged.iterrows():
        tags_str = str(row.get('tags', ''))
        if tags_str and tags_str != 'nan':
            for tag in tags_str.split('|'):
                tag = tag.strip()
                if tag and tag != 'nan':
                    tag_counts[tag] += 1

    vocab = pd.read_csv(version_dir / "tag_vocabulary.csv")
    tag_to_slug_map = dict(zip(vocab['tag'], vocab['tag_slug']))

    counts_rows = [
        {'tag': tag, 'tag_slug': tag_to_slug_map.get(tag, ''), 'project_count': count}
        for tag, count in sorted(tag_counts.items(), key=lambda x: -x[1])
    ]
    pd.DataFrame(counts_rows).to_csv(counts_path, index=False)
    logger.info("Tag counts: %s (%d tags)", counts_path, len(counts_rows))


# ---------------------------------------------------------------------------
# Step 3: Incremental dashboard
# ---------------------------------------------------------------------------

def generate_increment_dashboard(config: Dict) -> None:
    """Generate dashboard for incremental results, comparing with previous version."""
    prev_version = config['previous_version']
    version_dir = project_root() / "data" / "processed" / f"v{config['version']}"
    tags_csv = version_dir / "project_tags.csv"
    previous_csv = project_root() / "data" / "processed" / f"v{prev_version}" / "project_tags.csv"
    output_path = project_root() / "reports" / f"dashboard_v{config['version']}.html"

    generate_html_dashboard(
        tags_csv=tags_csv,
        output_path=output_path,
        config=config,
        previous_csv=previous_csv if previous_csv.exists() else None,
    )
    logger.info("Dashboard: %s", output_path)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main():
    config = load_config()
    setup_logging(config)

    logger.info("=== Incremental Pipeline: v%s -> v%s ===",
                config.get('previous_version', '?'), config['version'])

    logger.info("=== Step 1: Incremental Vocab Expansion ===")
    expand_vocabulary(config)

    logger.info("=== Step 2: Incremental Tagging ===")
    tag_increment(config)

    logger.info("=== Step 3: Incremental Dashboard ===")
    generate_increment_dashboard(config)

    logger.info("=== Incremental pipeline complete ===")


if __name__ == '__main__':
    main()
