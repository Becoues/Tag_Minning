"""Tagging pipeline runner: orchestrates chunked tag assignment."""
import logging
from typing import Dict

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils import project_root, load_config, ensure_dir, setup_logging
from src.common.embeddings import load_sentence_model, compute_text_embeddings, build_faiss_index
from src.common.filters import build_stopwords, build_banlists
from src.common.text import iter_project_text_chunks, count_projects
from src.seo.lexicons import load_lexicons
from src.tagger.index import (
    load_vocabulary, build_tag_embeddings, build_exact_match_index, build_tag_stats,
)
from src.tagger.match import exact_match, semantic_match_batch
from src.tagger.assemble import (
    TaggingContext, assemble_tags_nlp, assemble_tags_seo, assemble_tags_fused,
)

logger = logging.getLogger(__name__)

BATCH_SIZE = 128


def _load_llm_object_map(input_path, chunksize: int = 5000) -> Dict[str, str]:
    """Load project_id → llm_object mapping from input CSV."""
    obj_map = {}
    try:
        for chunk in pd.read_csv(input_path, usecols=['project_id', 'llm_object'],
                                 chunksize=chunksize, dtype=str):
            for _, row in chunk.iterrows():
                val = row.get('llm_object')
                if pd.notna(val) and str(val).strip() and str(val).strip() != 'nan':
                    obj_map[str(row['project_id'])] = str(val).strip().lower()
    except (ValueError, KeyError):
        logger.warning("llm_object column not found in input CSV; skipping anchor tag.")
    return obj_map


def _append_anchor_tag(result: Dict, llm_object: str) -> Dict:
    """Prepend llm_object as anchor tag if not already present in result tags."""
    existing_tags = result['tags'].split('|')
    existing_lower = {t.lower() for t in existing_tags}
    if llm_object.lower() in existing_lower:
        # Already present — move it to front
        sources = result['sources'].split('|')
        confs = result['confidences'].split('|')
        idx = next(i for i, t in enumerate(existing_tags) if t.lower() == llm_object.lower())
        tag = existing_tags.pop(idx)
        src = sources.pop(idx)
        conf = confs.pop(idx)
        result['tags'] = '|'.join([tag] + existing_tags)
        result['sources'] = '|'.join([src] + sources)
        result['confidences'] = '|'.join([conf] + confs)
        return result
    result['tags'] = f'{llm_object}|{result["tags"]}'
    result['sources'] = f'anchor|{result["sources"]}'
    result['confidences'] = f'1.00|{result["confidences"]}'
    return result


def tag_projects(config: Dict) -> None:
    """Main tagging pipeline: stream projects, assign tags, write results."""
    input_path = project_root() / config.get('input_csv', 'data/interim/project_case.csv')
    version_dir = project_root() / "data" / "processed" / f"v{config['version']}"
    vocab_path = version_dir / "tag_vocabulary.csv"
    output_tags_path = version_dir / "project_tags.csv"
    output_counts_path = version_dir / "tag_project_counts.csv"
    ensure_dir(version_dir)

    # Load resources
    vocab = load_vocabulary(vocab_path)
    logger.info("Vocabulary size: %d", len(vocab))

    model = load_sentence_model(config)
    tag_embeddings = build_tag_embeddings(vocab, model)
    faiss_index = build_faiss_index(tag_embeddings)
    tag_id_to_index = {tid: i for i, tid in enumerate(vocab['tag_id'])}
    exact_index, _ = build_exact_match_index(vocab)

    chunksize = int(config.get('csv_chunksize', 5000))
    max_projects = int(config.get('max_projects_tag', 0) or 0)
    n_projects = count_projects(input_path, chunksize, max_projects=max_projects)
    df_ratio_map, idf_map = build_tag_stats(vocab, n_projects)

    stopwords = build_stopwords(config)
    ban_phrases, ban_regex = build_banlists(config)
    seo_enable = bool(config.get('seo_enable', False))
    fused_mode = bool(config.get('fused_enable', False))

    llm_obj_map = _load_llm_object_map(input_path, chunksize)

    ctx = TaggingContext(
        vocab=vocab,
        tag_id_to_index=tag_id_to_index,
        tag_embeddings=tag_embeddings,
        tag_id_to_tag=dict(zip(vocab['tag_id'], vocab['tag'])),
        tag_text_to_id={str(t).lower(): tid for t, tid in zip(vocab['tag'], vocab['tag_id'])},
        stopwords=stopwords,
        ban_phrases=ban_phrases,
        ban_regex=ban_regex,
        config=config,
        df_ratio_map=df_ratio_map,
        idf_map=idf_map,
        model=model,
        seo_lexicons=load_lexicons(config) if (seo_enable or fused_mode) else None,
    )

    # Stream and process
    first_write = True
    tag_counts: Dict[str, int] = {}
    processed = 0

    for pids, texts_list in tqdm(
        iter_project_text_chunks(input_path, chunksize), desc="Chunks"
    ):
        if max_projects and processed >= max_projects:
            break
        if max_projects:
            remain = max_projects - processed
            pids, texts_list = pids[:remain], texts_list[:remain]

        results = []
        for batch_start in range(0, len(texts_list), BATCH_SIZE):
            batch_texts = texts_list[batch_start:batch_start + BATCH_SIZE]
            batch_pids = pids[batch_start:batch_start + BATCH_SIZE]
            batch_embs = compute_text_embeddings(model, batch_texts)

            # NLP pre-processing: batch exact match + batch semantic match
            need_nlp = not seo_enable or fused_mode
            if need_nlp:
                exact_batch = [
                    exact_match(text, exact_index, stopwords, ban_phrases, ban_regex)
                    for text in batch_texts
                ]
                exact_ids_batch = [{tid for _, tid, _ in em} for em in exact_batch]

                semantic_batch = [None] * len(batch_texts)
                need_sem = [
                    i for i, ids in enumerate(exact_ids_batch)
                    if len(ids) < config['per_project_max_tags']
                ]
                if need_sem:
                    sem_embs = np.array([batch_embs[i] for i in need_sem], dtype='float32')
                    sem_ids = [exact_ids_batch[i] for i in need_sem]
                    sem_texts = [batch_texts[i] for i in need_sem]
                    sem_results = semantic_match_batch(
                        sem_texts, model, faiss_index, vocab,
                        sem_ids, config, precomputed_embs=sem_embs,
                    )
                    for j, orig_i in enumerate(need_sem):
                        semantic_batch[orig_i] = sem_results[j]
            else:
                exact_batch = [[] for _ in batch_texts]
                semantic_batch = [None] * len(batch_texts)

            # Per-project assembly
            for i, (pid, text) in enumerate(zip(batch_pids, batch_texts)):
                if fused_mode:
                    result = assemble_tags_fused(
                        pid, text, batch_embs[i],
                        exact_batch[i], semantic_batch[i], ctx,
                    )
                elif seo_enable:
                    result = assemble_tags_seo(pid, text, batch_embs[i], ctx)
                else:
                    result = assemble_tags_nlp(
                        pid, batch_embs[i],
                        exact_batch[i], semantic_batch[i], ctx,
                    )

                if result:
                    # Append llm_object as anchor tag if available
                    anchor = llm_obj_map.get(pid)
                    if anchor:
                        result = _append_anchor_tag(result, anchor)
                    results.append(result)
                    for tag in result['tags'].split('|'):
                        tag_counts[tag] = tag_counts.get(tag, 0) + 1

        if results:
            df = pd.DataFrame(results)
            df.to_csv(
                output_tags_path, index=False,
                mode='w' if first_write else 'a', header=first_write,
            )
            first_write = False
        processed += len(texts_list)

    logger.info("Project tags written to: %s", output_tags_path)

    # Write tag counts summary
    counts_rows = []
    for tag, count in sorted(tag_counts.items(), key=lambda x: -x[1]):
        matches = vocab[vocab['tag'] == tag]
        if not matches.empty:
            row = matches.iloc[0]
            counts_rows.append({
                'tag': tag,
                'tag_slug': row['tag_slug'],
                'project_count': count,
            })
    pd.DataFrame(counts_rows).to_csv(output_counts_path, index=False)
    logger.info("Tag counts written to: %s", output_counts_path)


if __name__ == '__main__':
    cfg = load_config()
    setup_logging(cfg)
    tag_projects(cfg)
