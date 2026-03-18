"""Tag assembly: NLP, SEO, and fused pipelines for per-project tag construction."""
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.common.text import is_english_only
from src.common.filters import is_banned
from src.seo.lexicons import SeoLexicons
from src.seo.rules import (
    seo_normalize_text, extract_tokens, extract_ngrams,
    build_level_tags, expand_core_seo_tags, apply_attribute_ratio_limit,
    apply_quota, sensitive_term_gate,
)
from src.tagger.match import (
    tag_relevance_ok, get_tag_embedding, tag_relevance_ok_text,
    should_keep_unigram, semantic_threshold, mmr_select,
    dedup_and_merge_tags,
)

logger = logging.getLogger(__name__)

# (tag_text, tag_id, score, source, confidence)
TagItem = Tuple[str, str, float, str, float]


@dataclass
class TaggingContext:
    """Shared state for tag assembly functions."""
    vocab: pd.DataFrame
    tag_id_to_index: Dict[str, int]
    tag_embeddings: np.ndarray
    tag_id_to_tag: Dict[str, str]
    tag_text_to_id: Dict[str, str]
    stopwords: Set[str]
    ban_phrases: Set[str]
    ban_regex: list
    config: Dict
    df_ratio_map: Dict[str, float]
    idf_map: Dict[str, float]
    model: SentenceTransformer
    tag_emb_cache: Dict[str, np.ndarray] = field(default_factory=dict)
    seo_lexicons: Optional[SeoLexicons] = None


def backfill_tags(used_tag_ids: Set[str], vocab: pd.DataFrame,
                  config: Dict) -> List[Tuple[str, float]]:
    """Backfill tags using parent tag_ids when too few tags are assigned."""
    if not config.get('backfill_use_parents', True):
        return []
    if 'parent_tag_id' not in vocab.columns:
        return []
    matched = vocab[vocab['tag_id'].isin(used_tag_ids)]
    parent_ids = matched['parent_tag_id'].dropna().unique()
    parent_ids = [pid for pid in parent_ids if pid and pid not in used_tag_ids]
    return [(pid, 0.70) for pid in parent_ids[:2]]


def _format_result(pid: str, items: List[TagItem],
                   version: str) -> Optional[Dict]:
    """Format assembled items into output dict."""
    if not items:
        return None
    return {
        'project_id': pid,
        'tags': '|'.join(t for t, _, _, _, _ in items),
        'sources': '|'.join(s for _, _, _, s, _ in items),
        'confidences': '|'.join(f"{c:.2f}" for _, _, _, _, c in items),
        'version': version,
    }


def _is_tag_acceptable(tag_text: str, tag_id: str, text_emb: np.ndarray,
                       ctx: TaggingContext, check_unigram: bool = True) -> bool:
    """Common tag acceptance filter: english, stopwords, banned, unigram, relevance."""
    if not is_english_only(tag_text, threshold=0.95):
        return False
    if tag_text in ctx.stopwords or any(w in ctx.stopwords for w in tag_text.split()):
        return False
    if is_banned(tag_text, ctx.ban_phrases, ctx.ban_regex):
        return False
    if check_unigram and len(tag_text.split()) == 1:
        if not should_keep_unigram(tag_id, ctx.df_ratio_map, ctx.idf_map, ctx.config):
            return False
    relevance_min = float(ctx.config.get('tag_text_relevance_min', 0.35))
    if not tag_relevance_ok(text_emb, tag_id, ctx.tag_id_to_index,
                            ctx.tag_embeddings, relevance_min):
        return False
    return True


def _collect_nlp_items(
    text_emb: np.ndarray,
    exact_matches: List[Tuple[str, str, float]],
    semantic_results: Optional[List[Tuple[str, float]]],
    ctx: TaggingContext,
) -> List[TagItem]:
    """Collect raw NLP tag items (exact + semantic + backfill) before dedup."""
    items: List[TagItem] = []
    used_tag_ids: Set[str] = set()
    seen_texts: Set[str] = set()
    max_tags = ctx.config['per_project_max_tags']
    min_tags = ctx.config['per_project_min_tags']

    # 1) Exact matches (sorted by confidence, phrases first)
    #    Skip unigram filter for exact matches — if the word appears in text, keep it.
    for tag_text, tag_id, conf in sorted(exact_matches, key=lambda x: -x[2]):
        if not _is_tag_acceptable(tag_text, tag_id, text_emb, ctx, check_unigram=False):
            continue
        used_tag_ids.add(tag_id)
        if tag_text not in seen_texts:
            items.append((tag_text, tag_id, conf, 'exact', conf))
            seen_texts.add(tag_text)

    # 2) Semantic matches via MMR
    if semantic_results:
        generic_cap = float(ctx.config.get('generic_df_ratio_cap', 0.30))
        hard_generic_sim = float(ctx.config.get('hard_generic_sim', 0.72))
        beta = float(ctx.config.get('semantic_score_df_penalty',
                                     ctx.config.get('semantic_df_penalty', 0.06)))
        gamma = float(ctx.config.get('semantic_score_idf_weight', 0.05))
        exact_tag_ids = {tid for _, tid, _ in exact_matches}

        candidates = []
        for tag_id, sim in semantic_results:
            df_ratio = ctx.df_ratio_map.get(tag_id, 0.0)
            thr = semantic_threshold(df_ratio, ctx.config)
            if sim < thr:
                continue
            if df_ratio > generic_cap and tag_id not in exact_tag_ids and sim < hard_generic_sim:
                continue
            score = sim - beta * df_ratio + gamma * ctx.idf_map.get(tag_id, 0.0)
            candidates.append((tag_id, sim, score))

        if candidates:
            selected = mmr_select(
                candidates, ctx.tag_id_to_index, ctx.tag_embeddings,
                max_tags - len(used_tag_ids),
                float(ctx.config.get('mmr_lambda', 0.7)),
            )
            for tag_id, sim in selected:
                if tag_id in used_tag_ids:
                    continue
                tag_text = ctx.tag_id_to_tag[tag_id]
                if not _is_tag_acceptable(tag_text, tag_id, text_emb, ctx):
                    continue
                items.append((tag_text, tag_id, sim, 'semantic', sim))
                used_tag_ids.add(tag_id)

    # 3) Backfill from parents if too few tags
    if len(used_tag_ids) < min_tags:
        for tag_id, conf in backfill_tags(used_tag_ids, ctx.vocab, ctx.config):
            if len(used_tag_ids) >= min_tags:
                break
            if tag_id in used_tag_ids or tag_id not in ctx.tag_id_to_tag:
                continue
            tag_text = ctx.tag_id_to_tag[tag_id]
            if not _is_tag_acceptable(tag_text, tag_id, text_emb, ctx):
                continue
            items.append((tag_text, tag_id, conf, 'backfill', conf))
            used_tag_ids.add(tag_id)

    return items


def _collect_seo_items(
    text: str, text_emb: np.ndarray, ctx: TaggingContext,
) -> List[TagItem]:
    """Collect raw SEO tag items before dedup."""
    if ctx.seo_lexicons is None:
        return []

    text_norm = seo_normalize_text(text)
    if not is_english_only(text_norm, threshold=0.95):
        return []

    tokens = extract_tokens(text_norm)
    candidates = extract_ngrams(tokens, max_n=3)
    candidates = {
        c for c in candidates
        if c and c != "nan"
        and c not in ctx.stopwords
        and not any(w in ctx.stopwords for w in c.split())
        and not is_banned(c, ctx.ban_phrases, ctx.ban_regex)
    }

    level_tags = build_level_tags(text_norm, candidates, ctx.seo_lexicons)
    if ctx.config.get("seo_core_expand", True):
        expand_core_seo_tags(text_norm, candidates, ctx.seo_lexicons, level_tags)
    apply_attribute_ratio_limit(
        level_tags, ctx.seo_lexicons,
        float(ctx.config.get("seo_attribute_ratio_cap", 0.35)),
    )
    tags = apply_quota(level_tags, ctx.config)
    tags = sensitive_term_gate(tags, text_norm, ctx.seo_lexicons.sensitive_terms)

    items: List[TagItem] = []
    relevance_min = float(ctx.config.get('tag_text_relevance_min', 0.35))
    for tag_text in tags:
        if not tag_text or tag_text == "nan":
            continue
        if not is_english_only(tag_text, threshold=0.95):
            continue
        if tag_text in ctx.stopwords or any(w in ctx.stopwords for w in tag_text.split()):
            continue
        if is_banned(tag_text, ctx.ban_phrases, ctx.ban_regex):
            continue

        tag_id = ctx.tag_text_to_id.get(tag_text.lower(), tag_text)
        # Relevance check for tags not directly found in text
        if tag_text not in text_norm:
            tag_emb = get_tag_embedding(
                tag_text, tag_id, ctx.tag_id_to_index,
                ctx.tag_embeddings, ctx.model, ctx.tag_emb_cache,
            )
            if not tag_relevance_ok_text(text_emb, tag_emb, relevance_min):
                continue

        source = "seo"
        for level in ["L1", "L2", "L3", "L4"]:
            if tag_text in level_tags.get(level, []):
                source = f"seo_{level}"
                break
        items.append((tag_text, tag_id, 1.0, source, 1.0))

    return items


def assemble_tags_nlp(
    pid: str, text_emb: np.ndarray,
    exact_matches: List[Tuple[str, str, float]],
    semantic_results: Optional[List[Tuple[str, float]]],
    ctx: TaggingContext,
) -> Optional[Dict]:
    """Assemble tags using NLP pipeline: exact match + semantic + backfill."""
    items = _collect_nlp_items(text_emb, exact_matches, semantic_results, ctx)
    items = dedup_and_merge_tags(
        items, ctx.tag_id_to_index, ctx.tag_embeddings,
        ctx.config, ctx.stopwords, ctx.ban_phrases, ctx.ban_regex,
    )
    return _format_result(pid, items, ctx.config['version'])


def assemble_tags_seo(
    pid: str, text: str, text_emb: np.ndarray,
    ctx: TaggingContext,
) -> Optional[Dict]:
    """Assemble tags using SEO rule-based pipeline."""
    items = _collect_seo_items(text, text_emb, ctx)
    items = dedup_and_merge_tags(
        items, ctx.tag_id_to_index, ctx.tag_embeddings,
        ctx.config, ctx.stopwords, ctx.ban_phrases, ctx.ban_regex,
    )
    return _format_result(pid, items, ctx.config['version'])


def assemble_tags_fused(
    pid: str, text: str, text_emb: np.ndarray,
    exact_matches: List[Tuple[str, str, float]],
    semantic_results: Optional[List[Tuple[str, float]]],
    ctx: TaggingContext,
) -> Optional[Dict]:
    """Assemble tags by fusing NLP and SEO pipelines.

    Runs both pipelines, merges all items, deduplicates, and applies max_tags limit.
    """
    all_items = (_collect_nlp_items(text_emb, exact_matches, semantic_results, ctx)
                 + _collect_seo_items(text, text_emb, ctx))
    all_items = dedup_and_merge_tags(
        all_items, ctx.tag_id_to_index, ctx.tag_embeddings,
        ctx.config, ctx.stopwords, ctx.ban_phrases, ctx.ban_regex,
    )
    max_tags = ctx.config['per_project_max_tags']
    return _format_result(pid, all_items[:max_tags], ctx.config['version'])
