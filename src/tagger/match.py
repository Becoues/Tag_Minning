"""Matching algorithms: exact match, semantic match, MMR, dedup."""
import re
import logging
from typing import Dict, List, Set, Tuple

import numpy as np
import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.common.text import is_english_only
from src.common.filters import is_banned
from src.common.embeddings import compute_text_embeddings
from src.textnorm import normalize_text

logger = logging.getLogger(__name__)


def tag_relevance_ok(text_emb: np.ndarray, tag_id: str,
                     tag_id_to_index: Dict[str, int],
                     tag_embeddings: np.ndarray, min_sim: float) -> bool:
    """Check if a tag meets minimum relevance to the project text."""
    idx = tag_id_to_index.get(tag_id)
    if idx is None:
        return False
    return float(np.dot(text_emb, tag_embeddings[idx])) >= min_sim


def get_tag_embedding(tag_text: str, tag_id: str,
                      tag_id_to_index: Dict[str, int],
                      tag_embeddings: np.ndarray,
                      model: SentenceTransformer,
                      cache: Dict[str, np.ndarray]) -> np.ndarray | None:
    """Get tag embedding from index or compute and cache it."""
    idx = tag_id_to_index.get(tag_id)
    if idx is not None:
        return tag_embeddings[idx]
    key = tag_text.lower()
    if key in cache:
        return cache[key]
    emb = compute_text_embeddings(model, [tag_text])
    if emb.shape[0] > 0:
        cache[key] = emb[0]
        return emb[0]
    return None


def tag_relevance_ok_text(text_emb: np.ndarray, tag_emb: np.ndarray,
                          min_sim: float) -> bool:
    """Check tag-text relevance using precomputed tag embedding."""
    if tag_emb is None:
        return False
    return float(np.dot(text_emb, tag_emb)) >= min_sim


def semantic_threshold(df_ratio: float, config: Dict) -> float:
    """Compute dynamic semantic acceptance threshold based on tag frequency."""
    base = float(config.get('semantic_base', config.get('semantic_cos_accept', 0.45)))
    df_penalty = float(config.get('semantic_df_penalty', 0.0))
    tail_bonus = float(config.get('semantic_tail_bonus', 0.0))
    thr = base + df_penalty * df_ratio - tail_bonus * (1 - df_ratio)
    return min(0.95, max(0.2, thr))


def should_keep_unigram(tag_id: str, df_ratio_map: Dict[str, float],
                        idf_map: Dict[str, float], config: Dict) -> bool:
    """Check if a unigram tag should be kept based on df/IDF constraints."""
    cap = float(config.get('unigram_df_ratio_cap', 0.02))
    min_idf = float(config.get('unigram_min_idf', 0.0))
    df_ratio = df_ratio_map.get(tag_id, 0.0)
    if df_ratio > cap:
        return False
    if min_idf > 0 and idf_map.get(tag_id, 0.0) < min_idf:
        return False
    return True


def exact_match(text: str,
                exact_index: Dict[str, List[Tuple[str, float, bool]]],
                stopwords: Set[str],
                ban_phrases: Set[str],
                ban_regex: list,
                en_threshold: float = 0.95) -> List[Tuple[str, str, float]]:
    """Exact phrase matching using strict word boundary matching.

    Returns: [(matched_text, tag_id, confidence), ...]
    """
    matches = []
    norm_text = normalize_text(text, lowercase=True, strip_punct=False, keep_digits=True)

    def strict_word_match(word: str) -> bool:
        pattern = r'\b' + re.escape(word) + r'\b'
        return bool(re.search(pattern, norm_text, re.IGNORECASE))

    # Single-word matching (reduced confidence)
    words = [w for w in re.findall(r'\b\w+\b', norm_text.lower())
             if w not in stopwords and len(w) >= 3]
    for word in words:
        if word in exact_index and strict_word_match(word):
            for tag_id, conf, is_variant in exact_index[word]:
                adjusted_conf = conf * 0.79
                if is_banned(word, ban_phrases, ban_regex):
                    continue
                matches.append((word, tag_id, adjusted_conf))

    # Multi-word matching (2-3 grams, higher confidence)
    tokens = [t for t in re.findall(r'\b\w+\b', norm_text.lower()) if t not in stopwords]
    for n in [2, 3]:
        for i in range(len(tokens) - n + 1):
            ngram = ' '.join(tokens[i:i+n])
            if ngram in exact_index:
                pattern = r'\b' + re.escape(ngram) + r'\b'
                if re.search(pattern, norm_text, re.IGNORECASE):
                    if is_banned(ngram, ban_phrases, ban_regex):
                        continue
                    for tag_id, conf, is_variant in exact_index[ngram]:
                        matches.append((ngram, tag_id, conf))

    # Deduplicate: keep highest confidence per (text, tag_id) pair
    match_dict = {}
    for tag_text, tag_id, conf in matches:
        key = (tag_text, tag_id)
        if key not in match_dict or conf > match_dict[key]:
            match_dict[key] = conf

    return [(tag_text, tag_id, conf) for (tag_text, tag_id), conf in match_dict.items()]


def semantic_match_batch(
    texts: List[str], model: SentenceTransformer, index: faiss.Index,
    vocab: pd.DataFrame, exact_tag_ids_batch: List[Set[str]],
    config: Dict, precomputed_embs: np.ndarray | None = None
) -> List[List[Tuple[str, float]]]:
    """Batch semantic nearest-neighbor matching via FAISS.

    Returns: per-text list of [(tag_id, similarity), ...]
    """
    if not texts:
        return []

    text_embs = precomputed_embs if precomputed_embs is not None else compute_text_embeddings(model, texts)

    k = config['ann_topk']
    try:
        distances, indices = index.search(text_embs, k)
    except Exception:
        distances_list, indices_list = [], []
        for emb in text_embs:
            dist, idx = index.search(emb.reshape(1, -1), k)
            distances_list.append(dist[0])
            indices_list.append(idx[0])
        distances = np.array(distances_list)
        indices = np.array(indices_list)

    threshold = float(config.get('semantic_base', config.get('semantic_cos_accept', 0.45)))
    results = []

    for i, exact_ids in enumerate(exact_tag_ids_batch):
        candidates = []
        for sim, idx in zip(distances[i], indices[i]):
            tag_id = vocab.iloc[idx]['tag_id']
            if tag_id not in exact_ids and sim >= threshold:
                candidates.append((tag_id, float(sim)))
        results.append(candidates)

    return results


def mmr_select(candidates: List[Tuple[str, float, float]],
               tag_id_to_index: Dict[str, int],
               tag_embeddings: np.ndarray,
               max_tags: int, lambda_: float) -> List[Tuple[str, float]]:
    """Maximal Marginal Relevance selection for tag diversity.

    Args:
        candidates: [(tag_id, sim, score)]
    Returns:
        [(tag_id, sim)]
    """
    if not candidates:
        return []
    selected = []
    remaining = sorted(candidates, key=lambda x: -x[2])

    while remaining and len(selected) < max_tags:
        if not selected:
            tag_id, sim, _ = remaining.pop(0)
            selected.append((tag_id, sim))
            continue
        best_idx, best_mmr = None, -1e9
        for idx, (tag_id, sim, score) in enumerate(remaining):
            emb_idx = tag_id_to_index.get(tag_id)
            if emb_idx is None:
                redundancy = 0.0
            else:
                cand_emb = tag_embeddings[emb_idx]
                redundancy = 0.0
                for sel_id, _ in selected:
                    sel_idx = tag_id_to_index.get(sel_id)
                    if sel_idx is not None:
                        redundancy = max(redundancy, float(np.dot(cand_emb, tag_embeddings[sel_idx])))
            mmr = lambda_ * score - (1 - lambda_) * redundancy
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx
        tag_id, sim, _ = remaining.pop(best_idx)
        selected.append((tag_id, sim))
    return selected


def dedup_and_merge_tags(
    items: List[Tuple[str, str, float, str, float]],
    tag_id_to_index: Dict[str, int],
    tag_embeddings: np.ndarray,
    config: Dict,
    stopwords: Set[str],
    ban_phrases: Set[str],
    ban_regex: list,
    en_threshold: float = 0.95,
) -> List[Tuple[str, str, float, str, float]]:
    """Deduplicate and clean tag list: text dedup, semantic dedup, final filter.

    Items format: (tag_text, tag_id, score, source, confidence)
    """
    if not items:
        return []

    # 1) Keep best score per tag_text
    best = {}
    for tag_text, tag_id, score, source, conf in items:
        key = tag_text.lower()
        if key not in best or score > best[key][2]:
            best[key] = (tag_text, tag_id, score, source, conf)
    items = list(best.values())

    # 2) Semantic / containment dedup
    sim_th = float(config.get('tag_dedup_sim', 0.85))
    keep = [True] * len(items)
    for i in range(len(items)):
        if not keep[i]:
            continue
        ti, idi, score_i, _, _ = items[i]
        wi = ti.split()
        for j in range(i + 1, len(items)):
            if not keep[j]:
                continue
            tj, idj, score_j, _, _ = items[j]
            wj = tj.split()
            if set(wi) <= set(wj) or set(wj) <= set(wi):
                if len(wi) <= len(wj):
                    keep[j] = False
                else:
                    keep[i] = False
                continue
            idx_i = tag_id_to_index.get(idi)
            idx_j = tag_id_to_index.get(idj)
            if idx_i is not None and idx_j is not None:
                sim = float(np.dot(tag_embeddings[idx_i], tag_embeddings[idx_j]))
                if sim >= sim_th:
                    if score_i >= score_j:
                        keep[j] = False
                    else:
                        keep[i] = False
    merged = [items[i] for i in range(len(items)) if keep[i]]

    # 3) Final cleaning
    cleaned = []
    for tag_text, tag_id, score, source, conf in merged:
        if len(tag_text.split()) > 3:
            continue
        if not is_english_only(tag_text, threshold=en_threshold):
            continue
        if tag_text in stopwords or any(w in stopwords for w in tag_text.split()):
            continue
        if is_banned(tag_text, ban_phrases, ban_regex):
            continue
        cleaned.append((tag_text, tag_id, score, source, conf))
    return cleaned
