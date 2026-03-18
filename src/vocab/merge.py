"""String and semantic variant merging for vocabulary deduplication."""
import logging
from collections import defaultdict, Counter
from typing import Dict, List, Set, Tuple

import numpy as np
from tqdm import tqdm
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)


def string_similarity(s1: str, s2: str) -> float:
    """Jaro-Winkler similarity between two strings."""
    from Levenshtein import jaro_winkler
    return jaro_winkler(s1, s2)


def merge_string_variants(phrases: List[str], threshold: float) -> Dict[str, List[str]]:
    """Merge string-level variants with strict common-word constraints.

    Optimized with first-word bucketing to reduce O(n^2) comparisons.

    Rules:
    1. Unigrams: must be identical or >= 95% similar.
    2. Multi-word: must share at least one complete common word.
    3. Length ratio must be >= 0.6.
    """
    # Bucket by first word for efficiency
    buckets: Dict[str, List[str]] = defaultdict(list)
    unigrams: List[str] = []

    for phrase in phrases:
        words = phrase.split()
        if len(words) == 1:
            unigrams.append(phrase)
        else:
            # Index by each word in the phrase (since we need common words)
            for w in words:
                buckets[w].append(phrase)

    merged = {}
    processed = set()

    # Handle unigrams: sort and compare neighbors
    unigrams.sort()
    for i, phrase in enumerate(tqdm(unigrams, desc="String merge (unigrams)")):
        if phrase in processed:
            continue
        cluster = [phrase]
        processed.add(phrase)
        # Only compare with nearby unigrams (same first 2 chars as heuristic)
        prefix = phrase[:2]
        for j in range(i + 1, len(unigrams)):
            other = unigrams[j]
            if other in processed:
                continue
            if other[:2] != prefix and string_similarity(phrase, other) < 0.90:
                # Quick skip for very different strings
                if abs(len(phrase) - len(other)) > 3:
                    continue
            if phrase == other:
                cluster.append(other)
                processed.add(other)
            elif string_similarity(phrase, other) >= 0.95:
                cluster.append(other)
                processed.add(other)
        canonical = min(cluster, key=len)
        merged[canonical] = [p for p in cluster if p != canonical]

    # Handle multi-word phrases: iterate buckets
    all_multiword = set(p for p in phrases if len(p.split()) > 1)
    for phrase in tqdm(sorted(all_multiword), desc="String merge (multi-word)"):
        if phrase in processed:
            continue
        cluster = [phrase]
        processed.add(phrase)
        words_p = set(phrase.split())

        # Find candidates from shared-word buckets
        candidate_set = set()
        for w in words_p:
            for other in buckets.get(w, []):
                if other not in processed and other != phrase:
                    candidate_set.add(other)

        for other in candidate_set:
            if other in processed:
                continue
            words_o = set(other.split())
            common_words = words_p & words_o
            if not common_words:
                continue
            len_ratio = min(len(phrase), len(other)) / max(len(phrase), len(other))
            if len_ratio < 0.6:
                continue
            sim = string_similarity(phrase, other)
            if sim >= max(threshold, 0.88):
                min_words = min(len(words_p), len(words_o))
                if len(common_words) >= max(1, min_words * 0.5):
                    cluster.append(other)
                    processed.add(other)

        canonical = min(cluster, key=len)
        merged[canonical] = [p for p in cluster if p != canonical]

    return merged


def lexical_constraint(p1: str, p2: str) -> bool:
    """Check if two phrases have sufficient lexical overlap for merging."""
    w1 = p1.split()
    w2 = p2.split()
    if set(w1) & set(w2):
        return True
    if w1 and w2 and w1[-1] == w2[-1]:
        return True
    if p1 in p2 or p2 in p1:
        return True
    if len(w1) == 1 and len(w2) == 1 and string_similarity(p1, p2) >= 0.92:
        return True
    return False


def dynamic_merge_threshold(phrase: str, df_dict: Dict[str, int],
                            n_projects: int, config: Dict) -> float:
    """Compute length- and frequency-aware merge threshold."""
    length = len(phrase.split())
    base = config.get('merge_cos_by_len', {}).get(length, config.get('semantic_cos_threshold', 0.25))
    df = df_dict.get(phrase, 0)
    df_ratio = df / n_projects if n_projects else 0
    penalty = config.get('merge_df_penalty', 0.0) * df_ratio
    return min(0.95, max(0.5, base + penalty))


def canonical_score(phrase: str, df_dict: Dict[str, int], n_projects: int) -> float:
    """Score a phrase for canonical selection (prefer 2-3 word, moderate df)."""
    length = len(phrase.split())
    length_bonus = 1.0 if 2 <= length <= 3 else (0.5 if length > 3 else 0.0)
    df = df_dict.get(phrase, 0)
    df_norm = df / n_projects if n_projects else 0
    score = 0.7 * df_norm + 0.3 * length_bonus
    if df_norm > 0.3:
        score *= 0.7
    return score


def merge_semantic_variants(canonicals: List[str], model,
                            df_dict: Dict[str, int], n_projects: int,
                            config: Dict) -> Dict[str, List[str]]:
    """Graph-based semantic clustering with dynamic thresholds and lexical constraints."""
    logger.info("Encoding %d phrases for semantic merging...", len(canonicals))
    embeddings = model.encode(canonicals, show_progress_bar=True, batch_size=64)
    embeddings = normalize(embeddings)

    topk = int(config.get('merge_ann_topk', 30))
    nbrs = NearestNeighbors(n_neighbors=min(topk, len(canonicals)), metric='cosine')
    nbrs.fit(embeddings)
    distances, indices = nbrs.kneighbors(embeddings)

    # Union-Find
    parent = list(range(len(canonicals)))
    edge_sims = defaultdict(list)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b, sim):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
        edge_sims[find(a)].append(sim)

    for i, (dists, neighs) in enumerate(zip(distances, indices)):
        for dist, j in zip(dists[1:], neighs[1:]):
            sim = 1 - dist
            p1, p2 = canonicals[i], canonicals[j]
            thr = max(
                dynamic_merge_threshold(p1, df_dict, n_projects, config),
                dynamic_merge_threshold(p2, df_dict, n_projects, config)
            )
            if sim >= thr and lexical_constraint(p1, p2):
                union(i, j, sim)

    clusters = defaultdict(list)
    for idx, phrase in enumerate(canonicals):
        clusters[find(idx)].append(phrase)

    merged = {}
    for cid, cluster in clusters.items():
        if len(cluster) == 1:
            continue
        sims = edge_sims.get(cid, [])
        if sims and (sum(sims) / len(sims)) < config.get('merge_min_avg_sim', 0.7):
            continue
        canonical = max(cluster, key=lambda x: canonical_score(x, df_dict, n_projects))
        merged[canonical] = [p for p in cluster if p != canonical]

    logger.info("Semantic merge: %d clusters -> %d merge groups", len(clusters), len(merged))
    return merged
