"""Index building: vocabulary loading, tag embeddings, exact match index."""
import logging
import math
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize

from src.common.embeddings import build_faiss_index

logger = logging.getLogger(__name__)


def load_vocabulary(csv_path: Path) -> pd.DataFrame:
    """Load tag vocabulary and parse variants."""
    vocab = pd.read_csv(csv_path)
    vocab['variants_list'] = vocab['variants'].fillna('').apply(lambda x: x.split(';') if x else [])
    return vocab


def build_tag_embeddings(vocab: pd.DataFrame, model: SentenceTransformer) -> np.ndarray:
    """Compute normalized embeddings for all tags in vocabulary."""
    logger.info("Computing tag embeddings...")
    tags = vocab['tag'].tolist()
    embeddings = model.encode(tags, show_progress_bar=True, batch_size=32, convert_to_numpy=True)
    return normalize(embeddings).astype('float32')


def build_exact_match_index(
    vocab: pd.DataFrame,
) -> Tuple[Dict[str, List[Tuple[str, float, bool]]], Dict[str, str]]:
    """Build exact match lookup index from vocabulary.

    Returns:
        index: {normalized_phrase: [(tag_id, confidence, is_variant), ...]}
        variant_to_canonical: {variant: canonical_tag}
    """
    index = {}
    variant_to_canonical = {}

    for _, row in vocab.iterrows():
        tag_id = row['tag_id']
        tag = row['tag'].lower().strip()
        variants = row['variants_list']

        if tag not in index:
            index[tag] = []
        index[tag].append((tag_id, 0.95, False))

        for variant in variants:
            if variant:
                v_lower = variant.lower().strip()
                if v_lower and v_lower != tag:
                    if v_lower not in index:
                        index[v_lower] = []
                    index[v_lower].append((tag_id, 0.92, True))
                    variant_to_canonical[v_lower] = tag

    return index, variant_to_canonical


def build_tag_stats(
    vocab: pd.DataFrame, n_projects: int
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute df_ratio and IDF for each tag."""
    df_ratio = {}
    idf = {}
    for _, row in vocab.iterrows():
        tag_id = row['tag_id']
        df = float(row.get('df', 0))
        ratio = df / n_projects if n_projects else 0.0
        df_ratio[tag_id] = ratio
        idf[tag_id] = math.log((n_projects + 1) / (df + 1)) if n_projects else 0.0
    return df_ratio, idf
