"""Embedding model loading, vector computation, and FAISS index utilities."""
import os
from typing import Dict, List

import numpy as np
from sklearn.preprocessing import normalize

# Limit thread count before any BLAS/FAISS import to avoid segfaults
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import faiss
from sentence_transformers import SentenceTransformer


_model_cache: Dict[str, SentenceTransformer] = {}


def load_sentence_model(config: Dict) -> SentenceTransformer:
    """Load (and cache) the sentence transformer model specified in config."""
    model_name = config.get('embedding_model', 'paraphrase-multilingual-mpnet-base-v2')
    if model_name not in _model_cache:
        _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name]


def compute_text_embeddings(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    """Compute L2-normalized embeddings for a list of texts."""
    if not texts:
        return np.zeros((0, 1), dtype='float32')
    try:
        embs = model.encode(texts, show_progress_bar=False, batch_size=32, convert_to_numpy=True)
    except Exception:
        # Fallback to smaller batches on error
        embs_list = []
        for i in range(0, len(texts), 16):
            batch = model.encode(texts[i:i+16], show_progress_bar=False, batch_size=16, convert_to_numpy=True)
            embs_list.append(batch)
        embs = np.vstack(embs_list)
    return normalize(embs).astype('float32')


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """Build a FAISS inner-product index (equivalent to cosine on normalized vectors)."""
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index
