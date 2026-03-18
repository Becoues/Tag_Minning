"""Shared test fixtures for the tagging pipeline."""
import re
import pytest
import numpy as np
import pandas as pd


@pytest.fixture
def sample_config():
    """Minimal config dict for testing."""
    return {
        'version': '3.1-test',
        'min_token_len': 2,
        'max_ngram': 3,
        'pos_ngram_max': 3,
        'min_df': 2,
        'max_df_ratio': 0.6,
        'target_vocab_size': 100,
        'auto_min_df': False,
        'min_df_floor': 2,
        'candidate_sources': ['noun_chunks', 'pos_ngrams', 'compound_rules'],
        'allow_hyphenated': True,
        'allow_non_english': False,
        'tfidf_topk_per_doc': 20,
        'candidate_score_mode': 'cvalue_pmi',
        'stopwords_extra': ['hello'],
        'banlist_phrases': ['make me', 'dont'],
        'banlist_regex': [],
        'pmi_min': 0.0,
        'csv_chunksize': 100,
        'per_project_min_tags': 3,
        'per_project_max_tags': 8,
        'ann_topk': 10,
        'semantic_base': 0.50,
        'semantic_cos_accept': 0.50,
        'semantic_df_penalty': 0.06,
        'semantic_tail_bonus': 0.01,
        'generic_df_ratio_cap': 0.15,
        'hard_generic_sim': 0.72,
        'mmr_lambda': 0.85,
        'semantic_score_df_penalty': 0.03,
        'semantic_score_idf_weight': 0.05,
        'tag_text_relevance_min': 0.35,
        'tag_dedup_sim': 0.85,
        'backfill_use_parents': True,
        'unigram_df_ratio_cap': 0.05,
        'unigram_min_idf': 1.5,
        'seo_enable': False,
        'seo_level_quota': {'L1': 2, 'L2': 2, 'L3': 5, 'L4': 3},
        'seo_total_min': 8,
        'seo_total_max': 12,
        'seo_attribute_ratio_cap': 0.35,
        'seo_core_expand': True,
        'string_sim_threshold': 0.95,
        'semantic_cos_threshold': 0.25,
        'merge_cos_by_len': {1: 0.85, 2: 0.78, 3: 0.72},
        'merge_df_penalty': 0.05,
        'merge_min_avg_sim': 0.70,
        'merge_ann_topk': 30,
        'english_threshold_vocab': 0.85,
        'english_threshold_tag': 0.95,
    }


@pytest.fixture
def stopwords():
    """Common stopwords set."""
    return {
        'of', 'in', 'on', 'at', 'by', 'for', 'with', 'from', 'to',
        'the', 'a', 'an', 'is', 'are', 'and', 'or', 'but',
    }


@pytest.fixture
def ban_phrases():
    """Banned phrases set."""
    return {'make me', 'dont', 'featuring'}


@pytest.fixture
def ban_regex():
    """Banned regex patterns."""
    return [re.compile(r'^test_ban_\d+$', re.IGNORECASE)]


@pytest.fixture
def sample_vocab_df():
    """Small vocabulary DataFrame for testing."""
    return pd.DataFrame({
        'tag_id': ['tag_001', 'tag_002', 'tag_003', 'tag_004', 'tag_005'],
        'tag': ['dragon', 'anime character', 'sword', 'fantasy', 'robot'],
        'tag_slug': ['dragon', 'anime-character', 'sword', 'fantasy', 'robot'],
        'variants': ['dragons', 'anime figure;anime model', '', 'fantastical', ''],
        'df': [100, 50, 80, 200, 30],
        'parent_tag_id': [None, None, None, None, None],
    })


@pytest.fixture
def sample_tag_embeddings():
    """Random normalized embeddings for 5 tags (dim=8 for fast tests)."""
    rng = np.random.RandomState(42)
    embs = rng.randn(5, 8).astype('float32')
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / norms


@pytest.fixture
def tag_id_to_index():
    """Tag ID to index mapping."""
    return {
        'tag_001': 0, 'tag_002': 1, 'tag_003': 2,
        'tag_004': 3, 'tag_005': 4,
    }


@pytest.fixture
def sample_texts():
    """Sample project texts for testing."""
    return [
        "A detailed 3D dragon model with metallic scales and wings",
        "Anime character figurine in kimono traditional Japanese style",
        "Futuristic robot with laser sword weapon",
        "Fantasy castle architecture medieval stone building",
    ]
