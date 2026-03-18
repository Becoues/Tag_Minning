"""Tests for src.tagger.match: exact match, MMR, dedup."""
import re
import numpy as np
import pytest

from src.tagger.match import (
    exact_match, mmr_select, dedup_and_merge_tags,
    semantic_threshold, should_keep_unigram,
    tag_relevance_ok, tag_relevance_ok_text,
)


class TestExactMatch:
    def test_single_word_match(self):
        index = {'dragon': [('tag_001', 0.95, False)]}
        matches = exact_match("a detailed dragon model", index, set(), set(), [])
        tag_ids = {tid for _, tid, _ in matches}
        assert 'tag_001' in tag_ids

    def test_multi_word_match(self):
        index = {'anime character': [('tag_002', 0.95, False)]}
        matches = exact_match("beautiful anime character figurine", index, set(), set(), [])
        tag_ids = {tid for _, tid, _ in matches}
        assert 'tag_002' in tag_ids

    def test_stopword_filtering(self):
        index = {'the': [('tag_bad', 0.95, False)]}
        matches = exact_match("the dragon", index, {'the'}, set(), [])
        tag_ids = {tid for _, tid, _ in matches}
        assert 'tag_bad' not in tag_ids

    def test_banned_phrase_filtering(self):
        index = {'banned': [('tag_ban', 0.95, False)]}
        matches = exact_match("this is banned content", index, set(), {'banned'}, [])
        tag_ids = {tid for _, tid, _ in matches}
        assert 'tag_ban' not in tag_ids

    def test_short_words_ignored(self):
        # Words < 3 chars should be skipped in single-word matching
        index = {'ab': [('tag_short', 0.95, False)]}
        matches = exact_match("ab test", index, set(), set(), [])
        tag_ids = {tid for _, tid, _ in matches}
        assert 'tag_short' not in tag_ids

    def test_single_word_confidence_reduced(self):
        index = {'dragon': [('tag_001', 0.95, False)]}
        matches = exact_match("a dragon model", index, set(), set(), [])
        for _, _, conf in matches:
            assert conf < 0.95  # Should be reduced (0.95 * 0.79 ≈ 0.75)

    def test_ngram_confidence_preserved(self):
        index = {'anime character': [('tag_002', 0.95, False)]}
        matches = exact_match("anime character model", index, set(), set(), [])
        for text, _, conf in matches:
            if text == 'anime character':
                assert conf == 0.95

    def test_no_match_returns_empty(self):
        index = {'unicorn': [('tag_999', 0.95, False)]}
        matches = exact_match("dragon model", index, set(), set(), [])
        assert len(matches) == 0

    def test_dedup_keeps_highest_confidence(self):
        # Same text matched with different confidence
        index = {
            'dragon': [('tag_001', 0.95, False), ('tag_001', 0.92, True)]
        }
        matches = exact_match("dragon model", index, set(), set(), [])
        # Should only have one entry per (text, tag_id)
        keys = [(text, tid) for text, tid, _ in matches]
        assert len(keys) == len(set(keys))


class TestMmrSelect:
    def test_empty_candidates(self):
        assert mmr_select([], {}, np.zeros((0, 8)), 5, 0.7) == []

    def test_single_candidate(self, sample_tag_embeddings, tag_id_to_index):
        candidates = [('tag_001', 0.8, 0.8)]
        result = mmr_select(candidates, tag_id_to_index, sample_tag_embeddings, 5, 0.7)
        assert len(result) == 1
        assert result[0][0] == 'tag_001'

    def test_max_tags_limit(self, sample_tag_embeddings, tag_id_to_index):
        candidates = [
            ('tag_001', 0.9, 0.9),
            ('tag_002', 0.85, 0.85),
            ('tag_003', 0.8, 0.8),
            ('tag_004', 0.75, 0.75),
        ]
        result = mmr_select(candidates, tag_id_to_index, sample_tag_embeddings, 2, 0.7)
        assert len(result) == 2

    def test_first_selected_is_highest_score(self, sample_tag_embeddings, tag_id_to_index):
        candidates = [
            ('tag_003', 0.7, 0.7),
            ('tag_001', 0.9, 0.9),
            ('tag_002', 0.8, 0.8),
        ]
        result = mmr_select(candidates, tag_id_to_index, sample_tag_embeddings, 3, 0.7)
        assert result[0][0] == 'tag_001'


class TestDedupAndMergeTags:
    def test_empty(self, sample_tag_embeddings, tag_id_to_index, sample_config, stopwords, ban_phrases, ban_regex):
        result = dedup_and_merge_tags([], tag_id_to_index, sample_tag_embeddings,
                                       sample_config, stopwords, ban_phrases, ban_regex)
        assert result == []

    def test_text_dedup_keeps_highest(self, sample_tag_embeddings, tag_id_to_index,
                                      sample_config, stopwords, ban_phrases, ban_regex):
        items = [
            ('dragon', 'tag_001', 0.8, 'exact', 0.8),
            ('dragon', 'tag_001', 0.9, 'semantic', 0.9),
        ]
        result = dedup_and_merge_tags(items, tag_id_to_index, sample_tag_embeddings,
                                       sample_config, stopwords, ban_phrases, ban_regex)
        assert len(result) == 1
        assert result[0][2] == 0.9  # Higher score kept

    def test_filters_non_english(self, sample_tag_embeddings, tag_id_to_index,
                                  sample_config, stopwords, ban_phrases, ban_regex):
        items = [
            ('龙模型', 'tag_cn', 0.9, 'exact', 0.9),
            ('dragon', 'tag_001', 0.8, 'exact', 0.8),
        ]
        result = dedup_and_merge_tags(items, tag_id_to_index, sample_tag_embeddings,
                                       sample_config, stopwords, ban_phrases, ban_regex)
        tag_texts = [t for t, _, _, _, _ in result]
        assert '龙模型' not in tag_texts

    def test_filters_banned(self, sample_tag_embeddings, tag_id_to_index,
                             sample_config, stopwords, ban_phrases, ban_regex):
        items = [
            ('featuring', 'tag_ban', 0.9, 'exact', 0.9),
            ('dragon', 'tag_001', 0.8, 'exact', 0.8),
        ]
        result = dedup_and_merge_tags(items, tag_id_to_index, sample_tag_embeddings,
                                       sample_config, stopwords, ban_phrases, ban_regex)
        tag_texts = [t for t, _, _, _, _ in result]
        assert 'featuring' not in tag_texts

    def test_filters_overlong_tags(self, sample_tag_embeddings, tag_id_to_index,
                                    sample_config, stopwords, ban_phrases, ban_regex):
        items = [
            ('cap glass texture detail', 'tag_long', 0.9, 'exact', 0.9),
            ('dragon', 'tag_001', 0.8, 'exact', 0.8),
        ]
        result = dedup_and_merge_tags(items, tag_id_to_index, sample_tag_embeddings,
                                       sample_config, stopwords, ban_phrases, ban_regex)
        tag_texts = [t for t, _, _, _, _ in result]
        assert 'cap glass texture detail' not in tag_texts
        assert 'dragon' in tag_texts


class TestSemanticThreshold:
    def test_base_threshold(self, sample_config):
        thr = semantic_threshold(0.0, sample_config)
        assert abs(thr - (0.50 - 0.01)) < 0.01  # base - tail_bonus * 1.0

    def test_high_df_raises_threshold(self, sample_config):
        thr_low = semantic_threshold(0.0, sample_config)
        thr_high = semantic_threshold(0.5, sample_config)
        assert thr_high > thr_low

    def test_clamped_range(self, sample_config):
        thr = semantic_threshold(100.0, sample_config)
        assert thr <= 0.95
        thr = semantic_threshold(-100.0, sample_config)
        assert thr >= 0.2


class TestShouldKeepUnigram:
    def test_low_df_kept(self, sample_config):
        df_ratio = {'tag_001': 0.01}
        idf = {'tag_001': 3.0}
        assert should_keep_unigram('tag_001', df_ratio, idf, sample_config) is True

    def test_high_df_rejected(self, sample_config):
        df_ratio = {'tag_001': 0.10}
        idf = {'tag_001': 3.0}
        assert should_keep_unigram('tag_001', df_ratio, idf, sample_config) is False

    def test_low_idf_rejected(self, sample_config):
        df_ratio = {'tag_001': 0.01}
        idf = {'tag_001': 1.0}  # Below unigram_min_idf=1.5
        assert should_keep_unigram('tag_001', df_ratio, idf, sample_config) is False

    def test_unknown_tag(self, sample_config):
        # Unknown tag defaults to 0.0 df_ratio and 0.0 idf
        assert should_keep_unigram('unknown', {}, {}, sample_config) is False


class TestTagRelevance:
    def test_relevance_ok(self, sample_tag_embeddings, tag_id_to_index):
        # Self-similarity should be 1.0
        emb = sample_tag_embeddings[0]
        assert tag_relevance_ok(emb, 'tag_001', tag_id_to_index, sample_tag_embeddings, 0.5) is True

    def test_relevance_fail_unknown(self, sample_tag_embeddings, tag_id_to_index):
        emb = sample_tag_embeddings[0]
        assert tag_relevance_ok(emb, 'unknown_tag', tag_id_to_index, sample_tag_embeddings, 0.5) is False

    def test_relevance_ok_text_none(self):
        emb = np.ones(8, dtype='float32')
        assert tag_relevance_ok_text(emb, None, 0.5) is False
