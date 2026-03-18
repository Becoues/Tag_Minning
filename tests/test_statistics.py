"""Tests for src.vocab.statistics: PMI, C-value, filtering."""
import math
import pytest

from src.vocab.statistics import (
    compute_pmi, compute_cvalue, compute_nested_stats,
    compute_candidate_scores, filter_candidates,
)


class TestComputePmi:
    def test_single_word(self):
        # PMI is 0.0 for unigrams
        assert compute_pmi("dragon", {"dragon": 10}, {"dragon": 10}, 100) == 0.0

    def test_bigram(self):
        df_dict = {"anime character": 5}
        word_df = {"anime": 20, "character": 30}
        n = 100
        pmi = compute_pmi("anime character", df_dict, word_df, n)
        # p_phrase = 5/100 = 0.05
        # p_words = (20/100) * (30/100) = 0.06
        expected = math.log(0.05 / 0.06)
        assert abs(pmi - expected) < 1e-6

    def test_zero_phrase_df(self):
        assert compute_pmi("unknown phrase", {}, {"unknown": 10, "phrase": 10}, 100) == 0.0

    def test_zero_word_df(self):
        assert compute_pmi("foo bar", {"foo bar": 5}, {"foo": 10, "bar": 0}, 100) == 0.0


class TestComputeNestedStats:
    def test_nested_phrases(self):
        df_dict = {"anime": 50, "anime character": 20, "anime character model": 5}
        nested_sum, nested_count = compute_nested_stats(df_dict)
        # "anime" is a sub-phrase of "anime character" (df=20) and "anime character model" (df=5)
        assert "anime" in nested_sum
        assert nested_sum["anime"] >= 20

    def test_no_nesting(self):
        df_dict = {"alpha": 10, "beta": 20}
        nested_sum, nested_count = compute_nested_stats(df_dict)
        assert len(nested_sum) == 0


class TestComputeCvalue:
    def test_unigram(self):
        df_dict = {"dragon": 50}
        cval = compute_cvalue("dragon", df_dict, {}, {})
        assert cval == math.log2(2) * 50

    def test_bigram_no_nesting(self):
        df_dict = {"anime character": 20}
        cval = compute_cvalue("anime character", df_dict, {}, {})
        assert cval == math.log2(2) * 20

    def test_bigram_with_nesting(self):
        df_dict = {"anime character": 20}
        nested_sum = {"anime character": 30}
        nested_count = {"anime character": 2}
        cval = compute_cvalue("anime character", df_dict, nested_sum, nested_count)
        expected = math.log2(2) * (20 - 30 / 2)
        assert abs(cval - expected) < 1e-6


class TestComputeCandidateScores:
    def test_basic(self):
        df_dict = {"dragon": 50, "anime character": 20}
        word_df = {"dragon": 50, "anime": 30, "character": 40}
        scores = compute_candidate_scores(df_dict, word_df, 100)
        assert "dragon" in scores
        assert "anime character" in scores
        assert scores["dragon"] > 0

    def test_bigram_uses_pmi(self):
        df_dict = {"foo bar": 10}
        word_df = {"foo": 20, "bar": 30}
        scores = compute_candidate_scores(df_dict, word_df, 100)
        # Score = cvalue * max(pmi, 0)
        assert "foo bar" in scores


class TestFilterCandidates:
    def test_min_df_filter(self, sample_config):
        df_dict = {"dragon": 50, "rare": 1}  # "rare" below min_df=2
        result = filter_candidates(df_dict, 100, sample_config, {}, set(), set(), [])
        assert "dragon" in result
        assert "rare" not in result

    def test_max_df_filter(self, sample_config):
        df_dict = {"common": 100}
        # max_df = 0.6 * 100 = 60, so df=100 exceeds
        result = filter_candidates(df_dict, 100, sample_config, {}, set(), set(), [])
        assert "common" not in result

    def test_stopword_unigram_filtered(self, sample_config):
        df_dict = {"the": 50}
        result = filter_candidates(df_dict, 100, sample_config, {}, {'the'}, set(), [])
        assert "the" not in result

    def test_banned_filtered(self, sample_config):
        df_dict = {"make me": 50}
        result = filter_candidates(df_dict, 100, sample_config, {}, set(), {'make me'}, [])
        assert "make me" not in result

    def test_non_english_filtered(self, sample_config):
        df_dict = {"龙": 50}
        result = filter_candidates(df_dict, 100, sample_config, {}, set(), set(), [])
        assert "龙" not in result
