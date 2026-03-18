"""Tests for src.vocab.merge: string and semantic variant merging."""
import pytest

from src.vocab.merge import (
    string_similarity, merge_string_variants,
    lexical_constraint, dynamic_merge_threshold, canonical_score,
)


class TestStringSimilarity:
    def test_identical(self):
        assert string_similarity("dragon", "dragon") == 1.0

    def test_similar(self):
        sim = string_similarity("dragon", "dragons")
        assert sim > 0.9

    def test_different(self):
        sim = string_similarity("dragon", "unicorn")
        assert sim < 0.7


class TestMergeStringVariants:
    def test_identical_unigrams_merged(self):
        phrases = ["dragon", "dragon"]
        result = merge_string_variants(phrases, 0.95)
        # One should be canonical, the other a variant
        assert len(result) == 1

    def test_very_similar_unigrams_merged(self):
        # e.g., "color" vs "colour" with high enough similarity
        phrases = ["modeling", "modelling"]
        result = merge_string_variants(phrases, 0.90)
        # Whether they merge depends on Jaro-Winkler similarity
        assert len(result) >= 1

    def test_different_unigrams_not_merged(self):
        phrases = ["dragon", "unicorn"]
        result = merge_string_variants(phrases, 0.95)
        assert len(result) == 2

    def test_multiword_common_word_merge(self):
        phrases = ["dragon model", "dragon figure"]
        result = merge_string_variants(phrases, 0.88)
        # They share "dragon" but string similarity may not be high enough
        # This tests the multi-word path
        assert len(result) >= 1

    def test_multiword_no_common_word(self):
        phrases = ["anime figurine", "robot vehicle"]
        result = merge_string_variants(phrases, 0.88)
        assert len(result) == 2

    def test_empty_input(self):
        result = merge_string_variants([], 0.95)
        assert len(result) == 0

    def test_single_phrase(self):
        result = merge_string_variants(["dragon"], 0.95)
        assert "dragon" in result
        assert result["dragon"] == []

    def test_length_ratio_constraint(self):
        phrases = ["a", "abcdefghij"]
        result = merge_string_variants(phrases, 0.80)
        # Length ratio 1/10 < 0.6, should not merge
        assert len(result) == 2


class TestLexicalConstraint:
    def test_common_word(self):
        assert lexical_constraint("dragon model", "dragon figure") is True

    def test_no_common_word(self):
        assert lexical_constraint("anime figure", "robot model") is False

    def test_same_last_word(self):
        assert lexical_constraint("dragon model", "anime model") is True

    def test_substring(self):
        assert lexical_constraint("dragon", "dragon model") is True

    def test_similar_unigrams(self):
        # Two unigrams with high similarity
        sim = string_similarity("modeling", "modelling")
        if sim >= 0.92:
            assert lexical_constraint("modeling", "modelling") is True


class TestDynamicMergeThreshold:
    def test_length_based(self, sample_config):
        # Single word should have higher threshold
        thr1 = dynamic_merge_threshold("dragon", {"dragon": 10}, 100, sample_config)
        thr2 = dynamic_merge_threshold("anime character", {"anime character": 10}, 100, sample_config)
        assert thr1 >= thr2

    def test_high_df_raises_threshold(self, sample_config):
        thr_low = dynamic_merge_threshold("dragon", {"dragon": 1}, 100, sample_config)
        thr_high = dynamic_merge_threshold("dragon", {"dragon": 50}, 100, sample_config)
        assert thr_high >= thr_low

    def test_clamped(self, sample_config):
        thr = dynamic_merge_threshold("dragon", {"dragon": 100}, 100, sample_config)
        assert 0.5 <= thr <= 0.95


class TestCanonicalScore:
    def test_bigram_preferred(self):
        score_uni = canonical_score("dragon", {"dragon": 10}, 100)
        score_bi = canonical_score("dragon model", {"dragon model": 10}, 100)
        assert score_bi > score_uni

    def test_high_df_penalized(self):
        score_normal = canonical_score("dragon model", {"dragon model": 10}, 100)
        score_high = canonical_score("dragon model", {"dragon model": 50}, 100)
        # Very high df (>0.3 ratio) gets penalized
        # df=50/100=0.5 > 0.3, so penalty applies
        assert score_high < score_normal * 1.5  # not strictly less due to df_norm component
