"""Tests for src.seo.rules: SEO rule-based tagging."""
import pytest

from src.seo.lexicons import SeoLexicons, DEFAULT_CATEGORIES, DEFAULT_OBJECT_TYPES, DEFAULT_ATTRIBUTES, DEFAULT_EXPANSIONS, DEFAULT_HIERARCHY, DEFAULT_SENSITIVE
from src.seo.rules import (
    seo_normalize_text, extract_tokens, extract_ngrams,
    build_level_tags, expand_core_seo_tags, apply_quota,
    sensitive_term_gate, apply_attribute_ratio_limit,
)


@pytest.fixture
def default_lexicons():
    return SeoLexicons(
        categories=DEFAULT_CATEGORIES,
        objects=DEFAULT_OBJECT_TYPES,
        attributes=DEFAULT_ATTRIBUTES,
        expansions=DEFAULT_EXPANSIONS,
        ip_whitelist=set(),
        hierarchy=DEFAULT_HIERARCHY,
        sensitive_terms=DEFAULT_SENSITIVE,
    )


class TestSeoNormalizeText:
    def test_basic(self):
        assert seo_normalize_text("  Hello   World  ") == "hello world"

    def test_none(self):
        assert seo_normalize_text(None) == ""

    def test_preserves_content(self):
        result = seo_normalize_text("Dragon 3D Model")
        assert "dragon" in result
        assert "3d" in result
        assert "model" in result


class TestExtractTokens:
    def test_basic(self):
        tokens = extract_tokens("hello world 3d model")
        assert tokens == ["hello", "world", "3d", "model"]

    def test_hyphenated(self):
        tokens = extract_tokens("ultra-hd 4k-ready")
        assert "ultra-hd" in tokens
        assert "4k-ready" in tokens

    def test_removes_punctuation(self):
        tokens = extract_tokens("hello, world! foo.")
        assert "hello" in tokens
        assert "world" in tokens


class TestExtractNgrams:
    def test_unigrams(self):
        ngrams = extract_ngrams(["a", "b", "c"], max_n=1)
        assert ngrams == {"a", "b", "c"}

    def test_bigrams(self):
        ngrams = extract_ngrams(["a", "b", "c"], max_n=2)
        assert "a b" in ngrams
        assert "b c" in ngrams

    def test_trigrams(self):
        ngrams = extract_ngrams(["a", "b", "c", "d"], max_n=3)
        assert "a b c" in ngrams
        assert "b c d" in ngrams

    def test_empty(self):
        assert extract_ngrams([], max_n=3) == set()


class TestBuildLevelTags:
    def test_l1_category_detection(self, default_lexicons):
        text = "anime character with sword"
        candidates = {"anime", "character", "sword"}
        tags = build_level_tags(text, candidates, default_lexicons)
        assert "anime" in tags["L1"]

    def test_l2_object_detection(self, default_lexicons):
        text = "dragon figurine model"
        candidates = {"dragon", "figurine", "model"}
        tags = build_level_tags(text, candidates, default_lexicons)
        assert "figurine" in tags["L2"]

    def test_l3_attributes(self, default_lexicons):
        text = "blue metallic dragon"
        candidates = {"blue", "metallic", "dragon"}
        tags = build_level_tags(text, candidates, default_lexicons)
        assert "blue" in tags["L3"]
        assert "metallic" in tags["L3"]

    def test_l4_expansions(self, default_lexicons):
        text = "anime character"
        candidates = {"anime", "character"}
        tags = build_level_tags(text, candidates, default_lexicons)
        # "anime" is in expansions -> should add "anime character" to L4
        assert "anime character" in tags["L4"]

    def test_hierarchy_expansion(self, default_lexicons):
        text = "wizard character"
        candidates = {"wizard"}
        tags = build_level_tags(text, candidates, default_lexicons)
        # wizard -> character (L2 object), fantasy character (L4)
        assert "character" in tags["L1"] or "character" in tags["L2"] or "character" in tags["L4"]

    def test_3d_model_expansion(self, default_lexicons):
        text = "3d dragon model"
        candidates = {"dragon", "3d", "model"}
        tags = build_level_tags(text, candidates, default_lexicons)
        assert "3d model" in tags["L4"]

    def test_dragon_head(self, default_lexicons):
        text = "dragon head sculpture"
        candidates = {"dragon", "head", "sculpture"}
        tags = build_level_tags(text, candidates, default_lexicons)
        assert "dragon head" in tags["L3"]

    def test_l2_token_set_match(self, default_lexicons):
        """L2 objects should match via token set, not substring."""
        text = "a detailed dragon figurine sculpture"
        candidates = {"sculpture"}
        tags = build_level_tags(text, candidates, default_lexicons)
        assert "dragon" in tags["L2"]
        assert "figurine" in tags["L2"]

    def test_l2_no_false_positive_on_substring(self, default_lexicons):
        """Ensure token-based matching doesn't match partial words."""
        text = "iconic artwork and logotype design"
        candidates = {"artwork", "design"}
        tags = build_level_tags(text, candidates, default_lexicons)
        # "icon" is in objects but "iconic" is a different token
        assert "icon" not in tags["L2"]


class TestExpandCoreSeoTags:
    def test_dragon_expansion(self, default_lexicons):
        text = "dragon model"
        candidates = {"dragon", "model"}
        level_tags = {"L1": [], "L2": [], "L3": [], "L4": []}
        expand_core_seo_tags(text, candidates, default_lexicons, level_tags)
        assert "dragon model" in level_tags["L4"]
        assert "fantasy creature" in level_tags["L4"]

    def test_wizard_expansion(self, default_lexicons):
        text = "wizard character"
        candidates = {"wizard"}
        level_tags = {"L1": [], "L2": [], "L3": [], "L4": []}
        expand_core_seo_tags(text, candidates, default_lexicons, level_tags)
        assert "character" in level_tags["L2"]
        assert "fantasy character" in level_tags["L4"]


class TestSensitiveTermGate:
    def test_removes_absent_sensitive(self, default_lexicons):
        tags = ["dragon", "nude", "sword"]
        result = sensitive_term_gate(tags, "dragon sword model", default_lexicons.sensitive_terms)
        assert "dragon" in result
        assert "sword" in result
        assert "nude" not in result

    def test_keeps_present_sensitive(self, default_lexicons):
        tags = ["dragon", "nude"]
        result = sensitive_term_gate(tags, "nude dragon model", default_lexicons.sensitive_terms)
        assert "nude" in result

    def test_non_sensitive_always_kept(self, default_lexicons):
        tags = ["dragon", "sword"]
        result = sensitive_term_gate(tags, "hello world", default_lexicons.sensitive_terms)
        assert result == ["dragon", "sword"]


class TestApplyAttributeRatioLimit:
    def test_no_overflow(self, default_lexicons):
        level_tags = {"L1": ["anime"], "L2": ["character"], "L3": ["blue"], "L4": []}
        apply_attribute_ratio_limit(level_tags, default_lexicons, 0.35)
        assert "blue" in level_tags["L3"]  # ratio is 1/3 ≈ 0.33 < 0.35

    def test_overflow_trimmed(self, default_lexicons):
        level_tags = {
            "L1": ["anime"],
            "L2": [],
            "L3": ["blue", "red", "green", "gold", "silver", "metallic"],
            "L4": [],
        }
        original_count = sum(1 for t in level_tags["L3"] if t in default_lexicons.attributes)
        apply_attribute_ratio_limit(level_tags, default_lexicons, 0.35)
        trimmed_count = sum(1 for t in level_tags["L3"] if t in default_lexicons.attributes)
        assert trimmed_count < original_count  # some attributes were removed


class TestApplyQuota:
    def test_basic_quota(self, sample_config):
        level_tags = {
            "L1": ["anime", "fantasy", "character"],
            "L2": ["sword", "dragon", "robot"],
            "L3": ["blue", "metallic", "detailed", "large", "shiny", "ornate"],
            "L4": ["3d model", "anime character", "fantasy creature", "dragon model"],
        }
        result = apply_quota(level_tags, sample_config)
        assert len(result) <= sample_config['seo_total_max']

    def test_minimum_fill(self, sample_config):
        level_tags = {
            "L1": ["anime"],
            "L2": ["sword"],
            "L3": ["blue", "metallic", "detailed", "shiny", "ornate", "big", "tall"],
            "L4": ["3d model", "anime character"],
        }
        result = apply_quota(level_tags, sample_config)
        assert len(result) >= min(sample_config['seo_total_min'],
                                   sum(len(v) for v in level_tags.values()))

    def test_dedup_within_level(self, sample_config):
        level_tags = {
            "L1": ["anime", "anime"],  # duplicate
            "L2": [],
            "L3": [],
            "L4": [],
        }
        result = apply_quota(level_tags, sample_config)
        assert result.count("anime") == 1
