"""Tests for src.vocab.extract: candidate extraction."""
import pytest
from collections import Counter

from src.vocab.extract import extract_compound_terms, extract_camelcase_terms


class TestExtractCompoundTerms:
    def test_hyphenated(self):
        terms = extract_compound_terms("ultra-high-definition model")
        assert "ultra-high-definition" in terms

    def test_digit_containing(self):
        terms = extract_compound_terms("a 3d model with 4k textures")
        assert any("3d" in t for t in terms) or any("4k" in t for t in terms)

    def test_no_compounds(self):
        terms = extract_compound_terms("simple text here")
        assert len(terms) == 0

    def test_mixed(self):
        terms = extract_compound_terms("a high-poly 3d-model render")
        assert "high-poly" in terms
        assert "3d-model" in terms


class TestExtractCamelcaseTerms:
    def test_camel_case(self):
        terms = extract_camelcase_terms("The DragonModel is ready")
        assert "dragon model" in terms

    def test_no_camel_case(self):
        terms = extract_camelcase_terms("simple text here")
        assert len(terms) == 0

    def test_all_caps_not_split(self):
        # "API" should not be split
        terms = extract_camelcase_terms("The API endpoint")
        assert len(terms) == 0

    def test_multiple_camel(self):
        terms = extract_camelcase_terms("DragonHead and SwordBlade")
        assert "dragon head" in terms
        assert "sword blade" in terms
