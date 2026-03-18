"""Tests for src.textnorm: text normalization."""
from src.textnorm import normalize_text, normalize_for_lemmatization


class TestNormalizeText:
    def test_basic_lowercase(self):
        assert normalize_text("Hello World") == "hello world"

    def test_no_lowercase(self):
        assert normalize_text("Hello World", lowercase=False) == "Hello World"

    def test_empty_string(self):
        assert normalize_text("") == ""
        assert normalize_text(None) == ""

    def test_whitespace_collapse(self):
        assert normalize_text("hello   world  foo") == "hello world foo"

    def test_strip_punct(self):
        result = normalize_text("hello, world!", strip_punct=True)
        assert "," not in result
        assert "!" not in result

    def test_keep_digits(self):
        result = normalize_text("model 3d v2", strip_punct=True, keep_digits=True)
        assert "3" in result
        assert "2" in result

    def test_remove_digits(self):
        result = normalize_text("model 3d v2", strip_punct=True, keep_digits=False)
        assert "3" not in result
        assert "2" not in result

    def test_hyphen_normalization(self):
        # Various dash types should normalize to '-'
        result = normalize_text("ultra–hd—model")
        assert "ultra-hd-model" == result

    def test_leading_trailing_whitespace(self):
        assert normalize_text("  hello  ") == "hello"


class TestNormalizeForLemmatization:
    def test_basic(self):
        result = normalize_for_lemmatization("Hello World")
        assert result == "hello world"

    def test_preserves_word_boundaries(self):
        result = normalize_for_lemmatization("word.another")
        # Should insert space around punctuation
        assert "word" in result
        assert "another" in result
