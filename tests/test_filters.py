"""Tests for src.common.filters: stopwords, banlists, and text filtering."""
import re
import pytest

from src.common.filters import build_stopwords, build_banlists, is_banned, is_valid_pos
from src.common.text import is_english_only


class TestIsEnglishOnly:
    def test_pure_english(self):
        assert is_english_only("dragon model") is True

    def test_empty_string(self):
        assert is_english_only("") is False

    def test_non_english_strict(self):
        # Chinese characters should fail at strict threshold
        assert is_english_only("龙模型 dragon", threshold=0.95) is False

    def test_non_english_permissive(self):
        # Mostly English with a bit of non-ASCII
        assert is_english_only("dragon model café", threshold=0.85) is True

    def test_threshold_parameterization(self):
        text = "dragon model"
        assert is_english_only(text, threshold=0.5) is True
        assert is_english_only(text, threshold=0.99) is True

    def test_hyphenated_words(self):
        assert is_english_only("ultra-hd model") is True

    def test_digits_accepted(self):
        assert is_english_only("4k model 3d") is True

    def test_all_non_ascii(self):
        assert is_english_only("完全中文文本", threshold=0.85) is False


class TestBuildStopwords:
    def test_default_stopwords(self):
        config = {}
        sw = build_stopwords(config)
        assert 'the' in sw
        assert 'of' in sw
        assert 'in' in sw

    def test_extra_stopwords(self):
        config = {'stopwords_extra': ['custom', 'words']}
        sw = build_stopwords(config)
        assert 'custom' in sw
        assert 'words' in sw
        assert 'the' in sw  # still includes defaults

    def test_empty_extra(self):
        config = {'stopwords_extra': []}
        sw = build_stopwords(config)
        assert 'the' in sw


class TestBuildBanlists:
    def test_banlist_phrases(self):
        config = {'banlist_phrases': ['bad term', 'worse term']}
        phrases, regex = build_banlists(config)
        assert 'bad term' in phrases
        assert 'worse term' in phrases
        assert len(regex) == 0

    def test_banlist_regex(self):
        config = {'banlist_phrases': [], 'banlist_regex': [r'^test_\d+$']}
        phrases, regex = build_banlists(config)
        assert len(phrases) == 0
        assert len(regex) == 1
        assert regex[0].search('test_123')

    def test_invalid_regex_skipped(self):
        config = {'banlist_phrases': [], 'banlist_regex': ['[invalid']}
        phrases, regex = build_banlists(config)
        assert len(regex) == 0

    def test_empty_config(self):
        phrases, regex = build_banlists({})
        assert len(phrases) == 0
        assert len(regex) == 0


class TestIsBanned:
    def test_exact_phrase_match(self):
        phrases = {'bad word', 'another bad'}
        assert is_banned('bad word', phrases, []) is True
        assert is_banned('Bad Word', phrases, []) is True  # case insensitive

    def test_no_match(self):
        phrases = {'bad word'}
        assert is_banned('good word', phrases, []) is False

    def test_regex_match(self):
        regex = [re.compile(r'test_\d+', re.IGNORECASE)]
        assert is_banned('test_123', set(), regex) is True

    def test_regex_no_match(self):
        regex = [re.compile(r'test_\d+')]
        assert is_banned('hello_world', set(), regex) is False


class TestIsValidPos:
    def test_valid_noun_tags(self):
        assert is_valid_pos('NN') is True
        assert is_valid_pos('NNS') is True
        assert is_valid_pos('NNP') is True
        assert is_valid_pos('NNPS') is True

    def test_valid_adjective_tags(self):
        assert is_valid_pos('JJ') is True
        assert is_valid_pos('JJR') is True
        assert is_valid_pos('JJS') is True

    def test_valid_cardinal(self):
        assert is_valid_pos('CD') is True

    def test_invalid_tags(self):
        assert is_valid_pos('VB') is False
        assert is_valid_pos('RB') is False
        assert is_valid_pos('IN') is False
        assert is_valid_pos('DT') is False
