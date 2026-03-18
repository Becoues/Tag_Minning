"""Candidate phrase extraction: noun chunks, POS n-grams, compound terms."""
import re
import logging
from collections import Counter
from typing import Dict, List, Set

from src.common.text import tokenize_en, tokenize_unicode, is_english_only
from src.common.filters import is_banned, is_valid_pos

logger = logging.getLogger(__name__)

# Lazy-loaded spaCy model
_nlp = None


def _get_spacy_model():
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
        except Exception:
            logger.warning("spaCy not available; falling back to simple tokenization")
    return _nlp


def extract_compound_terms(text: str) -> List[str]:
    """Extract hyphenated and digit-containing compound terms."""
    patterns = [
        r"\b[a-zA-Z]+(?:-[a-zA-Z0-9]+)+\b",
        r"\b[a-zA-Z]*\d[a-zA-Z0-9-]*\b",
    ]
    terms = set()
    for pat in patterns:
        for m in re.findall(pat, text):
            terms.add(m.lower())
    return list(terms)


def extract_camelcase_terms(text: str) -> List[str]:
    """Split CamelCase tokens into space-separated phrases."""
    terms = set()
    for token in re.findall(r"\b[A-Za-z][A-Za-z0-9]+\b", text):
        if re.search(r"[A-Z][a-z]+[A-Z]", token):
            parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", token)
            if parts:
                terms.add(" ".join([p.lower() for p in parts]))
    return list(terms)


def _extract_noun_chunks(doc, stop_words_set: Set[str],
                         ban_phrases: Set[str], ban_regex: list) -> Counter:
    """Extract candidates from spaCy noun chunks."""
    candidates = Counter()
    for chunk in doc.noun_chunks:
        chunk_tokens = []
        for token in chunk:
            if token.tag_ == 'IN' or token.pos_ == 'ADP':
                continue
            if token.pos_ in ['NN', 'NNS', 'NNP', 'NNPS', 'CD', 'JJ', 'JJR', 'JJS']:
                chunk_tokens.append(
                    token.lemma_.lower() if token.tag_.startswith(('NN', 'JJ')) else token.text.lower()
                )
        if chunk_tokens and all(t.isalnum() or t.replace('-', '').isalnum() for t in chunk_tokens):
            chunk_text = ' '.join(chunk_tokens)
            if len(chunk_text) >= 2:
                if chunk_text in stop_words_set or any(w in stop_words_set for w in chunk_text.split()):
                    continue
                if is_banned(chunk_text, ban_phrases, ban_regex):
                    continue
                candidates[chunk_text] += 1
    return candidates


def _extract_pos_ngrams(doc, stop_words_set: Set[str],
                        ban_phrases: Set[str], ban_regex: list,
                        max_ngram: int) -> Counter:
    """Extract candidates from POS-filtered n-grams."""
    candidates = Counter()
    tokens_with_pos = [
        (t.lemma_.lower() if (t.tag_.startswith('NN') or t.tag_.startswith('JJ')) else t.text.lower(), t.tag_)
        for t in doc if t.is_alpha and t.text.lower() not in stop_words_set
    ]
    for n in range(1, max_ngram + 1):
        for i in range(len(tokens_with_pos) - n + 1):
            ngram_tokens = tokens_with_pos[i:i+n]
            if any(tag == 'IN' for _, tag in ngram_tokens):
                continue
            if not any(is_valid_pos(tag) for _, tag in ngram_tokens):
                continue
            ngram_text = ' '.join([t for t, _ in ngram_tokens])
            if len(ngram_text) >= 2 and is_english_only(ngram_text):
                words_in_ngram = set(ngram_text.split())
                if not (words_in_ngram & stop_words_set):
                    if is_banned(ngram_text, ban_phrases, ban_regex):
                        continue
                    candidates[ngram_text] += 1
    return candidates


def _extract_fallback_ngrams(text: str, stop_words_set: Set[str],
                             ban_phrases: Set[str], ban_regex: list,
                             min_token_len: int, max_ngram: int) -> Counter:
    """Fallback n-gram extraction when spaCy is unavailable."""
    candidates = Counter()
    tokens = tokenize_en(text, min_token_len)
    for n in range(1, min(max_ngram, 3) + 1):
        for i in range(len(tokens) - n + 1):
            ngram = ' '.join(tokens[i:i+n])
            if len(ngram) >= 2 and not (set(ngram.split()) & stop_words_set):
                if is_banned(ngram, ban_phrases, ban_regex):
                    continue
                candidates[ngram] += 1
    return candidates


def extract_candidates(text: str, lang: str, config: Dict,
                       stopwords: Set[str], ban_phrases: Set[str],
                       ban_regex: list) -> Counter:
    """Extract candidate phrases from text using multiple strategies.

    Combines noun chunks, POS n-grams, and compound rules based on config.
    """
    from src.textnorm import normalize_for_lemmatization

    candidates = Counter()
    norm_text = normalize_for_lemmatization(text)
    if not norm_text.strip():
        return candidates

    sources = set(config.get('candidate_sources', ['noun_chunks', 'pos_ngrams', 'compound_rules']))
    min_token_len = config['min_token_len']
    max_ngram = config.get('pos_ngram_max', config.get('max_ngram', 3))
    allow_non_english = config.get('allow_non_english', False)
    en_threshold = config.get('english_threshold_vocab', 0.85)

    # Non-English lightweight support
    if lang != 'en' and allow_non_english:
        tokens = tokenize_unicode(norm_text, min_token_len)
        for n in range(1, max_ngram + 1):
            for i in range(len(tokens) - n + 1):
                phrase = ' '.join(tokens[i:i+n])
                if len(phrase) >= 2:
                    if phrase in stopwords or any(w in stopwords for w in phrase.split()):
                        continue
                    if is_banned(phrase, ban_phrases, ban_regex):
                        continue
                    candidates[phrase] += 1
        return candidates

    # English text filter
    if not is_english_only(norm_text, threshold=en_threshold):
        return candidates

    nlp = _get_spacy_model()

    if lang == 'en' and nlp:
        try:
            doc = nlp(norm_text)
            if 'noun_chunks' in sources:
                candidates += _extract_noun_chunks(doc, stopwords, ban_phrases, ban_regex)
            if 'pos_ngrams' in sources:
                candidates += _extract_pos_ngrams(doc, stopwords, ban_phrases, ban_regex, max_ngram)
        except Exception:
            candidates += _extract_fallback_ngrams(norm_text, stopwords, ban_phrases, ban_regex, min_token_len, max_ngram)
    else:
        candidates += _extract_fallback_ngrams(norm_text, stopwords, ban_phrases, ban_regex, min_token_len, max_ngram)

    if 'compound_rules' in sources:
        if config.get('allow_hyphenated', True):
            for term in extract_compound_terms(text):
                if term in stopwords or any(w in stopwords for w in term.split()):
                    continue
                if is_banned(term, ban_phrases, ban_regex):
                    continue
                candidates[term] += 1
        for term in extract_camelcase_terms(text):
            if term in stopwords or any(w in stopwords for w in term.split()):
                continue
            if is_banned(term, ban_phrases, ban_regex):
                continue
            candidates[term] += 1

    return candidates
