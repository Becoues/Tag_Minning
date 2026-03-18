"""Statistical computations: document frequency, TF-IDF, PMI, C-value."""
import math
import logging
from collections import Counter
from typing import Dict, Iterable, List, Set, Tuple

from tqdm import tqdm

from src.common.text import detect_language, tokenize_en, tokenize_unicode, is_english_only
from src.common.filters import is_banned
from src.vocab.extract import extract_candidates

logger = logging.getLogger(__name__)


def compute_document_frequency(
    texts: Iterable[str], config: Dict,
    stopwords: Set[str], ban_phrases: Set[str], ban_regex: list
) -> Tuple[Dict[str, int], int, Dict[str, int]]:
    """Compute document frequency for each candidate phrase (streaming)."""
    df_counter = Counter()
    word_df = Counter()
    lang_stats = Counter()

    logger.info("Extracting candidate phrases...")
    n_projects = 0
    for text in tqdm(texts, desc="Processing projects"):
        n_projects += 1
        lang = detect_language(text)
        lang_stats[lang] += 1
        candidates = extract_candidates(text, lang, config, stopwords, ban_phrases, ban_regex)
        df_counter.update(candidates.keys())

        if lang == 'en':
            tokens = set(t for t in tokenize_en(text, config['min_token_len']) if t not in stopwords)
        else:
            tokens = set(t for t in tokenize_unicode(text, config['min_token_len']) if t not in stopwords)
        word_df.update(tokens)

    logger.info("Language distribution: %s", dict(lang_stats))
    return dict(df_counter), n_projects, dict(word_df)


def compute_pmi(phrase: str, df_dict: Dict[str, int],
                word_df: Dict[str, int], n_projects: int) -> float:
    """Compute pointwise mutual information for a multi-word phrase."""
    words = phrase.split()
    if len(words) < 2:
        return 0.0
    phrase_df = df_dict.get(phrase, 0)
    if phrase_df == 0:
        return 0.0
    p_phrase = phrase_df / n_projects
    p_words = 1.0
    for w in words:
        w_df = word_df.get(w, 0)
        if w_df == 0:
            return 0.0
        p_words *= (w_df / n_projects)
    if p_words <= 0:
        return 0.0
    return math.log(p_phrase / p_words)


def compute_nested_stats(df_dict: Dict[str, int]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Compute nested phrase statistics for C-value calculation."""
    nested_sum = Counter()
    nested_count = Counter()
    for phrase, df in df_dict.items():
        words = phrase.split()
        if len(words) <= 1:
            continue
        for n in range(1, len(words)):
            for i in range(len(words) - n + 1):
                sub = ' '.join(words[i:i+n])
                if sub in df_dict:
                    nested_sum[sub] += df
                    nested_count[sub] += 1
    return dict(nested_sum), dict(nested_count)


def compute_cvalue(phrase: str, df_dict: Dict[str, int],
                   nested_sum: Dict[str, int], nested_count: Dict[str, int]) -> float:
    """Compute C-value score for a phrase."""
    words = phrase.split()
    length = len(words)
    df = df_dict.get(phrase, 0)
    if length <= 1:
        return math.log2(length + 1) * df
    if nested_count.get(phrase, 0) > 0:
        return math.log2(length) * (df - (nested_sum.get(phrase, 0) / nested_count.get(phrase, 1)))
    return math.log2(length) * df


def compute_candidate_scores(df_dict: Dict[str, int],
                             word_df: Dict[str, int],
                             n_projects: int) -> Dict[str, float]:
    """Compute combined C-value * PMI scores for all candidates."""
    nested_sum, nested_count = compute_nested_stats(df_dict)
    scores = {}
    for phrase in df_dict.keys():
        length = len(phrase.split())
        cval = compute_cvalue(phrase, df_dict, nested_sum, nested_count)
        if length >= 2:
            pmi = compute_pmi(phrase, df_dict, word_df, n_projects)
            score = cval * max(pmi, 0.0)
        else:
            score = cval
        scores[phrase] = score
    return scores


def compute_tfidf_filtered_df(
    texts: Iterable[str], df_dict: Dict[str, int], n_projects: int,
    config: Dict, stopwords: Set[str], ban_phrases: Set[str],
    ban_regex: list, candidate_scores: Dict[str, float]
) -> Dict[str, int]:
    """Filter candidates by per-document top-K (TF-IDF or C-value+PMI)."""
    topk = int(config.get('tfidf_topk_per_doc', 0) or 0)
    if topk <= 0:
        return df_dict
    mode = str(config.get('candidate_score_mode', 'tfidf')).lower()

    df_topk = Counter()
    for text in tqdm(texts, desc="TF-IDF filtering"):
        lang = detect_language(text)
        candidates = extract_candidates(text, lang, config, stopwords, ban_phrases, ban_regex)
        if not candidates:
            continue

        scores = {}
        for cand, tf in candidates.items():
            if mode == 'cvalue_pmi':
                scores[cand] = tf * candidate_scores.get(cand, 0.0)
            else:
                df = df_dict.get(cand, 0)
                tfidf = tf * math.log((n_projects + 1) / (df + 1))
                scores[cand] = tfidf

        top_candidates = sorted(scores.items(), key=lambda x: -x[1])[:topk]
        df_topk.update([c for c, _ in top_candidates])

    return dict(df_topk)


def compute_auto_min_df(df_dict: Dict[str, int], n_projects: int, config: Dict,
                        word_df: Dict[str, int], stopwords: Set[str],
                        ban_phrases: Set[str], ban_regex: list) -> int:
    """Automatically determine min_df to reach target vocab size."""
    target = int(config.get('target_vocab_size', 100000))
    min_floor = int(config.get('min_df_floor', 2))
    max_df = int(config['max_df_ratio'] * n_projects)
    pmi_min = float(config.get('pmi_min', 0.0) or 0.0)

    df_hist = Counter()
    for phrase, df in df_dict.items():
        if df > max_df:
            continue
        words = phrase.split()
        if len(words) == 1 and words[0] in stopwords:
            continue
        if words and words[0] in stopwords:
            continue
        if all(w in stopwords for w in words):
            continue
        if is_banned(phrase, ban_phrases, ban_regex):
            continue
        if pmi_min > 0 and len(words) >= 2:
            pmi = compute_pmi(phrase, df_dict, word_df, n_projects)
            if pmi < pmi_min:
                continue
        df_hist[df] += 1

    if not df_hist:
        return max(min_floor, int(config.get('min_df', 2)))
    cumulative = 0
    chosen = min_floor
    for df_val in sorted(df_hist.keys(), reverse=True):
        cumulative += df_hist[df_val]
        chosen = df_val
        if cumulative >= target:
            break
    return max(min_floor, chosen)


def filter_candidates(df_dict: Dict[str, int], n_projects: int, config: Dict,
                      word_df: Dict[str, int], stopwords: Set[str],
                      ban_phrases: Set[str], ban_regex: list) -> List[str]:
    """Filter candidates by df range, language, stopwords, banlists, and PMI."""
    min_df = int(config['min_df'])
    max_df = int(config['max_df_ratio'] * n_projects)
    allow_non_english = config.get('allow_non_english', False)
    pmi_min = float(config.get('pmi_min', 0.0) or 0.0)
    en_threshold = config.get('english_threshold_vocab', 0.85)

    filtered = []
    for phrase, df in df_dict.items():
        if not (min_df <= df <= max_df):
            continue
        if not allow_non_english and not is_english_only(phrase, threshold=en_threshold):
            continue
        words = phrase.split()
        if len(words) == 1 and words[0] in stopwords:
            continue
        if words[0] in stopwords:
            continue
        if all(w in stopwords for w in words):
            continue
        if is_banned(phrase, ban_phrases, ban_regex):
            continue
        if pmi_min > 0 and len(words) >= 2:
            pmi = compute_pmi(phrase, df_dict, word_df, n_projects)
            if pmi < pmi_min:
                continue
            # Stricter PMI threshold for 3-grams to avoid spurious compounds
            if len(words) >= 3 and pmi < pmi_min * 1.5:
                continue
        filtered.append(phrase)

    logger.info("Candidates: %d -> filtered: %d", len(df_dict), len(filtered))
    return filtered
