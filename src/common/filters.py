"""Stopwords, banlists, and text filtering utilities."""
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

from src.utils import project_root


def build_stopwords(config: Dict) -> Set[str]:
    """Build a combined set of stopwords from prepositions, common words, and config extras."""
    stop_prepositions = {
        'of', 'in', 'on', 'at', 'by', 'for', 'with', 'from', 'to',
        'about', 'into', 'through', 'as', 'over', 'under', 'within', 'without'
    }
    stop_words = {
        'the', 'no', 'not', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'and', 'or', 'but', 'if', 'then', 'else'
    }
    extra = set(w.strip().lower() for w in config.get('stopwords_extra', []) if str(w).strip())
    return stop_prepositions | stop_words | extra


def build_banlists(config: Dict) -> Tuple[Set[str], List[re.Pattern]]:
    """Build ban phrase set and regex pattern list from config."""
    phrases = set(p.strip().lower() for p in config.get('banlist_phrases', []) if str(p).strip())

    csv_path = config.get('banlist_phrases_csv', '')
    if csv_path:
        path = Path(csv_path)
        if not path.is_absolute():
            path = project_root() / csv_path
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        term = line.strip().split(",")[0].strip().lower()
                        if term and term != "term":
                            phrases.add(term)
            except Exception:
                pass

    regex_list = []
    for pattern in config.get('banlist_regex', []) or []:
        try:
            regex_list.append(re.compile(pattern, flags=re.IGNORECASE))
        except re.error:
            continue

    return phrases, regex_list


def is_banned(text: str, ban_phrases: Set[str], ban_regex: List[re.Pattern]) -> bool:
    """Check if text matches any banned phrase or regex pattern."""
    t = text.lower()
    if t in ban_phrases:
        return True
    return any(r.search(t) for r in ban_regex)


def is_valid_pos(pos_tag: str) -> bool:
    """Check if POS tag is a valid noun/adjective type for candidate extraction."""
    valid_tags = {'NN', 'NNS', 'NNP', 'NNPS', 'CD', 'JJ', 'JJR', 'JJS'}
    return pos_tag in valid_tags
