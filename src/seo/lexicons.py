"""SEO lexicon definitions, loading, and default vocabularies."""
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set


DEFAULT_CATEGORIES = {
    "anime", "character", "vehicle", "furniture", "food", "weapon",
    "jewelry", "architecture", "animal", "plant", "robot", "fantasy"
}

DEFAULT_OBJECT_TYPES = {
    "character", "figurine", "statue", "logo", "icon", "vehicle",
    "sword", "helmet", "chair", "sofa", "dragon"
}

DEFAULT_ATTRIBUTES = {
    "pink", "green", "blue", "red", "yellow", "black", "white", "gold", "silver",
    "metallic", "wooden", "leather", "stylized", "realistic", "fantasy"
}

DEFAULT_EXPANSIONS = {
    "kimono": ["japanese clothing", "traditional clothing"],
    "geisha": ["japanese culture"],
    "samurai": ["japanese culture"],
    "dragon": ["fantasy character"],
    "anime": ["anime character"],
    "3d model": ["character model"],
}

DEFAULT_HIERARCHY = {
    "wizard": ["character", "fantasy character"],
    "dragon": ["creature", "fantasy creature"],
    "creature": ["fantasy creature"],
    "geisha": ["character", "female character"],
    "samurai": ["character"],
    "statue": ["statue model"],
    "figurine": ["figurine model"],
}

DEFAULT_SENSITIVE = {
    "cleavage", "visible", "nude", "sexy", "breast", "lingerie", "underwear"
}


@dataclass
class SeoLexicons:
    categories: Set[str]
    objects: Set[str]
    attributes: Set[str]
    expansions: Dict[str, List[str]]
    ip_whitelist: Set[str]
    hierarchy: Dict[str, List[str]]
    sensitive_terms: Set[str]


def _load_simple_lexicon(path: Path) -> Set[str]:
    if not path or not path.exists():
        return set()
    terms = set()
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if not row:
                continue
            term = str(row[0]).strip().lower()
            if term:
                terms.add(term)
    return terms


def _load_expansion(path: Path) -> Dict[str, List[str]]:
    if not path or not path.exists():
        return {}
    mapping: Dict[str, List[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if not row or len(row) < 2:
                continue
            anchor = str(row[0]).strip().lower()
            expansion = str(row[1]).strip().lower()
            if anchor and expansion:
                mapping.setdefault(anchor, []).append(expansion)
    return mapping


def _load_hierarchy(path: Path) -> Dict[str, List[str]]:
    if not path or not path.exists():
        return {}
    mapping: Dict[str, List[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if not row or len(row) < 2:
                continue
            child = str(row[0]).strip().lower()
            parent = str(row[1]).strip().lower()
            if child and parent:
                mapping.setdefault(child, []).append(parent)
    return mapping


def load_lexicons(config: Dict) -> SeoLexicons:
    """Load SEO lexicons from CSV files with fallback to defaults."""
    cat = _load_simple_lexicon(Path(config.get("seo_lexicon_category", "")))
    obj = _load_simple_lexicon(Path(config.get("seo_lexicon_object", "")))
    attr = _load_simple_lexicon(Path(config.get("seo_lexicon_attribute", "")))
    exp = _load_expansion(Path(config.get("seo_lexicon_expansion", "")))
    ip = _load_simple_lexicon(Path(config.get("seo_ip_whitelist", "")))
    hier = _load_hierarchy(Path(config.get("seo_hierarchy", "")))
    sensitive = _load_simple_lexicon(Path(config.get("seo_sensitive_terms", "")))

    return SeoLexicons(
        categories=cat if cat else DEFAULT_CATEGORIES,
        objects=obj if obj else DEFAULT_OBJECT_TYPES,
        attributes=attr if attr else DEFAULT_ATTRIBUTES,
        expansions=exp if exp else DEFAULT_EXPANSIONS,
        ip_whitelist=ip,
        hierarchy=hier if hier else DEFAULT_HIERARCHY,
        sensitive_terms=sensitive if sensitive else DEFAULT_SENSITIVE,
    )
