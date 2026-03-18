"""SEO rule-based tagging: level assignment, expansion, quota, and filtering."""
import re
from typing import Dict, List, Set

from src.seo.lexicons import SeoLexicons


def seo_normalize_text(text: str) -> str:
    """Normalize text for SEO matching (lowercase, collapse whitespace)."""
    text = str(text or "").lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def extract_tokens(text: str) -> List[str]:
    """Extract lowercase alphanumeric tokens (including hyphenated)."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def extract_ngrams(tokens: List[str], max_n: int = 3) -> Set[str]:
    """Generate n-grams from a token list."""
    ngrams = set()
    for n in range(1, max_n + 1):
        for i in range(len(tokens) - n + 1):
            ngrams.add(" ".join(tokens[i:i+n]))
    return ngrams


def build_level_tags(text: str, candidates: Set[str],
                     lex: SeoLexicons) -> Dict[str, List[str]]:
    """Assign candidates to SEO hierarchy levels L1-L4."""
    level_tags = {"L1": [], "L2": [], "L3": [], "L4": []}
    text_tokens = set(extract_tokens(text))

    # L1 categories
    for term in lex.categories:
        term_tokens = set(term.split())
        if term in candidates or term_tokens <= text_tokens:
            level_tags["L1"].append(term)

    # L2 object types (token-set match to avoid substring false positives)
    for term in lex.objects:
        term_tokens = set(term.split())
        if term in candidates or term_tokens <= text_tokens:
            level_tags["L2"].append(term)

    # L3 attributes & core objects from candidates
    for cand in candidates:
        if cand in lex.attributes:
            level_tags["L3"].append(cand)
        elif cand not in lex.categories and cand not in lex.objects:
            level_tags["L3"].append(cand)

    # L4 expansions (anchor-based)
    anchors = set(level_tags["L1"] + level_tags["L2"] + level_tags["L3"])
    for anchor in anchors:
        for exp in lex.expansions.get(anchor, []):
            level_tags["L4"].append(exp)

    # Hierarchy expansion (child -> parent)
    for child in list(anchors):
        for parent in lex.hierarchy.get(child, []):
            if parent in lex.categories:
                level_tags["L1"].append(parent)
            elif parent in lex.objects:
                level_tags["L2"].append(parent)
            else:
                level_tags["L4"].append(parent)

    # Core SEO expansions
    tokens = set(extract_tokens(text))
    core_objects = {
        c for c in candidates
        if len(c.split()) == 1
        and c not in lex.categories
        and c not in lex.objects
        and c not in lex.attributes
    }

    headables = {"dragon", "creature", "wolf", "lion", "tiger", "bird", "horse"}
    if "head" in tokens:
        for obj in headables:
            if obj in tokens:
                level_tags["L3"].append(f"{obj} head")

    if "model" in tokens or "3d" in tokens:
        for obj in core_objects:
            level_tags["L4"].append(f"{obj} model")
        if "creature" in tokens:
            level_tags["L4"].append("creature model")
        level_tags["L4"].append("3d model")

    if "statue" in tokens:
        level_tags["L4"].append("statue model")
    if "figurine" in tokens:
        level_tags["L4"].append("figurine model")

    if "character" in tokens:
        if "anime" in tokens:
            level_tags["L4"].append("anime character")
        if "fantasy" in tokens:
            level_tags["L4"].append("fantasy character")

    return level_tags


def expand_core_seo_tags(text: str, candidates: Set[str],
                         lex: SeoLexicons,
                         level_tags: Dict[str, List[str]]) -> None:
    """Additional domain-specific SEO expansions (modifies level_tags in place)."""
    tokens = set(extract_tokens(text))

    if "dragon" in tokens:
        if "head" in tokens:
            level_tags["L3"].append("dragon head")
        level_tags["L4"].append("dragon model")
        level_tags["L4"].append("fantasy creature")
    if "creature" in tokens and ("model" in tokens or "3d" in tokens):
        level_tags["L4"].append("creature model")
    if "pizza" in tokens and "oven" in tokens:
        level_tags["L3"].append("pizza oven")
        if "outdoor" in tokens:
            level_tags["L4"].append("outdoor pizza oven")
    if "sari" in tokens:
        level_tags["L3"].append("sari")
        level_tags["L4"].append("traditional clothing")
        if "woman" in tokens or "female" in tokens:
            level_tags["L4"].append("female character")
    if "model" in tokens or "3d" in tokens:
        level_tags["L4"].append("3d model")
    if "wizard" in tokens:
        level_tags["L2"].append("character")
        level_tags["L4"].append("fantasy character")


def sensitive_term_gate(tags: List[str], text: str,
                        sensitive_terms: Set[str]) -> List[str]:
    """Remove sensitive tags unless they appear directly in the source text."""
    tokens = set(extract_tokens(text))
    return [t for t in tags if t not in sensitive_terms or t in tokens]


def apply_attribute_ratio_limit(level_tags: Dict[str, List[str]],
                                lex: SeoLexicons, cap: float) -> None:
    """Limit the proportion of attribute tags to prevent attribute flooding."""
    if cap <= 0:
        return
    all_tags = level_tags["L1"] + level_tags["L2"] + level_tags["L3"] + level_tags["L4"]
    if not all_tags:
        return
    attr = [t for t in level_tags["L3"] if t in lex.attributes]
    if not attr:
        return
    if len(attr) / max(1, len(all_tags)) <= cap:
        return
    keep_n = max(2, int(cap * len(all_tags)))
    keep_attr = set(attr[:keep_n])
    level_tags["L3"] = [t for t in level_tags["L3"] if t not in lex.attributes or t in keep_attr]


def apply_quota(level_tags: Dict[str, List[str]], config: Dict) -> List[str]:
    """Apply per-level quotas and total min/max constraints."""
    quota = config.get("seo_level_quota", {"L1": 2, "L2": 2, "L3": 5, "L4": 3})
    total_min = int(config.get("seo_total_min", 8))
    total_max = int(config.get("seo_total_max", 12))

    ordered = []
    for level in ["L1", "L2", "L3", "L4"]:
        items = list(dict.fromkeys(level_tags.get(level, [])))
        limit = int(quota.get(level, 0))
        if limit > 0:
            ordered.extend(items[:limit])

    if len(ordered) < total_min:
        for level in ["L3", "L4"]:
            items = [t for t in level_tags.get(level, []) if t not in ordered]
            for t in items:
                ordered.append(t)
                if len(ordered) >= total_min:
                    break

    return ordered[:total_max]
