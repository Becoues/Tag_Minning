"""Text processing utilities: language detection, tokenization, text iteration."""
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import langid
import pandas as pd


def detect_language(text: str) -> str:
    """Lightweight language detection."""
    if not text.strip():
        return 'en'
    lang, _ = langid.classify(text)
    return lang


def is_english_only(text: str, threshold: float = 0.85) -> bool:
    """Check if text is predominantly English ASCII.

    Args:
        text: Input text.
        threshold: Minimum ratio of ASCII alphanumeric + space/hyphen characters.
                   Vocab building uses 0.85 (permissive), tagging uses 0.95 (strict).
    """
    if not text:
        return False
    ascii_ratio = sum(1 for c in text if c.isascii() and (c.isalnum() or c in ' -')) / len(text)
    return ascii_ratio >= threshold


def tokenize_en(text: str, min_token_len: int) -> List[str]:
    """Tokenize English text into lowercase alphanumeric tokens."""
    tokens = re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", text.lower())
    return [t for t in tokens if len(t) >= min_token_len]


def tokenize_unicode(text: str, min_token_len: int) -> List[str]:
    """Tokenize Unicode text into lowercase word tokens."""
    tokens = re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)
    tokens = [t.lower() for t in tokens]
    return [t for t in tokens if len(t) >= min_token_len]


def combine_caption_prompt(caption: str, prompt: str) -> str:
    """Combine caption and prompt fields into a single text string."""
    caption = str(caption) if caption and str(caption) != 'nan' else ""
    prompt = str(prompt) if prompt and str(prompt) != 'nan' else ""
    if prompt.strip():
        return f"{caption}. {prompt}" if caption.strip() else prompt
    return caption


def iter_project_texts(csv_path: Path, chunksize: int) -> Iterable[str]:
    """Stream project texts (caption + prompt) from CSV."""
    usecols = ('project_id', 'caption', 'prompt')
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize):
        for _, row in chunk.iterrows():
            caption = str(row['caption']) if pd.notna(row['caption']) else ""
            prompt = str(row['prompt']) if pd.notna(row['prompt']) else ""
            yield combine_caption_prompt(caption, prompt)


def iter_project_text_chunks(
    csv_path: Path, chunksize: int
) -> Iterable[Tuple[List[str], List[str]]]:
    """Stream project texts in chunks, yielding (project_ids, texts) tuples."""
    usecols = ['project_id', 'caption', 'prompt']
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize):
        pids = []
        texts = []
        for _, row in chunk.iterrows():
            pid = str(row['project_id'])
            caption = str(row['caption']) if pd.notna(row['caption']) else ""
            prompt = str(row['prompt']) if pd.notna(row['prompt']) else ""
            pids.append(pid)
            texts.append(combine_caption_prompt(caption, prompt))
        yield pids, texts


def count_projects(csv_path: Path, chunksize: int, max_projects: int = 0) -> int:
    """Count total projects in CSV, with optional cap."""
    total = 0
    for chunk in pd.read_csv(csv_path, usecols=['project_id'], chunksize=chunksize):
        total += len(chunk)
        if max_projects and total >= max_projects:
            return max_projects
    return total
