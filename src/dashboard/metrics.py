"""Metrics computation for tagging evaluation."""
import math
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


def compute_metrics(tags_csv: Path) -> Dict:
    """Compute evaluation metrics from project_tags.csv.

    Returns dict with: coverage, avg_tags, unique_tags, entropy,
    source_distribution, tag_frequency, per_project_tag_counts.
    """
    df = pd.read_csv(tags_csv)
    total_projects = len(df)

    if total_projects == 0:
        return {
            'total_projects': 0, 'coverage': 0.0, 'avg_tags': 0.0,
            'unique_tags': 0, 'entropy': 0.0, 'source_distribution': {},
            'tag_frequency': {}, 'per_project_tag_counts': [],
        }

    # Projects with at least one tag
    has_tags = df['tags'].notna() & (df['tags'] != '')
    coverage = has_tags.sum() / total_projects

    # Tag counts per project
    tag_counts = []
    all_tags = Counter()
    source_counts = Counter()

    for _, row in df.iterrows():
        tags_str = str(row.get('tags', ''))
        sources_str = str(row.get('sources', ''))

        tags = [t.strip() for t in tags_str.split('|') if t.strip() and t.strip() != 'nan']
        sources = [s.strip() for s in sources_str.split('|') if s.strip() and s.strip() != 'nan']

        tag_counts.append(len(tags))
        all_tags.update(tags)
        source_counts.update(sources)

    avg_tags = sum(tag_counts) / len(tag_counts) if tag_counts else 0.0
    unique_tags = len(all_tags)

    # Shannon entropy of tag distribution
    total_tag_assignments = sum(all_tags.values())
    entropy = 0.0
    if total_tag_assignments > 0:
        for count in all_tags.values():
            p = count / total_tag_assignments
            if p > 0:
                entropy -= p * math.log2(p)

    return {
        'total_projects': total_projects,
        'coverage': coverage,
        'avg_tags': avg_tags,
        'unique_tags': unique_tags,
        'entropy': entropy,
        'source_distribution': dict(source_counts),
        'tag_frequency': dict(all_tags.most_common()),
        'per_project_tag_counts': tag_counts,
    }


def compute_version_comparison(
    current_csv: Path, previous_csv: Path
) -> Optional[Dict]:
    """Compare metrics between two versions.

    Returns dict with deltas for each metric, or None if previous doesn't exist.
    """
    if not previous_csv.exists():
        return None

    current = compute_metrics(current_csv)
    previous = compute_metrics(previous_csv)

    comparison = {}
    for key in ['coverage', 'avg_tags', 'unique_tags', 'entropy']:
        cur_val = current.get(key, 0)
        prev_val = previous.get(key, 0)
        comparison[key] = {
            'current': cur_val,
            'previous': prev_val,
            'delta': cur_val - prev_val,
        }

    # Tag overlap
    cur_tags = set(current['tag_frequency'].keys())
    prev_tags = set(previous['tag_frequency'].keys())
    comparison['new_tags'] = len(cur_tags - prev_tags)
    comparison['removed_tags'] = len(prev_tags - cur_tags)
    comparison['shared_tags'] = len(cur_tags & prev_tags)

    return comparison
