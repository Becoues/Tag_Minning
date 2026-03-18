import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List

import pandas as pd


def reservoir_sample(csv_path: Path,
                     sample_size: int,
                     seed: int,
                     allowed_ids: set | None = None) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    sample = []
    total = 0
    for chunk in pd.read_csv(csv_path, usecols=['project_id', 'caption', 'prompt'], chunksize=5000):
        for _, row in chunk.iterrows():
            pid = str(row.get('project_id', ''))
            if allowed_ids is not None and pid not in allowed_ids:
                continue
            total += 1
            caption = str(row.get('caption', '') or '')
            prompt = str(row.get('prompt', '') or '')
            text = f"{caption}. {prompt}" if prompt else caption
            item = {
                'project_id': pid,
                'text': text
            }
            if len(sample) < sample_size:
                sample.append(item)
            else:
                j = rng.randint(1, total)
                if j <= sample_size:
                    sample[j - 1] = item
    return sample


def load_tags_map(path: Path) -> Dict[str, str]:
    if not path or not path.exists():
        return {}
    df = pd.read_csv(path, usecols=['project_id', 'tags'])
    return {str(r['project_id']): str(r['tags']) for _, r in df.iterrows()}


def load_tag_ids(path: Path) -> set:
    if not path or not path.exists():
        return set()
    df = pd.read_csv(path, usecols=['project_id'])
    return set(str(x) for x in df['project_id'].tolist())


def main():
    parser = argparse.ArgumentParser(description="抽样人工评估数据导出")
    parser.add_argument("--input-csv", required=True, help="项目输入 CSV")
    parser.add_argument("--tags-new", required=True, help="新打标结果 CSV")
    parser.add_argument("--tags-old", default="", help="旧打标结果 CSV（可选）")
    parser.add_argument("--output", required=True, help="输出 CSV")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    tags_new = Path(args.tags_new)
    tags_old = Path(args.tags_old) if args.tags_old else None
    output = Path(args.output)

    new_map = load_tags_map(tags_new)
    allowed_ids = load_tag_ids(tags_new) if tags_new.exists() else None
    sample = reservoir_sample(input_csv, args.sample_size, args.seed, allowed_ids=allowed_ids)
    old_map = load_tags_map(tags_old) if tags_old else {}

    rows = []
    for item in sample:
        pid = item['project_id']
        rows.append({
            'project_id': pid,
            'text': item['text'],
            'tags_new': new_map.get(pid, ''),
            'tags_old': old_map.get(pid, ''),
            'prec_at_5_new': '',
            'prec_at_5_old': '',
            'notes': ''
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"抽样评估文件已输出: {output}")


if __name__ == "__main__":
    main()
