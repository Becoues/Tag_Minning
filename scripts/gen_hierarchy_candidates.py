import argparse
import csv
from pathlib import Path

import pandas as pd


def load_terms(path: Path) -> set:
    if not path or not path.exists():
        return set()
    df = pd.read_csv(path)
    if len(df.columns) == 0:
        return set()
    col = df.columns[0]
    return set(str(x).strip().lower() for x in df[col].tolist() if str(x).strip())


def main():
    parser = argparse.ArgumentParser(description="生成 taxonomy hierarchy 候选（人工审阅）")
    parser.add_argument("--vocab", required=True, help="tag_vocabulary.csv 路径")
    parser.add_argument("--objects", default="data/external/seo_object_type.csv", help="对象类型词典")
    parser.add_argument("--categories", default="data/external/seo_category.csv", help="类别词典")
    parser.add_argument("--output", default="data/external/seo_hierarchy_candidates.csv")
    parser.add_argument("--topn", type=int, default=1000)
    args = parser.parse_args()

    vocab = pd.read_csv(args.vocab)
    if "tag" not in vocab.columns:
        raise ValueError("tag_vocabulary.csv 缺少 tag 列")

    objects = load_terms(Path(args.objects))
    categories = load_terms(Path(args.categories))

    candidates = {}

    for tag in vocab["tag"].astype(str).str.lower():
        if not tag or tag == "nan":
            continue
        words = tag.split()
        if len(words) >= 2:
            head = words[-1]
            if head in objects or head in categories:
                candidates[(tag, head)] = "head_noun"
            # X head -> X
            if words[-1] == "head" and len(words) >= 2:
                parent = words[0]
                candidates[(tag, parent)] = "head_relation"
            # X model -> model + X
            if words[-1] == "model":
                candidates[(tag, "model")] = "model_parent"
                parent = " ".join(words[:-1])
                candidates[(tag, parent)] = "model_child"
            # X statue/figurine -> statue/figurine
            if words[-1] in {"statue", "figurine"}:
                candidates[(tag, words[-1])] = "type_parent"

    rows = []
    for (child, parent), reason in candidates.items():
        rows.append({
            "child": child,
            "parent": parent,
            "reason": reason
        })

    rows = rows[: args.topn]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["child", "parent", "reason"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"已生成 hierarchy 候选：{output}（{len(rows)} 条）")


if __name__ == "__main__":
    main()
