import argparse
import csv
import math
from pathlib import Path

import pandas as pd
import yaml


COMMON_FUNCTION_WORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else",
    "of", "in", "on", "at", "by", "for", "with", "from", "to",
    "about", "into", "through", "as", "over", "under", "within", "without",
    "is", "are", "was", "were", "be", "been", "being",
    "his", "her", "their", "our", "your", "my", "its",
    "this", "that", "these", "those",
    "make", "made", "doing", "done",
    "featuring", "feature", "partial"
}


def load_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def count_projects(input_csv: Path) -> int:
    total = 0
    for chunk in pd.read_csv(input_csv, usecols=["project_id"], chunksize=5000):
        total += len(chunk)
    return total


def main():
    parser = argparse.ArgumentParser(description="生成 banlist 候选（人工审阅）")
    parser.add_argument("--vocab", required=True, help="tag_vocabulary.csv 路径")
    parser.add_argument("--input-csv", default="", help="输入数据 CSV（用于计算项目数）")
    parser.add_argument("--config", default="conf/tagging.yaml", help="配置文件")
    parser.add_argument("--output", default="data/external/banlist_candidates.csv")
    parser.add_argument("--topn", type=int, default=500)
    parser.add_argument("--min_df_ratio", type=float, default=0.05)
    parser.add_argument("--max_len", type=int, default=12)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stopwords_extra = set(w.strip().lower() for w in config.get("stopwords_extra", []) if str(w).strip())
    banlist_phrases = set(p.strip().lower() for p in config.get("banlist_phrases", []) if str(p).strip())

    vocab = pd.read_csv(args.vocab)
    if "tag" not in vocab.columns:
        raise ValueError("tag_vocabulary.csv 缺少 tag 列")

    n_projects = 0
    if args.input_csv:
        n_projects = count_projects(Path(args.input_csv))

    rows = []
    for _, row in vocab.iterrows():
        tag = str(row["tag"]).strip().lower()
        if not tag or tag == "nan":
            continue
        if tag in banlist_phrases:
            continue

        df = float(row.get("df", 0))
        df_ratio = (df / n_projects) if n_projects else 0.0
        idf = math.log((n_projects + 1) / (df + 1)) if n_projects else 0.0

        reason = []
        if tag in stopwords_extra or tag in COMMON_FUNCTION_WORDS:
            reason.append("stopword_like")
        if len(tag.split()) == 1 and len(tag) <= 4:
            reason.append("short_unigram")
        if df_ratio >= args.min_df_ratio:
            reason.append("high_df_ratio")
        if len(tag) > args.max_len:
            reason.append("long_noise")

        if reason:
            rows.append({
                "tag": tag,
                "df": int(df),
                "df_ratio_est": round(df_ratio, 6),
                "idf": round(idf, 6),
                "reason": "|".join(reason)
            })

    # 排序：高 df_ratio + stopword_like 优先
    def sort_key(r):
        score = r["df_ratio_est"]
        if "stopword_like" in r["reason"]:
            score += 1
        return -score

    rows = sorted(rows, key=sort_key)[: args.topn]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tag", "df", "df_ratio_est", "idf", "reason"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"已生成 banlist 候选：{output}（{len(rows)} 条）")


if __name__ == "__main__":
    main()
