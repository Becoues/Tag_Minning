# SEO 规则维护指南（v3.1）

本目录存放 SEO 相关词典与过滤规则文件。建议采用**半自动生成候选 + 人工审核**流程。

## 维护文件

| 文件 | 用途 | 格式 |
|------|------|------|
| `seo_category.csv` | L1 品类词典 | term 列 |
| `seo_object_type.csv` | L2 物体类型词典 | term 列 |
| `seo_attribute.csv` | L3 属性词典 | term 列 |
| `seo_expansion.csv` | L4 扩展映射 | anchor, expansion 列 |
| `seo_hierarchy.csv` | taxonomy 层级 | child, parent 列 |
| `seo_ip_whitelist.csv` | IP 白名单 | term 列 |
| `banlist_phrases.csv` | 禁止词列表 | term 列 |

另有 `conf/tagging.yaml` 中的配置：
- `banlist_phrases`：内联禁止词
- `banlist_regex`：正则禁止规则
- `seo_sensitive_terms`：敏感词（仅文本强证据时保留）

## 操作流程

### 1) 生成 banlist 候选

```bash
make gen-banlist
# 等价于：
python scripts/gen_banlist_candidates.py \
  --vocab data/processed/v3.1/tag_vocabulary.csv \
  --input-csv data/interim/tag_dataset.csv \
  --output data/external/banlist_candidates.csv
```

输出 `banlist_candidates.csv`，按 DF 排序并标注原因（stopword_like / short_unigram / high_df_ratio / long_noise）。

**人工审阅后**，将需禁用的词：
- 追加到 `data/external/banlist_phrases.csv`（推荐，永久生效）
- 或追加到 `conf/tagging.yaml` 的 `banlist_phrases` 列表

### 2) 生成 hierarchy 候选

```bash
make gen-hierarchy
# 等价于：
python scripts/gen_hierarchy_candidates.py \
  --vocab data/processed/v3.1/tag_vocabulary.csv \
  --output data/external/seo_hierarchy_candidates.csv
```

人工审阅后，将有效的 child → parent 关系追加到 `data/external/seo_hierarchy.csv`。

### 3) 修改 SEO 词典

直接编辑对应 CSV 文件即可。修改后重新运行：

```bash
make tag              # 重新打标（词典变更不需要重建词表）
make dashboard        # 重新生成报告
```

## 审核建议

- **banlist**：只禁用明显无意义词、prompt 泄漏词、非英文词
- **object_type**：避免过于泛化的词（如 ring, car, model 已移除，因为易产生 substring 误匹配）
- **hierarchy**：优先维护核心对象层级，避免过细或过拟合
- **expansion**：核心锚定词 → 常见变体/同义词

## v3.1 变更记录

- 从 `seo_object_type.csv` 移除 ring, car, model（过于泛化）
- L1/L2 匹配改为 token-set 匹配（避免 substring 误匹配，如 "iconic" 不再匹配 "icon"）
- banlist 对 SEO 规则生成的标签同样生效
- anchor tag (`llm_object`) 不受 banlist 过滤
