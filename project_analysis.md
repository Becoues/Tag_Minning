# 项目分析与版本演进

## 系统概述

3D 模型项目 SEO 无监督打标系统。从项目文本（caption + prompt）自动生成搜索友好标签，服务于站内搜索、分面导航、URL 结构等 SEO 场景。

## 版本演进

### v1.x → v2.x（基础架构）

- 单文件脚本 → 模块化管线
- NLP 受控词表（精确匹配 + 语义匹配）
- SEO 4 级分层规则（L1-L4）
- LLM 打标（DeepSeek-V3）和外部知识库（WordNet）管线

### v3.0（架构重构）

- **模块化重构**：`src/common/`, `src/vocab/`, `src/tagger/`, `src/seo/`, `src/dashboard/`
- **共享工具抽取**：消除代码重复，text/filters/embeddings 统一到 common
- **TaggingContext dataclass**：替代 15+ 参数函数
- **测试覆盖**：146 个单元测试
- **Dashboard**：Plotly 交互式 HTML + AI 评估（LLM batch 对比 v2.1）
- **删除冗余管线**：移除 LLM 打标和外部知识库管线，聚焦 NLP + SEO

### v3.1（质量优化）

基于 AI 评估发现的三类系统性问题，进行针对性修复：

**问题 1：高频词幻觉（ring, car）**
- 从 `seo_object_type.csv` 移除过于泛化的词（ring, car, model）
- L1/L2 匹配改为 token-set 匹配（避免 "monitoring" 匹配 "ring"）
- 收紧 `generic_df_ratio_cap` 从 0.30 → 0.15

**问题 2：核心实体丢失**
- 精确匹配跳过 unigram 过滤（文本中出现的词直接保留）
- 降低 `semantic_score_df_penalty` 从 0.06 → 0.03
- 提高 `mmr_lambda` 从 0.7 → 0.85（偏相关性）
- **Anchor Tag 机制**：`llm_object` 列强制置为首个标签

**问题 3：Tag Chunking（碎片化短语）**
- Dedup 阶段限制 tag 最大 3 个 token
- 3-gram 加严 PMI 阈值（`pmi_min * 1.5`）

## 当前架构

```
conf/tagging.yaml          ← 全局配置（~90 参数）
data/external/             ← SEO 词典 + banlist（人工维护）
data/interim/              ← 输入数据
data/processed/v{X.Y}/     ← 版本化输出

src/
  common/                  ← 共享工具（不含业务逻辑）
  vocab/                   ← 词表构建管线
  tagger/                  ← 打标管线（NLP / SEO / Fused + Anchor）
  seo/                     ← SEO 规则引擎
  dashboard/               ← 评估与可视化
```

### 核心设计模式

| 模式 | 说明 |
|------|------|
| Config-driven | `load_config(mode)` + `debug_overrides` 自动应用 |
| Streaming CSV | `csv_chunksize` + `BATCH_SIZE=128` 内存可控 |
| Bucketed merge | 字符串合并 O(n*k) 替代 O(n^2) |
| Union-Find | 语义聚类的传递性合并 |
| TaggingContext | Dataclass 持有全部共享状态 |
| Anchor Tag | `llm_object` 锚定核心实体到首位 |

### 质量保障

| 维度 | 机制 |
|------|------|
| 过滤 | stopwords + banlist (短语/正则/CSV) + is_english_only |
| 去冗余 | 语义 dedup + MMR 多样性选择 |
| 阈值 | 动态 semantic_threshold (DF-adaptive) |
| 评估 | Dashboard 自动指标 + AI 评估 (AiHubMix API) |
| 测试 | 147 个单元测试，覆盖核心模块 |

## 数据规模

| 指标 | v3.1 Production |
|------|-----------------|
| 输入项目 | 100,000 |
| 词表大小 | 8,719 tags |
| 每项目标签 | mean=6.1, min=3, max=11 |
| Anchor 命中 | 89.5% |
| 唯一标签 | 4,970 |
