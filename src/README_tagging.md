# 打标系统技术文档（v3.1）

## 管线概览

```
输入 (tag_dataset.csv)
  │
  ├─ vocab.builder ──→ tag_vocabulary.csv (受控词表)
  │    extract → statistics → merge (string + semantic)
  │
  ├─ tagger.runner ──→ project_tags.csv (打标结果)
  │    index → match → assemble → anchor tag
  │    模式: NLP / SEO / Fused (由 config 控制)
  │
  └─ dashboard.report ──→ dashboard_v3.1.html
       metrics + ai_eval (AiHubMix API)
```

## 安装

```bash
conda activate torch
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Embedding 模型 `paraphrase-multilingual-mpnet-base-v2` 首次运行自动下载。

## 运行

```bash
make all              # 完整流程
make debug-all        # Debug 模式（data 自动裁剪）
make test             # 147 个单元测试
```

## 输入数据

`data/interim/tag_dataset.csv`，必需列：

| 列 | 说明 |
|---|---|
| `project_id` | 项目唯一 ID |
| `caption` | 项目描述文本 |
| `prompt` | 生成提示文本（可为空） |
| `llm_object` | LLM 生成的核心物体名称（用于 anchor tag） |

## 模块说明

### `src/common/` — 共享工具

| 文件 | 功能 |
|------|------|
| `text.py` | 语言检测、tokenization、文本流式迭代 |
| `filters.py` | stopwords、banlist（短语 + 正则 + CSV）、`is_banned()` |
| `embeddings.py` | 模型加载（cached）、embedding 计算、FAISS 索引 |

### `src/vocab/` — 词表构建

| 文件 | 功能 |
|------|------|
| `extract.py` | 候选提取：noun chunks、POS n-grams、compound rules |
| `statistics.py` | DF/PMI/C-value/TF-IDF 过滤；3-gram 加严 PMI |
| `merge.py` | 字符串合并（bucketed O(n*k)）+ 语义合并（Union-Find + FAISS ANN） |
| `builder.py` | 主入口：`python -m src.vocab.builder` |

### `src/tagger/` — 打标管线

| 文件 | 功能 |
|------|------|
| `index.py` | 词表加载、tag embedding、精确匹配索引、DF/IDF 统计 |
| `match.py` | 精确匹配、语义匹配 batch、MMR 选择、dedup（≤3 token 限制） |
| `assemble.py` | 单项目标签组装：NLP / SEO / Fused 三种模式；TaggingContext dataclass |
| `runner.py` | 主入口：流式分块处理 + anchor tag 注入（`llm_object` 置首位） |

### `src/seo/` — SEO 规则

| 文件 | 功能 |
|------|------|
| `lexicons.py` | SeoLexicons dataclass、CSV 加载、内置默认词表 |
| `rules.py` | 4 级 taxonomy、token-set 匹配、扩展、配额、敏感词门控 |

### `src/dashboard/` — 评估报表

| 文件 | 功能 |
|------|------|
| `metrics.py` | coverage、entropy、source 分布、版本对比 |
| `ai_eval.py` | AiHubMix API (OpenAI SDK) batch 评估（2 次 API 调用） |
| `report.py` | Plotly 交互式 HTML Dashboard |

## 配置要点 (`conf/tagging.yaml`)

### 核心参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `version` | 3.1 | 版本号，控制输出目录 |
| `mode` | production | production / debug |
| `seo_enable` | true | 启用 SEO 规则模式 |
| `fused_enable` | false | 启用 NLP+SEO 融合模式 |
| `per_project_min_tags` | 3 | 每项目最少标签数 |
| `per_project_max_tags` | 7 | 每项目最多标签数 |

### 语义匹配

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `semantic_base` | 0.50 | 语义匹配基础阈值 |
| `semantic_tail_bonus` | 0.01 | 长尾标签奖励 |
| `semantic_score_df_penalty` | 0.03 | DF 惩罚系数 |
| `mmr_lambda` | 0.85 | MMR 多样性权重（越大越偏相关性） |

### 过滤

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `unigram_df_ratio_cap` | 0.05 | 单词标签最大 DF 比例 |
| `unigram_min_idf` | 1.5 | 单词标签最小 IDF |
| `generic_df_ratio_cap` | 0.15 | 泛标签阈值 |
| `banlist_phrases` | [...] | 禁止词列表 |
| `banlist_phrases_csv` | data/external/banlist_phrases.csv | 禁止词 CSV 文件 |
| `banlist_regex` | [] | 正则禁止规则 |

### Debug 模式

`mode: debug` 或 `MODE=debug` 环境变量会自动应用 `debug_overrides`：缩减 max_projects、csv_chunksize 等参数。

## Anchor Tag 机制

v3.1 新增功能。输入数据的 `llm_object` 列作为核心实体标签：
- 强制置于标签列表**首位**
- source 标记为 `anchor`
- 若已存在于 SEO/NLP 生成的标签中，自动移至首位
- 不受 banlist/stopwords 过滤（确保核心实体不丢失）

## Banlist 机制

三级叠加过滤，确保禁止词不出现在最终标签中：

1. **`conf/tagging.yaml` → `banlist_phrases`**：内联列表，直接生效
2. **`data/external/banlist_phrases.csv`**：CSV 文件，首列为 term
3. **`conf/tagging.yaml` → `banlist_regex`**：正则匹配

生成候选词用于人工审阅：
```bash
make gen-banlist
```

## AI 评估

Dashboard 内置 LLM 评估功能，对比当前版本 vs v2.1：
- API：AiHubMix (`https://aihubmix.com/v1`)，模型 `gemini-3.1-pro-preview`
- 只需 2 次 API 调用：1 次 batch 评估 20 个项目（JSON），1 次生成总结
- API Key 配置在 `.env` 文件（`AIHUBMIX_API_KEY`）

## SEO 维护

详见：`data/external/README_seo_maintenance.md`
