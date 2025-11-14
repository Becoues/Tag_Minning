# 项目打标系统使用说明

## 快速开始

### 1. 安装依赖

```bash
conda activate torch
pip install pandas numpy scikit-learn tqdm langid sentence-transformers faiss-cpu pyyaml matplotlib seaborn python-Levenshtein spacy
python -m spacy download en_core_web_sm
```

### 2. 准备输入数据

确保 `data/interim/project_case.csv` 存在，且至少包含三列：
- `project_id`: 项目 ID
- `caption`: 项目描述文本
- `prompt`: 提示文本（可为空）

### 3. 运行完整流程

```bash
# 方式1：使用 Makefile（推荐）
make all

# 方式2：分步执行
make vocab      # 构建词表
make tag        # 项目打标
make visualize  # 生成可视化
```

### 4. 输出文件

- `data/processed/tag_vocabulary.csv`: 受控标签词表
- `data/processed/project_tags.csv`: 项目打标结果
- `data/processed/tag_project_counts.csv`: 标签项目数统计
- `reports/figures/tag_project_counts_topN.png`: Top-N 标签柱状图
- `reports/figures/tag_project_counts_hist.png`: 标签分布直方图

## 配置说明

编辑 `conf/tagging.yaml` 可调整：
- `target_vocab_size`: 目标词表规模（默认 30000）
- `min_df`: 最小文档频次（默认 3）
- `semantic_cos_threshold`: 语义合并阈值（默认 0.20）
- `per_project_min_tags`: 每个项目最少标签数（默认 3）
- `per_project_max_tags`: 每个项目最多标签数（默认 5）

## 注意事项

1. 首次运行会自动下载多语向量模型（约 1.2GB）
2. 词表构建可能耗时较长（取决于项目数量）
3. 确保有足够内存（建议 8GB+）

