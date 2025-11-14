# 外部NP短语库打标系统

## 概述

这是一个独立的开放词表打标系统，从大型英文NP短语库中通过语义近邻扩词，补充标签。

## 功能特点

- 使用外部NP短语库（行业词典、维基类别、WordNet等）
- 语义近邻搜索（TopK=50）
- 严格过滤规则（英文、名词结尾、无介词、相似度≥0.62）
- 自动识别与现有词表重合的标签
- 生成标签发现队列（tag_discovery_queue）

## 工作流程

1. **加载外部NP短语库**
   - **WordNet**: 自动加载所有名词synset的lemma names和定义中的短语
   - **高频n-grams**: 从 `data/external/english_ngrams.csv` 加载（如果存在）
   - 两个来源合并去重

2. **构建向量索引**
   - 使用相同的多语句向量模型（paraphrase-multilingual-mpnet-base-v2）
   - 过滤：仅保留英文、名词结尾、无介词
   - 构建FAISS索引

3. **项目打标**
   - 对每个项目文本向量化
   - 在外部库中搜索TopK=50候选
   - 过滤：相似度≥0.62

4. **结果分类**
   - **existing**: 与现有词表重合的标签
   - **discovery**: 新发现的标签（写入tag_discovery_queue）

## 输出文件

### 1. 打标结果

- **位置**: `data/processed/external_vocab/project_tags_external.csv`
- **格式**: 
  - `project_id`: 项目ID
  - `tags`: 标签列表（用|分隔）
  - `sources`: 来源（existing|discovery）
  - `confidences`: 置信度（相似度分数）
  - `source_channel`: 'npbank_ann'
  - `tag_count`: 标签数量

### 2. 标签发现队列

- **位置**: `data/processed/external_vocab/tag_discovery_queue.csv`
- **格式**:
  - `tag`: 新发现的标签
  - `source_channel`: 'npbank_ann'
  - `origin_project_id`: 首次发现的项目ID
  - `similarity`: 相似度分数
  - `status`: 'pending'

## 配置

### 依赖安装

脚本需要以下依赖：

```bash
pip install nltk spacy
python -c "import nltk; nltk.download('wordnet')"
python -m spacy download en_core_web_sm
```

### 可选：高频n-grams文件

可以创建 `data/external/english_ngrams.csv` 补充高频n-grams，第一列为短语：

```csv
phrase
wood material
metal surface
sports car
...
```

如果不提供文件，将仅使用WordNet作为来源。

### 参数调整

在 `src/04_tag_with_external_vocab.py` 中可以调整：

- `topk`: TopK候选数量（默认50）
- `similarity_threshold`: 相似度阈值（默认0.62）

## 使用方法

### 使用 Makefile

```bash
make external-tag
```

### 直接运行

```bash
python src/04_tag_with_external_vocab.py
```

## 注意事项

1. **外部短语库**: 建议准备高质量的NP短语库，包含行业相关术语
2. **相似度阈值**: 0.62 比内部语义打标（0.50）更严格，确保质量
3. **POS过滤**: 需要安装spaCy和en_core_web_sm模型
4. **性能**: 首次运行需要构建索引，后续可以缓存

## 与NLP打标的区别

| 特性 | 外部词表打标 | NLP打标 |
|------|------------|---------|
| 词表来源 | 外部NP短语库 | 项目文本提取 |
| 词表规模 | 可扩展（数千到数万） | 受控（约3000） |
| 发现能力 | 发现新标签 | 仅使用已有标签 |
| 适用场景 | 补充专业术语 | 标准化标签 |

## 扩展外部短语库

可以准备以下来源的NP短语：

1. **行业词典**: 3D建模、设计、工程等专业术语
2. **维基类别**: 相关维基百科类别标题
3. **WordNet**: 名词短语
4. **领域特定词表**: 车辆、材质、风格等分类表

将短语整理为CSV文件，第一列为短语，放在 `data/external/np_bank.csv`。

