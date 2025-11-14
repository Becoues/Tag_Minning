# LLM 打标系统（DeepSeek-V3）

## 概述

这是一个独立的 LLM 打标系统，使用 DeepSeek-V3 模型通过 SiliconFlow API 对项目进行打标。

## 功能特点

- 使用 DeepSeek-V3 模型进行语义理解
- 自动生成 5-8 个 SEO 友好的英文标签
- 支持批量处理（默认前 1000 个项目）
- 自动生成统计和可视化图表
- 独立于 NLP 打标系统，互不干扰

## 环境配置

### 1. 安装依赖

```bash
pip install requests
```

或安装所有依赖：

```bash
pip install -r requirements.txt
```

### 2. 设置 API Token

需要设置 SiliconFlow API token 作为环境变量：

```bash
export SILICONFLOW_API_TOKEN='your_token_here'
```

或在运行脚本前设置：

```bash
SILICONFLOW_API_TOKEN='your_token_here' python src/llm_tag.py
```

## 使用方法

### 1. 验证 API（推荐先执行）

在开始打标前，建议先验证 API 是否可用：

```bash
python src/llm_tag.py --test
```

或直接运行完整流程，脚本会自动验证：

```bash
python src/llm_tag.py
```

### 2. 开始打标

#### 使用 Makefile（推荐）

```bash
make llm-tag
```

#### 直接运行

```bash
python src/llm_tag.py
```

脚本会在开始前自动验证 API，如果验证失败会提前退出，避免浪费时间。

## 输出文件

脚本会在以下位置生成输出：

### 1. 打标结果

- **位置**: `data/processed/llm_tags/project_tags_llm.csv`
- **格式**: CSV，包含每个项目的标签（用 `|` 分隔）和原始 JSON

### 2. 标签统计

- **位置**: `data/processed/llm_tags/tag_project_counts_llm.csv`
- **格式**: CSV，包含每个标签的项目数统计

### 3. 可视化图表

- **Top-N 标签图**: `reports/figures/llm_tag_project_counts_topN.png`
- **标签分布直方图**: `reports/figures/llm_tag_project_counts_hist.png`

## 配置说明

可以在 `src/llm_tag.py` 中修改以下配置：

- `MODEL_NAME`: 模型名称（默认：`deepseek-ai/DeepSeek-V3`）
- `max_projects`: 处理的项目数量（默认：1000）
- `max_workers`: 并发线程数（默认：5，可根据API限流调整，建议3-10）
- `batch_delay`: 每批之间的延迟（秒，默认：0.1，用于避免限流）

## 注意事项

1. **API Token**: 必须设置有效的 SiliconFlow API token
2. **并发控制**: 默认使用 5 个并发线程，可根据 API 限流情况调整：
   - 如果遇到 429 错误（限流），降低 `max_workers`（如 3）
   - 如果网络稳定且有足够配额，可增加到 8-10
3. **API 限流**: 脚本使用批量处理和延迟机制避免触发限流
4. **成本**: 每 1000 个项目大约需要调用 1000 次 API，请注意成本控制
5. **速度**: 使用并发后，速度可提升 3-5 倍（取决于网络和API响应速度）
6. **网络**: 需要稳定的网络连接访问 SiliconFlow API
7. **错误处理**: 脚本包含重试机制，但 API 错误仍可能导致部分项目打标失败

## 与 NLP 打标的区别

| 特性 | LLM 打标 | NLP 打标 |
|------|---------|---------|
| 方法 | DeepSeek-V3 语义理解 | 受控词表 + 语义匹配 |
| 标签来源 | LLM 生成 | 从项目文本提取 |
| 一致性 | 可能不一致 | 高度一致（受控词表） |
| 速度 | 较慢（需要 API 调用） | 较快（本地处理） |
| 成本 | 需要 API 费用 | 免费 |
| 灵活性 | 高（可适应新内容） | 中（需维护词表） |

## 示例输出

```
开始对 1000 个项目进行 LLM 打标...
使用模型: deepseek-ai/DeepSeek-V3
打标进度: 100%|████████████| 1000/1000 [15:23<00:00, 1.08it/s]

打标结果已保存: data/processed/llm_tags/project_tags_llm.csv

统计分析...
标签统计已保存: data/processed/llm_tags/tag_project_counts_llm.csv

=== LLM打标统计 ===
总项目数: 1000
成功打标: 987
失败/跳过: 13
平均标签数: 6.5
唯一标签数: 1245
Top 10 标签:
...
```

