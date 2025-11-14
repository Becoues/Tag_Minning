# 数据挖掘项目结构

本项目用于数据挖掘与实验性探索，推荐使用 Jupyter Notebook 进行迭代开发。

## 目录结构

```
data_minning/
├── data/                # 数据目录（默认忽略提交）
│   ├── raw/             # 原始数据（只读）
│   ├── interim/         # 中间产物
│   ├── processed/       # 特征/清洗后的数据
│   └── external/        # 外部公共数据
├── notebooks/           # Jupyter 笔记本（实验探索）
├── scripts/             # 可执行脚本（批处理、ETL 等）
├── src/                 # 可复用代码
│   └── utils/           # 工具函数
├── configs/             # 配置文件（YAML/JSON/ENV）
├── reports/             # 报告、图表导出
├── docs/                # 文档
├── tests/               # 测试
├── requirements.txt     # Python 依赖（pip）
└── .gitignore           # 忽略规则
```

## 快速开始

1. 创建并激活虚拟环境（可选）：
   - 使用 venv：
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
2. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
3. 启动 Jupyter：
   ```bash
   jupyter lab
   ```

## 约定
- `data/raw` 尽量保持只读；数据清洗流程在 `scripts/` 或 `notebooks/` 中记录。
- 可复用函数放在 `src/utils/`，notebooks 中通过相对导入使用。
- 机密信息放 `.env`（不提交），模板用 `.env.example`。







