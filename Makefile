# Makefile for 项目打标系统

.PHONY: all vocab tag visualize clean help llm-tag llm-test llm-convert external-tag

# 默认目标：执行完整流程
all: vocab tag visualize

llm-tag:
	@echo "LLM打标（DeepSeek-V3）..."
	@python src/llm_tag.py

llm-test:
	@echo "测试 LLM API 连接..."
	@python src/llm_tag.py --test

llm-convert:
	@echo "转换 LLM 打标结果为易读格式..."
	@python src/convert_llm_tags.py

external-tag:
	@echo "使用外部NP短语库进行开放词表打标..."
	@python src/04_tag_with_external_vocab.py

# 构建词表
vocab:
	@echo "构建受控词表..."
	python -m src.01_build_vocab

# 项目打标
tag:
	@echo "对项目打标..."
	python -m src.02_tag_projects

# 可视化
visualize:
	@echo "生成可视化..."
	python -m src.03_visualize

# 清理输出（谨慎使用）
clean:
	@echo "清理输出文件..."
	rm -f data/processed/*.csv
	rm -f reports/figures/*.png

# 帮助信息
help:
	@echo "可用命令："
	@echo "  make all      - 执行完整流程（词表→打标→可视化）"
	@echo "  make vocab    - 仅构建词表"
	@echo "  make tag      - 仅项目打标"
	@echo "  make visualize - 仅生成可视化"
	@echo "  make llm-tag     - LLM打标（DeepSeek-V3）"
	@echo "  make llm-test    - 测试LLM API连接"
	@echo "  make llm-convert       - 转换LLM打标结果为易读格式"
	@echo "  make external-tag      - 使用外部NP短语库打标"
	@echo "  make clean             - 清理输出文件"
	@echo "  make help      - 显示此帮助信息"

