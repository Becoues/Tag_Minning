# Makefile for SEO Tagging Pipeline v3.0

.PHONY: all vocab tag dashboard test test-quick clean help \
        debug-all debug-vocab debug-tag eval sample-eval \
        gen-banlist gen-hierarchy increment increment-debug

MODE ?= production

# Full pipeline: vocab → tag → dashboard
all: vocab tag dashboard

# Build vocabulary
vocab:
	@echo "Building vocabulary..."
	MODE=$(MODE) python -m src.vocab.builder

# Tag projects
tag:
	@echo "Tagging projects..."
	MODE=$(MODE) python -m src.tagger.runner

# Generate HTML dashboard
dashboard:
	@echo "Generating dashboard..."
	MODE=$(MODE) python -m src.dashboard.report

# Debug mode targets
debug-all:
	$(MAKE) all MODE=debug

debug-vocab:
	$(MAKE) vocab MODE=debug

debug-tag:
	$(MAKE) tag MODE=debug

# Testing
test:
	python -m pytest tests/ -v

test-quick:
	python -m pytest tests/ -v -k "not integration"

# Evaluation
eval:
	python -m src.dashboard.metrics

sample-eval:
	python scripts/sample_eval.py

# Utility scripts
gen-banlist:
	python scripts/gen_banlist_candidates.py

gen-hierarchy:
	python scripts/gen_hierarchy_candidates.py

# Clean v3.0 outputs
clean:
	@echo "Cleaning output files..."
	rm -rf data/processed/v3.0/
	rm -f reports/*.html

# Incremental pipeline: expand vocab → tag new projects → dashboard
increment:
	@echo "Running incremental pipeline..."
	MODE=$(MODE) python -m src.increment

increment-debug:
	$(MAKE) increment MODE=debug

# Help
help:
	@echo "Available commands:"
	@echo "  make all          - Full pipeline (vocab → tag → dashboard)"
	@echo "  make vocab        - Build vocabulary"
	@echo "  make tag          - Tag projects"
	@echo "  make dashboard    - Generate HTML dashboard"
	@echo "  make debug-all    - Debug mode full pipeline"
	@echo "  make debug-vocab  - Debug mode vocab building"
	@echo "  make debug-tag    - Debug mode tagging"
	@echo "  make test         - Run all tests"
	@echo "  make test-quick   - Run tests (skip integration)"
	@echo "  make eval         - Run metrics evaluation"
	@echo "  make sample-eval  - Run sample evaluation"
	@echo "  make gen-banlist  - Generate banlist candidates"
	@echo "  make gen-hierarchy - Generate hierarchy candidates"
	@echo "  make increment    - Incremental pipeline (expand vocab → tag new → dashboard)"
	@echo "  make increment-debug - Incremental pipeline in debug mode"
	@echo "  make clean        - Clean v3.0 outputs"
