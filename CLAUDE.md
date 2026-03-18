# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SEO-focused unsupervised tagging system for 3D model projects. Two complementary pipelines generate tags from project text (caption + prompt): NLP controlled vocabulary (exact + semantic matching) and SEO hierarchical rules. A fused mode can merge both. Anchor tag mechanism uses `llm_object` column to pin core entity as first tag. All configuration in `conf/tagging.yaml` (v3.1).

## Build & Run Commands

```bash
# Use conda torch environment
conda activate torch

make all              # Full pipeline: vocab → tag → dashboard
make vocab            # Build controlled vocabulary
make tag              # Tag projects
make dashboard        # Generate HTML dashboard report

# Debug mode (small data, fast iteration)
make debug-all        # Full pipeline in debug mode
make debug-vocab      # Debug vocab only
make debug-tag        # Debug tagging only

# Testing
make test             # Run all tests (143 tests)
make test-quick       # Skip integration tests

# Utilities
make eval             # Run metrics evaluation
make sample-eval      # Reservoir sampling for human eval
make gen-banlist      # Generate banlist candidates
make gen-hierarchy    # Generate hierarchy candidates
make clean            # Clean v3.0 outputs
```

## Architecture

### Module Structure

```
src/
  common/               # Shared utilities (no duplication)
    text.py             # Language detection, tokenization, text iteration
    filters.py          # Stopwords, banlists, is_banned, is_english_only(threshold)
    embeddings.py       # Model loading (cached), compute_text_embeddings, build_faiss_index
  vocab/                # Vocabulary building pipeline
    extract.py          # Candidate extraction (noun chunks, POS n-grams, compounds)
    statistics.py       # DF, PMI, C-value, TF-IDF filtering
    merge.py            # String variants (bucketed O(n*k)), semantic variants (Union-Find)
    builder.py          # Main entry: python -m src.vocab.builder
  tagger/               # Project tagging pipeline
    index.py            # Vocabulary loading, tag embeddings, exact match index
    match.py            # Exact match, semantic match, MMR select, dedup
    assemble.py         # Per-project assembly: assemble_tags_nlp/seo/fused + TaggingContext
    runner.py           # Main entry: python -m src.tagger.runner
  seo/                  # SEO rule-based tagging
    lexicons.py         # SeoLexicons dataclass, CSV loading, defaults
    rules.py            # 4-level taxonomy (L1-L4), expansion, quota, sensitive gate
  dashboard/            # Evaluation & visualization
    metrics.py          # Coverage, entropy, source distribution, version comparison
    report.py           # Plotly HTML dashboard: python -m src.dashboard.report
  textnorm.py           # Text normalization
  slugify.py            # URL slug generation
  utils/
    __init__.py         # project_root, load_config(mode), setup_logging, stable_hash, ensure_dir
    io.py               # CSV/JSON I/O helpers
```

### Key Design Patterns

- **TaggingContext dataclass** (`tagger/assemble.py`): holds all shared state for tag assembly, avoiding 15+ parameter functions
- **Config-driven debug mode**: `load_config(mode='debug')` or `MODE=debug` env var applies `debug_overrides` from YAML
- **Streaming CSV**: `csv_chunksize` + `BATCH_SIZE=128` for memory-efficient processing
- **Bucketed string merge**: O(n*k) instead of O(n^2) via first-word bucketing

## Data Layout

- `data/interim/tag_dataset.csv` — main input (columns: project_id, caption, prompt)
- `data/processed/v{X.Y}/` — versioned outputs (tag_vocabulary.csv, project_tags.csv, tag_project_counts.csv)
- `data/external/` — SEO lexicons, banlists, hierarchy CSVs
- `reports/` — generated HTML dashboard files

## Configuration

`conf/tagging.yaml` — key parameters:
- `mode`: 'production' or 'debug'
- `per_project_min_tags` / `per_project_max_tags` — tag count bounds
- `seo_enable` / `fused_enable` — pipeline mode selection
- `semantic_base`, `mmr_lambda` — matching thresholds
- `seo_level_quota` — tag distribution across L1-L4
- `debug_overrides` — auto-applied when mode=debug

## Dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Embedding model (`paraphrase-multilingual-mpnet-base-v2`) auto-downloaded on first run.
