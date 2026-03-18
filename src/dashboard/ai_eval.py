"""AI-powered evaluation: compare tagging results across versions using LLM."""
import json
import logging
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import openai
import pandas as pd

from src.utils import project_root

logger = logging.getLogger(__name__)

BASE_URL = "https://api.deerapi.com/v1"
DEFAULT_MODEL = "gemini-3.1-pro-preview"


def _load_api_key() -> str:
    """Load API key from .env file or environment."""
    key = os.environ.get("DEERAPI_API_KEY", "")
    if key and key != "your-api-key-here":
        return key
    env_path = project_root() / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == "DEERAPI_API_KEY":
                    val = v.strip()
                    if val and val != "your-api-key-here":
                        return val
    return ""


def _call_llm(prompt: str, api_key: str, model: str = DEFAULT_MODEL,
              max_tokens: int = 4000) -> str:
    """Call DeerAPI via OpenAI SDK and return response content."""
    client = openai.OpenAI(api_key=api_key, base_url=BASE_URL)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.3,
    )
    content = response.choices[0].message.content
    return content or ""


def _build_batch_eval_prompt(projects: List[Dict], version: str = "3.1") -> str:
    """Build a single prompt that evaluates all projects at once, returning JSON."""
    projects_block = ""
    for i, p in enumerate(projects, 1):
        projects_block += f"""
--- Project {i} ---
project_id: {p['project_id']}
description: {p['text'][:200]}
v{version}_tags: {p['tags_v3']}
v2.1_tags: {p['tags_v2']}
"""

    return f"""You are an expert evaluator for SEO tag quality on 3D model projects.

Below are {len(projects)} projects. Each has two sets of tags: v{version} (current) and v2.1 (previous).

{projects_block}

For EACH project, evaluate both tag sets on: Relevance, Specificity, Coverage, Quality.
Write a brief 2-3 sentence evaluation comparing v{version} vs v2.1.

Return ONLY a valid JSON array, no markdown fences, no extra text. Format:
[
  {{"project_id": "...", "evaluation": "your 2-3 sentence evaluation"}},
  ...
]"""


def _build_summary_prompt(evaluations: List[Dict], version: str = "3.1") -> str:
    """Build summary prompt from all individual evaluations."""
    eval_text = ""
    for i, ev in enumerate(evaluations, 1):
        eval_text += f"\n--- Project {i} ({ev['project_id'][:8]}...) ---\n"
        eval_text += f"Description: {ev['text'][:100]}...\n"
        eval_text += f"v{version} tags: {ev['tags_v3']}\n"
        eval_text += f"v2.1 tags: {ev['tags_v2']}\n"
        eval_text += f"Evaluation: {ev['ai_evaluation']}\n"

    return f"""You are an expert evaluator for SEO tag quality. Below are individual evaluations of {len(evaluations)} projects comparing v{version} (current) vs v2.1 (previous) tagging results.

{eval_text}

Please provide a comprehensive summary covering:
1. **Overall Quality**: Which version produces better tags overall?
2. **Common Strengths**: What does each version do well?
3. **Common Weaknesses**: What recurring problems exist in each version?
4. **Specific Issues**: Any systematic errors or patterns you notice?
5. **Recommendation**: What should be improved next?

Be objective and data-driven. Reference specific examples where helpful. Write in Chinese (中文)."""


def _parse_eval_json(raw: str) -> List[Dict]:
    """Parse LLM JSON response, stripping markdown fences if present."""
    if not raw:
        raise ValueError("Empty response from LLM")
    text = raw.strip()
    # Strip markdown code fences (```json ... ``` or ``` ... ```)
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fallback: find first [ ... ] block
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError(f"Cannot parse JSON from response (first 200 chars): {text[:200]}")


def sample_common_projects(
    current_csv: Path, previous_csv: Path, input_csv: Path,
    n: int = 20, seed: int = 42
) -> pd.DataFrame:
    """Sample n projects that exist in both versions, joined with source text."""
    df_cur = pd.read_csv(current_csv, dtype=str)
    df_prev = pd.read_csv(previous_csv, dtype=str)

    common_ids = set(df_cur['project_id']) & set(df_prev['project_id'])
    logger.info("Common projects between versions: %d", len(common_ids))

    if len(common_ids) == 0:
        return pd.DataFrame()

    # Sample
    random.seed(seed)
    sampled_ids = random.sample(sorted(common_ids), min(n, len(common_ids)))

    # Build result
    df_input = pd.read_csv(input_csv, usecols=['project_id', 'caption', 'prompt'], dtype=str)
    df_input = df_input[df_input['project_id'].isin(sampled_ids)]

    cur_map = df_cur.set_index('project_id')['tags'].to_dict()
    prev_map = df_prev.set_index('project_id')['tags'].to_dict()

    rows = []
    for _, row in df_input.iterrows():
        pid = row['project_id']
        caption = str(row.get('caption', '')) if pd.notna(row.get('caption')) else ''
        prompt = str(row.get('prompt', '')) if pd.notna(row.get('prompt')) else ''
        text = f"{caption}. {prompt}".strip('. ') if prompt else caption
        rows.append({
            'project_id': pid,
            'text': text,
            'tags_v3': cur_map.get(pid, ''),
            'tags_v2': prev_map.get(pid, ''),
        })

    return pd.DataFrame(rows)


def run_ai_evaluation(
    current_csv: Path, previous_csv: Path, input_csv: Path,
    n: int = 20, seed: int = 42, version: str = "3.1",
) -> Tuple[List[Dict], str]:
    """Run AI evaluation on sampled projects.

    Makes 2 API calls total:
      1. Batch evaluation of all projects (JSON response)
      2. Summary generation

    Returns:
        (evaluations, summary) where evaluations is a list of dicts with
        project_id, text, tags_v3, tags_v2, ai_evaluation; and summary is
        the overall AI summary string.
    """
    api_key = _load_api_key()
    if not api_key:
        raise ValueError(
            "DEERAPI_API_KEY not set. Please fill in your API key in .env file:\n"
            f"  {project_root() / '.env'}"
        )

    # Sample projects
    df = sample_common_projects(current_csv, previous_csv, input_csv, n, seed)
    if df.empty:
        raise ValueError("No common projects found between the two versions.")

    # Build project list
    projects = []
    for _, row in df.iterrows():
        projects.append({
            'project_id': row['project_id'],
            'text': row['text'],
            'tags_v3': row['tags_v3'].replace('|', ', '),
            'tags_v2': row['tags_v2'].replace('|', ', '),
        })

    # --- Call 1: Batch evaluate all projects ---
    logger.info("Batch evaluating %d projects with AI (1 API call)...", len(projects))
    try:
        batch_prompt = _build_batch_eval_prompt(projects, version=version)
        raw_response = _call_llm(batch_prompt, api_key, max_tokens=8000)
        eval_results = _parse_eval_json(raw_response)
        eval_map = {e['project_id']: e['evaluation'] for e in eval_results}
    except Exception as e:
        logger.error("Batch evaluation API error: %s", e)
        eval_map = {}

    # Merge evaluations
    evaluations = []
    for p in projects:
        evaluations.append({
            **p,
            'ai_evaluation': eval_map.get(p['project_id'], '[No evaluation returned]'),
        })

    # --- Call 2: Generate summary ---
    logger.info("Generating AI summary (1 API call)...")
    try:
        summary_prompt = _build_summary_prompt(evaluations, version=version)
        summary = _call_llm(summary_prompt, api_key, max_tokens=3000)
    except Exception as e:
        logger.error("Summary API error: %s", e)
        summary = f"[Summary generation failed: {e}]"

    return evaluations, summary
