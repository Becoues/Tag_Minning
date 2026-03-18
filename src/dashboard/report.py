"""HTML dashboard report generation using Plotly."""
import logging
from pathlib import Path
from typing import Dict, Optional

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd

from src.utils import project_root, load_config, ensure_dir, setup_logging
from src.dashboard.metrics import compute_metrics, compute_version_comparison

logger = logging.getLogger(__name__)


def _kpi_card_html(label: str, value: str, delta: str = "") -> str:
    """Generate HTML for a single KPI card."""
    delta_html = f'<div style="color:#888;font-size:14px">{delta}</div>' if delta else ""
    return f"""
    <div style="flex:1;min-width:180px;background:#f8f9fa;border-radius:8px;
                padding:20px;text-align:center;margin:8px;box-shadow:0 1px 3px rgba(0,0,0,0.1)">
        <div style="font-size:14px;color:#666;margin-bottom:8px">{label}</div>
        <div style="font-size:28px;font-weight:bold;color:#333">{value}</div>
        {delta_html}
    </div>
    """


def _kpi_section(metrics: Dict, comparison: Optional[Dict] = None) -> str:
    """Build KPI cards section."""
    def delta_str(key):
        if comparison and key in comparison:
            d = comparison[key]['delta']
            sign = "+" if d > 0 else ""
            return f"{sign}{d:.2f}" if isinstance(d, float) else f"{sign}{d}"
        return ""

    cards = [
        _kpi_card_html("Coverage", f"{metrics['coverage']:.1%}", delta_str('coverage')),
        _kpi_card_html("Avg Tags/Project", f"{metrics['avg_tags']:.1f}", delta_str('avg_tags')),
        _kpi_card_html("Unique Tags", f"{metrics['unique_tags']:,}", delta_str('unique_tags')),
        _kpi_card_html("Entropy", f"{metrics['entropy']:.2f}", delta_str('entropy')),
        _kpi_card_html("Total Projects", f"{metrics['total_projects']:,}"),
    ]
    return f'<div style="display:flex;flex-wrap:wrap;margin-bottom:24px">{"".join(cards)}</div>'


def _top_tags_chart(tag_freq: Dict, top_n: int = 50) -> str:
    """Create interactive top-N tags bar chart."""
    items = sorted(tag_freq.items(), key=lambda x: -x[1])[:top_n]
    if not items:
        return ""
    tags, counts = zip(*items)

    fig = go.Figure(go.Bar(x=list(counts), y=list(tags), orientation='h',
                           marker_color='#4e79a7'))
    fig.update_layout(
        title=f"Top {top_n} Tags by Frequency",
        yaxis=dict(autorange="reversed"),
        height=max(400, top_n * 20),
        margin=dict(l=200),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _tag_frequency_histogram(tag_freq: Dict) -> str:
    """Create tag frequency distribution histogram."""
    if not tag_freq:
        return ""
    counts = list(tag_freq.values())

    fig = go.Figure(go.Histogram(x=counts, nbinsx=50, marker_color='#59a14f'))
    fig.update_layout(
        title="Tag Frequency Distribution",
        xaxis_title="Frequency (# projects)",
        yaxis_title="# Tags",
        height=350,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _source_distribution_pie(source_dist: Dict) -> str:
    """Create tag source distribution pie chart."""
    if not source_dist:
        return ""
    labels = list(source_dist.keys())
    values = list(source_dist.values())

    colors = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f',
              '#edc948', '#b07aa1', '#ff9da7', '#9c755f', '#bab0ac']

    fig = go.Figure(go.Pie(labels=labels, values=values,
                           marker=dict(colors=colors[:len(labels)])))
    fig.update_layout(title="Tag Source Distribution", height=400)
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _per_project_histogram(tag_counts: list) -> str:
    """Create per-project tag count histogram."""
    if not tag_counts:
        return ""
    fig = go.Figure(go.Histogram(x=tag_counts, nbinsx=20, marker_color='#b07aa1'))
    fig.update_layout(
        title="Tags per Project Distribution",
        xaxis_title="# Tags",
        yaxis_title="# Projects",
        height=350,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _version_comparison_table(comparison: Optional[Dict]) -> str:
    """Create version comparison HTML table."""
    if not comparison:
        return ""

    rows = ""
    for key in ['coverage', 'avg_tags', 'unique_tags', 'entropy']:
        if key in comparison:
            info = comparison[key]
            delta = info['delta']
            color = "#28a745" if delta > 0 else ("#dc3545" if delta < 0 else "#666")
            sign = "+" if delta > 0 else ""
            fmt = f"{delta:.2f}" if isinstance(delta, float) else str(delta)
            rows += f"""
            <tr>
                <td style="padding:8px;border-bottom:1px solid #eee">{key}</td>
                <td style="padding:8px;border-bottom:1px solid #eee;text-align:right">
                    {info.get('previous', 'N/A')}</td>
                <td style="padding:8px;border-bottom:1px solid #eee;text-align:right">
                    {info.get('current', 'N/A')}</td>
                <td style="padding:8px;border-bottom:1px solid #eee;text-align:right;color:{color}">
                    {sign}{fmt}</td>
            </tr>
            """

    if 'new_tags' in comparison:
        rows += f"""
        <tr>
            <td style="padding:8px;border-bottom:1px solid #eee" colspan="3">New tags</td>
            <td style="padding:8px;border-bottom:1px solid #eee;text-align:right;color:#28a745">
                +{comparison['new_tags']}</td>
        </tr>
        <tr>
            <td style="padding:8px;border-bottom:1px solid #eee" colspan="3">Removed tags</td>
            <td style="padding:8px;border-bottom:1px solid #eee;text-align:right;color:#dc3545">
                -{comparison['removed_tags']}</td>
        </tr>
        """

    return f"""
    <h3>Version Comparison</h3>
    <table style="width:100%;border-collapse:collapse;margin-bottom:24px">
        <thead><tr style="background:#f1f3f5">
            <th style="padding:8px;text-align:left">Metric</th>
            <th style="padding:8px;text-align:right">Previous</th>
            <th style="padding:8px;text-align:right">Current</th>
            <th style="padding:8px;text-align:right">Delta</th>
        </tr></thead>
        <tbody>{rows}</tbody>
    </table>
    """


def _sample_projects_table(tags_csv: Path, n: int = 20) -> str:
    """Create scrollable sample projects table."""
    df = pd.read_csv(tags_csv).head(n)
    if df.empty:
        return ""

    rows = ""
    for _, row in df.iterrows():
        pid = row.get('project_id', '')
        tags = str(row.get('tags', '')).replace('|', ', ')
        sources = str(row.get('sources', '')).replace('|', ', ')
        rows += f"""
        <tr>
            <td style="padding:6px;border-bottom:1px solid #eee;font-size:12px">{pid}</td>
            <td style="padding:6px;border-bottom:1px solid #eee;font-size:12px">{tags}</td>
            <td style="padding:6px;border-bottom:1px solid #eee;font-size:12px">{sources}</td>
        </tr>
        """

    return f"""
    <h3>Sample Projects (first {n})</h3>
    <div style="max-height:400px;overflow-y:auto;border:1px solid #ddd;border-radius:4px">
        <table style="width:100%;border-collapse:collapse">
            <thead><tr style="background:#f1f3f5;position:sticky;top:0">
                <th style="padding:8px;text-align:left">Project ID</th>
                <th style="padding:8px;text-align:left">Tags</th>
                <th style="padding:8px;text-align:left">Sources</th>
            </tr></thead>
            <tbody>{rows}</tbody>
        </table>
    </div>
    """


def _ai_eval_section(evaluations: list, summary: str, version: str = "3.0") -> str:
    """Build AI evaluation HTML section."""
    if not evaluations:
        return ""

    rows = ""
    for ev in evaluations:
        pid = ev['project_id'][:12] + "..."
        text_preview = ev['text'][:80] + ("..." if len(ev['text']) > 80 else "")
        ai_eval = ev['ai_evaluation'].replace('\n', '<br>')
        rows += f"""
        <tr>
            <td style="padding:8px;border-bottom:1px solid #eee;font-size:11px;
                        vertical-align:top;white-space:nowrap">{pid}</td>
            <td style="padding:8px;border-bottom:1px solid #eee;font-size:11px;
                        vertical-align:top;color:#555">{text_preview}</td>
            <td style="padding:8px;border-bottom:1px solid #eee;font-size:11px;
                        vertical-align:top;color:#4e79a7">{ev['tags_v3']}</td>
            <td style="padding:8px;border-bottom:1px solid #eee;font-size:11px;
                        vertical-align:top;color:#e15759">{ev['tags_v2']}</td>
            <td style="padding:8px;border-bottom:1px solid #eee;font-size:11px;
                        vertical-align:top">{ai_eval}</td>
        </tr>
        """

    summary_html = summary.replace('\n', '<br>') if summary else ""

    return f"""
    <h2 style="color:#333;border-bottom:2px solid #e15759;padding-bottom:8px;margin-top:48px">
        AI Evaluation (v{version} vs v2.1)</h2>
    <p style="color:#666;font-size:13px">
        20 randomly sampled projects evaluated by DeepSeek-V3 for tag quality comparison.
    </p>

    <div style="max-height:600px;overflow-y:auto;border:1px solid #ddd;border-radius:4px;
                margin-bottom:24px">
        <table style="width:100%;border-collapse:collapse">
            <thead><tr style="background:#f1f3f5;position:sticky;top:0">
                <th style="padding:8px;text-align:left;min-width:100px">Project ID</th>
                <th style="padding:8px;text-align:left;min-width:150px">Description</th>
                <th style="padding:8px;text-align:left;min-width:120px">v{version} Tags</th>
                <th style="padding:8px;text-align:left;min-width:120px">v2.1 Tags</th>
                <th style="padding:8px;text-align:left;min-width:200px">AI Evaluation</th>
            </tr></thead>
            <tbody>{rows}</tbody>
        </table>
    </div>

    <h3>AI Summary</h3>
    <div style="background:#f8f9fa;border-left:4px solid #4e79a7;padding:16px 20px;
                border-radius:0 4px 4px 0;line-height:1.6;font-size:14px">
        {summary_html}
    </div>
    """


def generate_html_dashboard(
    tags_csv: Path,
    output_path: Path,
    config: Dict,
    previous_csv: Optional[Path] = None,
    ai_evaluations: Optional[list] = None,
    ai_summary: Optional[str] = None,
) -> Path:
    """Generate a single-file HTML dashboard with interactive charts.

    Args:
        tags_csv: Path to project_tags.csv
        output_path: Where to write the HTML file
        config: Config dict for version info
        previous_csv: Optional path to previous version's tags for comparison
        ai_evaluations: Optional list of AI evaluation dicts
        ai_summary: Optional AI summary string
    """
    logger.info("Computing metrics from %s", tags_csv)
    metrics = compute_metrics(tags_csv)
    top_n = int(config.get('topN', 50))

    comparison = None
    if previous_csv and previous_csv.exists():
        logger.info("Computing version comparison with %s", previous_csv)
        comparison = compute_version_comparison(tags_csv, previous_csv)

    version = config.get('version', 'unknown')
    ai_section = _ai_eval_section(ai_evaluations or [], ai_summary or "", version=str(version))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SEO Tagging Dashboard v{version}</title>
    <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
               max-width: 1200px; margin: 0 auto; padding: 20px; background: #fff; }}
        h1 {{ color: #333; border-bottom: 2px solid #4e79a7; padding-bottom: 10px; }}
        h2 {{ color: #333; }}
        h3 {{ color: #555; margin-top: 32px; }}
        .chart-row {{ display: flex; flex-wrap: wrap; gap: 16px; }}
        .chart-half {{ flex: 1; min-width: 500px; }}
    </style>
</head>
<body>
    <h1>SEO Tagging Dashboard &mdash; v{version}</h1>

    {_kpi_section(metrics, comparison)}

    {_version_comparison_table(comparison)}

    <h3>Top {top_n} Tags</h3>
    {_top_tags_chart(metrics['tag_frequency'], top_n)}

    <div class="chart-row">
        <div class="chart-half">
            {_tag_frequency_histogram(metrics['tag_frequency'])}
        </div>
        <div class="chart-half">
            {_source_distribution_pie(metrics['source_distribution'])}
        </div>
    </div>

    <div class="chart-row">
        <div class="chart-half">
            {_per_project_histogram(metrics['per_project_tag_counts'])}
        </div>
    </div>

    {_sample_projects_table(tags_csv)}

    {ai_section}

    <footer style="margin-top:40px;padding-top:16px;border-top:1px solid #eee;
                    color:#999;font-size:12px">
        Generated by SEO Tagging Pipeline v{version}
    </footer>
</body>
</html>
"""

    ensure_dir(output_path.parent)
    output_path.write_text(html, encoding='utf-8')
    logger.info("Dashboard written to: %s", output_path)
    return output_path


if __name__ == '__main__':
    config = load_config()
    setup_logging(config)

    version_dir = project_root() / "data" / "processed" / f"v{config['version']}"
    tags_csv = version_dir / "project_tags.csv"
    previous_csv = project_root() / "data" / "processed" / "v2.1" / "project_tags.csv"
    input_csv = project_root() / config.get('input_csv', 'data/interim/tag_dataset.csv')
    output_path = project_root() / "reports" / f"dashboard_v{config['version']}.html"

    if not tags_csv.exists():
        logger.error("Tags CSV not found: %s. Run 'make tag' first.", tags_csv)
    else:
        # Run AI evaluation if API key is available and previous version exists
        ai_evaluations, ai_summary = None, None
        if previous_csv.exists():
            try:
                from src.dashboard.ai_eval import run_ai_evaluation
                logger.info("Running AI evaluation (v%s vs v2.1)...", config['version'])
                ai_evaluations, ai_summary = run_ai_evaluation(
                    tags_csv, previous_csv, input_csv, n=20,
                    version=str(config['version']),
                )
            except ValueError as e:
                logger.warning("Skipping AI evaluation: %s", e)
            except Exception as e:
                logger.error("AI evaluation failed: %s", e)

        generate_html_dashboard(
            tags_csv, output_path, config,
            previous_csv=previous_csv,
            ai_evaluations=ai_evaluations,
            ai_summary=ai_summary,
        )
