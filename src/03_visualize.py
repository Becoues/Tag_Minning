"""
03_visualize.py - 标签分布可视化

输入：tag_project_counts.csv
输出：两张图 + 一个表（CSV）
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager, rcParams

import sys
from pathlib import Path
from typing import Dict

# 添加项目根目录到路径
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

# 设置中文字体
PREFERRED_FONTS = ["PingFang SC", "Noto Sans CJK SC", "Noto Sans CJK", "SimHei", "Arial Unicode MS", "Songti SC", "STHeiti"]
existing = set(f.name for f in font_manager.fontManager.ttflist)
for name in PREFERRED_FONTS:
    if name in existing:
        rcParams["font.sans-serif"] = [name]
        rcParams["font.family"] = "sans-serif"
        break
rcParams["axes.unicode_minus"] = False

from src.utils import project_root, load_config, ensure_dir


def plot_topN(counts_df: pd.DataFrame, topN: int, output_path: Path):
    """绘制 Top-N 标签的柱状图"""
    top = counts_df.head(topN).copy()
    top['tag_display'] = top['tag_slug'].apply(lambda x: x[:30] + '...' if len(x) > 30 else x)
    
    plt.figure(figsize=(10, max(8, topN * 0.3)))
    sns.barplot(data=top, x='project_count', y='tag_display', color='#4C78A8')
    plt.xlabel('项目数')
    plt.ylabel('标签 (slug)')
    plt.title(f'Top {topN} 标签（按项目数）')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"图表已保存: {output_path}")


def plot_distribution(counts_df: pd.DataFrame, bins: list, output_path: Path):
    """绘制标签分布直方图（按项目数量区间）"""
    def bucketize(count: int) -> str:
        for i in range(len(bins) - 1):
            if bins[i] <= count < bins[i + 1]:
                if bins[i] == 1:
                    return f"{bins[i]}"
                else:
                    return f"{bins[i]}-{bins[i+1]-1}"
        return f"{bins[-1]}+"
    
    counts_df['bucket'] = counts_df['project_count'].apply(bucketize)
    bucket_counts = counts_df['bucket'].value_counts()
    
    # 按区间顺序排序
    bucket_order = []
    for i in range(len(bins) - 1):
        if bins[i] == 1:
            bucket_order.append(f"{bins[i]}")
        else:
            bucket_order.append(f"{bins[i]}-{bins[i+1]-1}")
    bucket_order.append(f"{bins[-1]}+")
    
    bucket_counts = bucket_counts.reindex([b for b in bucket_order if b in bucket_counts.index])
    
    plt.figure(figsize=(8, 5))
    sns.barplot(x=bucket_counts.index, y=bucket_counts.values, color='#4C78A8')
    plt.xlabel('项目数量区间')
    plt.ylabel('标签数')
    plt.title('标签分布（按项目数量区间）')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"分布图已保存: {output_path}")


def visualize(config: Dict):
    """主流程：生成可视化"""
    data_dir = project_root() / "data"
    version_dir = data_dir / "processed" / f"v{config['version']}"
    counts_path = version_dir / "tag_project_counts.csv"
    figures_dir = project_root() / "reports" / "figures"
    
    ensure_dir(figures_dir)
    
    # 加载数据
    counts_df = pd.read_csv(counts_path)
    print(f"加载标签统计: {len(counts_df)} 个标签")
    
    # 生成 Top-N 图
    topN = config['topN']
    topN_path = figures_dir / "tag_project_counts_topN.png"
    plot_topN(counts_df, topN, topN_path)
    
    # 生成分布图
    bins = config['hist_bins']
    hist_path = figures_dir / "tag_project_counts_hist.png"
    plot_distribution(counts_df, bins, hist_path)
    
    print("可视化完成")


if __name__ == '__main__':
    from src.utils import load_config
    config = load_config()
    visualize(config)

