"""
llm_tag.py - 使用 DeepSeek-V3 进行 LLM 打标

输入：project_case.csv（caption + prompt）
输出：LLM 生成的标签（JSON）和可视化统计make external-tag
"""
import os
import json
import time
import requests
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager, rcParams
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import sys
from pathlib import Path

# 添加项目根目录到路径
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import project_root, ensure_dir

# 设置中文字体
PREFERRED_FONTS = ["PingFang SC", "Noto Sans CJK SC", "Noto Sans CJK", "SimHei", "Arial Unicode MS", "Songti SC", "STHeiti"]
existing = set(f.name for f in font_manager.fontManager.ttflist)
for name in PREFERRED_FONTS:
    if name in existing:
        rcParams["font.sans-serif"] = [name]
        rcParams["font.family"] = "sans-serif"
        break
rcParams["axes.unicode_minus"] = False

# API 配置
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL_NAME = "deepseek-ai/DeepSeek-V3"

# 从环境变量获取 token（或使用配置文件）
API_TOKEN = os.getenv("SILICONFLOW_API_TOKEN", "")


def build_batch_prompt(projects: List[Dict]) -> Tuple[str, str]:
    """构建批量处理的 LLM prompt，一次处理多个项目"""
    system_prompt = """你是一个专业的SEO标签生成助手。请为给定的多个3D模型项目批量生成SEO友好的英文标签。

要求：
1. 每个项目的标签应该是英文单词或短语（2-3个词）
2. 每个项目需要生成5-8个标签
3. 标签应该描述项目的关键特征：材质、颜色、风格、类型、用途等，不需要出现3d_model等字样
4. 标签应该对SEO友好，用户可能搜索这些词
5. 返回JSON格式，包含一个 "results" 数组，每个元素对应一个项目，格式如下：
   {
     "results": [
       {
         "project_id": "项目ID",
         "tags": ["tag1", "tag2", "tag3", ...]
       },
       ...
     ]
   }

示例输出：
{
  "results": [
    {
      "project_id": "project_1",
      "tags": ["sports car", "luxury vehicle", "silver metallic", "realistic", "automotive"]
    },
    {
      "project_id": "project_2",
      "tags": ["handbag", "mermaid design", "blue leather", "ornate", "fashion accessory"]
    }
  ]
}

现在为以下项目批量生成标签："""

    # 构建用户prompt，列出所有项目
    project_list = []
    for i, proj in enumerate(projects, 1):
        project_id = proj.get('project_id', f'project_{i}')
        caption = str(proj.get('caption', ''))
        prompt = str(proj.get('prompt', ''))
        
        combined_text = caption
        if prompt and prompt.strip() and prompt != 'nan':
            combined_text = f"{caption}\n{prompt}"
        
        project_list.append(f"项目 {i} (ID: {project_id}):\n{combined_text}")
    
    user_prompt = "\n\n---\n\n".join(project_list) + "\n\n请为以上所有项目返回JSON格式的标签列表。"
    
    return system_prompt, user_prompt


def verify_api() -> bool:
    """验证 API 是否可用"""
    if not API_TOKEN:
        print("❌ 错误：未设置 API token")
        print("   请设置环境变量: export SILICONFLOW_API_TOKEN='your_token_here'")
        return False
    
    print("🔍 验证 API 连接...")
    
    # 使用简单的测试 prompt
    test_system_prompt = "你是一个测试助手。"
    test_user_prompt = "请回复 'OK' 表示API正常工作。"
    
    headers = {
        "Authorization": f"Bearer {API_TOKEN}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": test_system_prompt},
            {"role": "user", "content": test_user_prompt}
        ],
        "temperature": 0.3,
        "max_tokens": 50  # 只需要简短回复
    }
    
    try:
        print(f"   测试模型: {MODEL_NAME}")
        print(f"   API 地址: {API_URL}")
        
        response = requests.post(
            API_URL,
            headers=headers,
            json=data,
            timeout=(10, 30)  # 较短的超时用于测试
        )
        
        # 检查 HTTP 状态码
        if response.status_code == 401:
            print("❌ API token 无效或已过期")
            print("   请检查 SILICONFLOW_API_TOKEN 是否正确")
            return False
        elif response.status_code == 403:
            print("❌ API 访问被拒绝")
            print("   请检查账户权限或配额")
            return False
        elif response.status_code == 429:
            print("⚠️  API 请求频率过高（限流）")
            print("   请稍后再试")
            return False
        elif response.status_code != 200:
            print(f"❌ API 返回错误状态码: {response.status_code}")
            try:
                error_info = response.json()
                print(f"   错误信息: {error_info}")
            except:
                print(f"   响应内容: {response.text[:200]}")
            return False
        
        # 检查响应格式
        result = response.json()
        if "choices" not in result or len(result["choices"]) == 0:
            print("❌ API 响应格式异常")
            print(f"   响应内容: {result}")
            return False
        
        content = result["choices"][0]["message"]["content"]
        print(f"✅ API 验证成功！")
        print(f"   模型响应: {content[:100]}")
        return True
        
    except requests.exceptions.Timeout:
        print("❌ API 连接超时")
        print("   请检查网络连接或稍后再试")
        return False
        
    except requests.exceptions.ConnectionError as e:
        print(f"❌ 无法连接到 API 服务器")
        print(f"   错误: {str(e)[:100]}")
        print("   请检查网络连接和 API 地址是否正确")
        return False
        
    except requests.exceptions.RequestException as e:
        print(f"❌ API 请求失败")
        print(f"   错误: {str(e)[:100]}")
        return False
        
    except Exception as e:
        print(f"❌ 验证过程出错")
        print(f"   错误: {str(e)[:100]}")
        return False


def call_llm_api(system_prompt: str, user_prompt: str, max_retries: int = 5) -> Optional[Dict]:
    """调用 LLM API（增强超时和重试机制）"""
    if not API_TOKEN:
        raise ValueError("请设置环境变量 SILICONFLOW_API_TOKEN")
    
    headers = {
        "Authorization": f"Bearer {API_TOKEN}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.3,  # 降低随机性，保证一致性
        "max_tokens": 2000  # 批量处理需要更多tokens（10个项目需要更多输出）
    }
    
    # 创建会话以复用连接
    session = requests.Session()
    session.headers.update(headers)
    
    for attempt in range(max_retries):
        try:
            # 增加超时时间：连接超时10秒，读取超时60秒
            response = session.post(
                API_URL, 
                json=data, 
                timeout=(10, 60),  # (connect_timeout, read_timeout)
                stream=False  # 禁用流式响应
            )
            response.raise_for_status()
            
            result = response.json()
            
            # 提取回复内容
            if "choices" in result and len(result["choices"]) > 0:
                content = result["choices"][0]["message"]["content"]
                
                # 尝试解析 JSON
                try:
                    # 如果返回的内容包含代码块，提取JSON部分
                    if "```json" in content:
                        json_start = content.find("```json") + 7
                        json_end = content.find("```", json_start)
                        content = content[json_start:json_end].strip()
                    elif "```" in content:
                        json_start = content.find("```") + 3
                        json_end = content.find("```", json_start)
                        content = content[json_start:json_end].strip()
                    
                    parsed = json.loads(content)
                    return parsed
                except json.JSONDecodeError:
                    # 如果解析失败，尝试提取 tags 字段
                    import re
                    tags_match = re.search(r'"tags"\s*:\s*\[(.*?)\]', content, re.DOTALL)
                    if tags_match:
                        tags_str = tags_match.group(1)
                        tags = [t.strip().strip('"').strip("'") for t in tags_str.split(",")]
                        return {"tags": tags}
                    else:
                        print(f"警告：无法解析JSON，原始内容: {content[:200]}")
                        return None
            else:
                print(f"警告：API返回格式异常: {result}")
                return None
                
        except requests.exceptions.Timeout as e:
            if attempt < max_retries - 1:
                wait_time = min(2 ** attempt, 10)  # 指数退避，最多10秒
                print(f"API调用超时，{wait_time}秒后重试 (尝试 {attempt+1}/{max_retries})...")
                time.sleep(wait_time)
            else:
                print(f"API调用超时，已重试{max_retries}次: {e}")
                return None
                
        except requests.exceptions.ConnectionError as e:
            if attempt < max_retries - 1:
                wait_time = min(2 ** attempt, 10)
                print(f"连接错误，{wait_time}秒后重试 (尝试 {attempt+1}/{max_retries})...")
                time.sleep(wait_time)
            else:
                print(f"连接错误，已重试{max_retries}次: {e}")
                return None
                
        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                wait_time = min(2 ** attempt, 10)
                print(f"API调用失败，{wait_time}秒后重试 (尝试 {attempt+1}/{max_retries})... ({str(e)[:100]})")
                time.sleep(wait_time)
            else:
                print(f"API调用失败，已重试{max_retries}次: {e}")
                return None
                
        except Exception as e:
            print(f"处理响应时出错: {e}")
            if attempt < max_retries - 1:
                time.sleep(1)
            else:
                return None
    
    return None


def tag_batch_projects(batch_data: List[tuple]) -> List[Dict]:
    """批量项目的打标任务（一次处理多个项目）"""
    results = []
    
    # 准备批量数据
    projects = []
    for idx, row in batch_data:
        project_id = row.get('project_id', f'project_{idx}')
        caption = str(row.get('caption', ''))
        prompt = str(row.get('prompt', ''))
        
        # 跳过空caption
        if not caption or caption == 'nan':
            results.append({
                'project_id': project_id,
                'tags': '',
                'tags_json': '{}',
                'tag_count': 0,
                'status': 'skipped'
            })
        else:
            projects.append({
                'project_id': project_id,
                'caption': caption,
                'prompt': prompt,
                'idx': idx,
                'row': row
            })
    
    if not projects:
        return results
    
    # 构建批量prompt并调用API
    system_prompt, user_prompt = build_batch_prompt(projects)
    llm_result = call_llm_api(system_prompt, user_prompt)
    
    # 解析批量结果
    if llm_result and 'results' in llm_result:
        # 创建project_id到结果的映射
        result_map = {}
        for item in llm_result['results']:
            pid = item.get('project_id', '')
            tags = item.get('tags', [])
            
            # 确保标签数量在5-8之间
            if len(tags) > 8:
                tags = tags[:8]
            
            result_map[pid] = tags
        
        # 为每个项目创建结果
        for proj in projects:
            project_id = proj['project_id']
            tags = result_map.get(project_id, [])
            
            if tags:
                tags_str = '|'.join(tags)
                tags_json = json.dumps({'tags': tags}, ensure_ascii=False)
                results.append({
                    'project_id': project_id,
                    'tags': tags_str,
                    'tags_json': tags_json,
                    'tag_count': len(tags),
                    'status': 'success'
                })
            else:
                results.append({
                    'project_id': project_id,
                    'tags': '',
                    'tags_json': '{}',
                    'tag_count': 0,
                    'status': 'failed'
                })
    else:
        # 如果批量处理失败，标记为失败
        for proj in projects:
            results.append({
                'project_id': proj['project_id'],
                'tags': '',
                'tags_json': '{}',
                'tag_count': 0,
                'status': 'failed'
            })
    
    return results


def tag_projects(df: pd.DataFrame, max_projects: int = 500, 
                 batch_size: int = 10, max_workers: int = 3, batch_delay: float = 0.5) -> pd.DataFrame:
    """
    对项目进行 LLM 打标（批量处理，一次处理多个项目）
    
    Args:
        df: 项目数据框
        max_projects: 最大处理数量（默认500）
        batch_size: 每批处理的项目数（默认10，一次传给模型的个数）
        max_workers: 并发批次数量（默认3，同时处理3个批次）
        batch_delay: 每批次之间的延迟（秒）
    """
    results = []
    
    # 只处理前 max_projects 个
    df_subset = df.head(max_projects).copy()
    
    print(f"开始对 {len(df_subset)} 个项目进行 LLM 打标...")
    print(f"使用模型: {MODEL_NAME}")
    print(f"批量大小: {batch_size} 个项目/批")
    print(f"并发批次: {max_workers} 批")
    print(f"预计API调用次数: {len(df_subset) // batch_size + (1 if len(df_subset) % batch_size else 0)} 次")
    
    # 准备数据：将项目分组为批次
    project_data = [(idx, row) for idx, row in df_subset.iterrows()]
    
    # 分批处理
    batches = []
    for i in range(0, len(project_data), batch_size):
        batches.append(project_data[i:i+batch_size])
    
    print(f"总批次数: {len(batches)}")
    
    # 使用线程池并发处理批次
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有批次任务
        future_to_batch = {
            executor.submit(tag_batch_projects, batch): batch_idx 
            for batch_idx, batch in enumerate(batches)
        }
        
        # 使用 tqdm 显示进度
        with tqdm(total=len(df_subset), desc="打标进度") as pbar:
            for future in as_completed(future_to_batch):
                try:
                    batch_results = future.result()
                    results.extend(batch_results)
                    pbar.update(len(batch_results))
                    
                    # 批次延迟
                    time.sleep(batch_delay)
                except Exception as e:
                    batch_idx = future_to_batch[future]
                    print(f"\n处理批次 {batch_idx} 时出错: {e}")
                    # 为失败批次创建空结果
                    batch = batches[batch_idx]
                    for idx, row in batch:
                        project_id = row.get('project_id', f'project_{idx}')
                        results.append({
                            'project_id': project_id,
                            'tags': '',
                            'tags_json': '{}',
                            'tag_count': 0,
                            'status': 'error'
                        })
                    pbar.update(len(batch))
    
    # 转换为DataFrame并按project_id排序（尽量保持与原数据顺序一致）
    results_df = pd.DataFrame(results)
    # 如果原数据有project_id，按project_id排序；否则保持现有顺序
    if 'project_id' in df_subset.columns:
        # 创建一个映射来保持原始顺序
        original_order = {pid: i for i, pid in enumerate(df_subset['project_id'])}
        results_df['_order'] = results_df['project_id'].map(original_order).fillna(999999)
        results_df = results_df.sort_values('_order').drop('_order', axis=1)
    
    return results_df


def analyze_tags(project_tags_df: pd.DataFrame) -> pd.DataFrame:
    """分析标签统计"""
    all_tags = []
    
    for _, row in project_tags_df.iterrows():
        status = str(row.get('status', ''))
        tags_str = str(row.get('tags', ''))
        if status == 'success' and tags_str and tags_str != 'nan':
            tags = tags_str.split('|')
            all_tags.extend([t.strip() for t in tags if t.strip()])
    
    # 统计标签出现次数
    tag_counter = Counter(all_tags)
    
    # 转换为DataFrame
    tag_counts = pd.DataFrame([
        {'tag': tag, 'project_count': count}
        for tag, count in tag_counter.most_common()
    ])
    
    return tag_counts


def plot_topN(counts_df: pd.DataFrame, topN: int, output_path: Path):
    """绘制 Top-N 标签的柱状图"""
    top = counts_df.head(topN).copy()
    top['tag_display'] = top['tag'].apply(lambda x: x[:40] + '...' if len(x) > 40 else x)
    
    plt.figure(figsize=(12, max(8, topN * 0.3)))
    sns.barplot(data=top, x='project_count', y='tag_display', color='#4C78A8')
    plt.xlabel('项目数', fontsize=12)
    plt.ylabel('标签', fontsize=12)
    plt.title(f'Top {topN} LLM标签（按项目数）', fontsize=14, fontweight='bold')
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
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=bucket_counts.index, y=bucket_counts.values, color='#4C78A8')
    plt.xlabel('项目数量区间', fontsize=12)
    plt.ylabel('标签数', fontsize=12)
    plt.title('LLM标签分布（按项目数量区间）', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"分布图已保存: {output_path}")


def main():
    """主流程"""
    # 路径配置
    data_dir = project_root() / "data"
    input_path = data_dir / "interim" / "project_case.csv"
    output_dir = data_dir / "processed" / "llm_tags"
    ensure_dir(output_dir)
    
    figures_dir = project_root() / "reports" / "figures"
    ensure_dir(figures_dir)
    
    # 验证 API 是否可用
    if not verify_api():
        print("\n❌ API 验证失败，请修复上述问题后重试")
        return
    
    print()  # 空行分隔
    
    # 1. 加载数据
    print("加载项目数据...")
    df = pd.read_csv(input_path)
    print(f"总项目数: {len(df)}")
    
    # 2. LLM 打标（前500个，每批10个项目）
    # max_projects: 处理数量（默认500）
    # batch_size: 每批项目数（默认10，一次传给模型的项目数）
    # max_workers: 并发批次数量（默认3，同时处理3个批次）
    # batch_delay: 每批次延迟（秒，用于避免限流）
    project_tags_df = tag_projects(
        df, 
        max_projects=500, 
        batch_size=10, 
        max_workers=3, 
        batch_delay=0.5
    )
    
    # 3. 加载 NLP 打标结果用于对比
    print("\n加载 NLP 打标结果用于对比...")
    nlp_tags_path = data_dir / "processed" / "v1.4" / "project_tags.csv"
    if nlp_tags_path.exists():
        nlp_tags_df = pd.read_csv(nlp_tags_path)
        print(f"加载了 {len(nlp_tags_df)} 个项目的 NLP 标签")
        
        # 创建 project_id 到 NLP 标签的映射
        nlp_tag_map = {}
        for _, row in nlp_tags_df.iterrows():
            pid = str(row.get('project_id', ''))
            tags = str(row.get('tags', ''))
            sources = str(row.get('sources', ''))
            confidences = str(row.get('confidences', ''))
            version = str(row.get('version', ''))
            
            # 组合 NLP 标签信息
            nlp_tag_map[pid] = {
                'nlp_tags': tags,
                'nlp_sources': sources,
                'nlp_confidences': confidences,
                'nlp_version': version
            }
        
        # 合并到 LLM 结果中
        project_tags_df['nlp_tags'] = project_tags_df['project_id'].map(
            lambda x: nlp_tag_map.get(str(x), {}).get('nlp_tags', '')
        )
        project_tags_df['nlp_sources'] = project_tags_df['project_id'].map(
            lambda x: nlp_tag_map.get(str(x), {}).get('nlp_sources', '')
        )
        project_tags_df['nlp_confidences'] = project_tags_df['project_id'].map(
            lambda x: nlp_tag_map.get(str(x), {}).get('nlp_confidences', '')
        )
        project_tags_df['nlp_version'] = project_tags_df['project_id'].map(
            lambda x: nlp_tag_map.get(str(x), {}).get('nlp_version', '')
        )
        
        # 统计匹配情况
        matched = project_tags_df['nlp_tags'].notna() & (project_tags_df['nlp_tags'] != '')
        print(f"匹配到 NLP 标签的项目数: {matched.sum()} / {len(project_tags_df)}")
    else:
        print(f"⚠️  未找到 NLP 打标文件: {nlp_tags_path}")
        print("   将只保存 LLM 标签，不包含对比列")
        project_tags_df['nlp_tags'] = ''
        project_tags_df['nlp_sources'] = ''
        project_tags_df['nlp_confidences'] = ''
        project_tags_df['nlp_version'] = ''
    
    # 4. 保存打标结果（包含 NLP 对比列）
    output_path = output_dir / "project_tags_llm.csv"
    
    # 调整列顺序，让对比列更明显
    columns_order = [
        'project_id',
        'tags',  # LLM 标签
        'tag_count',
        'status',
        'nlp_tags',  # NLP 标签（用于对比）
        'nlp_sources',
        'nlp_confidences',
        'nlp_version',
        'tags_json'  # JSON 放到最后
    ]
    # 确保所有列都存在
    existing_columns = [col for col in columns_order if col in project_tags_df.columns]
    project_tags_df = project_tags_df[existing_columns]
    
    project_tags_df.to_csv(output_path, index=False)
    print(f"\n打标结果已保存: {output_path}")
    print(f"   包含列: {', '.join(existing_columns)}")
    
    # 5. 统计分析
    print("\n统计分析...")
    tag_counts_df = analyze_tags(project_tags_df)
    
    # 保存标签统计
    tag_counts_path = output_dir / "tag_project_counts_llm.csv"
    tag_counts_df.to_csv(tag_counts_path, index=False)
    print(f"标签统计已保存: {tag_counts_path}")
    
    # 打印基本统计
    print(f"\n=== LLM打标统计 ===")
    print(f"总项目数: {len(project_tags_df)}")
    print(f"成功打标: {len(project_tags_df[project_tags_df['status'] == 'success'])}")
    print(f"失败/跳过: {len(project_tags_df[project_tags_df['status'] != 'success'])}")
    print(f"平均标签数: {project_tags_df[project_tags_df['tag_count'] > 0]['tag_count'].mean():.2f}")
    print(f"唯一标签数: {len(tag_counts_df)}")
    print(f"Top 10 标签:")
    print(tag_counts_df.head(10).to_string(index=False))
    
    # 6. 可视化
    print("\n生成可视化...")
    
    # Top-N 图
    topN_path = figures_dir / "llm_tag_project_counts_topN.png"
    plot_topN(tag_counts_df, topN=50, output_path=topN_path)
    
    # 分布图
    bins = [1, 2, 5, 10, 20, 50, 100, 100000]
    hist_path = figures_dir / "llm_tag_project_counts_hist.png"
    plot_distribution(tag_counts_df, bins=bins, output_path=hist_path)
    
    print("\n完成！")


def test_api():
    """独立的 API 测试函数"""
    if verify_api():
        print("\n✅ API 测试通过，可以开始打标")
        return 0
    else:
        print("\n❌ API 测试失败，请修复问题后重试")
        return 1


if __name__ == "__main__":
    import sys
    
    # 如果使用 --test 参数，只进行 API 测试
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        sys.exit(test_api())
    
    # 否则执行完整流程
    main()

