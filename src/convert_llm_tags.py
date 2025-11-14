"""
convert_llm_tags.py - 转换 LLM 打标结果为易读格式

将 project_tags_llm.csv 转换为三列表格：
- project_id
- llm_tags (JSON格式)
- nlp_tags (JSON格式)
"""
import pandas as pd
from pathlib import Path
import sys

# 添加项目根目录到路径
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import project_root, ensure_dir


def convert_llm_tags():
    """转换 LLM 打标结果为易读格式"""
    data_dir = project_root() / "data"
    input_path = data_dir / "processed" / "llm_tags" / "project_tags_llm.csv"
    output_path = data_dir / "processed" / "llm_tags" / "project_tags_llm_readable.csv"
    
    if not input_path.exists():
        print(f"❌ 未找到输入文件: {input_path}")
        return
    
    print(f"读取文件: {input_path}")
    df = pd.read_csv(input_path)
    print(f"总项目数: {len(df)}")
    
    import json
    
    # 构建输出DataFrame
    def format_llm_tags(row):
        """格式化 LLM 标签为 JSON"""
        # 优先使用 tags_json
        if 'tags_json' in df.columns and pd.notna(row.get('tags_json')) and str(row.get('tags_json')).strip() != '':
            json_str = str(row['tags_json'])
            try:
                # 尝试解析并格式化 JSON
                parsed = json.loads(json_str)
                return json.dumps(parsed, ensure_ascii=False, indent=2)
            except:
                # 如果解析失败，返回原字符串
                return json_str
        # 如果没有 tags_json，从 tags 构建
        elif 'tags' in df.columns and pd.notna(row.get('tags')) and str(row.get('tags')).strip() != '':
            tags_str = str(row['tags'])
            if tags_str and tags_str != 'nan':
                tags_list = [t.strip() for t in tags_str.split('|') if t.strip()]
                return json.dumps({'tags': tags_list}, ensure_ascii=False, indent=2)
        
        return '{}'
    
    def format_nlp_tags(row):
        """格式化 NLP 标签为 JSON"""
        nlp_tags = row.get('nlp_tags', '')
        if pd.isna(nlp_tags) or str(nlp_tags).strip() == '' or str(nlp_tags) == 'nan':
            return '{}'
        
        tags_str = str(nlp_tags)
        if tags_str and tags_str != 'nan':
            # 分割标签并构建 JSON
            tags_list = [t.strip() for t in tags_str.split('|') if t.strip()]
            if tags_list:
                return json.dumps({'tags': tags_list}, ensure_ascii=False, indent=2)
        
        return '{}'
    
    output_df = pd.DataFrame({
        'project_id': df['project_id'],
        'llm_tags': df.apply(format_llm_tags, axis=1),
        'nlp_tags': df.apply(format_nlp_tags, axis=1)
    })
    
    # 保存结果
    output_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"\n✅ 转换完成！")
    print(f"输出文件: {output_path}")
    print(f"\n输出格式:")
    print(f"  - 列1: project_id")
    print(f"  - 列2: llm_tags (JSON格式)")
    print(f"  - 列3: nlp_tags (JSON格式)")
    
    # 显示前几行示例
    print(f"\n前 3 行示例:")
    print("=" * 80)
    for idx, row in output_df.head(3).iterrows():
        print(f"\n项目 {idx + 1}:")
        print(f"  project_id: {row['project_id']}")
        print(f"  llm_tags: {row['llm_tags'][:200]}..." if len(row['llm_tags']) > 200 else f"  llm_tags: {row['llm_tags']}")
        print(f"  nlp_tags: {row['nlp_tags']}")
        print("-" * 80)


if __name__ == "__main__":
    convert_llm_tags()

