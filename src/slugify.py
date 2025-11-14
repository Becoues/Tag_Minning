"""Slug 生成工具（kebab-case, ASCII）"""
import re
import unicodedata


def slugify(text: str) -> str:
    """
    将文本转为 SEO slug（kebab-case, ASCII）
    
    示例：
        "rear spoiler" → "rear-spoiler"
        "4k ultra-hd" → "4k-ultra-hd"
        "3D Model" → "3d-model"
    
    Args:
        text: 原始文本
    
    Returns:
        kebab-case slug
    """
    if not text:
        return ""
    
    # 转为小写
    text = text.lower().strip()
    
    # Unicode 规范化（去重音等）
    text = unicodedata.normalize('NFKD', text)
    
    # 替换空白为连字符
    text = re.sub(r'\s+', '-', text)
    
    # 只保留字母、数字、连字符
    text = re.sub(r'[^\w-]', '', text)
    
    # 合并连续连字符
    text = re.sub(r'-+', '-', text)
    
    # 去掉首尾连字符
    text = text.strip('-')
    
    return text


def tag_to_slug(tag: str) -> str:
    """专用于 tag 的 slug 生成（可扩展特殊规则）"""
    return slugify(tag)

