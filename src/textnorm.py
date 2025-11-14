"""文本规范化工具"""
import re
from typing import Optional


def normalize_text(text: str, 
                   lowercase: bool = True,
                   strip_punct: bool = False,
                   keep_digits: bool = True) -> str:
    """
    基础文本规范化
    
    Args:
        text: 原始文本
        lowercase: 是否转为小写
        strip_punct: 是否移除标点（默认仅规范）
        keep_digits: 是否保留数字
    
    Returns:
        规范化后的文本
    """
    if not text:
        return ""
    
    text = str(text).strip()
    
    if lowercase:
        text = text.lower()
    
    # 统一连字符和空格
    text = re.sub(r'[-–—]', '-', text)
    text = re.sub(r'\s+', ' ', text)
    
    if strip_punct:
        # 仅保留字母、数字、连字符、空格
        if keep_digits:
            text = re.sub(r'[^\w\s-]', '', text)
        else:
            text = re.sub(r'[^\w\s-]', '', text)
            text = re.sub(r'\d', '', text)
    
    return text.strip()


def normalize_for_lemmatization(text: str) -> str:
    """为 lemmatization 准备的规范化（保留词边界）"""
    text = normalize_text(text, lowercase=True, strip_punct=False, keep_digits=True)
    # 确保单词边界清晰
    text = re.sub(r'([\w])([^\w\s])', r'\1 \2', text)
    text = re.sub(r'([^\w\s])([\w])', r'\1 \2', text)
    return text

