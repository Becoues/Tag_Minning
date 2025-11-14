"""
01_build_vocab.py - 构建受控标签词表

从项目文本中提取候选短语，合并同义/变体，生成受控词表 tag_vocabulary.csv
"""
import re
import yaml
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple
import pandas as pd
import numpy as np
from tqdm import tqdm
import langid
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

import sys
from pathlib import Path
# 添加项目根目录到路径
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

from src.textnorm import normalize_text, normalize_for_lemmatization
from src.slugify import tag_to_slug
from src.utils import project_root, stable_hash, load_config, ensure_dir

try:
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except Exception:
    nlp = None
    print("警告：spaCy 未安装，英文 lemmatization 将被跳过")


def load_project_texts(csv_path: Path) -> Dict[str, str]:
    """加载项目文本（caption + prompt）"""
    df = pd.read_csv(csv_path, usecols=('project_id', 'caption', 'prompt'))
    texts = {}
    for _, row in df.iterrows():
        pid = str(row['project_id'])
        caption = str(row['caption']) if pd.notna(row['caption']) else ""
        prompt = str(row['prompt']) if pd.notna(row['prompt']) else ""
        if prompt:
            text = f"{caption}. {prompt}" if caption else prompt
        else:
            text = caption
        texts[pid] = text
    return texts


def detect_language(text: str) -> str:
    """轻量语言检测"""
    if not text.strip():
        return 'en'
    lang, _ = langid.classify(text)
    return lang


def is_english_only(text: str) -> bool:
    """检查文本是否为纯英文（ASCII 字母为主）"""
    if not text:
        return False
    # 只允许 ASCII 字母、数字、空格和连字符
    ascii_ratio = sum(1 for c in text if c.isascii() and (c.isalnum() or c in ' -')) / len(text) if text else 0
    return ascii_ratio >= 0.85  # 至少85%是ASCII字符


def is_valid_pos(pos_tag: str) -> bool:
    """检查词性标签是否有效（保留名词类和形容词）"""
    # 保留名词和形容词：NN, NNS, NNP, NNPS, CD, JJ, JJR, JJS
    valid_tags = {'NN', 'NNS', 'NNP', 'NNPS', 'CD', 'JJ', 'JJR', 'JJS'}
    return pos_tag in valid_tags


def extract_candidates(text: str, lang: str, config: Dict) -> Set[str]:
    """
    提取候选短语（保留名词和形容词，只过滤介词）
    
    返回规范化后的候选集合（仅英文）
    """
    candidates = set()
    
    # 规范化
    norm_text = normalize_for_lemmatization(text)
    if not norm_text.strip():
        return candidates
    
    # 只处理英文文本（或主要为英文的文本）
    if not is_english_only(norm_text):
        return candidates
    
    # 英文：使用 spaCy 提取 noun_chunks（仅保留名词成分）
    if lang == 'en' and nlp:
        try:
            doc = nlp(norm_text)
            
            # 提取 noun_chunks，但过滤掉介词（保留形容词）
            for chunk in doc.noun_chunks:
                # 只保留名词性成分，过滤介词（IN），保留形容词和名词
                chunk_tokens = []
                for token in chunk:
                    if token.pos_ == 'IN':  # 介词，跳过
                        continue
                    # 保留名词类和形容词
                    if token.pos_ in ['NN', 'NNS', 'NNP', 'NNPS', 'CD', 'JJ', 'JJR', 'JJS']:
                        chunk_tokens.append(token.lemma_.lower() if token.tag_.startswith('NN') or token.tag_.startswith('JJ') else token.text.lower())
                
                if chunk_tokens and all(t.isalnum() or t.replace('-', '').isalnum() for t in chunk_tokens):
                    chunk_text = ' '.join(chunk_tokens)
                    if len(chunk_text.split()) >= 1 and len(chunk_text) >= 2:
                        candidates.add(chunk_text)
            
            # 从 doc 提取名词性 n-gram（带 POS 过滤，保留形容词）
            stop_words_set = {'the', 'no', 'not', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being'}
            tokens_with_pos = [(t.lemma_.lower() if (t.tag_.startswith('NN') or t.tag_.startswith('JJ')) else t.text.lower(), t.pos_) 
                              for t in doc if t.is_alpha and t.text.lower() not in stop_words_set]
            
            max_ngram = config['max_ngram']
            for n in range(1, max_ngram + 1):
                for i in range(len(tokens_with_pos) - n + 1):
                    ngram_tokens = tokens_with_pos[i:i+n]
                    # 检查是否包含介词（跳过介词，但保留形容词）
                    if any(pos == 'IN' for _, pos in ngram_tokens):
                        continue
                    # 至少有一个名词或形容词
                    if not any(pos in ['NN', 'NNS', 'NNP', 'NNPS', 'CD', 'JJ', 'JJR', 'JJS'] 
                              for _, pos in ngram_tokens):
                        continue
                    
                    ngram_text = ' '.join([t for t, _ in ngram_tokens])
                    if len(ngram_text.strip()) >= 2 and is_english_only(ngram_text):
                        # 确保不包含停用词
                        words_in_ngram = set(ngram_text.split())
                        if not (words_in_ngram & stop_words_set):
                            candidates.add(ngram_text)
                        
        except Exception as e:
            # 如果 spaCy 失败，回退到简单提取（仅英文单词，过滤停用词）
            stop_words_set = {'the', 'no', 'not', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being'}
            tokens = [t for t in re.findall(r'\b[a-zA-Z]+\b', norm_text.lower()) 
                     if len(t) >= config['min_token_len'] and t not in stop_words_set]
            
            if tokens:
                max_ngram = min(config['max_ngram'], 3)
                for n in range(1, max_ngram + 1):
                    for i in range(len(tokens) - n + 1):
                        ngram = ' '.join(tokens[i:i+n])
                        if len(ngram.strip()) >= 2:
                            candidates.add(ngram)
    
    return candidates


def compute_document_frequency(texts: Dict[str, str], config: Dict) -> Tuple[Dict[str, int], int]:
    """计算每个候选短语的文档频次（df）"""
    df_counter = Counter()
    lang_stats = Counter()
    
    print("提取候选短语...")
    for pid, text in tqdm(texts.items(), desc="处理项目"):
        lang = detect_language(text)
        lang_stats[lang] += 1
        candidates = extract_candidates(text, lang, config)
        df_counter.update(candidates)
    
    n_projects = len(texts)
    print(f"语言分布: {dict(lang_stats)}")
    return dict(df_counter), n_projects


def filter_candidates(df_dict: Dict[str, int], n_projects: int, config: Dict) -> List[str]:
    """按 df 过滤候选短语，并确保只保留英文"""
    min_df = config['min_df']
    max_df = int(config['max_df_ratio'] * n_projects)
    
    # 定义需要过滤的词（介词、停用词）
    stop_prepositions = {'of', 'in', 'on', 'at', 'by', 'for', 'with', 'from', 'to', 'about', 'into', 'through'}
    stop_words = {'the', 'no', 'not', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being'}
    stop_all = stop_prepositions | stop_words
    
    filtered = []
    for phrase, df in df_dict.items():
        if not (min_df <= df <= max_df):
            continue
        
        # 确保是英文
        if not is_english_only(phrase):
            continue
        
        words = phrase.split()
        
        # 过滤纯停用词/介词
        if len(words) == 1 and words[0] in stop_all:
            continue
        
        # 过滤以停用词/介词开头的短语
        if words[0] in stop_all:
            continue
        
        # 过滤全部是停用词的短语
        if all(w in stop_all for w in words):
            continue
        
        filtered.append(phrase)
    
    print(f"候选数量: {len(df_dict)} → 过滤后（英文+名词/形容词，无介词）: {len(filtered)}")
    return filtered


def string_similarity(s1: str, s2: str) -> float:
    """Jaro-Winkler 相似度（简化版：归一化 Levenshtein）"""
    from Levenshtein import jaro_winkler
    return jaro_winkler(s1, s2)


def merge_string_variants(phrases: List[str], threshold: float) -> Dict[str, List[str]]:
    """
    字符串层面的变体合并（非常严格的检查，拒绝基于字母拼写的合并）
    
    规则：
    1. 单字词：必须完全相同，或>=95%相似（几乎完全相同）
    2. 多词短语：必须至少有一个完整的共同单词（不能只是字母相似）
    3. 拒绝基于字母拼写相似性的合并（如 "red" 与 "and curved"）
    """
    merged = {}
    processed = set()
    
    for phrase in tqdm(phrases, desc="字符串合并"):
        if phrase in processed:
            continue
        
        cluster = [phrase]
        processed.add(phrase)
        words_p = set(phrase.split())
        
        for other in phrases:
            if other in processed:
                continue
            
            words_o = set(other.split())
            
            # 【修复2-1】单字词：必须完全相同或几乎完全相同（>=95%）
            if len(words_p) == 1 and len(words_o) == 1:
                word_p = list(words_p)[0]
                word_o = list(words_o)[0]
                if word_p == word_o:
                    cluster.append(other)
                    processed.add(other)
                elif string_similarity(word_p, word_o) >= 0.95:
                    cluster.append(other)
                    processed.add(other)
                continue
            
            # 【修复2-2】多词短语：必须有至少一个完整的共同单词
            common_words = words_p & words_o
            if not common_words:
                # 没有共同单词，拒绝合并（避免 "red" 与 "and curved" 合并）
                continue
            
            # 长度差异检查
            len_ratio = min(len(phrase), len(other)) / max(len(phrase), len(other))
            if len_ratio < 0.6:  # 长度差异超过40%，跳过
                continue
            
            # 只有有共同单词时才检查相似度
            sim = string_similarity(phrase, other)
            if sim >= max(threshold, 0.88):  # 提高阈值
                # 额外验证：共同单词至少占较短短语的50%（确保不是巧合）
                min_words = min(len(words_p), len(words_o))
                if len(common_words) >= max(1, min_words * 0.5):
                    cluster.append(other)
                    processed.add(other)
        
        # 选择 canonical（更短优先）
        canonical = min(cluster, key=len)
        merged[canonical] = [p for p in cluster if p != canonical]
    
    return merged


def merge_semantic_variants(canonicals: List[str], model, threshold: float, df_dict: Dict[str, int] = None) -> Dict[str, List[str]]:
    """语义层面的聚类合并"""
    print(f"语义向量化 {len(canonicals)} 个短语...")
    embeddings = model.encode(canonicals, show_progress_bar=True, batch_size=64)
    
    # 归一化（用于 cosine）
    from sklearn.preprocessing import normalize
    embeddings = normalize(embeddings)
    
    # 层次聚类
    print("层次聚类...")
    n_clusters = None
    clustering = AgglomerativeClustering(
        n_clusters=n_clusters,
        distance_threshold=threshold,
        linkage='average',
        metric='cosine'
    )
    labels = clustering.fit_predict(embeddings)
    
    # 按簇合并
    clusters = defaultdict(list)
    for phrase, label in zip(canonicals, labels):
        clusters[label].append(phrase)
    
    # 生成最终合并映射
    # 【优化】选择 df 最大的作为 canonical，提高覆盖率
    merged = {}
    for cluster in clusters.values():
        if len(cluster) == 1:
            continue
        # 选择 df 最大的作为 canonical（而非最短），提高标签覆盖率
        if df_dict:
            canonical = max(cluster, key=lambda x: df_dict.get(x, 0))
        else:
            canonical = min(cluster, key=len)
        merged[canonical] = [p for p in cluster if p != canonical]
    
    print(f"语义合并: {len(clusters)} 簇 → {len(merged)} 个合并组")
    return merged


def build_vocabulary(config: Dict) -> pd.DataFrame:
    """主流程：构建词表"""
    data_dir = project_root() / "data"
    input_path = data_dir / "interim" / "project_case.csv"
    # 输出到版本化目录
    version_dir = data_dir / "processed" / f"v{config['version']}"
    output_path = version_dir / "tag_vocabulary.csv"
    
    ensure_dir(output_path.parent)
    
    print("加载项目文本...")
    texts = load_project_texts(input_path)
    print(f"项目数: {len(texts)}")
    
    # 1. 提取候选并统计 df
    df_dict, n_projects = compute_document_frequency(texts, config)
    
    # 2. 过滤候选
    candidates = filter_candidates(df_dict, n_projects, config)
    
    # 3. 字符串层面合并
    string_merged = merge_string_variants(candidates, config['string_sim_threshold'])
    
    # 4. 语义层面合并
    print("加载多语向量模型...")
    model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
    canonicals_after_string = list(string_merged.keys())
    semantic_merged = merge_semantic_variants(canonicals_after_string, model, config['semantic_cos_threshold'], df_dict)
    
    # 5. 合并两层结果
    final_canonicals = set()
    variant_map = {}
    
    for canonical, variants in string_merged.items():
        # 检查是否被语义合并
        merged_to = None
        for sem_can, sem_vars in semantic_merged.items():
            if canonical in [sem_can] + sem_vars:
                merged_to = sem_can
                break
        
        if merged_to:
            if merged_to not in final_canonicals:
                final_canonicals.add(merged_to)
                variant_map[merged_to] = []
            variant_map[merged_to].extend(variants)
        else:
            final_canonicals.add(canonical)
            variant_map[canonical] = variants
    
    # 6. 计算最终 df 和 score
    final_df_dict = {}
    for canonical in final_canonicals:
        all_forms = [canonical] + variant_map.get(canonical, [])
        df_sum = sum(df_dict.get(f, 0) for f in all_forms)
        final_df_dict[canonical] = df_sum
    
    # 7. 生成输出表（最终英文过滤 + 清理错误变体）
    rows = []
    for canonical in sorted(final_canonicals, key=lambda x: -final_df_dict.get(x, 0)):
        # 最终英文检查
        if not is_english_only(canonical):
            continue
        
        # 过滤变体：确保变体与 canonical 有语义相关性（有共同单词或非常相似）
        raw_variants = variant_map.get(canonical, [])
        filtered_variants = []
        canonical_words = set(canonical.split())
        
        for v in raw_variants:
            if not is_english_only(v):
                continue
            v_words = set(v.split())
            # 变体必须满足以下条件之一：
            # 1. 与 canonical 有共同单词
            # 2. 单字词且与 canonical 完全相同或>=90%相似
            # 3. 是 canonical 的子串或超串（但不只是字母拼写相似）
            if canonical_words & v_words:  # 有共同单词
                filtered_variants.append(v)
            elif len(canonical_words) == 1 and len(v_words) == 1:
                # 单字词：必须>=90%相似
                if string_similarity(canonical, v) >= 0.90:
                    filtered_variants.append(v)
            elif canonical in v or v in canonical:
                # 子串/超串关系（如 "red" 和 "red color"）
                filtered_variants.append(v)
        
        tag_id = stable_hash(canonical)
        tag_slug = tag_to_slug(canonical)
        variants = ';'.join(filtered_variants)
        df = final_df_dict.get(canonical, 0)
        score = df / n_projects  # 简单归一化，可按需调整
        
        rows.append({
            'tag_id': tag_id,
            'tag': canonical,
            'tag_slug': tag_slug,
            'df': df,
            'score': score,
            'parent_tag_id': '',  # 后续可补充层级
            'variants': variants,
            'status': 'active',
            'version': config['version'],
            'updated_at': pd.Timestamp.now().isoformat()
        })
    
    vocab_df = pd.DataFrame(rows)
    
    # 8. 如果规模过大，提高 min_df 重新过滤（简化版：仅提示）
    if len(vocab_df) > config['target_vocab_size']:
        print(f"警告：词表规模 {len(vocab_df)} > 目标 {config['target_vocab_size']}")
        print("建议提高 min_df 或收紧合并阈值")
    
    # 9. 输出
    vocab_df.to_csv(output_path, index=False)
    print(f"词表已输出: {output_path}")
    print(f"词表规模: {len(vocab_df)}")
    
    return vocab_df


if __name__ == '__main__':
    config = load_config()
    vocab_df = build_vocabulary(config)

