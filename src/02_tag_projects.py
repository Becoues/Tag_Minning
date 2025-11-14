"""
02_tag_projects.py - 基于词表对项目进行打标

输入：项目文本 + tag_vocabulary.csv
输出：project_tags.csv, tag_project_counts.csv
"""
import os
# 设置环境变量避免多线程冲突导致的段错误
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import re
from pathlib import Path
from typing import Dict, List, Set, Tuple
import pandas as pd
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import faiss

import sys
from pathlib import Path
# 添加项目根目录到路径
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

from src.textnorm import normalize_text, normalize_for_lemmatization
from src.utils import project_root, load_config, ensure_dir


def load_vocabulary(csv_path: Path) -> pd.DataFrame:
    """加载词表"""
    vocab = pd.read_csv(csv_path)
    vocab['variants_list'] = vocab['variants'].fillna('').apply(lambda x: x.split(';') if x else [])
    return vocab


def load_project_texts(csv_path: Path) -> Dict[str, str]:
    """加载项目文本"""
    df = pd.read_csv(csv_path, usecols=['project_id', 'caption', 'prompt'])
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


def build_tag_embeddings(vocab: pd.DataFrame, model: SentenceTransformer) -> np.ndarray:
    """为所有 tag 计算向量"""
    print("计算 tag 向量...")
    tags = vocab['tag'].tolist()
    # 使用单线程，避免段错误
    embeddings = model.encode(tags, show_progress_bar=True, batch_size=32, convert_to_numpy=True)
    # 归一化用于 cosine
    from sklearn.preprocessing import normalize
    embeddings = normalize(embeddings)
    return embeddings.astype('float32')


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """构建 FAISS 索引（内积 = cosine，因为已归一化）"""
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # 内积
    index.add(embeddings)
    return index


def build_exact_match_index(vocab: pd.DataFrame) -> Tuple[Dict[str, List[Tuple[str, float, bool]]], Dict[str, str]]:
    """
    构建精确匹配索引（预处理所有 tag 和 variant）
    
    返回: 
        index: {normalized_phrase: [(tag_id, confidence, is_variant), ...]}
        variant_to_canonical: {variant: canonical_tag} 映射
    """
    index = {}
    variant_to_canonical = {}  # variant -> canonical tag 映射
    
    for _, row in vocab.iterrows():
        tag_id = row['tag_id']
        tag = row['tag'].lower().strip()
        variants = row['variants_list']
        
        # 索引 canonical
        if tag not in index:
            index[tag] = []
        index[tag].append((tag_id, 0.95, False))  # False 表示是 canonical
        
        # 索引 variants
        for variant in variants:
            if variant:
                v_lower = variant.lower().strip()
                if v_lower and v_lower != tag:  # 避免重复
                    if v_lower not in index:
                        index[v_lower] = []
                    index[v_lower].append((tag_id, 0.92, True))  # True 表示是 variant
                    # 记录 variant -> canonical 映射（使用原始形式）
                    variant_to_canonical[v_lower] = tag
    
    return index, variant_to_canonical


def exact_match(text: str, 
                exact_index: Dict[str, List[Tuple[str, float, bool]]],
                variant_to_canonical: Dict[str, str],
                vocab: pd.DataFrame,
                tag_id_to_tag: Dict[str, str]) -> List[Tuple[str, str, float]]:
    """
    精确匹配：使用严格边界匹配，避免字母相似性导致的错误匹配
    【重要】只返回实际匹配到的文本（variant 或 canonical），不强制添加 canonical
    
    返回: [(tag_or_variant, tag_id, confidence), ...]
    """
    matches = []
    norm_text = normalize_text(text, lowercase=True, strip_punct=False, keep_digits=True)
    
    # 过滤停用词
    stop_words = {'the', 'no', 'not', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being'}
    
    # 使用严格的单词边界匹配（避免 "god" 匹配到 "gold"）
    def strict_word_match(word: str) -> bool:
        """严格单词边界匹配，确保不是子字符串"""
        pattern = r'\b' + re.escape(word) + r'\b'
        return bool(re.search(pattern, norm_text, re.IGNORECASE))
    
    # 过滤并检查单个词匹配（降低置信度，优先语义匹配）
    words = [w for w in re.findall(r'\b\w+\b', norm_text.lower()) if w not in stop_words and len(w) >= 3]
    
    for word in words:
        if word in exact_index and strict_word_match(word):
            for tag_id, conf, is_variant in exact_index[word]:
                # 单字匹配降低置信度（从 0.95/0.92 降到 0.75/0.72），让语义匹配更有优势
                adjusted_conf = conf * 0.79  # 约降到 0.75/0.72
                # 【修复1】只使用匹配到的文本，不强制添加 canonical
                matches.append((word, tag_id, adjusted_conf))
    
    # 检查 2-3 gram 匹配（短语匹配置信度更高）
    tokens = [t for t in re.findall(r'\b\w+\b', norm_text.lower()) if t not in stop_words]
    for n in [2, 3]:
        for i in range(len(tokens) - n + 1):
            ngram = ' '.join(tokens[i:i+n])
            if ngram in exact_index:
                # 短语匹配要求完全匹配（避免部分匹配）
                pattern = r'\b' + re.escape(ngram) + r'\b'
                if re.search(pattern, norm_text, re.IGNORECASE):
                    for tag_id, conf, is_variant in exact_index[ngram]:
                        # 【修复1】只使用匹配到的文本，不强制添加 canonical
                        matches.append((ngram, tag_id, conf))
    
    # 去重：同一个 tag_id 的相同文本只保留一次（保留最高置信度）
    match_dict = {}  # {(tag_text, tag_id): confidence}
    for tag_text, tag_id, conf in matches:
        key = (tag_text, tag_id)
        if key not in match_dict or conf > match_dict[key]:
            match_dict[key] = conf
    
    # 返回 (tag_text, tag_id, confidence)
    return [(tag_text, tag_id, conf) for (tag_text, tag_id), conf in match_dict.items()]


def semantic_match_batch(texts: List[str],
                          model: SentenceTransformer,
                          index: faiss.Index,
                          vocab: pd.DataFrame,
                          exact_tag_ids_batch: List[Set[str]],
                          config: Dict) -> List[List[Tuple[str, float]]]:
    """
    批量语义近邻匹配
    
    返回: 每个文本的匹配列表 [[(tag_id, similarity), ...], ...]
    """
    if not texts:
        return []
    
    # 批量向量化（使用较小的batch_size和单线程）
    try:
        text_embs = model.encode(texts, show_progress_bar=False, batch_size=32, convert_to_numpy=True)
    except Exception as e:
        print(f"向量化错误: {e}, 改用更小的批量...")
        # 分批处理避免内存问题
        text_embs_list = []
        for i in range(0, len(texts), 16):
            batch_texts = texts[i:i+16]
            batch_embs = model.encode(batch_texts, show_progress_bar=False, batch_size=16, convert_to_numpy=True)
            text_embs_list.append(batch_embs)
        text_embs = np.vstack(text_embs_list)
    
    from sklearn.preprocessing import normalize
    text_embs = normalize(text_embs).astype('float32')
    
    # 批量 ANN 搜索
    k = config['ann_topk']
    try:
        distances, indices = index.search(text_embs, k)
    except Exception as e:
        print(f"FAISS搜索错误: {e}")
        # 回退到逐个搜索
        distances_list = []
        indices_list = []
        for text_emb in text_embs:
            dist, idx = index.search(text_emb.reshape(1, -1), k)
            distances_list.append(dist[0])
            indices_list.append(idx[0])
        distances = np.array(distances_list)
        indices = np.array(indices_list)
    
    threshold = config['semantic_cos_accept']
    results = []
    
    for i, (text_emb, exact_ids) in enumerate(zip(text_embs, exact_tag_ids_batch)):
        candidates = []
        similarities = distances[i]
        tag_indices = indices[i]
        
        for sim, idx in zip(similarities, tag_indices):
            tag_id = vocab.iloc[idx]['tag_id']
            if tag_id not in exact_ids and sim >= threshold:
                candidates.append((tag_id, float(sim)))
        
        results.append(candidates)
    
    return results


def backfill_tags(exact_tag_ids: Set[str],
                  vocab: pd.DataFrame,
                  config: Dict) -> List[Tuple[str, float]]:
    """回退补全：使用 parent 或通用词表词"""
    filled = []
    
    if not config.get('backfill_use_parents', True):
        return filled
    
    # 查找已匹配 tag 的 parent
    exact_tags = vocab[vocab['tag_id'].isin(exact_tag_ids)]
    parent_ids = exact_tags['parent_tag_id'].dropna().unique()
    parent_ids = [pid for pid in parent_ids if pid and pid not in exact_tag_ids]
    
    for pid in parent_ids[:2]:  # 最多 2 个
        filled.append((pid, 0.70))
    
    return filled


def tag_projects(config: Dict):
    """主流程：对项目打标"""
    data_dir = project_root() / "data"
    input_path = data_dir / "interim" / "project_case.csv"
    version_dir = data_dir / "processed" / f"v{config['version']}"
    vocab_path = version_dir / "tag_vocabulary.csv"
    
    output_tags_path = version_dir / "project_tags.csv"
    output_counts_path = version_dir / "tag_project_counts.csv"
    
    ensure_dir(output_tags_path.parent)
    
    # 加载数据
    print("加载词表...")
    vocab = load_vocabulary(vocab_path)
    print(f"词表规模: {len(vocab)}")
    
    print("加载项目文本...")
    texts = load_project_texts(input_path)
    print(f"项目数: {len(texts)}")
    
    # 加载模型
    print("加载多语向量模型...")
    model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
    
    # 构建索引
    tag_embeddings = build_tag_embeddings(vocab, model)
    index = build_faiss_index(tag_embeddings)
    
    # 构建精确匹配索引
    print("构建精确匹配索引...")
    exact_index, variant_to_canonical = build_exact_match_index(vocab)
    
    # 创建 tag_id -> tag 映射
    tag_id_to_tag = dict(zip(vocab['tag_id'], vocab['tag']))
    
    # 批量处理
    min_tags = config['per_project_min_tags']
    max_tags = config['per_project_max_tags']
    batch_size = 128  # 减小批量大小，避免内存和段错误问题
    
    results = []
    pids = list(texts.keys())
    texts_list = list(texts.values())
    
    print("对项目打标（批量处理）...")
    for batch_start in tqdm(range(0, len(texts_list), batch_size), desc="批次"):
        batch_end = min(batch_start + batch_size, len(texts_list))
        batch_texts = texts_list[batch_start:batch_end]
        batch_pids = pids[batch_start:batch_end]
        
        # 1. 批量精确匹配
        exact_matches_batch = []
        exact_tag_ids_batch = []
        for text in batch_texts:
            exact_matches = exact_match(text, exact_index, variant_to_canonical, vocab, tag_id_to_tag)
            exact_tag_ids = {tid for _, tid, _ in exact_matches}
            exact_matches_batch.append(exact_matches)
            exact_tag_ids_batch.append(exact_tag_ids)
        
        # 2. 批量语义匹配（对需要补充的项目）
        texts_for_semantic = []
        indices_for_semantic = []
        for i, (text, exact_matches, exact_ids) in enumerate(zip(batch_texts, exact_matches_batch, exact_tag_ids_batch)):
            # 检查唯一tag数量（不是匹配总数，因为variant和canonical可能都匹配）
            if len(exact_ids) < max_tags:
                texts_for_semantic.append(text)
                indices_for_semantic.append(i)
        
        semantic_results_batch = [None] * len(batch_texts)
        if texts_for_semantic:
            semantic_exact_ids = [exact_tag_ids_batch[i] for i in indices_for_semantic]
            semantic_matches_batch = semantic_match_batch(
                texts_for_semantic, model, index, vocab, semantic_exact_ids, config
            )
            for idx_in_semantic, orig_idx in enumerate(indices_for_semantic):
                semantic_results_batch[orig_idx] = semantic_matches_batch[idx_in_semantic]
        
        # 3. 组装结果
        for i, (pid, text) in enumerate(zip(batch_pids, batch_texts)):
            tags_list = []
            sources_list = []
            confidences_list = []
            exact_tag_ids = exact_tag_ids_batch[i]
            
            # 添加精确匹配（可能是 canonical 或 variant）
            # 记录已使用的 tag_id（用于计数，但允许variant和canonical都出现）
            used_tag_ids = set()
            seen_texts = set()  # 避免重复添加相同的标签文本
            
            # 按置信度排序，优先添加高置信度的匹配（短语匹配优先于单字匹配）
            sorted_exact = sorted(exact_matches_batch[i], key=lambda x: -x[2])
            
            for tag_text, tag_id, conf in sorted_exact:
                used_tag_ids.add(tag_id)
                # 避免完全重复的文本，但允许variant和canonical同时出现
                if tag_text not in seen_texts:
                    tags_list.append(tag_text)
                    sources_list.append('exact')
                    confidences_list.append(conf)
                    seen_texts.add(tag_text)
            
            # 添加语义匹配（确保不重复已有的tag_id，按相似度排序）
            # 【优化】优先添加高覆盖率的标签（通过相似度+覆盖率加权）
            if semantic_results_batch[i]:
                # 获取标签的项目覆盖率（从词表获取 df，近似代表覆盖率）
                tag_coverage = {}
                for tag_id, _ in semantic_results_batch[i]:
                    if tag_id not in tag_coverage:
                        tag_row = vocab[vocab['tag_id'] == tag_id]
                        if len(tag_row) > 0:
                            tag_coverage[tag_id] = tag_row.iloc[0]['df']  # 使用 df 作为覆盖率代理
                        else:
                            tag_coverage[tag_id] = 0
                
                # 按相似度和覆盖率加权排序（相似度权重0.5，覆盖率权重0.5，优先高覆盖率标签）
                sorted_semantic = sorted(
                    semantic_results_batch[i],
                    key=lambda x: -(0.5 * x[1] + 0.5 * min(tag_coverage.get(x[0], 0) / 1000, 1.0))
                )
                
                for tag_id, sim in sorted_semantic:
                    if len(used_tag_ids) >= max_tags:
                        break
                    if tag_id not in used_tag_ids:
                        tags_list.append(tag_id_to_tag[tag_id])
                        sources_list.append('semantic')
                        confidences_list.append(sim)
                        used_tag_ids.add(tag_id)
            
            # 回退补全（基于唯一tag_id数量）
            if len(used_tag_ids) < min_tags:
                backfill = backfill_tags(used_tag_ids, vocab, config)
                for tag_id, conf in backfill:
                    if len(used_tag_ids) >= min_tags:
                        break
                    if tag_id not in used_tag_ids and tag_id in tag_id_to_tag:
                        tags_list.append(tag_id_to_tag[tag_id])
                        sources_list.append('backfill')
                        confidences_list.append(conf)
                        used_tag_ids.add(tag_id)
            
            if tags_list:
                results.append({
                    'project_id': pid,
                    'tags': '|'.join(tags_list),
                    'sources': '|'.join(sources_list),
                    'confidences': '|'.join([f"{c:.2f}" for c in confidences_list]),
                    'version': config['version']
                })
    
    # 输出 project_tags.csv
    tags_df = pd.DataFrame(results)
    tags_df.to_csv(output_tags_path, index=False)
    print(f"项目打标结果已输出: {output_tags_path}")
    
    # 统计每个 tag 的项目数
    tag_counts = {}
    for _, row in tags_df.iterrows():
        tags = row['tags'].split('|')
        for tag in tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    
    # 生成 tag_project_counts.csv
    counts_rows = []
    for tag, count in sorted(tag_counts.items(), key=lambda x: -x[1]):
        tag_row = vocab[vocab['tag'] == tag].iloc[0] if len(vocab[vocab['tag'] == tag]) > 0 else None
        if tag_row is not None:
            counts_rows.append({
                'tag': tag,
                'tag_slug': tag_row['tag_slug'],
                'project_count': count
            })
    
    counts_df = pd.DataFrame(counts_rows)
    counts_df.to_csv(output_counts_path, index=False)
    print(f"标签统计已输出: {output_counts_path}")


if __name__ == '__main__':
    config = load_config()
    tag_projects(config)

