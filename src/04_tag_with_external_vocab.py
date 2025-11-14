"""
04_tag_with_external_vocab.py - 使用外部NP短语库进行开放词表打标

从大型英文NP短语库中通过语义近邻扩词，补充标签。
"""
import os
import re
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
import pandas as pd
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
import faiss
import spacy

import sys
from pathlib import Path

# 设置环境变量避免多线程冲突
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

# 添加项目根目录到路径
if str(Path(__file__).parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent.parent))

from src.textnorm import normalize_text
from src.utils import project_root, load_config, ensure_dir

# 尝试导入nltk（可选）
try:
    import nltk
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False

# 加载 spaCy 模型用于POS过滤
try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except Exception:
    nlp = None
    print("警告：spaCy 未安装，将跳过POS过滤")


def load_wordnet_phrases() -> List[str]:
    """
    从WordNet加载名词和名词短语
    """
    if not HAS_NLTK:
        print("警告: nltk未安装，跳过WordNet")
        print("请运行: pip install nltk")
        return []
    
    try:
        from nltk.corpus import wordnet as wn
    except LookupError:
        print("WordNet数据未下载，正在自动下载...")
        try:
            import nltk
            nltk.download('wordnet', quiet=True)
            from nltk.corpus import wordnet as wn
            print("WordNet数据下载完成")
        except Exception as e:
            print(f"自动下载WordNet失败: {e}")
            print("请手动运行: python -c \"import nltk; nltk.download('wordnet')\"")
            return []
    except Exception as e:
        print(f"警告: 加载WordNet失败: {e}")
        return []
    
    print("从WordNet加载名词短语...")
    phrases = set()
    
    # 获取所有名词synset
    print("  遍历所有名词synset...")
    synset_count = 0
    for synset in wn.all_synsets(wn.NOUN):
        synset_count += 1
        # 获取lemma names（名词形式）
        for lemma in synset.lemmas():
            name = lemma.name().replace('_', ' ')
            # 过滤：只保留英文、不含数字、长度合理
            if name.isascii() and not any(c.isdigit() for c in name):
                word_count = len(name.split())
                if 1 <= word_count <= 3:  # 1-3个词
                    name_lower = name.lower().strip()
                    if name_lower:
                        phrases.add(name_lower)
        
        # 从synset的定义中提取名词短语（2-gram）
        definition = synset.definition()
        words = definition.split()
        for i in range(len(words) - 1):
            if i + 1 < len(words):
                phrase = ' '.join(words[i:i+2]).lower()
                # 简单过滤：只保留字母和空格
                if phrase.replace(' ', '').isalpha():
                    phrases.add(phrase)
        
        # 每处理1000个synset显示一次进度
        if synset_count % 1000 == 0:
            print(f"  已处理 {synset_count} 个synset，收集到 {len(phrases)} 个短语...")
    
    print(f"从WordNet加载了 {len(phrases)} 个短语（处理了 {synset_count} 个synset）")
    return list(phrases)


def load_high_frequency_ngrams() -> List[str]:
    """
    加载高频英文n-grams
    
    可以从以下来源获取：
    1. Google Books Ngram (需要下载数据)
    2. Wikipedia常用短语
    3. 其他公开n-gram数据集
    """
    print("加载高频英文n-grams...")
    phrases = set()
    
    # 方法1: 尝试从本地文件加载（如果用户提供了）
    ngram_file = project_root() / "data" / "external" / "english_ngrams.csv"
    if ngram_file.exists():
        print(f"从文件加载n-grams: {ngram_file}")
        try:
            df = pd.read_csv(ngram_file)
            # 假设第一列是n-gram，第二列是频率（可选）
            if len(df.columns) >= 1:
                ngrams = df.iloc[:, 0].astype(str).tolist()
                ngrams = [ng.strip().lower() for ng in ngrams if ng.strip() and ng != 'nan']
                phrases.update(ngrams)
                print(f"从文件加载了 {len(ngrams)} 个n-grams")
        except Exception as e:
            print(f"加载n-gram文件失败: {e}")
    
    # 方法2: 使用Wikipedia常见短语（通过spaCy提取）
    # 这里可以使用预训练的短语列表，或者从Wikipedia dump中提取
    
    # 方法3: 如果没有任何短语，返回空列表（依赖WordNet）
    # 如果需要，可以在这里添加其他n-gram来源
    
    return list(phrases)


def load_external_np_bank() -> List[str]:
    """
    加载外部NP短语库：WordNet + 高频英文n-grams
    """
    all_phrases = set()
    
    # 1. 从WordNet加载
    wordnet_phrases = load_wordnet_phrases()
    all_phrases.update(wordnet_phrases)
    
    # 2. 加载高频n-grams
    ngram_phrases = load_high_frequency_ngrams()
    all_phrases.update(ngram_phrases)
    
    # 去重并过滤（最多3个词）
    phrases = [p for p in all_phrases if p and len(p.split()) <= 3]
    
    # 额外过滤：移除太短的短语（少于2个字符）和纯标点
    phrases = [p for p in phrases if len(p.strip()) >= 2 and p.strip().replace(' ', '').isalpha()]
    
    print(f"\n总共加载了 {len(phrases)} 个外部NP短语")
    print(f"  - WordNet: {len(wordnet_phrases)}")
    print(f"  - N-grams: {len(ngram_phrases)}")
    
    if not phrases:
        print("⚠️  警告: 未加载到任何短语，请检查依赖或数据文件")
        print("   提示: 安装nltk并下载wordnet数据:")
        print("   pip install nltk")
        print("   python -c \"import nltk; nltk.download('wordnet')\"")
    
    return phrases


def filter_phrase_by_pos(phrase: str) -> bool:
    """
    过滤短语：仅保留英文、名词结尾、无介词
    
    Returns:
        True if phrase passes filter, False otherwise
    """
    if not nlp:
        # 如果没有spaCy，简单检查：至少包含字母，不全是标点
        return bool(re.search(r'[a-zA-Z]', phrase))
    
    try:
        doc = nlp(phrase)
        
        # 检查是否主要是英文
        if not all(token.is_ascii for token in doc if token.is_alpha):
            return False
        
        # 检查是否包含介词
        if any(token.pos_ == 'ADP' for token in doc):  # ADP = 介词
            return False
        
        # 检查最后一个词是否是名词（NN, NNS, NNP, NNPS）
        if len(doc) > 0:
            last_token = doc[-1]
            if last_token.pos_ in ['NOUN', 'PROPN']:  # 名词或专有名词
                return True
        
        # 或者至少包含一个名词
        if any(token.pos_ in ['NOUN', 'PROPN'] for token in doc):
            return True
        
        return False
    except Exception:
        return False


def build_external_index(phrases: List[str], model: SentenceTransformer) -> Tuple[np.ndarray, faiss.Index, List[str]]:
    """
    构建外部NP短语库的向量索引
    
    Returns:
        embeddings: 向量数组
        index: FAISS索引
        filtered_phrases: 过滤后的短语列表
    """
    print(f"处理 {len(phrases)} 个外部短语...")
    
    # 过滤短语
    filtered_phrases = []
    for phrase in tqdm(phrases, desc="过滤短语"):
        # 检查是否英文
        if not re.search(r'[a-zA-Z]', phrase):
            continue
        
        # POS过滤
        if filter_phrase_by_pos(phrase):
            filtered_phrases.append(phrase)
    
    print(f"过滤后剩余 {len(filtered_phrases)} 个短语")
    
    if not filtered_phrases:
        raise ValueError("没有有效的短语可以构建索引")
    
    # 向量化
    print("向量化外部短语库...")
    embeddings = model.encode(filtered_phrases, show_progress_bar=True, batch_size=64)
    embeddings = normalize(embeddings).astype('float32')
    
    # 构建FAISS索引
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # 内积 = cosine（因为已归一化）
    index.add(embeddings)
    
    print(f"索引构建完成，维度: {dim}, 短语数: {len(filtered_phrases)}")
    
    return embeddings, index, filtered_phrases


def search_external_candidates(project_text: str,
                               model: SentenceTransformer,
                               index: faiss.Index,
                               phrase_list: List[str],
                               topk: int = 50,
                               similarity_threshold: float = 0.62) -> List[Tuple[str, float]]:
    """
    在外部短语库中搜索候选标签
    
    Returns:
        List of (phrase, similarity_score) tuples
    """
    # 向量化项目文本
    text_emb = model.encode([project_text], show_progress_bar=False)
    text_emb = normalize(text_emb).astype('float32')
    
    # 搜索TopK
    distances, indices = index.search(text_emb, topk)
    
    # 过滤：相似度 >= threshold
    candidates = []
    for dist, idx in zip(distances[0], indices[0]):
        if dist >= similarity_threshold:
            phrase = phrase_list[idx]
            candidates.append((phrase, float(dist)))
    
    return candidates


def load_existing_vocab(vocab_path: Path) -> Set[str]:
    """加载现有词表，用于检查重合"""
    if not vocab_path.exists():
        return set()
    
    df = pd.read_csv(vocab_path)
    existing_tags = set(df['tag'].str.lower().tolist())
    # 也包含variants
    if 'variants' in df.columns:
        for variants_str in df['variants'].dropna():
            if variants_str:
                variants = [v.strip().lower() for v in str(variants_str).split(';') if v.strip()]
                existing_tags.update(variants)
    
    return existing_tags


def tag_with_external_vocab(config: Dict):
    """主流程：使用外部NP短语库进行打标"""
    data_dir = project_root() / "data"
    input_path = data_dir / "interim" / "project_case.csv"
    
    # 输出路径
    version_dir = data_dir / "processed" / f"v{config['version']}"
    existing_vocab_path = version_dir / "tag_vocabulary.csv"
    output_dir = data_dir / "processed" / "external_vocab"
    ensure_dir(output_dir)
    
    output_path = output_dir / "project_tags_external.csv"
    discovery_queue_path = output_dir / "tag_discovery_queue.csv"
    
    # 1. 加载项目文本
    print("加载项目文本...")
    df = pd.read_csv(input_path)
    texts = {}
    for _, row in df.iterrows():
        pid = row.get('project_id', '')
        caption = str(row.get('caption', ''))
        prompt = str(row.get('prompt', ''))
        
        combined = caption
        if prompt and str(prompt).strip() and str(prompt) != 'nan':
            combined = f"{caption}. {prompt}"
        
        if combined and combined != 'nan':
            texts[pid] = combined
    
    print(f"项目数: {len(texts)}")
    
    # 2. 加载外部NP短语库（WordNet + 高频n-grams）
    external_phrases = load_external_np_bank()
    
    if not external_phrases:
        print("❌ 外部NP短语库为空，无法继续")
        return
    
    # 3. 加载模型
    print("加载多语向量模型...")
    model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
    
    # 4. 构建外部索引
    embeddings, index, filtered_phrases = build_external_index(external_phrases, model)
    
    # 5. 加载现有词表（用于检查重合）
    existing_tags = load_existing_vocab(existing_vocab_path)
    print(f"现有词表标签数: {len(existing_tags)}")
    
    # 6. 对每个项目进行打标
    print("\n开始外部词表打标...")
    results = []
    discovery_queue = []
    
    similarity_threshold = 0.62  # 比内部语义打标更严格
    topk = 50
    
    for pid, text in tqdm(texts.items(), desc="处理项目"):
        # 搜索候选
        candidates = search_external_candidates(
            text, model, index, filtered_phrases, 
            topk=topk, similarity_threshold=similarity_threshold
        )
        
        if not candidates:
            results.append({
                'project_id': pid,
                'tags': '',
                'sources': '',
                'confidences': '',
                'source_channel': 'npbank_ann',
                'tag_count': 0
            })
            continue
        
        # 分离existing和discovery
        existing_tags_list = []
        discovery_tags_list = []
        discovery_related = []  # 用于存储上位词/同义词关系
        
        for phrase, sim in candidates:
            phrase_lower = phrase.lower()
            # 检查是否与现有词表重合（包括variants）
            is_existing = phrase_lower in existing_tags
            
            # 检查是否有其他候选是当前短语的变体（简单启发式）
            related_phrases = []
            for other_phrase, other_sim in candidates:
                if other_phrase != phrase:
                    other_lower = other_phrase.lower()
                    # 检查是否是子串/超串关系（可能是上位词/同义词）
                    if (phrase_lower in other_lower or other_lower in phrase_lower) and abs(sim - other_sim) < 0.1:
                        related_phrases.append(other_phrase)
            
            if is_existing:
                existing_tags_list.append((phrase, sim, related_phrases))
            else:
                discovery_tags_list.append((phrase, sim, related_phrases))
                discovery_related.append((phrase, related_phrases))
        
        # 构建结果（按相似度排序，优先高相似度）
        existing_tags_list.sort(key=lambda x: -x[1])
        discovery_tags_list.sort(key=lambda x: -x[1])
        
        all_tags = existing_tags_list + discovery_tags_list
        tags_list = [t[0] for t in all_tags]
        confidences_list = [f"{t[1]:.3f}" for t in all_tags]
        sources_list = ['existing'] * len(existing_tags_list) + ['discovery'] * len(discovery_tags_list)
        
        results.append({
            'project_id': pid,
            'tags': '|'.join(tags_list),
            'sources': '|'.join(sources_list),
            'confidences': '|'.join(confidences_list),
            'source_channel': 'npbank_ann',
            'tag_count': len(tags_list)
        })
        
        # 添加到discovery queue（包含上位词/同义词信息）
        for phrase, sim, related in discovery_tags_list:
            related_str = ';'.join(related) if related else ''
            discovery_queue.append({
                'tag': phrase,
                'source_channel': 'npbank_ann',
                'origin_project_id': pid,
                'similarity': f"{sim:.3f}",
                'related_tags': related_str,  # 上位词/同义词
                'status': 'pending'
            })
    
    # 7. 保存结果
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)
    print(f"\n打标结果已保存: {output_path}")
    
    # 保存discovery queue
    if discovery_queue:
        discovery_df = pd.DataFrame(discovery_queue)
        discovery_df.to_csv(discovery_queue_path, index=False)
        print(f"发现队列已保存: {discovery_queue_path} (共 {len(discovery_queue)} 个新标签)")
    else:
        print("没有发现新标签")
    
    # 统计信息
    print(f"\n=== 外部词表打标统计 ===")
    print(f"总项目数: {len(results)}")
    print(f"有标签的项目: {len(results_df[results_df['tag_count'] > 0])}")
    print(f"平均标签数: {results_df[results_df['tag_count'] > 0]['tag_count'].mean():.2f}")
    print(f"使用existing标签的项目: {len(results_df[results_df['sources'].str.contains('existing', na=False)])}")
    print(f"发现新标签的项目: {len(results_df[results_df['sources'].str.contains('discovery', na=False)])}")
    print(f"新标签总数: {len(discovery_queue)}")
    
    print("\n完成！")


if __name__ == "__main__":
    config = load_config()
    tag_with_external_vocab(config)

