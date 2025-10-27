import os
import math
import spacy
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer
import nltk
import uuid
import tiktoken
import logging
from glob import glob
from tqdm import tqdm
from typing import List, Tuple, Dict, Any
import warnings
# 忽略 ST 关于 encode_multi_process 的弃用告警（功能仍可用）
warnings.filterwarnings(
    "ignore",
    message="The `encode_multi_process` method has been deprecated",
    category=DeprecationWarning,
)

# ========== 配置 ==========
# 一次性并行处理多少个文档做 embedding（避免多次预热）
DOCS_PER_EMBED_BATCH = 500
# 期望使用的 GPU 列表（按需修改）。若自动探测失败，会回退到单卡。
TARGET_GPUS = [0, 1, 2, 3]
# TARGET_GPUS = [0]
# encode 的 batch size（按卡显存大小调整）
EMBED_BATCH_SIZE = 7
# 语义分割相似度阈值分位数
PERCENTILE_THRESHOLD = 85
# 邻接块重叠的句子数量
OVERLAP_SIZE = 1
# spaCy 模型
SPACY_MODEL = 'en_core_web_sm'
# 输入/输出
INPUT_DIR = '/data/muskliu/pdf_parse/docs/ar5iv_parsed/'
OUTPUT_DIR = 'chunks/'
# 固定 embedding 模型（不可更换）
EMBED_MODEL_PATH = '/data/public_model/Qwen3-Embedding-0.6B/'

# --- 日志 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def init_token_encoder():
    try:
        return tiktoken.encoding_for_model('gpt-4o')
    except Exception:
        logging.warning("使用默认 cl100k_base 编码器作为回退")
        return tiktoken.get_encoding('cl100k_base')


def count_tokens_with_encoder(text: str, encoder) -> int:
    if not text or not isinstance(text, str):
        return 0
    return len(encoder.encode(text, disallowed_special=()))


# --- NLTK 数据 ---
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except Exception:
        logging.info("正在下载NLTK的 'punkt' 模型用于句子分割...")
        nltk.download('punkt')
        logging.info("'punkt' 模型下载成功。")


def load_spacy_model(model_name=SPACY_MODEL):
    try:
        nlp = spacy.load(model_name)
    except OSError:
        logging.info(f"spaCy模型 '{model_name}' 未找到，正在尝试安装...")
        os.system(f"python -m spacy download {model_name}")
        nlp = spacy.load(model_name)
    return nlp


# ========== 分块相关 ==========
def _chunk_sentences_from_embeddings(sentences: List[str],
                                     embeddings: np.ndarray,
                                     percentile_threshold: int,
                                     overlap_size: int = 1) -> List[str]:
    """根据相邻句向量的距离分段。"""
    if len(sentences) < 2:
        return [" ".join(sentences).strip()] if sentences else []

    # 1) 相邻句子余弦距离
    similarities = []
    for i in range(len(embeddings) - 1):
        emb1 = embeddings[i]
        emb2 = embeddings[i + 1]
        denom = (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        sim = float(np.dot(emb1, emb2) / denom) if denom != 0 else 0.0
        similarities.append(sim)

    distances = 1 - np.asarray(similarities)
    threshold = np.percentile(distances, percentile_threshold)

    # 2) 找分割点
    split_indices = [i for i, dist in enumerate(distances) if dist > threshold]

    chunks = []
    start_index = 0

    # 3) 根据分割点构造 chunk，带重叠
    for end_index in split_indices:
        chunk_sentences = sentences[start_index: end_index + 1]
        if len(chunk_sentences) == 1 and start_index == 0:
            # 第一个块若只有一句且太短，则继续累积
            if len(chunk_sentences[0].split()) <= 3:
                continue
        chunks.append(" ".join(chunk_sentences).strip())
        start_index = max(0, end_index + 1 - overlap_size)

    # 4) 末尾补齐
    if start_index < len(sentences):
        chunks.append(" ".join(sentences[start_index:]).strip())

    return [c for c in chunks if c]


def _split_paragraphs(text: str) -> List[str]:
    """保持标题与正文的粘连，先按空行分段，再把相邻标题并入同组。"""
    raw_paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    processed = []
    current = ''
    for p in raw_paragraphs:
        is_heading = p.startswith('#')
        if is_heading and current.strip():
            processed.append(current.strip())
            current = p
        else:
            current = f"{current}\n\n{p}".strip() if current else p
    if current:
        processed.append(current.strip())
    return [p for p in processed if p]


def split_doc_into_sentences(text: str, nlp=None) -> Tuple[List[List[str]], List[str]]:
    """
    返回: (按段落的句子列表, 全部句子扁平列表)
    """
    if not text or not isinstance(text, str):
        return [], []

    paragraphs = _split_paragraphs(text)
    sentences_by_paragraph: List[List[str]] = []
    all_sentences: List[str] = []

    for paragraph in paragraphs:
        if nlp:
            try:
                sents = nltk.sent_tokenize(paragraph)
            except Exception as e:
                logging.warning(f"NLTK 句子分割失败，使用 spaCy 备选: {e}")
                doc = nlp(paragraph)
                sents = [s.text.strip() for s in doc.sents if s.text.strip()]
        else:
            sents = nltk.sent_tokenize(paragraph)
        sents = [s for s in sents if s]
        sentences_by_paragraph.append(sents)
        all_sentences.extend(sents)

    return sentences_by_paragraph, all_sentences


# ========== 多卡编码 ==========
def encode_sentences_multi_gpu(model: SentenceTransformer,
                               sentences: List[str],
                               target_devices: List[str],
                               batch_size: int = 128,
                               show_progress_bar: bool = True) -> np.ndarray:
    """
    使用 SentenceTransformer 的多进程多 GPU 能力做并行编码。
    注意：每个进程会在目标 GPU 上各自加载一份模型，会占用等量显存。
    """
    if len(target_devices) <= 1:
        emb = model.encode(
            sentences,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        )
        return emb

    # 多进程池
    pool = model.start_multi_process_pool(target_devices=target_devices)
    try:
        emb = model.encode_multi_process(
            sentences,
            pool,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )
    finally:
        model.stop_multi_process_pool(pool)
    return np.asarray(emb)


# ========== 主逻辑：批量 20 个文档一起 embedding ==========
def process_batch(files: List[str],
                  model: SentenceTransformer,
                  nlp,
                  encoder,
                  global_chunk_id_start: int) -> int:
    """
    读取 files 列表中的文档 -> 预分句 -> 合并所有句子一次性 embedding -> 回切片做分块 -> 各自落盘。
    返回处理后更新的 global_chunk_id。
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1) 预读取与分句，构造映射
    docs_meta: List[Dict[str, Any]] = []
    combined_sentences: List[str] = []

    for file_path in files:
        file_name = os.path.basename(file_path)
        output_file_path = os.path.join(OUTPUT_DIR, file_name)

        if os.path.exists(output_file_path):
            logging.info(f">> {file_name} 已存在，跳过。")
            continue

        try:
            df = pd.read_parquet(file_path)
        except Exception as e:
            logging.error(f"读取 {file_name} 失败: {e}")
            continue

        if df.empty or 'fulltext' not in df.columns:
            logging.warning(f"{file_name} 空文件或缺少 fulltext 列，跳过。")
            continue

        row = df.iloc[0]
        content = row.get('fulltext')
        doc_id = str(row.get('doc_id'))

        if pd.isna(content) or not isinstance(content, str) or not content.strip():
            logging.warning(f"Doc {doc_id} 的 fulltext 无效，跳过。")
            continue

        sents_by_para, sents_flat = split_doc_into_sentences(content, nlp=nlp)
        if not sents_flat:
            logging.info(f"Doc {doc_id} 无句子，跳过。")
            continue

        docs_meta.append({
            'file_name': file_name,
            'file_path': file_path,
            'output_file_path': output_file_path,
            'doc_id': doc_id,
            'sentences_by_paragraph': sents_by_para,
            'sent_counts_per_paragraph': [len(x) for x in sents_by_para],
            'total_sentences': len(sents_flat)
        })
        combined_sentences.extend(sents_flat)

    if not docs_meta:
        logging.info("本批次没有可处理的文档。")
        return global_chunk_id_start

    logging.info(f"本批共 {len(docs_meta)} 个文档，合计 {len(combined_sentences)} 句，开始并行编码...")

    # 2) 选择目标 GPU（存在即可使用）
    available = []
    try:
        import torch
        gpu_count = torch.cuda.device_count()
        for g in TARGET_GPUS:
            if g < gpu_count:
                available.append(f"cuda:{g}")
        if not available and gpu_count > 0:
            available = ["cuda:0"]
    except Exception:
        available = []

    if available:
        logging.info(f"使用设备: {', '.join(available)}")
    else:
        logging.info("未检测到可用 GPU，退回 CPU。")

    # 3) 一次性多卡编码
    all_embeddings = encode_sentences_multi_gpu(
        model=model,
        sentences=combined_sentences,
        target_devices=available,
        batch_size=EMBED_BATCH_SIZE,
        normalize_embeddings=False,
        show_progress_bar=True,
    )

    # 4) 回切片并对每个文档做语义分块 & 落盘
    cursor = 0
    global_chunk_id = global_chunk_id_start

    for meta in docs_meta:
        sent_total = meta['total_sentences']
        doc_emb = all_embeddings[cursor: cursor + sent_total]
        cursor += sent_total

        # 逐段落切片
        chunks: List[str] = []
        pos_cursor = 0
        for para_idx, sent_count in enumerate(meta['sent_counts_per_paragraph']):
            if sent_count == 0:
                continue
            para_sents = meta['sentences_by_paragraph'][para_idx]
            para_emb = doc_emb[pos_cursor: pos_cursor + sent_count]
            pos_cursor += sent_count

            para_chunks = _chunk_sentences_from_embeddings(
                para_sents,
                para_emb,
                percentile_threshold=PERCENTILE_THRESHOLD,
                overlap_size=OVERLAP_SIZE,
            )
            chunks.extend(para_chunks)

        if not chunks:
            logging.info(f"Doc {meta['doc_id']} 未生成任何分块。")
            continue

        # 组装并写出 parquet
        rows = []
        for pos, chunk_text in enumerate(chunks):
            rows.append({
                'chunk_id': global_chunk_id,
                'doc_id': meta['doc_id'],
                'pos': pos,
                'chunk_text': chunk_text,
                'len_tokens': count_tokens_with_encoder(chunk_text, encoder),
            })
            global_chunk_id += 1

        out_df = pd.DataFrame(rows)
        out_df['chunk_id'] = out_df['chunk_id'].astype('int64')
        out_df['pos'] = out_df['pos'].astype('int64')
        out_df['len_tokens'] = out_df['len_tokens'].astype('int64')
        out_df['doc_id'] = out_df['doc_id'].astype('str')
        out_df['chunk_text'] = out_df['chunk_text'].astype('str')

        try:
            out_df.to_parquet(meta['output_file_path'], index=False, engine='pyarrow')
            logging.info(f"保存成功: {meta['file_name']} -> {meta['output_file_path']}")
        except Exception as e:
            logging.error(f"写入 {meta['output_file_path']} 失败: {e}")

    return global_chunk_id


# ========== 入口 ==========
def main():
    download_nltk_data()
    nlp = load_spacy_model()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1) 收集 parquet 文件
    parquet_files = glob(os.path.join(INPUT_DIR, '**/*.parquet'), recursive=True)
    logging.info(f"找到 {len(parquet_files)} 个 Parquet 文件。")

    # 2) 预加载 embedding 模型（固定不可替换）
    logging.info(f"加载 SentenceTransformer 模型: {EMBED_MODEL_PATH}")
    try:
        model = SentenceTransformer(EMBED_MODEL_PATH)
        try:
            model.half()
            logging.info('已切换 FP16')
        except Exception:
            logging.info('模型未启用 FP16，按默认精度运行。')
    except Exception as e:
        logging.error(f"加载 SentenceTransformer 模型失败: {e}")
        return

    # 3) 预加载 tiktoken 编码器
    encoder = init_token_encoder()

    # 4) 分批（每 20 个文档）做一次 embedding
    global_chunk_id = 0

    # 过滤掉已存在输出的文件，避免批次里混入已完成的文件导致映射复杂
    files_to_process = []
    for fp in parquet_files:
        fn = os.path.basename(fp)
        if not os.path.exists(os.path.join(OUTPUT_DIR, fn)):
            files_to_process.append(fp)
    if len(files_to_process) != len(parquet_files):
        logging.info(f"已过滤 {len(parquet_files) - len(files_to_process)} 个已完成文件。")

    for i in tqdm(range(0, len(files_to_process), DOCS_PER_EMBED_BATCH), desc="Processing in embed-batches"):
        batch_files = files_to_process[i: i + DOCS_PER_EMBED_BATCH]
        logging.info(f"\n===== 开始处理批次 {i//DOCS_PER_EMBED_BATCH + 1} ，文档数 {len(batch_files)} =====")
        global_chunk_id = process_batch(
            files=batch_files,
            model=model,
            nlp=nlp,
            encoder=encoder,
            global_chunk_id_start=global_chunk_id,
        )

    logging.info("全部处理完成。")


if __name__ == '__main__':
    main()
