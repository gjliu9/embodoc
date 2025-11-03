#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IsaacLab/IsaacSim 技术文档智能分块工具 (基于Qwen3-Embedding)
================================================================

基于语义相似度的智能文档分块，专门用于处理 isaaclab/isaacsim 技术文档。
结合网页抓取和语义分块算法，生成高质量的分块数据用于RAG系统。

功能特点：
- 支持8080和8090端口的文档抓取
- 基于Qwen3-Embedding模型的语义分块
- 多GPU并行处理支持
- 智能句子分割和段落保持
- 重叠机制确保上下文连续性

使用方法：
    # 处理IsaacLab文档 (8090端口)
    python chunk_isaac_docs_qwen.py --port 8090 --output-dir rag_qwen/isaaclab
    
    # 处理IsaacSim文档 (8080端口)  
    python chunk_isaac_docs_qwen.py --port 8080 --output-dir rag_qwen/isaacsim
    
    # 多GPU并行处理
    python chunk_isaac_docs_qwen.py --port 8090 --gpus 0,1,2,3 --output-dir rag_qwen/isaaclab

依赖安装：
    pip install requests beautifulsoup4 tqdm numpy pandas pyarrow \
               sentence-transformers nltk spacy tiktoken
"""

import os
import math
import json
import hashlib
import logging
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from urllib.parse import urljoin
import warnings

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup, NavigableString, Tag
from tqdm import tqdm
import nltk
import spacy
import tiktoken

# 忽略弃用警告
warnings.filterwarnings("ignore", category=DeprecationWarning)

# ========== 配置 ==========
# Qwen3-Embedding 模型路径
QWEN_EMBED_MODEL_PATH = '/data/public_model/Qwen3-Embedding-0.6B/'
# 分块参数
CHUNK_SIZE_TOKENS = 1000
CHUNK_OVERLAP_TOKENS = 150
# 语义分割相似度阈值分位数
PERCENTILE_THRESHOLD = 85
# 邻接块重叠的句子数量
OVERLAP_SIZE = 1
# spaCy 模型
SPACY_MODEL = 'en_core_web_sm'
# 文档抓取参数
BATCH_SIZE = 50
REQUEST_TIMEOUT = 20
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

# 日志配置
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class IsaacDocChunker:
    """IsaacLab/IsaacSim 文档智能分块器"""
    
    def __init__(self, 
                 embed_model_path: str = QWEN_EMBED_MODEL_PATH,
                 chunk_size: int = CHUNK_SIZE_TOKENS,
                 chunk_overlap: int = CHUNK_OVERLAP_TOKENS,
                 percentile_threshold: int = PERCENTILE_THRESHOLD,
                 overlap_size: int = OVERLAP_SIZE):
        self.embed_model_path = embed_model_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.percentile_threshold = percentile_threshold
        self.overlap_size = overlap_size
        
        # 初始化组件
        self._init_components()
        
    def _init_components(self):
        """初始化各种组件"""
        logger.info("初始化组件...")
        
        # 下载NLTK数据
        self._download_nltk_data()
        
        # 加载spaCy模型
        self.nlp = self._load_spacy_model()
        
        # 初始化token编码器
        self.encoder = self._init_token_encoder()
        
        # 加载embedding模型
        self.embed_model = self._load_embed_model()
        
        logger.info("组件初始化完成")
    
    def _download_nltk_data(self):
        """下载NLTK数据"""
        try:
            nltk.data.find('tokenizers/punkt')
        except Exception:
            logger.info("正在下载NLTK的 'punkt' 模型...")
            nltk.download('punkt')
            logger.info("'punkt' 模型下载成功")
    
    def _load_spacy_model(self):
        """加载spaCy模型"""
        try:
            nlp = spacy.load(SPACY_MODEL)
        except OSError:
            logger.info(f"spaCy模型 '{SPACY_MODEL}' 未找到，正在安装...")
            os.system(f"python -m spacy download {SPACY_MODEL}")
            nlp = spacy.load(SPACY_MODEL)
        return nlp
    
    def _init_token_encoder(self):
        """初始化token编码器"""
        try:
            return tiktoken.encoding_for_model('gpt-4o')
        except Exception:
            logger.warning("使用默认 cl100k_base 编码器")
            return tiktoken.get_encoding('cl100k_base')
    
    def _load_embed_model(self):
        """加载Qwen3-Embedding模型"""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"加载 SentenceTransformer 模型: {self.embed_model_path}")
            model = SentenceTransformer(self.embed_model_path)
            try:
                model.half()
                logger.info('已启用 FP16')
            except Exception:
                logger.info('模型未启用 FP16，按默认精度运行')
            return model
        except Exception as e:
            logger.error(f"加载 SentenceTransformer 模型失败: {e}")
            raise
    
    def count_tokens(self, text: str) -> int:
        """计算文本的token数量"""
        if not text or not isinstance(text, str):
            return 0
        return len(self.encoder.encode(text, disallowed_special=()))
    
    def _split_paragraphs(self, text: str) -> List[str]:
        """保持标题与正文的粘连，先按空行分段，再把相邻标题并入同组"""
        raw_paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        processed = []
        current = ''
        
        for p in raw_paragraphs:
            is_heading = p.startswith('#') or p.startswith('##') or p.startswith('###')
            if is_heading and current.strip():
                processed.append(current.strip())
                current = p
            else:
                current = f"{current}\n\n{p}".strip() if current else p
        
        if current:
            processed.append(current.strip())
        
        return [p for p in processed if p]
    
    def split_doc_into_sentences(self, text: str) -> Tuple[List[List[str]], List[str]]:
        """将文档分割成句子，返回(按段落的句子列表, 全部句子扁平列表)"""
        if not text or not isinstance(text, str):
            return [], []
        
        paragraphs = self._split_paragraphs(text)
        sentences_by_paragraph: List[List[str]] = []
        all_sentences: List[str] = []
        
        for paragraph in paragraphs:
            try:
                sents = nltk.sent_tokenize(paragraph)
            except Exception as e:
                logger.warning(f"NLTK 句子分割失败，使用 spaCy 备选: {e}")
                doc = self.nlp(paragraph)
                sents = [s.text.strip() for s in doc.sents if s.text.strip()]
            
            sents = [s for s in sents if s]
            sentences_by_paragraph.append(sents)
            all_sentences.extend(sents)
        
        return sentences_by_paragraph, all_sentences
    
    def _chunk_sentences_from_embeddings(self, 
                                       sentences: List[str],
                                       embeddings: np.ndarray) -> List[str]:
        """根据相邻句向量的距离分段"""
        if len(sentences) < 2:
            return [" ".join(sentences).strip()] if sentences else []
        
        # 计算相邻句子余弦相似度
        similarities = []
        for i in range(len(embeddings) - 1):
            emb1 = embeddings[i]
            emb2 = embeddings[i + 1]
            denom = (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            sim = float(np.dot(emb1, emb2) / denom) if denom != 0 else 0.0
            similarities.append(sim)
        
        distances = 1 - np.asarray(similarities)
        threshold = np.percentile(distances, self.percentile_threshold)
        
        # 找分割点
        split_indices = [i for i, dist in enumerate(distances) if dist > threshold]
        
        chunks = []
        start_index = 0
        
        # 根据分割点构造chunk，带重叠
        for end_index in split_indices:
            chunk_sentences = sentences[start_index: end_index + 1]
            if len(chunk_sentences) == 1 and start_index == 0:
                # 第一个块若只有一句且太短，则继续累积
                if len(chunk_sentences[0].split()) <= 3:
                    continue
            chunks.append(" ".join(chunk_sentences).strip())
            start_index = max(0, end_index + 1 - self.overlap_size)
        
        # 末尾补齐
        if start_index < len(sentences):
            chunks.append(" ".join(sentences[start_index:]).strip())
        
        return [c for c in chunks if c]
    
    def encode_sentences_multi_gpu(self, 
                                 sentences: List[str],
                                 target_devices: List[str],
                                 batch_size: int = 32) -> np.ndarray:
        """使用多GPU并行编码句子"""
        if len(target_devices) <= 1:
            device = target_devices[0] if target_devices else "cpu"
            return self.embed_model.encode(
                sentences,
                device=device,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=True,
            )
        
        # 多进程池
        pool = self.embed_model.start_multi_process_pool(target_devices=target_devices)
        try:
            emb = self.embed_model.encode_multi_process(
                sentences,
                pool,
                batch_size=batch_size,
                show_progress_bar=True,
            )
        finally:
            self.embed_model.stop_multi_process_pool(pool)
        return np.asarray(emb)
    
    def get_available_gpus(self) -> List[str]:
        """检测可用的GPU设备"""
        try:
            import torch
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                return [f"cuda:{i}" for i in range(gpu_count)]
        except ImportError:
            pass
        return []
    
    def fetch_document_pages(self, base_url: str, limit: int = 0) -> List[Dict[str, Any]]:
        """从网站抓取文档页面列表"""
        logger.info(f"从 {base_url} 抓取文档页面...")
        
        # 尝试获取searchindex.js
        search_url = urljoin(base_url.rstrip("/") + "/", "searchindex.js")
        try:
            resp = requests.get(search_url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            pages = self._parse_searchindex(resp.text, base_url)
        except Exception as e:
            logger.warning(f"无法获取searchindex.js: {e}")
            # 回退到手动构建一些常见页面
            pages = self._get_fallback_pages(base_url)
        
        if limit > 0:
            pages = pages[:limit]
        
        logger.info(f"发现 {len(pages)} 个页面")
        return pages
    
    def _parse_searchindex(self, js_text: str, base_url: str) -> List[Dict[str, Any]]:
        """解析searchindex.js文件"""
        import re
        
        # 尝试多种模式匹配JSON数据
        patterns = [
            r"Search\.setIndex\((\{.*\})\);?",
            r"Documentation\.addSearchIndex\((\{.*\})\);?",
            r"window\.__SEARCH_INDEX__\s*=\s*(\{.*\});?",
            r"var\s+SearchIndex\s*=\s*(\{.*\});?",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, js_text, re.S)
            if match:
                try:
                    data = json.loads(match.group(1))
                    return self._extract_pages_from_data(data, base_url)
                except json.JSONDecodeError:
                    continue
        
        # 如果都失败，返回空列表
        return []
    
    def _extract_pages_from_data(self, data: dict, base_url: str) -> List[Dict[str, Any]]:
        """从解析的数据中提取页面信息"""
        pages = []
        
        # 检查是否是新的搜索数据格式
        search_data = None
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
            search_data = data
        elif isinstance(data, dict) and 'data' in data:
            search_data = data['data']
        
        if search_data and isinstance(search_data, list):
            # 新格式：搜索条目数组
            unique_files = set()
            for item in search_data:
                filename = item.get("filename")
                if filename:
                    unique_files.add(filename)
            
            for filename in unique_files:
                if not filename.endswith('.html'):
                    if filename.endswith('.rst'):
                        filename = filename[:-4] + '.html'
                    else:
                        filename = filename + '.html'
                
                url = urljoin(base_url.rstrip("/") + "/", filename)
                title = filename.split('/')[-1].replace('.html', '').replace('_', ' ').title()
                pages.append({
                    'url': url,
                    'title': title,
                    'filename': filename
                })
        else:
            # 传统格式
            docnames = data.get("docnames", [])
            titles = data.get("titles", [])
            filenames = data.get("filenames", [])
            
            for i, (docname, title) in enumerate(zip(docnames, titles)):
                if i < len(filenames) and filenames[i]:
                    filename = filenames[i]
                    if filename.endswith('.rst'):
                        filename = filename[:-4] + '.html'
                else:
                    filename = f"{docname}.html"
                
                url = urljoin(base_url.rstrip("/") + "/", filename)
                pages.append({
                    'url': url,
                    'title': title,
                    'filename': filename
                })
        
        return pages
    
    def _get_fallback_pages(self, base_url: str) -> List[Dict[str, Any]]:
        """获取回退页面列表"""
        # 一些常见的IsaacLab/IsaacSim页面
        common_pages = [
            "index.html",
            "getting_started.html", 
            "tutorials.html",
            "api_reference.html",
            "examples.html"
        ]
        
        pages = []
        for page in common_pages:
            url = urljoin(base_url.rstrip("/") + "/", page)
            title = page.replace('.html', '').replace('_', ' ').title()
            pages.append({
                'url': url,
                'title': title,
                'filename': page
            })
        
        return pages
    
    def extract_content_from_html(self, html: str, page_title: str) -> List[Dict[str, Any]]:
        """从HTML中提取内容并分块"""
        soup = BeautifulSoup(html, "html.parser")
        
        # 查找主要内容区域
        main_selectors = [
            "main", "div[role=main]", "div.bd-content", 
            "div#main-content", "div.document", "article#content"
        ]
        
        main_content = None
        for selector in main_selectors:
            element = soup.select_one(selector)
            if element:
                main_content = element
                break
        
        if not main_content:
            main_content = soup
        
        # 提取文本内容
        text_content = main_content.get_text(separator='\n', strip=True)
        
        # 按段落分割
        paragraphs = self._split_paragraphs(text_content)
        
        # 对每个段落进行句子分割和语义分块
        all_chunks = []
        for para_idx, paragraph in enumerate(paragraphs):
            if not paragraph.strip():
                continue
                
            sents_by_para, sents_flat = self.split_doc_into_sentences(paragraph)
            
            if not sents_flat:
                continue
            
            # 计算句子嵌入
            try:
                para_embeddings = self.embed_model.encode(
                    sents_flat,
                    batch_size=32,
                    convert_to_numpy=True,
                    show_progress_bar=False
                )
                
                # 语义分块
                para_chunks = self._chunk_sentences_from_embeddings(sents_flat, para_embeddings)
                
                # 添加到结果
                for chunk_idx, chunk_text in enumerate(para_chunks):
                    if len(chunk_text.strip()) < 50:  # 过滤太短的块
                        continue
                    
                    all_chunks.append({
                        'text': chunk_text.strip(),
                        'title': page_title,
                        'paragraph_index': para_idx,
                        'chunk_index': chunk_idx,
                        'token_count': self.count_tokens(chunk_text)
                    })
                    
            except Exception as e:
                logger.warning(f"处理段落失败: {e}")
                continue
        
        return all_chunks
    
    def process_documents(self, 
                         base_url: str, 
                         output_dir: str,
                         gpus: Optional[List[int]] = None,
                         limit_pages: int = 0) -> None:
        """处理文档并生成分块"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 获取页面列表
        pages = self.fetch_document_pages(base_url, limit_pages)
        
        if not pages:
            logger.error("未找到任何页面")
            return
        
        # 确定使用的GPU
        available_gpus = self.get_available_gpus()
        if gpus is None:
            target_devices = available_gpus[:4] if available_gpus else ["cpu"]
        else:
            target_devices = [f"cuda:{gpu}" for gpu in gpus if f"cuda:{gpu}" in available_gpus]
            if not target_devices:
                target_devices = ["cpu"]
        
        logger.info(f"使用设备: {target_devices}")
        
        # 处理每个页面
        all_chunks = []
        processed_pages = 0
        
        for page in tqdm(pages, desc="处理页面"):
            try:
                logger.info(f"处理页面: {page['title']}")
                
                # 获取页面内容
                resp = requests.get(
                    page['url'], 
                    headers={"User-Agent": USER_AGENT}, 
                    timeout=REQUEST_TIMEOUT
                )
                resp.raise_for_status()
                
                # 提取并分块
                chunks = self.extract_content_from_html(resp.text, page['title'])
                
                # 添加页面元数据
                for chunk in chunks:
                    chunk.update({
                        'page_url': page['url'],
                        'page_title': page['title'],
                        'filename': page.get('filename', ''),
                        'source': 'isaaclab' if 'isaaclab' in base_url else 'isaacsim'
                    })
                
                all_chunks.extend(chunks)
                processed_pages += 1
                
                logger.info(f"页面 {page['title']} 生成了 {len(chunks)} 个分块")
                
            except Exception as e:
                logger.error(f"处理页面 {page['title']} 失败: {e}")
                continue
        
        if not all_chunks:
            logger.error("未生成任何分块")
            return
        
        # 保存结果
        self._save_chunks(all_chunks, output_path, base_url)
        
        logger.info(f"处理完成！共处理 {processed_pages} 个页面，生成 {len(all_chunks)} 个分块")
    
    def _save_chunks(self, chunks: List[Dict[str, Any]], output_path: Path, base_url: str):
        """保存分块结果"""
        # 保存为Parquet格式
        df = pd.DataFrame(chunks)
        
        # 添加唯一ID
        df['chunk_id'] = [hashlib.md5(f"{chunk['page_url']}_{chunk['paragraph_index']}_{chunk['chunk_index']}".encode()).hexdigest()[:16] for chunk in chunks]
        
        # 重新排列列
        columns = ['chunk_id', 'text', 'title', 'page_url', 'page_title', 'filename', 
                  'paragraph_index', 'chunk_index', 'token_count', 'source']
        df = df[columns]
        
        # 保存Parquet文件
        parquet_path = output_path / "chunks.parquet"
        df.to_parquet(parquet_path, index=False, engine='pyarrow')
        logger.info(f"分块数据已保存到: {parquet_path}")
        
        # 保存JSONL格式（用于兼容性）
        jsonl_path = output_path / "chunks.jsonl"
        with open(jsonl_path, 'w', encoding='utf-8') as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
        logger.info(f"JSONL格式已保存到: {jsonl_path}")
        
        # 保存元数据
        metadata = {
            'base_url': base_url,
            'total_chunks': len(chunks),
            'total_tokens': sum(chunk['token_count'] for chunk in chunks),
            'avg_tokens_per_chunk': sum(chunk['token_count'] for chunk in chunks) / len(chunks),
            'embed_model': self.embed_model_path,
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'percentile_threshold': self.percentile_threshold
        }
        
        metadata_path = output_path / "metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        logger.info(f"元数据已保存到: {metadata_path}")


def main():
    parser = argparse.ArgumentParser(description="IsaacLab/IsaacSim 文档智能分块工具")
    parser.add_argument("--port", type=int, required=True, choices=[8080, 8090], 
                       help="文档服务器端口 (8080=IsaacSim, 8090=IsaacLab)")
    parser.add_argument("--output-dir", type=str, required=True,
                       help="输出目录路径")
    parser.add_argument("--gpus", type=str, default=None,
                       help="使用的GPU列表，用逗号分隔，如 '0,1,2,3'")
    parser.add_argument("--limit-pages", type=int, default=0,
                       help="限制处理的页面数量 (0=全部)")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE_TOKENS,
                       help="分块大小 (token数)")
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP_TOKENS,
                       help="分块重叠大小 (token数)")
    parser.add_argument("--percentile-threshold", type=int, default=PERCENTILE_THRESHOLD,
                       help="语义分割阈值分位数")
    
    args = parser.parse_args()
    
    # 构建base URL
    base_url = f"http://localhost:{args.port}"
    
    # 解析GPU列表
    gpus = None
    if args.gpus:
        try:
            gpus = [int(gpu.strip()) for gpu in args.gpus.split(',')]
        except ValueError:
            logger.error("GPU列表格式错误，应为逗号分隔的数字")
            return
    
    # 创建分块器
    chunker = IsaacDocChunker(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        percentile_threshold=args.percentile_threshold
    )
    
    # 处理文档
    chunker.process_documents(
        base_url=base_url,
        output_dir=args.output_dir,
        gpus=gpus,
        limit_pages=args.limit_pages
    )


if __name__ == "__main__":
    main()
