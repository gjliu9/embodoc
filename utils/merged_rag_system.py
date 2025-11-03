#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
合并RAG系统
-----------
支持多个RAG数据源的合并搜索和查询
"""

import json
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import jsonlines
from sentence_transformers import SentenceTransformer
import time


@dataclass
class SearchResult:
    """搜索结果数据类"""
    title: str
    url: str
    content: str
    kind: str
    relevance: float
    source: str  # 新增：数据源标识


class MergedRAGSystem:
    """合并RAG系统"""
    
    def __init__(self, data_dirs: List[Path]):
        """
        初始化合并RAG系统
        
        Args:
            data_dirs: RAG数据目录列表
        """
        self.data_dirs = data_dirs
        self.rag_systems = {}
        self.merged_index = None
        self.merged_embeddings = None
        self.merged_chunks = []
        self.merged_api_symbols = {}
        self.embed_model = None
        self.embed_dim = None
        
    def load_rag_data(self) -> Dict[str, Any]:
        """加载所有RAG数据"""
        print("正在加载合并RAG数据...")
        
        all_chunks = []
        all_embeddings = []
        all_api_symbols = {}
        total_pages = 0
        total_chunks = 0
        
        # 加载每个数据源
        for data_dir in self.data_dirs:
            if not data_dir.exists():
                print(f"⚠️ 数据目录不存在: {data_dir}")
                continue
                
            print(f"  - 加载数据源: {data_dir.name}")
            
            # 加载manifest
            manifest_path = data_dir / "manifest.json"
            if not manifest_path.exists():
                print(f"⚠️ 缺少manifest文件: {manifest_path}")
                continue
                
            with open(manifest_path, 'r', encoding='utf-8') as f:
                manifest = json.load(f)
            
            print(f"    - 页面数: {manifest['num_pages']}")
            print(f"    - 分块数: {manifest['num_chunks']}")
            print(f"    - 嵌入模型: {manifest['embed_model']}")
            
            total_pages += manifest['num_pages']
            total_chunks += manifest['num_chunks']
            
            # 设置嵌入模型
            if self.embed_model is None:
                self.embed_model = manifest['embed_model']
                self.embed_dim = 1024  # BAAI/bge-m3的维度
            
            # 加载分块数据
            chunks_path = data_dir / "chunks.jsonl"
            if chunks_path.exists():
                with jsonlines.open(chunks_path) as reader:
                    for chunk in reader:
                        chunk['source'] = data_dir.name  # 添加数据源标识
                        all_chunks.append(chunk)
            
            # 加载嵌入向量
            embeddings_path = data_dir / "embeddings.npy"
            if embeddings_path.exists():
                embeddings = np.load(embeddings_path)
                all_embeddings.append(embeddings)
            
            # 加载API符号
            api_symbols_path = data_dir / "api_symbols.json"
            if api_symbols_path.exists():
                with open(api_symbols_path, 'r', encoding='utf-8') as f:
                    api_symbols = json.load(f)
                    # 为API符号添加数据源标识
                    for symbol, info in api_symbols.items():
                        if isinstance(info, dict):
                            info['source'] = data_dir.name
                            all_api_symbols[f"{data_dir.name}:{symbol}"] = info
                        else:
                            # 如果info不是字典，创建一个新的字典
                            all_api_symbols[f"{data_dir.name}:{symbol}"] = {
                                'description': str(info),
                                'source': data_dir.name
                            }
        
        # 合并所有数据
        if not all_chunks:
            raise ValueError("没有找到有效的RAG数据")
        
        self.merged_chunks = all_chunks
        
        if all_embeddings:
            self.merged_embeddings = np.vstack(all_embeddings)
            print(f"  - 合并嵌入向量形状: {self.merged_embeddings.shape}")
        else:
            raise ValueError("没有找到嵌入向量数据")
        
        self.merged_api_symbols = all_api_symbols
        
        # 构建合并的FAISS索引
        print("  - 构建合并FAISS索引...")
        self.merged_index = faiss.IndexFlatIP(self.embed_dim)
        self.merged_index.add(self.merged_embeddings.astype('float32'))
        
        # 加载嵌入模型（如果尚未提供）
        if self.model is None:
            print(f"加载嵌入模型: {self.embed_model}")
            if self.embed_model and "bge-m3" in self.embed_model:
                model_path = Path("./bge-m3")
                if model_path.exists():
                    model = SentenceTransformer(str(model_path))
                    print(f"加载本地嵌入模型: {model_path}")
                else:
                    model = SentenceTransformer(self.embed_model)
            else:
                model = SentenceTransformer(self.embed_model)
            self.model = model
            print(f"加载嵌入模型完成: {self.model}")

        print(f"✅ 数据加载完成")
        print(f"  - 总页面数: {total_pages}")
        print(f"  - 总分块数: {total_chunks}")
        print(f"  - 嵌入模型: {self.embed_model}")
        print(f"  - 合并分块: {len(self.merged_chunks)}")
        print(f"  - 合并API符号: {len(self.merged_api_symbols)}")
        print(f"  - 嵌入向量形状: {self.merged_embeddings.shape}")
        print(f"  - FAISS索引: {self.merged_index.ntotal} 个向量")
        
        return {
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "embed_model": self.embed_model,
            "merged_chunks": len(self.merged_chunks),
            "merged_api_symbols": len(self.merged_api_symbols),
            "embedding_shape": self.merged_embeddings.shape,
            "faiss_index_size": self.merged_index.ntotal
        }
    
    def search_semantic(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """语义搜索"""
        if self.merged_index is None:
            raise ValueError("请先加载RAG数据")
        
        model = self.model
        
        # 计算查询向量
        query_embedding = model.encode([query], normalize_embeddings=True)
        
        # 搜索
        scores, indices = self.merged_index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.merged_chunks):
                chunk = self.merged_chunks[idx]
                result = SearchResult(
                    title=chunk.get('title', ''),
                    url=chunk.get('url', ''),
                    content=chunk.get('text', chunk.get('content', '')),
                    kind=chunk.get('kind', ''),
                    relevance=float(score),
                    source=chunk.get('source', 'unknown')
                )
                results.append(result)
        
        return results
    
    def search_api_symbols(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """API符号搜索"""
        if not self.merged_api_symbols:
            return []
        
        query_lower = query.lower()
        results = []
        
        for symbol, info in self.merged_api_symbols.items():
            if query_lower in symbol.lower() or query_lower in info.get('description', '').lower():
                result = SearchResult(
                    title=info.get('title', symbol),
                    url=info.get('url', ''),
                    content=info.get('description', ''),
                    kind=info.get('kind', 'api'),
                    relevance=1.0,  # 精确匹配
                    source=info.get('source', 'unknown')
                )
                results.append(result)
        
        # 按相关性排序
        results.sort(key=lambda x: x.relevance, reverse=True)
        return results[:top_k]
    
    def search_hybrid(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """混合搜索"""
        # 语义搜索
        semantic_results = self.search_semantic(query, top_k)
        
        # API符号搜索
        api_results = self.search_api_symbols(query, top_k)
        
        # 合并结果
        all_results = semantic_results + api_results
        
        # 去重（基于URL）
        seen_urls = set()
        unique_results = []
        for result in all_results:
            # if result.url not in seen_urls:
            seen_urls.add(result.url)
            unique_results.append(result)
        
        # 按相关性排序
        unique_results.sort(key=lambda x: x.relevance, reverse=True)
        
        return unique_results[:top_k]
    
    def format_results(self, results: List[SearchResult]) -> str:
        """格式化搜索结果"""
        if not results:
            return "没有找到相关文档。"
        
        formatted = []
        for i, result in enumerate(results, 1):
            source_mark = f"[{result.source}]" if result.source else ""
            formatted.append(f"文档 {i}: {result.title} {source_mark}")
            formatted.append(f"URL: {result.url}")
            formatted.append(f"类型: {result.kind}")
            formatted.append(f"相关性: {result.relevance:.3f}")
            formatted.append(f"内容: {result.content[:200]}...")
            formatted.append("-" * 50)
        
        return "\n".join(formatted)
    
    def get_source_stats(self) -> Dict[str, Any]:
        """获取各数据源统计信息"""
        stats = {}
        for data_dir in self.data_dirs:
            if data_dir.exists():
                manifest_path = data_dir / "manifest.json"
                if manifest_path.exists():
                    with open(manifest_path, 'r', encoding='utf-8') as f:
                        manifest = json.load(f)
                    stats[data_dir.name] = {
                        "pages": manifest.get('num_pages', 0),
                        "chunks": manifest.get('num_chunks', 0),
                        "base_url": manifest.get('base_url', ''),
                        "created_at": manifest.get('created_at', '')
                    }
        return stats


def main():
    """测试合并RAG系统"""
    # 数据目录
    data_dirs = [
        Path("./rag_isaaclab"),
        Path("./rag_isaacsim")
    ]
    
    # 初始化系统
    rag_system = MergedRAGSystem(data_dirs)
    
    # 加载数据
    stats = rag_system.load_rag_data()
    print(f"\n📊 数据源统计:")
    source_stats = rag_system.get_source_stats()
    for source, info in source_stats.items():
        print(f"  - {source}: {info['pages']} 页面, {info['chunks']} 分块")
    
    # 测试搜索
    test_queries = [
        "如何创建机器人环境？",
        "什么是IsaacLab？",
        "如何配置传感器？",
        "ActuatorBase类有哪些方法？"
    ]
    
    for query in test_queries:
        print(f"\n🔍 查询: {query}")
        print("=" * 60)
        
        # 混合搜索
        results = rag_system.search_hybrid(query, top_k=3)
        
        print(f"📚 找到 {len(results)} 个相关文档")
        for i, result in enumerate(results, 1):
            print(f"{i}. {result.title} [{result.source}] (相关性: {result.relevance:.3f})")
            print(f"   {result.url}")
            print(f"   {result.content[:100]}...")
            print()


if __name__ == "__main__":
    main()
