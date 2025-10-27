#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IsaacLab RAG 查询系统
-------------------
基于向量检索的IsaacLab文档智能查询系统

功能特性：
- 语义搜索：基于BGE-M3向量的智能检索
- API符号查找：精确匹配API类名、方法名
- 混合检索：结合向量搜索和关键词匹配
- 结果排序：按相关度和文档类型排序
- 上下文展示：显示相关代码示例和文档片段

使用方法：
    python query_isaaclab.py --query "如何创建机器人环境"
    python query_isaaclab.py --query "ActuatorBase" --api-search
    python query_isaaclab.py --query "强化学习" --top-k 10
    python query_isaaclab.py --interactive  # 交互式查询模式

依赖安装：
    pip install faiss-cpu sentence-transformers numpy
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

# 可选依赖
try:
    import faiss
except ImportError:
    faiss = None
    print("警告: faiss未安装，将使用numpy进行相似度计算")


class IsaacLabRAG:
    """IsaacLab RAG查询系统"""
    
    def __init__(self, data_dir: Path = Path("./rag_isaaclab")):
        self.data_dir = Path(data_dir)
        self.chunks = []
        self.api_symbols = {}
        self.embeddings = None
        self.faiss_index = None
        self.model = None
        self.manifest = {}
        
        # 加载数据
        self._load_data()
    
    def _load_data(self):
        """加载所有必要的数据"""
        print("正在加载IsaacLab RAG数据...")
        
        # 加载manifest
        manifest_path = self.data_dir / "manifest.json"
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as f:
                self.manifest = json.load(f)
            print(f"  - 数据源: {self.manifest.get('source', 'unknown')}")
            print(f"  - 页面数: {self.manifest.get('num_pages', 0)}")
            print(f"  - 分块数: {self.manifest.get('num_chunks', 0)}")
            print(f"  - 嵌入模型: {self.manifest.get('embed_model', 'unknown')}")
        
        # 加载分块数据
        chunks_path = self.data_dir / "chunks.jsonl"
        if chunks_path.exists():
            with chunks_path.open("r", encoding="utf-8") as f:
                for line in f:
                    chunk_data = json.loads(line.strip())
                    self.chunks.append(chunk_data)
            print(f"  - 加载分块: {len(self.chunks)}")
        
        # 加载API符号
        api_path = self.data_dir / "api_symbols.json"
        if api_path.exists():
            with api_path.open("r", encoding="utf-8") as f:
                self.api_symbols = json.load(f)
            print(f"  - 加载API符号: {len(self.api_symbols)}")
        
        # 加载嵌入向量
        embeddings_path = self.data_dir / "embeddings.npy"
        if embeddings_path.exists():
            self.embeddings = np.load(embeddings_path)
            print(f"  - 嵌入向量形状: {self.embeddings.shape}")
        
        # 加载FAISS索引
        if faiss is not None:
            faiss_path = self.data_dir / "faiss.index"
            if faiss_path.exists():
                self.faiss_index = faiss.read_index(str(faiss_path))
                print(f"  - FAISS索引: {self.faiss_index.ntotal} 个向量")
        
        # 加载嵌入模型
        self._load_embedding_model()
        
        print("✅ 数据加载完成")
    
    def _load_embedding_model(self):
        """加载嵌入模型"""
        model_name = self.manifest.get("embed_model", "BAAI/bge-m3")
        
        # 首先尝试本地模型
        local_model_path = Path(__file__).parent / "bge-m3"
        if local_model_path.exists():
            try:
                self.model = SentenceTransformer(str(local_model_path))
                print(f"  - 使用本地模型: {local_model_path}")
                return
            except Exception as e:
                print(f"  - 本地模型加载失败: {e}")
        
        # 回退到网络下载
        try:
            print(f"  - 从网络加载模型: {model_name}")
            self.model = SentenceTransformer(model_name)
        except Exception as e:
            print(f"  - 模型加载失败: {e}")
            self.model = None
    
    def search_api_symbols(self, query: str, exact_match: bool = False) -> List[Dict]:
        """搜索API符号"""
        results = []
        query_lower = query.lower()
        
        for symbol, url in self.api_symbols.items():
            if exact_match:
                if query_lower == symbol.lower():
                    results.append({
                        "symbol": symbol,
                        "url": url,
                        "match_type": "exact"
                    })
            else:
                if query_lower in symbol.lower():
                    results.append({
                        "symbol": symbol,
                        "url": url,
                        "match_type": "partial"
                    })
        
        # 按匹配类型和长度排序
        results.sort(key=lambda x: (x["match_type"] == "exact", len(x["symbol"])))
        return results
    
    def search_semantic(self, query: str, top_k: int = 5) -> List[Dict]:
        """语义搜索"""
        if self.model is None or self.embeddings is None:
            print("错误: 嵌入模型或向量数据未加载")
            return []
        
        # 计算查询向量
        query_embedding = self.model.encode([query], normalize_embeddings=True)
        query_embedding = np.asarray(query_embedding, dtype=np.float32)
        
        # 使用FAISS或numpy进行搜索
        if self.faiss_index is not None:
            scores, indices = self.faiss_index.search(query_embedding, top_k)
            scores = scores[0]
            indices = indices[0]
        else:
            # 使用numpy计算相似度
            similarities = np.dot(self.embeddings, query_embedding.T).flatten()
            indices = np.argsort(similarities)[::-1][:top_k]
            scores = similarities[indices]
        
        # 构建结果
        results = []
        for i, (score, idx) in enumerate(zip(scores, indices)):
            if idx < len(self.chunks):
                chunk = self.chunks[idx]
                results.append({
                    "rank": i + 1,
                    "score": float(score),
                    "chunk": chunk,
                    "text_preview": chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"]
                })
        
        return results
    
    def search_hybrid(self, query: str, top_k: int = 5, api_weight: float = 0.3) -> List[Dict]:
        """混合搜索：结合语义搜索和API符号搜索"""
        results = []
        
        # 语义搜索
        semantic_results = self.search_semantic(query, top_k * 2)
        
        # API符号搜索
        api_results = self.search_api_symbols(query)
        
        # 合并结果
        seen_urls = set()
        
        # 添加API符号结果
        for api_result in api_results[:3]:  # 最多3个API结果
            if api_result["url"] not in seen_urls:
                results.append({
                    "type": "api",
                    "symbol": api_result["symbol"],
                    "url": api_result["url"],
                    "match_type": api_result["match_type"],
                    "score": 1.0 if api_result["match_type"] == "exact" else 0.8
                })
                seen_urls.add(api_result["url"])
        
        # 添加语义搜索结果
        for semantic_result in semantic_results:
            chunk = semantic_result["chunk"]
            if chunk["url"] not in seen_urls:
                results.append({
                    "type": "semantic",
                    "rank": semantic_result["rank"],
                    "score": semantic_result["score"],
                    "chunk": chunk,
                    "text_preview": semantic_result["text_preview"]
                })
                seen_urls.add(chunk["url"])
        
        # 按分数排序
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
    
    def format_results(self, results: List[Dict], show_code: bool = True) -> str:
        """格式化搜索结果"""
        if not results:
            return "未找到相关结果。"
        
        output = []
        for i, result in enumerate(results, 1):
            if result["type"] == "api":
                output.append(f"🔧 API符号 {i}: {result['symbol']}")
                output.append(f"   URL: {result['url']}")
                output.append(f"   匹配类型: {result['match_type']}")
            else:
                chunk = result["chunk"]
                output.append(f"📄 文档 {i}: {chunk['title']}")
                output.append(f"   URL: {chunk['url']}")
                output.append(f"   类型: {chunk['kind']}")
                output.append(f"   相关度: {result['score']:.3f}")
                output.append(f"   内容预览: {result['text_preview']}")
                
                # 显示代码块
                if show_code and chunk.get("code_blocks"):
                    output.append("   💻 代码示例:")
                    for j, code in enumerate(chunk["code_blocks"][:2], 1):  # 最多显示2个代码块
                        code_preview = code[:300] + "..." if len(code) > 300 else code
                        output.append(f"      {j}. {code_preview}")
            
            output.append("")  # 空行分隔
        
        return "\n".join(output)
    
    def interactive_mode(self):
        """交互式查询模式"""
        print("🚀 IsaacLab RAG 交互式查询系统")
        print("输入 'quit' 或 'exit' 退出")
        print("输入 'help' 查看帮助")
        print("-" * 50)
        
        while True:
            try:
                query = input("\n🔍 请输入查询: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("👋 再见！")
                    break
                
                if query.lower() == 'help':
                    print("""
📖 帮助信息:
- 直接输入问题: 进行语义搜索
- 输入 'api:符号名': 搜索API符号
- 输入 'exact:符号名': 精确匹配API符号
- 输入 'top:数字': 设置返回结果数量
- 输入 'code:on/off': 开启/关闭代码显示
                    """)
                    continue
                
                if not query:
                    continue
                
                # 解析命令
                top_k = 5
                show_code = True
                search_type = "hybrid"
                
                if query.startswith("api:"):
                    search_type = "api"
                    query = query[4:].strip()
                elif query.startswith("exact:"):
                    search_type = "exact"
                    query = query[6:].strip()
                elif query.startswith("top:"):
                    try:
                        top_k = int(query[4:].strip())
                        query = input("请输入查询: ").strip()
                    except ValueError:
                        print("❌ 无效的数字")
                        continue
                elif query.startswith("code:"):
                    code_setting = query[5:].strip().lower()
                    show_code = code_setting in ['on', 'true', '1', 'yes']
                    query = input("请输入查询: ").strip()
                
                # 执行搜索
                print(f"\n🔍 搜索: {query}")
                print("=" * 50)
                
                if search_type == "api":
                    results = self.search_api_symbols(query)
                    formatted_results = []
                    for result in results[:top_k]:
                        formatted_results.append({
                            "type": "api",
                            "symbol": result["symbol"],
                            "url": result["url"],
                            "match_type": result["match_type"],
                            "score": 1.0 if result["match_type"] == "exact" else 0.8
                        })
                elif search_type == "exact":
                    results = self.search_api_symbols(query, exact_match=True)
                    formatted_results = []
                    for result in results[:top_k]:
                        formatted_results.append({
                            "type": "api",
                            "symbol": result["symbol"],
                            "url": result["url"],
                            "match_type": result["match_type"],
                            "score": 1.0
                        })
                else:
                    formatted_results = self.search_hybrid(query, top_k)
                
                print(self.format_results(formatted_results, show_code))
                
            except KeyboardInterrupt:
                print("\n👋 再见！")
                break
            except Exception as e:
                print(f"❌ 查询出错: {e}")


def main():
    parser = argparse.ArgumentParser(description="IsaacLab RAG 查询系统")
    parser.add_argument("--query", type=str, help="查询问题")
    parser.add_argument("--data-dir", type=Path, default=Path("./rag_isaaclab"), 
                       help="RAG数据目录")
    parser.add_argument("--top-k", type=int, default=5, help="返回结果数量")
    parser.add_argument("--api-search", action="store_true", help="仅搜索API符号")
    parser.add_argument("--exact-match", action="store_true", help="精确匹配API符号")
    parser.add_argument("--interactive", action="store_true", help="交互式模式")
    parser.add_argument("--no-code", action="store_true", help="不显示代码示例")
    
    args = parser.parse_args()
    
    # 检查数据目录
    if not args.data_dir.exists():
        print(f"❌ 数据目录不存在: {args.data_dir}")
        print("请先运行 ingest_isaaclab.py 生成RAG数据")
        sys.exit(1)
    
    # 初始化RAG系统
    try:
        rag = IsaacLabRAG(args.data_dir)
    except Exception as e:
        print(f"❌ 初始化RAG系统失败: {e}")
        sys.exit(1)
    
    # 交互式模式
    if args.interactive:
        rag.interactive_mode()
        return
    
    # 命令行查询
    if not args.query:
        print("❌ 请提供查询问题或使用 --interactive 进入交互模式")
        sys.exit(1)
    
    print(f"🔍 查询: {args.query}")
    print("=" * 50)
    
    # 执行搜索
    if args.api_search:
        results = rag.search_api_symbols(args.query, args.exact_match)
        formatted_results = []
        for result in results[:args.top_k]:
            formatted_results.append({
                "type": "api",
                "symbol": result["symbol"],
                "url": result["url"],
                "match_type": result["match_type"],
                "score": 1.0 if result["match_type"] == "exact" else 0.8
            })
    else:
        formatted_results = rag.search_hybrid(args.query, args.top_k)
    
    # 显示结果
    print(rag.format_results(formatted_results, not args.no_code))


if __name__ == "__main__":
    main()
