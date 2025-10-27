#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IsaacLab RAG 系统演示
-------------------
快速演示RAG系统的各种查询功能
"""

from query_isaaclab import IsaacLabRAG
from pathlib import Path

def demo_queries():
    """演示各种查询功能"""
    print("🚀 IsaacLab RAG 系统演示")
    print("=" * 60)
    
    # 初始化RAG系统
    rag = IsaacLabRAG(Path("./rag_isaaclab"))
    
    # 演示查询
    demos = [
        {
            "title": "🔍 语义搜索：如何创建机器人环境",
            "query": "如何创建机器人环境",
            "type": "semantic"
        },
        {
            "title": "🔧 API搜索：ActuatorBase相关API",
            "query": "ActuatorBase",
            "type": "api"
        },
        {
            "title": "🤖 混合搜索：强化学习环境",
            "query": "强化学习环境",
            "type": "hybrid"
        }
    ]
    
    for i, demo in enumerate(demos, 1):
        print(f"\n{demo['title']}")
        print("-" * 50)
        
        if demo['type'] == 'semantic':
            results = rag.search_semantic(demo['query'], top_k=2)
            formatted_results = []
            for result in results:
                formatted_results.append({
                    "type": "semantic",
                    "rank": result["rank"],
                    "score": result["score"],
                    "chunk": result["chunk"],
                    "text_preview": result["text_preview"]
                })
        elif demo['type'] == 'api':
            results = rag.search_api_symbols(demo['query'])
            formatted_results = []
            for result in results[:3]:
                formatted_results.append({
                    "type": "api",
                    "symbol": result["symbol"],
                    "url": result["url"],
                    "match_type": result["match_type"],
                    "score": 1.0 if result["match_type"] == "exact" else 0.8
                })
        else:  # hybrid
            formatted_results = rag.search_hybrid(demo['query'], top_k=2)
        
        # 显示结果
        print(rag.format_results(formatted_results, show_code=False))
    
    print(f"\n{'='*60}")
    print("🎉 演示完成！")
    print("\n💡 更多功能：")
    print("  - 交互式查询: python query_isaaclab.py --interactive")
    print("  - 命令行查询: python query_isaaclab.py --query '你的问题'")
    print("  - 查看帮助: python query_isaaclab.py --help")

if __name__ == "__main__":
    demo_queries()
