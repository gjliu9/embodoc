#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IsaacLab RAG 查询示例
-------------------
展示如何使用RAG系统查询IsaacLab相关API和文档
"""

from query_isaaclab import IsaacLabRAG
from pathlib import Path

def main():
    # 初始化RAG系统
    print("🚀 初始化IsaacLab RAG系统...")
    rag = IsaacLabRAG(Path("./rag_isaaclab"))
    
    # 示例查询列表
    queries = [
        {
            "title": "1. 如何创建机器人环境",
            "query": "如何创建机器人环境",
            "type": "semantic"
        },
        {
            "title": "2. 搜索ActuatorBase API",
            "query": "ActuatorBase",
            "type": "api"
        },
        {
            "title": "3. 强化学习相关文档",
            "query": "强化学习",
            "type": "semantic"
        },
        {
            "title": "4. 传感器相关API",
            "query": "sensor",
            "type": "api"
        },
        {
            "title": "5. 混合搜索：机器人控制",
            "query": "机器人控制",
            "type": "hybrid"
        }
    ]
    
    for example in queries:
        print(f"\n{'='*60}")
        print(f"📋 {example['title']}")
        print(f"🔍 查询: {example['query']}")
        print('='*60)
        
        if example['type'] == 'api':
            # API符号搜索
            results = rag.search_api_symbols(example['query'])
            formatted_results = []
            for result in results[:5]:
                formatted_results.append({
                    "type": "api",
                    "symbol": result["symbol"],
                    "url": result["url"],
                    "match_type": result["match_type"],
                    "score": 1.0 if result["match_type"] == "exact" else 0.8
                })
        elif example['type'] == 'semantic':
            # 语义搜索
            results = rag.search_semantic(example['query'], top_k=3)
            formatted_results = []
            for result in results:
                formatted_results.append({
                    "type": "semantic",
                    "rank": result["rank"],
                    "score": result["score"],
                    "chunk": result["chunk"],
                    "text_preview": result["text_preview"]
                })
        else:
            # 混合搜索
            formatted_results = rag.search_hybrid(example['query'], top_k=3)
        
        # 显示结果
        print(rag.format_results(formatted_results, show_code=True))
        
        # 暂停一下，让用户看清楚结果
        try:
            input("\n按回车键继续下一个查询...")
        except EOFError:
            # 在非交互式环境中自动继续
            pass
    
    print(f"\n{'='*60}")
    print("🎉 示例查询完成！")
    print("💡 提示：使用 'python query_isaaclab.py --interactive' 进入交互模式")
    print("📖 更多用法：python query_isaaclab.py --help")

if __name__ == "__main__":
    main()
