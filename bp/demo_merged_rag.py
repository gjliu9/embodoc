#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
合并RAG系统演示
---------------
展示如何使用合并RAG系统同时搜索IsaacLab和Isaac Sim文档
"""

from rag_qa_system import RAGQASystem
from pathlib import Path
import time


def demo_merged_rag():
    """演示合并RAG系统"""
    print("🚀 合并RAG系统演示")
    print("=" * 60)
    
    # 初始化合并RAG系统
    print("📚 初始化合并RAG系统...")
    qa_system = RAGQASystem(
        rag_data_dir=Path("./rag_isaaclab"),
        use_merged=True,
        additional_data_dirs=[Path("./rag_isaacsim")]
    )
    
    # 设置大模型
    qa_system.setup_llm("openai")
    
    # 演示问题
    questions = [
        "什么是IsaacLab？",
        "如何创建机器人环境？",
        "如何配置传感器？",
        "Isaac Sim有哪些功能？"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*60}")
        print(f"📝 问题 {i}: {question}")
        print("="*60)
        
        start_time = time.time()
        result = qa_system.ask(question, top_k=3, debug_prompt=False)
        end_time = time.time()
        
        print(f"🤖 回答:")
        print(result["answer"][:300] + "..." if len(result["answer"]) > 300 else result["answer"])
        
        print(f"\n📚 参考来源:")
        for j, source in enumerate(result["sources"][:3], 1):
            if "title" in source:
                source_mark = f" [{source.get('source', '')}]" if source.get('source') else ""
                print(f"  {j}. {source['title']} ({source['type']}){source_mark}")
                print(f"     {source['url']}")
            else:
                print(f"  {j}. {source['symbol']} (API)")
                print(f"     {source['url']}")
        
        print(f"\n⏱️ 响应时间: {end_time - start_time:.2f}秒")
        print(f"📊 检索到 {len(result['sources'])} 个相关文档")
        
        # 等待用户确认
        input(f"\n按回车键继续下一个问题...")


def compare_single_vs_merged():
    """比较单一RAG和合并RAG的结果"""
    print("\n🔍 单一RAG vs 合并RAG 对比演示")
    print("=" * 60)
    
    question = "如何创建机器人环境？"
    
    # 单一RAG系统（IsaacLab）
    print("📚 单一RAG系统（仅IsaacLab）:")
    print("-" * 40)
    qa_single = RAGQASystem(Path("./rag_isaaclab"), use_merged=False)
    qa_single.setup_llm("openai")
    
    start_time = time.time()
    result_single = qa_single.ask(question, top_k=3)
    end_time = time.time()
    
    print(f"检索到 {len(result_single['sources'])} 个相关文档")
    for i, source in enumerate(result_single['sources'][:2], 1):
        print(f"  {i}. {source['title']} ({source['type']})")
    print(f"响应时间: {end_time - start_time:.2f}秒")
    
    # 合并RAG系统
    print(f"\n📚 合并RAG系统（IsaacLab + Isaac Sim）:")
    print("-" * 40)
    qa_merged = RAGQASystem(
        rag_data_dir=Path("./rag_isaaclab"),
        use_merged=True,
        additional_data_dirs=[Path("./rag_isaacsim")]
    )
    qa_merged.setup_llm("openai")
    
    start_time = time.time()
    result_merged = qa_merged.ask(question, top_k=3)
    end_time = time.time()
    
    print(f"检索到 {len(result_merged['sources'])} 个相关文档")
    for i, source in enumerate(result_merged['sources'][:2], 1):
        source_mark = f" [{source.get('source', '')}]" if source.get('source') else ""
        print(f"  {i}. {source['title']} ({source['type']}){source_mark}")
    print(f"响应时间: {end_time - start_time:.2f}秒")
    
    print(f"\n💡 对比结果:")
    print(f"  - 单一RAG: {len(result_single['sources'])} 个文档")
    print(f"  - 合并RAG: {len(result_merged['sources'])} 个文档")
    print(f"  - 数据源覆盖: 合并RAG可以同时搜索IsaacLab和Isaac Sim文档")


def demo_source_identification():
    """演示数据源标识功能"""
    print("\n🏷️ 数据源标识演示")
    print("=" * 60)
    
    qa_system = RAGQASystem(
        rag_data_dir=Path("./rag_isaaclab"),
        use_merged=True,
        additional_data_dirs=[Path("./rag_isaacsim")]
    )
    qa_system.setup_llm("openai")
    
    question = "IsaacLab和Isaac Sim有什么区别？"
    
    print(f"🤔 问题: {question}")
    print("-" * 40)
    
    result = qa_system.ask(question, top_k=5)
    
    print(f"📚 检索结果（按数据源分类）:")
    
    # 按数据源分类显示结果
    isaaclab_sources = []
    isaacsim_sources = []
    
    for source in result['sources']:
        if source.get('source') == 'rag_isaaclab':
            isaaclab_sources.append(source)
        elif source.get('source') == 'rag_isaacsim':
            isaacsim_sources.append(source)
    
    print(f"\n📖 IsaacLab文档 ({len(isaaclab_sources)} 个):")
    for i, source in enumerate(isaaclab_sources[:3], 1):
        print(f"  {i}. {source['title']} ({source['type']})")
        print(f"     {source['url']}")
    
    print(f"\n📖 Isaac Sim文档 ({len(isaacsim_sources)} 个):")
    for i, source in enumerate(isaacsim_sources[:3], 1):
        print(f"  {i}. {source['title']} ({source['type']})")
        print(f"     {source['url']}")


def main():
    """主函数"""
    print("🚀 IsaacLab + Isaac Sim 合并RAG系统演示")
    print("=" * 80)
    
    try:
        # 基本功能演示
        demo_merged_rag()
        
        # 对比演示
        compare_single_vs_merged()
        
        # 数据源标识演示
        demo_source_identification()
        
        print("\n" + "="*80)
        print("🎉 合并RAG系统演示完成！")
        print("="*80)
        
        print("\n💡 合并RAG系统优势:")
        print("1. 同时搜索多个数据源，覆盖面更广")
        print("2. 自动去重，避免重复结果")
        print("3. 数据源标识，清楚知道结果来源")
        print("4. 统一接口，使用简单")
        print("5. 支持混合搜索（语义+API符号）")
        
        print("\n🚀 使用方法:")
        print("• 命令行: python rag_qa_system.py --query '问题' --use-merged --additional-data-dirs ./rag_isaacsim")
        print("• 交互式: python rag_qa_system.py --interactive --use-merged --additional-data-dirs ./rag_isaacsim")
        print("• 编程接口: RAGQASystem(use_merged=True, additional_data_dirs=[...])")
        
    except Exception as e:
        print(f"❌ 演示失败: {e}")
        print("💡 请确保:")
        print("  1. 已正确配置API密钥")
        print("  2. RAG数据已加载")
        print("  3. 网络连接正常")


if __name__ == "__main__":
    main()
