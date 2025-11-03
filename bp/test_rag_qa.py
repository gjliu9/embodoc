#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG + LLM 问答系统测试
--------------------
测试RAG检索和问答系统的基本功能
"""

from rag_qa_system import RAGQASystem
from pathlib import Path
import json


def test_rag_retrieval():
    """测试RAG检索功能"""
    print("🔍 测试RAG检索功能")
    print("=" * 40)
    
    qa_system = RAGQASystem(Path("./rag_isaaclab"))
    
    test_queries = [
        "如何创建机器人环境",
        "ActuatorBase",
        "强化学习"
    ]
    
    for query in test_queries:
        print(f"\n📝 查询: {query}")
        results = qa_system.rag.search_hybrid(query, top_k=2)
        
        if results:
            print(f"✅ 找到 {len(results)} 个相关结果")
            for i, result in enumerate(results, 1):
                if result["type"] == "semantic":
                    print(f"  {i}. {result['chunk']['title']} (相关度: {result['score']:.3f})")
                else:
                    print(f"  {i}. {result['symbol']} (API)")
        else:
            print("❌ 没有找到相关结果")
    
    print("\n✅ RAG检索测试完成")


def test_context_formatting():
    """测试上下文格式化功能"""
    print("\n📝 测试上下文格式化功能")
    print("=" * 40)
    
    qa_system = RAGQASystem(Path("./rag_isaaclab"))
    
    # 获取检索结果
    results = qa_system.rag.search_hybrid("如何创建机器人环境", top_k=3)
    
    # 格式化上下文
    context = qa_system.format_context(results, max_context_length=1000)
    
    print(f"📊 上下文长度: {len(context)} 字符")
    print(f"📄 上下文预览:")
    print("-" * 30)
    print(context[:500] + "..." if len(context) > 500 else context)
    
    print("\n✅ 上下文格式化测试完成")


def test_llm_config():
    """测试大模型配置"""
    print("\n⚙️ 测试大模型配置")
    print("=" * 40)
    
    config_path = "llm_config.json"
    
    if not Path(config_path).exists():
        print("❌ 配置文件不存在")
        return
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    print(f"📋 默认提供商: {config.get('default_provider', 'unknown')}")
    print(f"📋 支持的提供商: {list(config['providers'].keys())}")
    
    # 检查API密钥
    for provider, provider_config in config["providers"].items():
        api_key = provider_config.get("api_key", "")
        if api_key and not api_key.startswith("your-"):
            print(f"✅ {provider}: API密钥已配置")
        else:
            print(f"❌ {provider}: API密钥未配置")
    
    print("\n✅ 大模型配置测试完成")


def test_qa_system_initialization():
    """测试问答系统初始化"""
    print("\n🚀 测试问答系统初始化")
    print("=" * 40)
    
    try:
        qa_system = RAGQASystem(Path("./rag_isaaclab"))
        print("✅ RAG系统初始化成功")
        
        # 测试检索功能
        results = qa_system.rag.search_hybrid("测试", top_k=1)
        print(f"✅ 检索功能正常 (找到 {len(results)} 个结果)")
        
        # 测试上下文格式化
        if results:
            context = qa_system.format_context(results)
            print(f"✅ 上下文格式化正常 (长度: {len(context)})")
        
        print("✅ 问答系统初始化测试完成")
        
    except Exception as e:
        print(f"❌ 初始化失败: {e}")


def main():
    print("🧪 RAG + LLM 问答系统测试")
    print("=" * 50)
    
    # 运行各项测试
    test_rag_retrieval()
    test_context_formatting()
    test_llm_config()
    test_qa_system_initialization()
    
    print("\n" + "=" * 50)
    print("🎉 所有测试完成！")
    print("\n💡 下一步:")
    print("1. 配置大模型API密钥")
    print("2. 运行 python rag_qa_system.py --interactive 开始使用")
    print("3. 查看 README_RAG_QA.md 了解详细用法")


if __name__ == "__main__":
    main()
