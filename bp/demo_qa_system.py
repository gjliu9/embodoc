#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IsaacLab RAG + LLM 问答系统演示
-----------------------------
展示如何使用RAG+LLM系统进行智能问答
"""

from rag_qa_system import RAGQASystem
from pathlib import Path
import json


def demo_without_llm():
    """演示不使用大模型的RAG检索"""
    print("🔍 RAG检索演示（不使用大模型）")
    print("=" * 50)
    
    # 初始化RAG系统
    rag = RAGQASystem(Path("./rag_isaaclab"))
    
    # 示例查询
    queries = [
        "如何创建机器人环境？",
        "ActuatorBase有哪些方法？",
        "强化学习环境如何配置？"
    ]
    
    for query in queries:
        print(f"\n📝 查询: {query}")
        print("-" * 30)
        
        # 检索相关文档
        results = rag.rag.search_hybrid(query, top_k=3)
        
        # 显示检索结果
        print(rag.rag.format_results(results, show_code=True))
        print("\n" + "="*50)


def demo_with_llm():
    """演示使用大模型的问答系统"""
    print("🤖 RAG + LLM 问答系统演示")
    print("=" * 50)
    
    # 检查配置文件
    config_path = "llm_config.json"
    if not Path(config_path).exists():
        print("❌ 配置文件不存在，请先配置大模型API密钥")
        return
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    # 检查是否有有效的API密钥
    has_valid_key = False
    for provider, provider_config in config["providers"].items():
        if provider_config.get("api_key") and not provider_config["api_key"].startswith("your-"):
            has_valid_key = True
            break
    
    if not has_valid_key:
        print("❌ 没有找到有效的API密钥")
        print("请编辑 llm_config.json 文件，填入你的API密钥")
        return
    
    # 初始化问答系统
    qa_system = RAGQASystem(Path("./rag_isaaclab"), config_path)
    
    # 示例问题
    questions = [
        "如何创建一个IsaacLab强化学习环境？",
        "ActuatorBase类的主要功能是什么？",
        "如何在环境中添加传感器？"
    ]
    
    for question in questions:
        print(f"\n🤔 问题: {question}")
        print("=" * 50)
        
        try:
            # 尝试使用第一个可用的提供商
            for provider, provider_config in config["providers"].items():
                if provider_config.get("api_key") and not provider_config["api_key"].startswith("your-"):
                    qa_system.setup_llm(provider)
                    break
            else:
                print("❌ 没有可用的API密钥")
                break
            
            # 执行问答
            result = qa_system.ask(question, top_k=3)
            
            print(f"🤖 回答:")
            print(result["answer"])
            
            if result["sources"]:
                print(f"\n📚 参考来源:")
                for i, source in enumerate(result["sources"][:2], 1):
                    if "title" in source:
                        print(f"  {i}. {source['title']} ({source['type']})")
                    else:
                        print(f"  {i}. {source['symbol']} (API)")
            
            if result.get("response_time"):
                print(f"\n⏱️ 响应时间: {result['response_time']:.2f}秒")
            
        except Exception as e:
            print(f"❌ 问答失败: {e}")
        
        print("\n" + "="*50)


def show_usage_examples():
    """显示使用示例"""
    print("📖 使用示例")
    print("=" * 50)
    
    examples = [
        {
            "title": "基本问答",
            "command": "python rag_qa_system.py --query '如何创建机器人环境'"
        },
        {
            "title": "交互式问答",
            "command": "python rag_qa_system.py --interactive --provider openai"
        },
        {
            "title": "使用特定模型",
            "command": "python rag_qa_system.py --query '强化学习' --provider anthropic"
        },
        {
            "title": "英文问答",
            "command": "python rag_qa_system.py --query 'How to create robot environment' --language en"
        },
        {
            "title": "增加检索数量",
            "command": "python rag_qa_system.py --query '传感器配置' --top-k 10"
        }
    ]
    
    for example in examples:
        print(f"📌 {example['title']}:")
        print(f"   {example['command']}")
        print()


def main():
    print("🚀 IsaacLab RAG + LLM 问答系统演示")
    print("=" * 60)
    
    # 演示RAG检索
    demo_without_llm()
    
    print("\n" + "="*60)
    
    # 演示LLM问答
    demo_with_llm()
    
    print("\n" + "="*60)
    
    # 显示使用示例
    show_usage_examples()
    
    print("🎉 演示完成！")
    print("\n💡 下一步:")
    print("1. 编辑 llm_config.json 文件，填入你的API密钥")
    print("2. 运行 python rag_qa_system.py --interactive 开始交互式问答")
    print("3. 查看 README_RAG_QA.md 了解更多功能")


if __name__ == "__main__":
    main()
