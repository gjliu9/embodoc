#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IsaacLab RAG + LLM 问答系统使用示例
---------------------------------
展示如何使用RAG+LLM系统进行各种类型的问答
"""

from rag_qa_system import RAGQASystem
from pathlib import Path
import time


def example_basic_qa():
    """基本问答示例"""
    print("🔍 基本问答示例")
    print("=" * 50)
    
    qa_system = RAGQASystem(Path("./rag_isaaclab"))
    qa_system.setup_llm("openai")
    
    questions = [
        "如何创建机器人环境？",
        "IsaacLab有哪些主要功能？",
        "如何配置传感器？"
    ]
    
    for question in questions:
        print(f"\n🤔 问题: {question}")
        print("-" * 30)
        
        start_time = time.time()
        result = qa_system.ask(question, top_k=3)
        response_time = time.time() - start_time
        
        print(f"🤖 回答: {result['answer'][:200]}...")
        print(f"⏱️ 响应时间: {response_time:.2f}秒")
        print(f"📚 参考来源: {len(result['sources'])} 个")


def example_api_qa():
    """API相关问答示例"""
    print("\n🔧 API相关问答示例")
    print("=" * 50)
    
    qa_system = RAGQASystem(Path("./rag_isaaclab"))
    qa_system.setup_llm("openai")
    
    api_questions = [
        "ActuatorBase类有哪些方法？",
        "如何初始化ManagerBasedRLEnv？",
        "传感器配置类的使用方法？"
    ]
    
    for question in api_questions:
        print(f"\n🤔 问题: {question}")
        print("-" * 30)
        
        result = qa_system.ask(question, top_k=5)
        print(f"🤖 回答: {result['answer'][:300]}...")
        
        # 显示API来源
        api_sources = [s for s in result['sources'] if s.get('type') == 'api']
        if api_sources:
            print(f"🔧 API来源: {len(api_sources)} 个")
            for source in api_sources[:2]:
                symbol = source.get('symbol', 'Unknown')
                print(f"  - {symbol}")


def example_conversation():
    """多轮对话示例"""
    print("\n💬 多轮对话示例")
    print("=" * 50)
    
    qa_system = RAGQASystem(Path("./rag_isaaclab"))
    qa_system.setup_llm("openai")
    
    conversation = [
        "什么是IsaacLab？",
        "它有哪些主要功能？",
        "如何开始使用它？"
    ]
    
    for i, question in enumerate(conversation, 1):
        print(f"\n💬 第{i}轮对话:")
        print(f"🤔 问题: {question}")
        print("-" * 30)
        
        result = qa_system.ask(question, top_k=3)
        print(f"🤖 回答: {result['answer'][:250]}...")
        
        if i < len(conversation):
            print("💡 系统会记住之前的对话内容")


def example_technical_qa():
    """技术问题问答示例"""
    print("\n⚙️ 技术问题问答示例")
    print("=" * 50)
    
    qa_system = RAGQASystem(Path("./rag_isaaclab"))
    qa_system.setup_llm("openai")
    
    technical_questions = [
        "强化学习环境如何配置？",
        "如何添加自定义传感器？",
        "多GPU训练如何设置？",
        "环境重置时需要注意什么？"
    ]
    
    for question in technical_questions:
        print(f"\n🔧 技术问题: {question}")
        print("-" * 40)
        
        result = qa_system.ask(question, top_k=4)
        print(f"🤖 回答: {result['answer'][:300]}...")
        
        # 显示代码示例
        if "代码" in result['answer'] or "code" in result['answer'].lower():
            print("💻 回答包含代码示例")


def example_performance_test():
    """性能测试示例"""
    print("\n📊 性能测试示例")
    print("=" * 50)
    
    qa_system = RAGQASystem(Path("./rag_isaaclab"))
    qa_system.setup_llm("openai")
    
    test_questions = [
        "如何创建机器人环境？",
        "传感器配置方法？",
        "强化学习环境设置？"
    ]
    
    total_time = 0
    total_tokens = 0
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n🧪 测试 {i}: {question}")
        
        start_time = time.time()
        result = qa_system.ask(question, top_k=3)
        response_time = time.time() - start_time
        
        total_time += response_time
        if result.get('usage'):
            total_tokens += result['usage'].get('total_tokens', 0)
        
        print(f"⏱️ 响应时间: {response_time:.2f}秒")
        print(f"📊 Token使用: {result['usage'].get('total_tokens', 0) if result.get('usage') else 'N/A'}")
    
    print(f"\n📈 性能统计:")
    print(f"  - 总响应时间: {total_time:.2f}秒")
    print(f"  - 平均响应时间: {total_time/len(test_questions):.2f}秒")
    print(f"  - 总Token使用: {total_tokens}")
    print(f"  - 平均Token使用: {total_tokens//len(test_questions) if test_questions else 0}")


def main():
    print("🚀 IsaacLab RAG + LLM 问答系统使用示例")
    print("=" * 60)
    
    try:
        # 运行各种示例
        example_basic_qa()
        example_api_qa()
        example_conversation()
        example_technical_qa()
        example_performance_test()
        
        print("\n" + "=" * 60)
        print("🎉 所有示例运行完成！")
        print("\n💡 更多功能:")
        print("  - 交互式问答: python rag_qa_system.py --interactive")
        print("  - 命令行问答: python rag_qa_system.py --query '你的问题'")
        print("  - 英文问答: python rag_qa_system.py --query 'How to...' --language en")
        print("  - 查看帮助: python rag_qa_system.py --help")
        
    except Exception as e:
        print(f"❌ 运行示例时出错: {e}")
        print("请确保:")
        print("1. RAG数据已正确生成")
        print("2. 大模型API密钥已配置")
        print("3. 网络连接正常")


if __name__ == "__main__":
    main()
