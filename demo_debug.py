#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prompt调试功能演示
-----------------
展示如何使用调试模式查看发送给大模型的完整Prompt
"""

from rag_qa_system import RAGQASystem
from pathlib import Path
import time


def demo_debug_functionality():
    """演示调试功能"""
    print("🔍 Prompt调试功能演示")
    print("=" * 60)
    
    # 初始化系统
    print("📚 正在加载RAG系统...")
    qa_system = RAGQASystem(Path("./rag_isaaclab"))
    qa_system.setup_llm("openai")
    
    # 演示问题
    questions = [
        "什么是IsaacLab？",
        "如何创建机器人环境？",
        "ActuatorBase类有哪些方法？"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*60}")
        print(f"📝 演示 {i}: {question}")
        print("="*60)
        
        # 普通模式
        print("🔍 普通模式（不显示Prompt）:")
        print("-" * 40)
        start_time = time.time()
        result1 = qa_system.ask(question, top_k=2, debug_prompt=False)
        end_time = time.time()
        
        print(f"🤖 回答: {result1['answer'][:150]}...")
        print(f"⏱️ 响应时间: {end_time - start_time:.2f}秒")
        print(f"📊 检索到 {len(result1['sources'])} 个相关文档")
        
        # 调试模式
        print(f"\n🔍 调试模式（显示完整Prompt）:")
        print("-" * 40)
        start_time = time.time()
        result2 = qa_system.ask(question, top_k=2, debug_prompt=True)
        end_time = time.time()
        
        print(f"🤖 回答: {result2['answer'][:150]}...")
        print(f"⏱️ 响应时间: {end_time - start_time:.2f}秒")
        print(f"📊 检索到 {len(result2['sources'])} 个相关文档")
        
        # 等待用户确认
        input(f"\n按回车键继续下一个演示...")
    
    print(f"\n{'='*60}")
    print("🎉 调试功能演示完成！")
    print("="*60)
    
    print("\n💡 调试功能说明:")
    print("1. 显示完整的系统提示词")
    print("2. 显示检索到的文档内容")
    print("3. 显示用户问题和对话历史")
    print("4. 显示消息统计信息（数量、字符数）")
    print("5. 帮助理解RAG系统的工作原理")
    
    print("\n🚀 使用方法:")
    print("• 命令行: python rag_qa_system.py --query '问题' --debug-prompt")
    print("• 交互式: 输入 'debug' 开启/关闭调试模式")
    print("• 编程接口: qa_system.ask(question, debug_prompt=True)")


def demo_interactive_debug():
    """演示交互式调试模式"""
    print("\n🔍 交互式调试模式演示")
    print("=" * 60)
    
    qa_system = RAGQASystem(Path("./rag_isaaclab"))
    qa_system.setup_llm("openai")
    
    print("🚀 启动交互式模式...")
    print("💡 提示: 输入 'debug' 开启调试模式")
    print("💡 提示: 输入 'quit' 退出")
    print("-" * 60)
    
    # 模拟交互式对话
    debug_mode = False
    questions = [
        "什么是IsaacLab？",
        "debug",  # 开启调试模式
        "如何创建机器人环境？",
        "debug",  # 关闭调试模式
        "ActuatorBase类有哪些方法？"
    ]
    
    for question in questions:
        if question == "debug":
            debug_mode = not debug_mode
            print(f"🔍 Prompt调试模式: {'开启' if debug_mode else '关闭'}")
            continue
        
        if question == "quit":
            print("👋 再见！")
            break
        
        print(f"\n🤔 问题: {question}")
        result = qa_system.ask(question, debug_prompt=debug_mode)
        print(f"🤖 回答: {result['answer'][:200]}...")
        print(f"⏱️ 响应时间: {result.get('response_time', 0):.2f}秒")
        print("-" * 60)


def main():
    """主函数"""
    print("🚀 IsaacLab RAG + LLM 调试功能演示")
    print("=" * 80)
    
    try:
        # 演示调试功能
        demo_debug_functionality()
        
        # 演示交互式调试
        demo_interactive_debug()
        
        print("\n" + "="*80)
        print("✅ 所有演示完成！")
        print("="*80)
        
    except Exception as e:
        print(f"❌ 演示失败: {e}")
        print("💡 请确保:")
        print("  1. 已正确配置API密钥")
        print("  2. RAG数据已加载")
        print("  3. 网络连接正常")


if __name__ == "__main__":
    main()
