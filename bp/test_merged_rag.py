#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
合并RAG系统测试
---------------
快速测试合并RAG系统的基本功能
"""

from rag_qa_system import RAGQASystem
from pathlib import Path


def test_merged_rag():
    """测试合并RAG系统"""
    print("🧪 测试合并RAG系统")
    print("=" * 50)
    
    # 初始化合并RAG系统
    qa_system = RAGQASystem(
        rag_data_dir=Path("./rag_isaaclab"),
        use_merged=True,
        additional_data_dirs=[Path("./rag_isaacsim")]
    )
    
    # 设置大模型
    qa_system.setup_llm("openai")
    
    # 测试问题
    question = "如何创建机器人环境？"
    print(f"🤔 问题: {question}")
    
    # 执行问答
    result = qa_system.ask(question, top_k=3)
    
    print(f"\n✅ 测试结果:")
    print(f"  - 检索到 {len(result['sources'])} 个相关文档")
    print(f"  - 响应时间: {result.get('response_time', 0):.2f}秒")
    print(f"  - 回答长度: {len(result['answer'])} 字符")
    
    print(f"\n📚 来源统计:")
    isaaclab_count = sum(1 for s in result['sources'] if s.get('source') == 'rag_isaaclab')
    isaacsim_count = sum(1 for s in result['sources'] if s.get('source') == 'rag_isaacsim')
    print(f"  - IsaacLab: {isaaclab_count} 个文档")
    print(f"  - Isaac Sim: {isaacsim_count} 个文档")
    
    print(f"\n🎉 合并RAG系统测试完成！")


if __name__ == "__main__":
    test_merged_rag()
