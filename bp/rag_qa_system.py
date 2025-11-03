#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IsaacLab RAG + LLM 问答系统
--------------------------
结合RAG检索和远程大模型的智能问答系统

功能特性：
- 基于RAG检索相关文档
- 调用远程大模型生成回答
- 支持多种大模型提供商
- 智能上下文管理
- 多轮对话支持

使用方法：
    python rag_qa_system.py --query "如何创建机器人环境"
    python rag_qa_system.py --interactive --provider openai
    python rag_qa_system.py --query "强化学习" --provider anthropic --top-k 5

依赖安装：
    pip install requests openai anthropic
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any

from query_isaaclab import IsaacLabRAG
from merged_rag_system import MergedRAGSystem, SearchResult
from llm_integration import LLMFactory, PromptTemplate, load_llm_config, LLMResponse


class RAGQASystem:
    """RAG + LLM 问答系统"""
    
    def __init__(self, rag_data_dir: Path = Path("./rag_isaaclab"), 
                 llm_config_path: str = "llm_config.json",
                 use_merged: bool = False,
                 additional_data_dirs: List[Path] = None):
        """
        Initialize RAG Q&A system
        
        Args:
            rag_data_dir: Main RAG data directory
            llm_config_path: LLM configuration file path
            use_merged: Whether to use merged RAG system
            additional_data_dirs: Additional data directory list
        """
        self.use_merged = use_merged
        self.llm_config = load_llm_config(llm_config_path)
        self.llm = None
        self.conversation_history = []
        
        if use_merged:
            # Use merged RAG system
            data_dirs = [rag_data_dir]
            if additional_data_dirs:
                data_dirs.extend(additional_data_dirs)
            self.rag = MergedRAGSystem(data_dirs)
            # Load merged RAG data
            print("Loading merged RAG data...")
            self.rag.load_rag_data()
        else:
            # Use single RAG system
            self.rag = IsaacLabRAG(rag_data_dir)
        
    def setup_llm(self, provider: str = None, **kwargs) -> None:
        """Setup LLM"""
        provider = provider or self.llm_config.get("default_provider", "openai")
        provider_config = self.llm_config["providers"].get(provider, {})
        
        # Merge configuration
        config = {**provider_config, **kwargs}
        
        try:
            self.llm = LLMFactory.create_llm(provider, **config)
            print(f"✅ LLM loaded: {self.llm.get_model_name()}")
        except Exception as e:
            print(f"❌ LLM loading failed: {e}")
            print("Please check API key settings in configuration file")
            sys.exit(1)
    
    def format_context(self, results: List[Dict], max_context_length: int = 32000) -> str:
        """Format search results as context"""
        context_parts = []
        current_length = 0
        
        for i, result in enumerate(results, 1):
            content = ""  # Initialize content variable
            
            if isinstance(result, SearchResult):
                # MergedRAG system SearchResult object
                content = f"Document {i}: {result.title}"
                if result.source:
                    content += f" [{result.source}]"
                content += f" (Type: {result.kind}, Relevance: {result.relevance:.3f})\n"
                
                # Truncate content if too long
                result_content = result.content
                if len(result_content) > 8000:  # Limit individual document content
                    result_content = result_content[:8000] + "...\n[Content truncated]"
                
                content += f"Content: {result_content}\n"
                content += "\n" + "="*50 + "\n"
                
            elif result.get("type") == "semantic":
                # Original RAG system result
                chunk = result["chunk"]
                content = f"Document {i}: {chunk['title']} (Type: {chunk['kind']})\n"
                
                # Truncate content if too long
                chunk_text = chunk['text']
                if len(chunk_text) > 8000:  # Limit individual document content
                    chunk_text = chunk_text[:8000] + "...\n[Content truncated]"
                
                content += f"Content: {chunk_text}\n"
                
                if chunk.get("code_blocks"):
                    content += "Code examples:\n"
                    for j, code in enumerate(chunk["code_blocks"][:2], 1):
                        content += f"{j}. {code}\n"
                
                content += "\n" + "="*50 + "\n"
                
            elif result.get("type") == "api":
                # API symbol result
                content = f"API {i}: {result['symbol']} (Match type: {result['match_type']})\n"
                content += f"Content: {result.get('content', 'No content available')}\n\n"
            
            # Only add content if it's not empty
            if content and current_length + len(content) <= max_context_length:
                context_parts.append(content)
                current_length += len(content)
            elif content and current_length + len(content) > max_context_length:
                break
        
        return "".join(context_parts)
    
    def ask(self, question: str, top_k: int = 5, use_conversation: bool = True, 
            language: str = "zh", debug_prompt: bool = False) -> Dict[str, Any]:
        """Ask a question and get an answer"""
        if self.llm is None:
            raise ValueError("Please set up the LLM first")
        
        print(f"🔍 Searching for relevant documents...")
        
        # Search for relevant documents
        if self.use_merged:
            # Merged RAG system
            rag_results = self.rag.search_hybrid(question, top_k=top_k)
        else:
            # Original RAG system
            rag_results = self.rag.search_hybrid(question, top_k=top_k)
        
        if not rag_results:
            return {
                "question": question,
                "answer": "Sorry, no relevant documentation found to answer your question.",
                "sources": [],
                "model": self.llm.get_model_name(),
                "rag_results": []
            }
        
        print(f"📚 Found {len(rag_results)} relevant documents")
        
        # Format context
        context = self.format_context(rag_results)
        
        # Build conversation history
        messages = []
        
        # Add system prompt
        if use_conversation and self.conversation_history:
            # Multi-turn conversation mode
            messages.append({
                "role": "system", 
                "content": f"You are an expert assistant for the IsaacLab robotics learning framework. Please answer user questions based on the provided documentation and conversation history.\n\nCurrent relevant documentation:\n{context}"
            })
            
            # Add conversation history
            for hist in self.conversation_history[-6:]:  # Keep last 3 rounds of conversation
                messages.append(hist)
        else:
            # Single-turn conversation mode
            messages = PromptTemplate.get_rag_prompt(question, context, language)
        
        # Add current question
        messages.append({"role": "user", "content": question})
        
        # Debug mode: output prompt
        if debug_prompt:
            print(f"\n🔍 Debug mode: Displaying prompt sent to LLM")
            print("=" * 60)
            for i, msg in enumerate(messages, 1):
                role = msg["role"]
                content = msg["content"]
                print(f"\n📝 Message {i} ({role}):")
                print("-" * 40)
                if role == "system":
                    print(f"System prompt:\n{content}")
                elif role == "user":
                    print(f"User question:\n{content}")
                elif role == "assistant":
                    print(f"Assistant answer:\n{content}")
                print("-" * 40)
            print("=" * 60)
            print(f"📊 Total messages: {len(messages)}")
            print(f"📊 Total characters: {sum(len(msg['content']) for msg in messages)}")
            print("=" * 60)
        
        print(f"🤖 Calling LLM to generate answer...")
        
        # Call LLM
        try:
            response = self.llm.generate(messages)
            
            # Update conversation history
            if use_conversation:
                self.conversation_history.append({"role": "user", "content": question})
                self.conversation_history.append({"role": "assistant", "content": response.content})
                
                # Limit conversation history length
                if len(self.conversation_history) > 20:
                    self.conversation_history = self.conversation_history[-20:]
            
            # Extract source information
            sources = []
            for result in rag_results:
                if isinstance(result, SearchResult):
                    # MergedRAG system SearchResult object
                    sources.append({
                        "title": result.title,
                        "type": result.kind,
                        "score": result.relevance,
                        "source": result.source
                    })
                elif isinstance(result, dict) and result.get("type") == "semantic":
                    # Original RAG system result
                    sources.append({
                        "title": result["chunk"]["title"],
                        "type": result["chunk"]["kind"],
                        "score": result["score"]
                    })
                elif isinstance(result, dict) and result.get("type") == "api":
                    # API symbol result
                    sources.append({
                        "symbol": result["symbol"],
                        "type": "api",
                        "score": result["score"]
                    })
            
            return {
                "question": question,
                "answer": response.content,
                "sources": sources,
                "model": response.model,
                "response_time": response.response_time,
                "usage": response.usage,
                "rag_results": rag_results
            }
            
        except Exception as e:
            return {
                "question": question,
                "answer": f"Sorry, an error occurred while generating the answer: {e}",
                "sources": [],
                "model": self.llm.get_model_name(),
                "rag_results": rag_results,
                "error": str(e)
            }
    
    def clear_conversation(self):
        """Clear conversation history"""
        self.conversation_history = []
        print("🗑️ Conversation history cleared")
    
    def interactive_mode(self, provider: str = None, language: str = "zh"):
        """Interactive Q&A mode"""
        self.setup_llm(provider)
        
        print("🚀 IsaacLab RAG + LLM Intelligent Q&A System")
        print("=" * 60)
        print("Type 'quit' or 'exit' to exit")
        print("Type 'clear' to clear conversation history")
        print("Type 'debug' to toggle prompt debug mode")
        print("Type 'help' to view help")
        print("Type 'config' to view current configuration")
        print("-" * 60)
        
        debug_mode = False
        
        while True:
            try:
                question = input(f"\n🤔 Please enter your question: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if question.lower() == 'clear':
                    self.clear_conversation()
                    continue
                
                if question.lower() == 'debug':
                    debug_mode = not debug_mode
                    print(f"🔍 Prompt debug mode: {'enabled' if debug_mode else 'disabled'}")
                    continue
                
                if question.lower() == 'help':
                    print("""
📖 Help Information:
- Enter questions directly: Start intelligent Q&A
- clear: Clear conversation history
- debug: Toggle prompt debug mode
- config: View current configuration
- quit/exit: Exit system

💡 Tips:
- The system will answer your questions based on IsaacLab documentation
- Supports multi-turn conversations, remembers previous conversation context
- You can ask about API usage, concept explanations, code examples, etc.
- Use debug command to view the complete prompt sent to the LLM
                    """)
                    continue
                
                if question.lower() == 'config':
                    print(f"Current Configuration:")
                    print(f"  - LLM Model: {self.llm.get_model_name()}")
                    print(f"  - Conversation History: {len(self.conversation_history)} messages")
                    print(f"  - Language: {language}")
                    print(f"  - Debug Mode: {'enabled' if debug_mode else 'disabled'}")
                    if self.use_merged:
                        print(f"  - RAG Mode: Merged multi-source")
                        if hasattr(self.rag, 'get_source_stats'):
                            stats = self.rag.get_source_stats()
                            print(f"  - Data Source Statistics:")
                            for source, info in stats.items():
                                print(f"    - {source}: {info['pages']} pages, {info['chunks']} chunks")
                    else:
                        print(f"  - RAG Mode: Single data source")
                    continue
                
                if not question:
                    continue
                
                # Execute Q&A
                result = self.ask(question, language=language, debug_prompt=debug_mode)
                
                print(f"\n🤖 Answer:")
                print("=" * 50)
                print(result["answer"])
                
                if result["sources"]:
                    print(f"\n📚 Reference Sources:")
                    for i, source in enumerate(result["sources"][:3], 1):
                        if "title" in source:
                            source_mark = f" [{source.get('source', '')}]" if source.get('source') else ""
                            print(f"  {i}. {source['title']} ({source['type']}){source_mark}")
                        else:
                            print(f"  {i}. {source['symbol']} (API)")
                
                if result.get("response_time"):
                    print(f"\n⏱️ Response Time: {result['response_time']:.2f} seconds")
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error occurred: {e}")


def main():
    parser = argparse.ArgumentParser(description="IsaacLab RAG + LLM 智能问答系统")
    parser.add_argument("--query", type=str, default="如何创建机器人环境", help="要询问的问题")
    parser.add_argument("--data-dir", type=Path, default=Path("./rag_isaaclab"), 
                       help="主RAG数据目录")
    parser.add_argument("--additional-data-dirs", type=Path, nargs="*", 
                       help="额外的RAG数据目录列表")
    parser.add_argument("--use-merged", action="store_true",
                       help="使用合并RAG系统（多数据源）")
    parser.add_argument("--provider", type=str, default="openai", 
                       choices=["openai", "anthropic", "ollama", "qwen"],
                       help="大模型提供商")
    parser.add_argument("--top-k", type=int, default=5, help="检索文档数量")
    parser.add_argument("--interactive", action="store_true", help="交互式模式")
    parser.add_argument("--language", type=str, default="zh", choices=["zh", "en"],
                       help="回答语言")
    parser.add_argument("--no-conversation", action="store_true", 
                       help="禁用多轮对话")
    parser.add_argument("--debug-prompt", action="store_true",
                       help="显示发送给大模型的完整Prompt")
    parser.add_argument("--config", type=str, default="llm_config.json",
                       help="大模型配置文件路径")
    
    args = parser.parse_args()
    
    # 检查数据目录
    if not args.data_dir.exists():
        print(f"❌ 主数据目录不存在: {args.data_dir}")
        print("请先运行 ingest_isaaclab.py 生成RAG数据")
        sys.exit(1)
    
    # 检查额外数据目录
    additional_dirs = []
    if args.additional_data_dirs:
        for data_dir in args.additional_data_dirs:
            if not data_dir.exists():
                print(f"⚠️ 额外数据目录不存在: {data_dir}")
            else:
                additional_dirs.append(data_dir)
    
    # 初始化问答系统
    try:
        qa_system = RAGQASystem(
            rag_data_dir=args.data_dir,
            llm_config_path=args.config,
            use_merged=args.use_merged,
            additional_data_dirs=additional_dirs
        )
    except Exception as e:
        print(f"❌ 初始化问答系统失败: {e}")
        sys.exit(1)
    
    # 交互式模式
    if args.interactive:
        qa_system.interactive_mode(args.provider, args.language)
        return
    
    # 命令行问答
    if not args.query:
        print("❌ 请提供问题或使用 --interactive 进入交互模式")
        sys.exit(1)
    
    # 设置大模型
    qa_system.setup_llm(args.provider)
    
    print(f"🔍 问题: {args.query}")
    print("=" * 60)
    
    # 执行问答
    result = qa_system.ask(
        args.query, 
        top_k=args.top_k, 
        use_conversation=not args.no_conversation,
        language=args.language,
        debug_prompt=args.debug_prompt
    )
    
    # Display results
    print(f"🤖 Answer:")
    print("=" * 50)
    print(result["answer"])
    
    if result["sources"]:
        print(f"\n📚 Reference Sources:")
        for i, source in enumerate(result["sources"][:3], 1):
            if "title" in source:
                print(f"  {i}. {source['title']} ({source['type']})")
            else:
                print(f"  {i}. {source['symbol']} (API)")
    
    if result.get("response_time"):
        print(f"\n⏱️ Response Time: {result['response_time']:.2f} seconds")
    
    if result.get("usage"):
        print(f"📊 Token Usage: {result['usage']}")


if __name__ == "__main__":
    main()
