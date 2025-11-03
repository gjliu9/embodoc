#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大模型集成模块
-------------
支持多种远程大模型API的集成模块，用于RAG问答系统
"""

import json
import os
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
import requests
from dataclasses import dataclass


@dataclass
class LLMResponse:
    """大模型响应数据结构"""
    content: str
    model: str
    usage: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
    response_time: Optional[float] = None


class BaseLLM(ABC):
    """大模型基类"""
    
    def __init__(self, api_key: str, base_url: Optional[str] = None):
        self.api_key = api_key
        self.base_url = base_url
    
    @abstractmethod
    def generate(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """生成回答"""
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        """获取模型名称"""
        pass


class OpenAILLM(BaseLLM):
    """OpenAI API集成"""
    
    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1"):
        super().__init__(api_key, base_url)
        self.model_name = "gpt-4o"
    
    def generate(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """调用OpenAI API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": kwargs.get("model", self.model_name),
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 2000),
            "stream": False
        }
        
        start_time = time.time()
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data,
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            response_time = time.time() - start_time
            
            return LLMResponse(
                content=result["choices"][0]["message"]["content"],
                model=result["model"],
                usage=result.get("usage"),
                finish_reason=result["choices"][0].get("finish_reason"),
                response_time=response_time
            )
        except Exception as e:
            raise Exception(f"OpenAI API调用失败: {e}")
    
    def get_model_name(self) -> str:
        return self.model_name


class AnthropicLLM(BaseLLM):
    """Anthropic Claude API集成"""
    
    def __init__(self, api_key: str, base_url: str = "https://api.anthropic.com/v1"):
        super().__init__(api_key, base_url)
        self.model_name = "claude-3-sonnet-20240229"
    
    def generate(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """调用Anthropic API"""
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01"
        }
        
        # 转换消息格式
        system_message = ""
        user_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_message = msg["content"]
            else:
                user_messages.append(msg)
        
        data = {
            "model": kwargs.get("model", self.model_name),
            "max_tokens": kwargs.get("max_tokens", 2000),
            "temperature": kwargs.get("temperature", 0.7),
            "messages": user_messages
        }
        
        if system_message:
            data["system"] = system_message
        
        start_time = time.time()
        try:
            response = requests.post(
                f"{self.base_url}/messages",
                headers=headers,
                json=data,
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            response_time = time.time() - start_time
            
            return LLMResponse(
                content=result["content"][0]["text"],
                model=result["model"],
                usage=result.get("usage"),
                finish_reason=result.get("stop_reason"),
                response_time=response_time
            )
        except Exception as e:
            raise Exception(f"Anthropic API调用失败: {e}")
    
    def get_model_name(self) -> str:
        return self.model_name


class OllamaLLM(BaseLLM):
    """Ollama本地模型集成"""
    
    def __init__(self, api_key: str = "", base_url: str = "http://localhost:11434"):
        super().__init__(api_key, base_url)
        self.model_name = "llama2"
    
    def generate(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """调用Ollama API"""
        # 合并消息
        prompt = ""
        for msg in messages:
            if msg["role"] == "system":
                prompt += f"System: {msg['content']}\n\n"
            elif msg["role"] == "user":
                prompt += f"User: {msg['content']}\n\n"
            elif msg["role"] == "assistant":
                prompt += f"Assistant: {msg['content']}\n\n"
        
        prompt += "Assistant:"
        
        data = {
            "model": kwargs.get("model", self.model_name),
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", 0.7),
                "num_predict": kwargs.get("max_tokens", 2000)
            }
        }
        
        start_time = time.time()
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=data,
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            response_time = time.time() - start_time
            
            return LLMResponse(
                content=result["response"],
                model=result["model"],
                response_time=response_time
            )
        except Exception as e:
            raise Exception(f"Ollama API调用失败: {e}")
    
    def get_model_name(self) -> str:
        return self.model_name


class QwenLLM(BaseLLM):
    """通义千问API集成"""
    
    def __init__(self, api_key: str, base_url: str = "https://dashscope.aliyuncs.com/api/v1"):
        super().__init__(api_key, base_url)
        self.model_name = "qwen-turbo"
    
    def generate(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        """调用通义千问API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": kwargs.get("model", self.model_name),
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 2000)
        }
        
        start_time = time.time()
        try:
            response = requests.post(
                f"{self.base_url}/services/aigc/text-generation/generation",
                headers=headers,
                json=data,
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            response_time = time.time() - start_time
            
            return LLMResponse(
                content=result["output"]["text"],
                model=result["model"],
                usage=result.get("usage"),
                response_time=response_time
            )
        except Exception as e:
            raise Exception(f"通义千问API调用失败: {e}")
    
    def get_model_name(self) -> str:
        return self.model_name


class LLMFactory:
    """大模型工厂类"""
    
    @staticmethod
    def create_llm(provider: str, api_key: str, **kwargs) -> BaseLLM:
        """创建大模型实例"""
        providers = {
            "openai": OpenAILLM,
            "anthropic": AnthropicLLM,
            "ollama": OllamaLLM,
            "qwen": QwenLLM
        }
        
        if provider not in providers:
            raise ValueError(f"不支持的提供商: {provider}. 支持的提供商: {list(providers.keys())}")
        
        # 根据提供商过滤参数
        if provider == "openai":
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in ["base_url"]}
        elif provider == "anthropic":
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in ["base_url"]}
        elif provider == "ollama":
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in ["base_url"]}
        elif provider == "qwen":
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in ["base_url"]}
        else:
            filtered_kwargs = {}
        
        return providers[provider](api_key, **filtered_kwargs)


class PromptTemplate:
    """提示词模板"""
    
    @staticmethod
    def get_rag_prompt(query: str, context: str, language: str = "zh") -> List[Dict[str, str]]:
        """Generate RAG Q&A prompt"""
        system_prompt = """You are an expert assistant for the IsaacLab robotics learning framework. Please answer user questions based on the provided documentation.

Requirements:
1. Answer based on the provided documentation, do not make up information
2. If the documentation doesn't contain relevant information, please state this clearly
3. Answers should be accurate, detailed, and easy to understand
4. If code is involved, provide specific code examples
5. Structure your answers with appropriate headings and lists
6. If the question involves multiple aspects, please explain them separately

Please answer in English."""
        
        user_prompt = f"""User question: {query}

Relevant documentation:
{context}

Please answer the user's question based on the above documentation."""
        
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    
    @staticmethod
    def get_summary_prompt(context: str, language: str = "zh") -> List[Dict[str, str]]:
        """生成文档摘要提示词"""
        if language == "zh":
            system_prompt = "请为以下IsaacLab文档内容生成简洁的摘要，突出关键信息。"
            user_prompt = f"文档内容：\n{context}"
        else:
            system_prompt = "Please generate a concise summary of the following IsaacLab documentation, highlighting key information."
            user_prompt = f"Documentation content:\n{context}"
        
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]


def load_llm_config(config_path: str = "llm_config.json") -> Dict[str, Any]:
    """加载大模型配置"""
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        # 创建默认配置
        default_config = {
            "default_provider": "openai",
            "providers": {
                "openai": {
                    "api_key": "your-openai-api-key",
                    "base_url": "https://api.openai.com/v1",
                    "model": "gpt-4o"
                },
                "anthropic": {
                    "api_key": "your-anthropic-api-key",
                    "base_url": "https://api.anthropic.com/v1",
                    "model": "claude-3-sonnet-20240229"
                },
                "ollama": {
                    "api_key": "",
                    "base_url": "http://localhost:11434",
                    "model": "llama2"
                },
                "qwen": {
                    "api_key": "your-qwen-api-key",
                    "base_url": "https://dashscope.aliyuncs.com/api/v1",
                    "model": "qwen-turbo"
                }
            }
        }
        
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(default_config, f, ensure_ascii=False, indent=2)
        
        print(f"已创建默认配置文件: {config_path}")
        print("请编辑配置文件，填入你的API密钥")
        return default_config
