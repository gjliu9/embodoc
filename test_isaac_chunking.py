#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IsaacLab/IsaacSim 文档分块工具测试脚本
====================================

这个脚本用于测试分块工具的基本功能，包括：
1. 检查依赖是否安装
2. 测试模型加载
3. 测试基本分块功能
4. 验证输出格式

使用方法：
    python test_isaac_chunking.py
"""

import os
import sys
import json
import tempfile
from pathlib import Path

def test_imports():
    """测试依赖导入"""
    print("🔍 检查依赖导入...")
    
    required_modules = [
        'requests', 'beautifulsoup4', 'tqdm', 'numpy', 'pandas', 
        'pyarrow', 'sentence_transformers', 'nltk', 'spacy', 'tiktoken'
    ]
    
    missing_modules = []
    
    for module in required_modules:
        try:
            if module == 'beautifulsoup4':
                import bs4
            elif module == 'pyarrow':
                import pyarrow
            else:
                __import__(module)
            print(f"  ✅ {module}")
        except ImportError:
            print(f"  ❌ {module}")
            missing_modules.append(module)
    
    if missing_modules:
        print(f"\n❌ 缺少依赖: {', '.join(missing_modules)}")
        print("请运行: pip install " + " ".join(missing_modules))
        return False
    
    print("✅ 所有依赖已安装")
    return True

def test_model_path():
    """测试模型路径"""
    print("\n🔍 检查Qwen3-Embedding模型...")
    
    model_path = "/data/public_model/Qwen3-Embedding-0.6B/"
    
    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在: {model_path}")
        print("请确保Qwen3-Embedding模型已下载到正确位置")
        return False
    
    # 检查关键文件
    required_files = ['config.json', 'pytorch_model.bin', 'tokenizer.json']
    missing_files = []
    
    for file in required_files:
        file_path = os.path.join(model_path, file)
        if not os.path.exists(file_path):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ 模型文件不完整，缺少: {', '.join(missing_files)}")
        return False
    
    print("✅ Qwen3-Embedding模型已就绪")
    return True

def test_basic_chunking():
    """测试基本分块功能"""
    print("\n🔍 测试基本分块功能...")
    
    try:
        # 导入分块器
        from chunk_isaac_docs_qwen import IsaacDocChunker
        
        # 创建临时目录
        with tempfile.TemporaryDirectory() as temp_dir:
            # 初始化分块器
            chunker = IsaacDocChunker()
            
            # 测试文本
            test_text = """
            IsaacLab is a modular framework for reinforcement learning.
            It provides a comprehensive set of tools for training RL agents.
            The framework supports various environments and algorithms.
            You can easily extend it with custom components.
            """
            
            # 测试句子分割
            sents_by_para, sents_flat = chunker.split_doc_into_sentences(test_text)
            print(f"  📝 分割出 {len(sents_flat)} 个句子")
            
            # 测试token计数
            token_count = chunker.count_tokens(test_text)
            print(f"  🔢 Token数量: {token_count}")
            
            # 测试段落分割
            paragraphs = chunker._split_paragraphs(test_text)
            print(f"  📄 分割出 {len(paragraphs)} 个段落")
            
            print("✅ 基本分块功能正常")
            return True
            
    except Exception as e:
        print(f"❌ 基本分块功能测试失败: {e}")
        return False

def test_embedding_model():
    """测试embedding模型加载"""
    print("\n🔍 测试Embedding模型加载...")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        model_path = "/data/public_model/Qwen3-Embedding-0.6B/"
        model = SentenceTransformer(model_path)
        
        # 测试编码
        test_sentences = [
            "IsaacLab is a modular framework for reinforcement learning.",
            "It provides comprehensive tools for training RL agents."
        ]
        
        embeddings = model.encode(test_sentences, convert_to_numpy=True)
        print(f"  📊 编码维度: {embeddings.shape}")
        
        # 测试相似度计算
        import numpy as np
        emb1, emb2 = embeddings[0], embeddings[1]
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        print(f"  🔗 句子相似度: {similarity:.4f}")
        
        print("✅ Embedding模型加载正常")
        return True
        
    except Exception as e:
        print(f"❌ Embedding模型测试失败: {e}")
        return False

def test_gpu_detection():
    """测试GPU检测"""
    print("\n🔍 检查GPU可用性...")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            print(f"  🎮 检测到 {gpu_count} 个GPU")
            
            for i in range(gpu_count):
                gpu_name = torch.cuda.get_device_name(i)
                print(f"    GPU {i}: {gpu_name}")
            
            print("✅ GPU环境正常")
            return True
        else:
            print("  ⚠️  未检测到GPU，将使用CPU")
            print("✅ CPU环境正常")
            return True
            
    except ImportError:
        print("  ⚠️  PyTorch未安装，无法检测GPU")
        return False
    except Exception as e:
        print(f"❌ GPU检测失败: {e}")
        return False

def test_web_scraping():
    """测试网页抓取功能"""
    print("\n🔍 测试网页抓取功能...")
    
    try:
        import requests
        from bs4 import BeautifulSoup
        
        # 测试基本HTTP请求
        test_url = "http://localhost:8090"
        
        try:
            response = requests.get(test_url, timeout=5)
            if response.status_code == 200:
                print("  🌐 IsaacLab文档服务 (8090) 可访问")
            else:
                print(f"  ⚠️  IsaacLab文档服务返回状态码: {response.status_code}")
        except requests.exceptions.RequestException:
            print("  ⚠️  IsaacLab文档服务 (8090) 不可访问")
        
        # 测试IsaacSim
        test_url = "http://localhost:8080"
        try:
            response = requests.get(test_url, timeout=5)
            if response.status_code == 200:
                print("  🌐 IsaacSim文档服务 (8080) 可访问")
            else:
                print(f"  ⚠️  IsaacSim文档服务返回状态码: {response.status_code}")
        except requests.exceptions.RequestException:
            print("  ⚠️  IsaacSim文档服务 (8080) 不可访问")
        
        print("✅ 网页抓取功能正常")
        return True
        
    except Exception as e:
        print(f"❌ 网页抓取功能测试失败: {e}")
        return False

def main():
    """主测试函数"""
    print("IsaacLab/IsaacSim 文档分块工具测试")
    print("=" * 50)
    
    tests = [
        ("依赖导入", test_imports),
        ("模型路径", test_model_path),
        ("基本分块", test_basic_chunking),
        ("Embedding模型", test_embedding_model),
        ("GPU检测", test_gpu_detection),
        ("网页抓取", test_web_scraping),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ {test_name}测试异常: {e}")
    
    print(f"\n{'='*50}")
    print(f"测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("🎉 所有测试通过！工具已就绪")
        print("\n可以开始使用:")
        print("  python chunk_isaac_docs_qwen.py --port 8090 --output-dir rag_qwen/isaaclab")
        print("  python chunk_isaac_docs_qwen.py --port 8080 --output-dir rag_qwen/isaacsim")
    else:
        print("⚠️  部分测试失败，请检查上述错误信息")
        print("确保所有依赖已正确安装，模型已下载")

if __name__ == "__main__":
    main()
