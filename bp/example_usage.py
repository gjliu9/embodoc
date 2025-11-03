#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IsaacLab/IsaacSim 文档分块工具使用示例
====================================

这个文件展示了如何使用 chunk_isaac_docs_qwen.py 工具。
"""

import os
import subprocess
from pathlib import Path

def run_isaaclab_chunking():
    """处理IsaacLab文档的示例"""
    print("🚀 开始处理IsaacLab文档...")
    
    cmd = [
        "python", "chunk_isaac_docs_qwen.py",
        "--port", "8090",
        "--output-dir", "rag_qwen/isaaclab",
        "--gpus", "0,1,2,3",
        "--chunk-size", "1000",
        "--chunk-overlap", "150",
        "--limit-pages", "5"  # 限制5个页面用于测试
    ]
    
    print(f"执行命令: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("✅ IsaacLab文档处理成功")
        print("输出:")
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ IsaacLab文档处理失败: {e}")
        if e.stderr:
            print("错误信息:")
            print(e.stderr)
        return False

def run_isaacsim_chunking():
    """处理IsaacSim文档的示例"""
    print("\n🚀 开始处理IsaacSim文档...")
    
    cmd = [
        "python", "chunk_isaac_docs_qwen.py",
        "--port", "8080",
        "--output-dir", "rag_qwen/isaacsim",
        "--gpus", "0,1,2,3",
        "--chunk-size", "1000",
        "--chunk-overlap", "150",
        "--limit-pages", "5"  # 限制5个页面用于测试
    ]
    
    print(f"执行命令: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("✅ IsaacSim文档处理成功")
        print("输出:")
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ IsaacSim文档处理失败: {e}")
        if e.stderr:
            print("错误信息:")
            print(e.stderr)
        return False

def check_results():
    """检查处理结果"""
    print("\n📊 检查处理结果...")
    
    base_dir = Path("rag_qwen")
    if not base_dir.exists():
        print("❌ 输出目录不存在")
        return
    
    for subdir in ["isaaclab", "isaacsim"]:
        subdir_path = base_dir / subdir
        if subdir_path.exists():
            print(f"\n📁 {subdir} 目录:")
            for file in subdir_path.iterdir():
                if file.is_file():
                    size = file.stat().st_size
                    print(f"  📄 {file.name} ({size:,} bytes)")
        else:
            print(f"❌ {subdir} 目录不存在")

def main():
    """主函数"""
    print("IsaacLab/IsaacSim 文档分块工具使用示例")
    print("=" * 50)
    
    # 检查当前目录
    if not os.path.exists("chunk_isaac_docs_qwen.py"):
        print("❌ 找不到 chunk_isaac_docs_qwen.py 文件")
        print("请确保在正确的目录中运行此脚本")
        return
    
    # 创建输出目录
    os.makedirs("rag_qwen", exist_ok=True)
    
    # 处理IsaacLab文档
    isaaclab_success = run_isaaclab_chunking()
    
    # 处理IsaacSim文档
    isaacsim_success = run_isaacsim_chunking()
    
    # 检查结果
    check_results()
    
    # 总结
    print("\n" + "=" * 50)
    if isaaclab_success and isaacsim_success:
        print("🎉 所有文档处理完成！")
        print("分块数据已保存到 rag_qwen/ 目录")
    else:
        print("⚠️  部分文档处理失败，请检查错误信息")

if __name__ == "__main__":
    main()
