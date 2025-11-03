#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IsaacLab/IsaacSim 文档分块运行脚本
================================

这个脚本演示如何使用 chunk_isaac_docs_qwen.py 来处理 isaaclab 和 isaacsim 的文档。

使用方法：
    python run_isaac_chunking.py
"""

import os
import sys
import subprocess
from pathlib import Path

def run_command(cmd, description):
    """运行命令并显示结果"""
    print(f"\n{'='*60}")
    print(f"执行: {description}")
    print(f"命令: {cmd}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print("✅ 执行成功")
        if result.stdout:
            print("输出:")
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 执行失败: {e}")
        if e.stdout:
            print("标准输出:")
            print(e.stdout)
        if e.stderr:
            print("错误输出:")
            print(e.stderr)
        return False

def main():
    """主函数"""
    print("IsaacLab/IsaacSim 文档分块工具")
    print("=" * 50)
    
    # 检查Python环境
    python_cmd = sys.executable
    print(f"使用Python: {python_cmd}")
    
    # 创建输出目录
    output_base = Path("rag_qwen")
    output_base.mkdir(exist_ok=True)
    
    # 检查Qwen3-Embedding模型是否存在
    model_path = "/data/public_model/Qwen3-Embedding-0.6B/"
    if not os.path.exists(model_path):
        print(f"⚠️  警告: Qwen3-Embedding模型路径不存在: {model_path}")
        print("请确保模型已下载到正确位置")
        return
    
    print(f"✅ 找到Qwen3-Embedding模型: {model_path}")
    
    # 处理IsaacLab文档 (8090端口)
    print("\n开始处理IsaacLab文档...")
    isaaclab_cmd = f"""
    {python_cmd} chunk_isaac_docs_qwen.py \
        --port 8090 \
        --output-dir {output_base}/isaaclab \
        --gpus 0,1,2,3 \
        --chunk-size 1000 \
        --chunk-overlap 150 \
        --limit-pages 10
    """
    
    if not run_command(isaaclab_cmd, "处理IsaacLab文档 (8090端口)"):
        print("IsaacLab文档处理失败，跳过...")
    
    # 处理IsaacSim文档 (8080端口)
    print("\n开始处理IsaacSim文档...")
    isaacsim_cmd = f"""
    {python_cmd} chunk_isaac_docs_qwen.py \
        --port 8080 \
        --output-dir {output_base}/isaacsim \
        --gpus 0,1,2,3 \
        --chunk-size 1000 \
        --chunk-overlap 150 \
        --limit-pages 10
    """
    
    if not run_command(isaacsim_cmd, "处理IsaacSim文档 (8080端口)"):
        print("IsaacSim文档处理失败，跳过...")
    
    # 显示结果
    print(f"\n{'='*60}")
    print("处理完成！结果目录结构:")
    print(f"{'='*60}")
    
    for root, dirs, files in os.walk(output_base):
        level = root.replace(str(output_base), '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = ' ' * 2 * (level + 1)
        for file in files:
            file_path = os.path.join(root, file)
            file_size = os.path.getsize(file_path)
            print(f"{subindent}{file} ({file_size:,} bytes)")
    
    print(f"\n✅ 所有文档已处理完成，结果保存在: {output_base}")

if __name__ == "__main__":
    main()
