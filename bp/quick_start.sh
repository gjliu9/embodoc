#!/bin/bash
# IsaacLab/IsaacSim 文档分块工具快速启动脚本
# ================================================

echo "IsaacLab/IsaacSim 文档分块工具快速启动"
echo "======================================"

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 未找到，请先安装Python3"
    exit 1
fi

echo "✅ Python3 环境检查通过"

# 检查必要文件
if [ ! -f "chunk_isaac_docs_qwen.py" ]; then
    echo "❌ 找不到 chunk_isaac_docs_qwen.py 文件"
    exit 1
fi

echo "✅ 分块工具文件检查通过"

# 检查模型路径
MODEL_PATH="/data/public_model/Qwen3-Embedding-0.6B/"
if [ ! -d "$MODEL_PATH" ]; then
    echo "⚠️  警告: Qwen3-Embedding模型路径不存在: $MODEL_PATH"
    echo "请确保模型已下载到正确位置"
    read -p "是否继续？(y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo "✅ Qwen3-Embedding模型路径检查通过"
fi

# 创建输出目录
mkdir -p rag_qwen/isaaclab
mkdir -p rag_qwen/isaacsim

echo "✅ 输出目录创建完成"

# 显示菜单
echo ""
echo "请选择要处理的文档："
echo "1) IsaacLab文档 (8090端口)"
echo "2) IsaacSim文档 (8080端口)"
echo "3) 两个都处理"
echo "4) 运行测试"
echo "5) 退出"

read -p "请输入选择 (1-5): " choice

case $choice in
    1)
        echo "🚀 开始处理IsaacLab文档..."
        python3 chunk_isaac_docs_qwen.py \
            --port 8090 \
            --output-dir rag_qwen/isaaclab \
            --gpus 0,1,2,3 \
            --chunk-size 1000 \
            --chunk-overlap 150 \
            --limit-pages 10
        ;;
    2)
        echo "🚀 开始处理IsaacSim文档..."
        python3 chunk_isaac_docs_qwen.py \
            --port 8080 \
            --output-dir rag_qwen/isaacsim \
            --gpus 0,1,2,3 \
            --chunk-size 1000 \
            --chunk-overlap 150 \
            --limit-pages 10
        ;;
    3)
        echo "🚀 开始处理所有文档..."
        
        echo "处理IsaacLab文档..."
        python3 chunk_isaac_docs_qwen.py \
            --port 8090 \
            --output-dir rag_qwen/isaaclab \
            --gpus 0,1,2,3 \
            --chunk-size 1000 \
            --chunk-overlap 150 \
            --limit-pages 10
        
        echo "处理IsaacSim文档..."
        python3 chunk_isaac_docs_qwen.py \
            --port 8080 \
            --output-dir rag_qwen/isaacsim \
            --gpus 0,1,2,3 \
            --chunk-size 1000 \
            --chunk-overlap 150 \
            --limit-pages 10
        ;;
    4)
        echo "🧪 运行测试..."
        python3 test_isaac_chunking.py
        ;;
    5)
        echo "👋 再见！"
        exit 0
        ;;
    *)
        echo "❌ 无效选择"
        exit 1
        ;;
esac

# 显示结果
echo ""
echo "📊 处理结果："
if [ -d "rag_qwen" ]; then
    echo "输出目录结构："
    find rag_qwen -type f -exec ls -lh {} \; | awk '{print "  " $9 " (" $5 ")"}'
else
    echo "❌ 未找到输出目录"
fi

echo ""
echo "✅ 处理完成！"
echo "分块数据已保存到 rag_qwen/ 目录"
