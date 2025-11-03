#!/bin/bash
# Isaac Sim 文档网站爬虫 (使用wget)
# 用于下载 https://docs.isaacsim.omniverse.nvidia.com/latest/py/ 的所有内容

set -e

# 配置变量
BASE_URL="https://docs.isaacsim.omniverse.nvidia.com/latest/"
OUTPUT_DIR="isaac_sim_docs"
MAX_DEPTH=10
DELAY=1
USER_AGENT="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"

echo "开始爬取 Isaac Sim 文档网站..."
echo "目标URL: $BASE_URL"
echo "输出目录: $OUTPUT_DIR"
echo "最大深度: $MAX_DEPTH"
echo "请求延迟: ${DELAY}秒"
echo ""

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 使用wget进行镜像下载
wget \
    --mirror \
    --convert-links \
    --adjust-extension \
    --page-requisites \
    --no-parent \
    --recursive \
    --level="$MAX_DEPTH" \
    --wait="$DELAY" \
    --random-wait \
    --user-agent="$USER_AGENT" \
    --reject="*.pdf,*.zip,*.tar.gz,*.exe,*.dmg" \
    --exclude-directories="/api,/search,/_static,/_sources" \
    --directory-prefix="$OUTPUT_DIR" \
    --no-clobber \
    --continue \
    --timeout=30 \
    --tries=3 \
    --retry-connrefused \
    --waitretry=10 \
    --progress=bar \
    --show-progress \
    "$BASE_URL"

echo ""
echo "爬取完成!"
echo "文档已保存到: $OUTPUT_DIR"

# 显示统计信息
echo ""
echo "统计信息:"
echo "总文件数: $(find "$OUTPUT_DIR" -type f | wc -l)"
echo "总大小: $(du -sh "$OUTPUT_DIR" | cut -f1)"

# 创建启动脚本
cat > "$OUTPUT_DIR/start_server.sh" << 'EOF'
#!/bin/bash
# 启动本地Web服务器

PORT=${1:-8000}
echo "启动本地Web服务器，端口: $PORT"
echo "访问地址: http://localhost:$PORT"
echo "按 Ctrl+C 停止服务器"

cd "$(dirname "$0")"
python3 -m http.server "$PORT"
EOF

chmod +x "$OUTPUT_DIR/start_server.sh"

echo ""
echo "已创建启动脚本: $OUTPUT_DIR/start_server.sh"
echo "使用方法: ./$OUTPUT_DIR/start_server.sh [端口号]"
