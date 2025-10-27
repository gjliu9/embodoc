# Isaac Sim 文档爬虫

这个项目用于爬取 [Isaac Sim Python API 文档](https://docs.isaacsim.omniverse.nvidia.com/latest/py/) 并在本地部署。

## 功能特性

- 🕷️ 智能爬虫，支持递归下载所有子页面
- 📁 自动处理静态资源（CSS、JS、图片等）
- 🔗 自动修复本地链接
- 🌐 本地Web服务器部署
- 📊 详细的爬取统计信息
- 🛠️ 多种爬虫方式（Python + wget）

## 安装依赖

### Python依赖
```bash
pip install -r requirements.txt
```

### 系统依赖
```bash
# Ubuntu/Debian
sudo apt-get install wget

# CentOS/RHEL
sudo yum install wget
```

## 使用方法

### 方法1: 使用主程序（推荐）

```bash
# 自动选择爬虫方法并启动服务器
python3 run_crawler.py

# 指定参数
python3 run_crawler.py --output my_docs --delay 2.0 --port 8080

# 仅启动服务器（不爬取）
python3 run_crawler.py --server-only --port 8080
```

### 方法2: 使用Python爬虫

```bash
# 基本使用
python3 isaac_sim_crawler.py

# 自定义参数
python3 isaac_sim_crawler.py --output my_docs --max-pages 500 --delay 1.5
```

### 方法3: 使用wget爬虫

```bash
# 使用脚本
chmod +x wget_crawler.sh
./wget_crawler.sh

# 或直接使用wget命令
wget --mirror --convert-links --adjust-extension --page-requisites --no-parent \
     --recursive --level=10 --wait=1 --random-wait \
     --user-agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36" \
     --reject="*.pdf,*.zip,*.tar.gz,*.exe,*.dmg" \
     --exclude-directories="/api,/search,/_static,/_sources" \
     --directory-prefix=isaac_sim_docs \
     https://docs.isaacsim.omniverse.nvidia.com/latest/py/
```

### 方法4: 使用本地服务器

```bash
# 启动服务器
python3 local_server.py

# 指定端口
python3 local_server.py --port 8080

# 不自动打开浏览器
python3 local_server.py --no-browser
```

## 参数说明

### 主程序参数
- `--url`: 要爬取的网站URL（默认: Isaac Sim文档）
- `--output`: 输出目录（默认: isaac_sim_docs）
- `--method`: 爬虫方法（python/wget/auto，默认: auto）
- `--max-pages`: 最大爬取页面数（仅Python爬虫，默认: 1000）
- `--max-depth`: 最大爬取深度（仅wget爬虫，默认: 10）
- `--delay`: 请求间隔秒数（默认: 1.0）
- `--server-only`: 仅启动服务器，不爬取
- `--port`: 服务器端口（默认: 8000）

### Python爬虫参数
- `--url`: 目标网站URL
- `--output`: 输出目录
- `--max-pages`: 最大页面数
- `--delay`: 请求延迟

### 本地服务器参数
- `--port`: 服务器端口
- `--no-browser`: 不自动打开浏览器

## 输出结构

```
isaac_sim_docs/
├── index.html              # 主页
├── modules/                # 模块文档
├── classes/                # 类文档
├── functions/              # 函数文档
├── _static/                # 静态资源
├── _images/                # 图片资源
├── crawler.log             # 爬取日志
├── crawl_stats.json        # 统计信息
└── start_server.sh         # 启动脚本
```

## 访问文档

爬取完成后，启动本地服务器：

```bash
# 方法1: 使用Python服务器
cd isaac_sim_docs
python3 -m http.server 8000

# 方法2: 使用提供的脚本
./isaac_sim_docs/start_server.sh

# 方法3: 使用本地服务器脚本
python3 local_server.py
```

然后在浏览器中访问: http://localhost:8000

## 注意事项

1. **版权声明**: 请确保遵守NVIDIA的使用条款和版权规定
2. **网络礼仪**: 爬取时请设置适当的延迟，避免对服务器造成过大压力
3. **存储空间**: 完整文档可能需要几百MB到几GB的存储空间
4. **更新频率**: 建议定期更新本地副本以获取最新文档

## 故障排除

### 常见问题

1. **依赖安装失败**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **wget命令不存在**
   ```bash
   # Ubuntu/Debian
   sudo apt-get install wget
   
   # CentOS/RHEL
   sudo yum install wget
   ```

3. **权限问题**
   ```bash
   chmod +x wget_crawler.sh
   chmod +x isaac_sim_docs/start_server.sh
   ```

4. **端口被占用**
   ```bash
   # 查看端口占用
   lsof -i :8000
   
   # 使用其他端口
   python3 local_server.py --port 8080
   ```

### 日志文件

- `isaac_sim_docs/crawler.log`: 详细的爬取日志
- `isaac_sim_docs/crawl_stats.json`: 爬取统计信息

## 许可证

本项目仅供学习和研究使用。请遵守NVIDIA Isaac Sim的许可证条款。
