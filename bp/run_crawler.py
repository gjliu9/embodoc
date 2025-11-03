#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isaac Sim 文档爬虫主程序
提供多种爬虫方式选择
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def check_dependencies():
    """检查依赖是否安装"""
    print("检查依赖...")
    
    # 检查Python依赖
    try:
        import requests
        import bs4
        print("✓ Python依赖已安装")
    except ImportError as e:
        print(f"✗ Python依赖缺失: {e}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    # 检查wget
    try:
        subprocess.run(['wget', '--version'], capture_output=True, check=True)
        print("✓ wget已安装")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("✗ wget未安装")
        print("请安装wget: sudo apt-get install wget")
        return False
    
    return True

def run_python_crawler(args):
    """运行Python爬虫"""
    print("使用Python爬虫...")
    from isaac_sim_crawler import IsaacSimCrawler
    
    crawler = IsaacSimCrawler(
        base_url=args.url,
        output_dir=args.output
    )
    crawler.crawl(
        max_pages=args.max_pages,
        delay=args.delay
    )

def run_wget_crawler(args):
    """运行wget爬虫"""
    print("使用wget爬虫...")
    
    # 确保URL以index.html结尾
    start_url = args.url
    if not start_url.endswith('.html') and not start_url.endswith('/'):
        start_url = start_url.rstrip('/') + '/index.html'
    elif start_url.endswith('/'):
        start_url = start_url.rstrip('/') + '/index.html'
    
    # 构建wget命令
    cmd = [
        'wget',
        '--mirror',
        '--convert-links',
        '--adjust-extension',
        '--page-requisites',
        '--no-parent',
        '--recursive',
        f'--level={args.max_depth}',
        f'--wait={args.delay}',
        '--random-wait',
        '--user-agent=Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36',
        '--reject=*.pdf,*.zip,*.tar.gz,*.exe,*.dmg',
        '--exclude-directories=/api,/search,/_static,/_sources',
        f'--directory-prefix={args.output}',
        '--no-clobber',
        '--continue',
        '--timeout=30',
        '--tries=3',
        '--progress=bar',
        start_url
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("wget爬取完成!")
    except subprocess.CalledProcessError as e:
        print(f"wget爬取失败: {e}")
        return False
    
    return True

def start_local_server(args):
    """启动本地服务器"""
    print("启动本地Web服务器...")
    
    docs_dir = Path(args.output)
    if not docs_dir.exists():
        print(f"错误: 文档目录不存在: {docs_dir}")
        return False
    
    # 启动服务器
    cmd = [
        sys.executable, '-m', 'http.server', str(args.port)
    ]
    
    print(f"服务器地址: http://localhost:{args.port}")
    print("按 Ctrl+C 停止服务器")
    
    try:
        subprocess.run(cmd, cwd=docs_dir)
    except KeyboardInterrupt:
        print("\n服务器已停止")
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Isaac Sim 文档爬虫')
    parser.add_argument('--url', 
                       default='https://docs.isaacsim.omniverse.nvidia.com/latest/',
                       help='要爬取的网站URL')
    parser.add_argument('--output', default='isaac_sim_docs',
                       help='输出目录')
    parser.add_argument('--method', choices=['python', 'wget', 'auto'],
                       default='auto', help='爬虫方法')
    parser.add_argument('--max-pages', type=int, default=1000,
                       help='最大爬取页面数 (仅Python爬虫)')
    parser.add_argument('--max-depth', type=int, default=10,
                       help='最大爬取深度 (仅wget爬虫)')
    parser.add_argument('--delay', type=float, default=1.0,
                       help='请求间隔（秒）')
    parser.add_argument('--server-only', action='store_true',
                       help='仅启动服务器，不爬取')
    parser.add_argument('--port', type=int, default=8000,
                       help='服务器端口')
    parser.add_argument('--no-deps-check', action='store_true',
                       help='跳过依赖检查')
    
    args = parser.parse_args()
    
    print("Isaac Sim 文档爬虫")
    print("=" * 50)
    
    # 如果只是启动服务器
    if args.server_only:
        return start_local_server(args)
    
    # 检查依赖
    if not args.no_deps_check and not check_dependencies():
        return 1
    
    # 选择爬虫方法
    if args.method == 'auto':
        # 自动选择：优先使用wget，如果失败则使用Python
        print("自动选择爬虫方法...")
        if run_wget_crawler(args):
            print("wget爬取成功!")
        else:
            print("wget爬取失败，尝试Python爬虫...")
            run_python_crawler(args)
    elif args.method == 'wget':
        run_wget_crawler(args)
    elif args.method == 'python':
        run_python_crawler(args)
    
    # 询问是否启动服务器
    if not args.server_only:
        try:
            response = input("\n是否启动本地Web服务器? (y/N): ").strip().lower()
            if response in ['y', 'yes']:
                start_local_server(args)
        except KeyboardInterrupt:
            print("\n程序已退出")
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
