#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地Web服务器
用于提供下载的Isaac Sim文档
"""

import os
import sys
import http.server
import socketserver
import webbrowser
import argparse
from pathlib import Path

class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """自定义HTTP请求处理器"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).parent / "isaac_sim_docs"), **kwargs)
    
    def end_headers(self):
        # 添加CORS头以支持本地访问
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()
    
    def do_GET(self):
        # 如果请求的是目录，尝试返回index.html
        if self.path.endswith('/') or self.path == '':
            index_path = os.path.join(self.directory, self.path.lstrip('/'), 'index.html')
            if os.path.exists(index_path):
                self.path = self.path.rstrip('/') + '/index.html'
        
        return super().do_GET()

def start_server(port=8000, open_browser=True):
    """启动本地服务器"""
    # 检查文档目录是否存在
    docs_dir = Path(__file__).parent / "isaac_sim_docs"
    if not docs_dir.exists():
        print(f"错误: 文档目录不存在: {docs_dir}")
        print("请先运行爬虫脚本下载文档")
        return False
    
    # 创建服务器
    with socketserver.TCPServer(("", port), CustomHTTPRequestHandler) as httpd:
        print(f"本地服务器已启动")
        print(f"访问地址: http://localhost:{port}")
        print(f"文档目录: {docs_dir}")
        print("按 Ctrl+C 停止服务器")
        
        # 自动打开浏览器
        if open_browser:
            try:
                webbrowser.open(f'http://localhost:{port}')
                print("已自动打开浏览器")
            except Exception as e:
                print(f"无法自动打开浏览器: {e}")
        
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n服务器已停止")
            return True
    
    return False

def main():
    parser = argparse.ArgumentParser(description='Isaac Sim 文档本地服务器')
    parser.add_argument('--port', type=int, default=8000,
                       help='服务器端口 (默认: 8000)')
    parser.add_argument('--no-browser', action='store_true',
                       help='不自动打开浏览器')
    
    args = parser.parse_args()
    
    start_server(args.port, not args.no_browser)

if __name__ == '__main__':
    main()
