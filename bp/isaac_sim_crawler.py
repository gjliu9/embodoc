#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Isaac Sim 文档网站爬虫
用于下载 https://docs.isaacsim.omniverse.nvidia.com/latest/py/ 的所有内容
"""

import os
import sys
import time
import requests
import urllib.parse
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
import re
from pathlib import Path
import json
import logging
from typing import Set, List, Dict
import argparse

class IsaacSimCrawler:
    def __init__(self, base_url: str, output_dir: str = "isaac_sim_docs"):
        self.base_url = base_url.rstrip('/')
        self.domain = urlparse(base_url).netloc
        self.output_dir = Path(output_dir)
        self.visited_urls: Set[str] = set()
        self.failed_urls: Set[str] = set()
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        
        # 创建输出目录
        self.output_dir.mkdir(exist_ok=True)
        
        # 设置日志
        self.setup_logging()
        
        # 统计信息
        self.stats = {
            'pages_downloaded': 0,
            'assets_downloaded': 0,
            'total_size': 0
        }
    
    def setup_logging(self):
        """设置日志记录"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.output_dir / 'crawler.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def is_valid_url(self, url: str) -> bool:
        """检查URL是否有效且应该被爬取"""
        parsed = urlparse(url)
        
        # 只爬取同一域名的内容
        if parsed.netloc != self.domain:
            return False
        
        # 排除一些不需要的文件类型
        excluded_extensions = {'.pdf', '.zip', '.tar.gz', '.exe', '.dmg'}
        if any(url.lower().endswith(ext) for ext in excluded_extensions):
            return False
        
        # 排除一些不需要的路径
        excluded_paths = ['/api/', '/search/', '/_static/', '/_sources/']
        if any(path in url for path in excluded_paths):
            return False
        
        return True
    
    def normalize_url(self, url: str) -> str:
        """标准化URL"""
        # 移除锚点
        url = url.split('#')[0]
        # 移除查询参数（除了必要的）
        if '?' in url:
            base, query = url.split('?', 1)
            # 保留一些重要的查询参数
            important_params = ['highlight', 'search']
            if any(param in query for param in important_params):
                return url
            return base
        return url
    
    def get_local_path(self, url: str) -> Path:
        """将URL转换为本地文件路径"""
        parsed = urlparse(url)
        path = parsed.path.strip('/')
        
        if not path or path == 'py/':
            return self.output_dir / 'index.html'
        
        # 移除 'py/' 前缀
        if path.startswith('py/'):
            path = path[3:]
        
        # 确保以 .html 结尾
        if not path.endswith('.html') and not path.endswith('/'):
            path += '.html'
        elif path.endswith('/'):
            path += 'index.html'
        
        return self.output_dir / path
    
    def download_file(self, url: str, local_path: Path) -> bool:
        """下载文件"""
        try:
            response = self.session.get(url, timeout=30, stream=True)
            response.raise_for_status()
            
            # 创建目录
            local_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 下载文件
            with open(local_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            
            self.stats['total_size'] += local_path.stat().st_size
            return True
            
        except Exception as e:
            self.logger.error(f"下载失败 {url}: {e}")
            return False
    
    def extract_links(self, html_content: str, base_url: str) -> List[str]:
        """从HTML内容中提取链接"""
        soup = BeautifulSoup(html_content, 'html.parser')
        links = []
        
        # 提取所有链接
        for tag in soup.find_all(['a', 'link', 'script', 'img']):
            url = None
            if tag.name == 'a':
                url = tag.get('href')
            elif tag.name == 'link':
                url = tag.get('href')
            elif tag.name == 'script':
                url = tag.get('src')
            elif tag.name == 'img':
                url = tag.get('src')
            
            if url:
                # 转换为绝对URL
                absolute_url = urljoin(base_url, url)
                if self.is_valid_url(absolute_url):
                    links.append(absolute_url)
        
        return links
    
    def fix_local_links(self, html_content: str, current_url: str) -> str:
        """修复HTML中的链接，使其指向本地文件"""
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # 修复链接
        for tag in soup.find_all(['a', 'link', 'script', 'img']):
            url_attr = None
            if tag.name == 'a':
                url_attr = 'href'
            elif tag.name == 'link':
                url_attr = 'href'
            elif tag.name == 'script':
                url_attr = 'src'
            elif tag.name == 'img':
                url_attr = 'src'
            
            if url_attr and tag.get(url_attr):
                original_url = tag[url_attr]
                absolute_url = urljoin(current_url, original_url)
                
                if self.is_valid_url(absolute_url):
                    # 转换为相对路径
                    local_path = self.get_local_path(absolute_url)
                    relative_path = os.path.relpath(local_path, self.get_local_path(current_url).parent)
                    tag[url_attr] = relative_path
        
        return str(soup)
    
    def crawl_page(self, url: str) -> bool:
        """爬取单个页面"""
        if url in self.visited_urls:
            return True
        
        self.visited_urls.add(url)
        normalized_url = self.normalize_url(url)
        
        try:
            self.logger.info(f"正在爬取: {normalized_url}")
            response = self.session.get(normalized_url, timeout=30)
            response.raise_for_status()
            
            # 确定内容类型
            content_type = response.headers.get('content-type', '').lower()
            
            if 'text/html' in content_type:
                # HTML页面
                local_path = self.get_local_path(normalized_url)
                
                # 修复链接
                fixed_html = self.fix_local_links(response.text, normalized_url)
                
                # 保存文件
                local_path.parent.mkdir(parents=True, exist_ok=True)
                with open(local_path, 'w', encoding='utf-8') as f:
                    f.write(fixed_html)
                
                self.stats['pages_downloaded'] += 1
                
                # 提取链接
                links = self.extract_links(fixed_html, normalized_url)
                return links
                
            else:
                # 静态资源
                local_path = self.get_local_path(normalized_url)
                if self.download_file(normalized_url, local_path):
                    self.stats['assets_downloaded'] += 1
                    return True
                else:
                    return False
                    
        except Exception as e:
            self.logger.error(f"爬取失败 {normalized_url}: {e}")
            self.failed_urls.add(normalized_url)
            return False
    
    def crawl(self, max_pages: int = 1000, delay: float = 1.0):
        """开始爬取"""
        self.logger.info(f"开始爬取 {self.base_url}")
        self.logger.info(f"输出目录: {self.output_dir}")
        
        # 从主页开始
        urls_to_visit = [self.base_url]
        pages_crawled = 0
        
        while urls_to_visit and pages_crawled < max_pages:
            current_url = urls_to_visit.pop(0)
            
            if current_url in self.visited_urls:
                continue
            
            result = self.crawl_page(current_url)
            
            if isinstance(result, list):
                # 添加新发现的链接
                for link in result:
                    if link not in self.visited_urls and link not in urls_to_visit:
                        urls_to_visit.append(link)
            
            pages_crawled += 1
            
            # 延迟以避免过于频繁的请求
            time.sleep(delay)
            
            # 每10页显示一次进度
            if pages_crawled % 10 == 0:
                self.logger.info(f"已爬取 {pages_crawled} 页，待爬取 {len(urls_to_visit)} 页")
        
        self.logger.info("爬取完成!")
        self.print_stats()
    
    def print_stats(self):
        """打印统计信息"""
        self.logger.info("=" * 50)
        self.logger.info("爬取统计:")
        self.logger.info(f"页面下载: {self.stats['pages_downloaded']}")
        self.logger.info(f"资源下载: {self.stats['assets_downloaded']}")
        self.logger.info(f"总大小: {self.stats['total_size'] / 1024 / 1024:.2f} MB")
        self.logger.info(f"失败URL: {len(self.failed_urls)}")
        
        if self.failed_urls:
            self.logger.info("失败的URL:")
            for url in list(self.failed_urls)[:10]:  # 只显示前10个
                self.logger.info(f"  - {url}")
        
        # 保存统计信息
        stats_file = self.output_dir / 'crawl_stats.json'
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump({
                'stats': self.stats,
                'failed_urls': list(self.failed_urls),
                'visited_urls_count': len(self.visited_urls)
            }, f, indent=2, ensure_ascii=False)

def main():
    parser = argparse.ArgumentParser(description='Isaac Sim 文档网站爬虫')
    parser.add_argument('--url', default='https://docs.isaacsim.omniverse.nvidia.com/latest/',
                       help='要爬取的网站URL')
    parser.add_argument('--output', default='isaac_sim_docs',
                       help='输出目录')
    parser.add_argument('--max-pages', type=int, default=1000,
                       help='最大爬取页面数')
    parser.add_argument('--delay', type=float, default=1.0,
                       help='请求间隔（秒）')
    
    args = parser.parse_args()
    
    crawler = IsaacSimCrawler(args.url, args.output)
    crawler.crawl(args.max_pages, args.delay)

if __name__ == '__main__':
    main()
