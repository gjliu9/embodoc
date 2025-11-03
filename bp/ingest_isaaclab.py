#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IsaacLab Docs Ingestion (localhost:8090)
---------------------------------------
读取 Sphinx 搜索索引 (searchindex.js) 与 API 索引 (objects.inv)，抓取网页正文，
按段落/标题分块并写入 JSONL，同时构建向量索引（FAISS）。

依赖安装（推荐在独立虚拟环境中）：
    pip install -U requests beautifulsoup4 tqdm numpy faiss-cpu \
                   sentence-transformers sphobjinv

快速使用：
    python ingest_isaaclab.py \
        --base-url http://localhost:8090 \
        --out-dir ./rag_isaaclab2 \
        --embed-config embed_config.json \
        --semantic-chunk \
        --semantic-sim-threshold 0.7

    python ingest_isaaclab.py \
        --base-url http://localhost:8090 \
        --out-dir ./rag_isaaclab \
        --embed-config embed_config.json \
        --chunk-size 1100 --chunk-overlap 150

    python ingest_isaaclab.py \
        --base-url http://localhost:8080/docs.isaacsim.omniverse.nvidia.com/latest/ \
        --out-dir ./rag_isaacsim \
        --embed-config embed_config.json \
        --chunk-size 1100 --chunk-overlap 150

    python ingest_isaaclab.py \
        --base-url http://localhost:8080/docs.isaacsim.omniverse.nvidia.com/latest/py/ \
        --out-dir ./rag_isaacsim_api \
        --embed-config embed_config.json \
        --chunk-size 1100 \
        --chunk-overlap 150

多GPU并行使用：
    # 使用多进程池在多个GPU上并行计算（推荐）
    python ingest_isaaclab.py \
        --base-url http://localhost:8090 \
        --out-dir ./rag_isaaclab \
        --devices cuda:0 cuda:1 cuda:2 \
        --use-multi-process
    
    # 指定特定GPU设备（单GPU）
    python ingest_isaaclab.py \
        --base-url http://localhost:8090 \
        --out-dir ./rag_isaaclab \
        --devices cuda:0
    
    # 强制使用CPU
    python ingest_isaaclab.py \
        --base-url http://localhost:8090 \
        --out-dir ./rag_isaaclab \
        --devices cpu
    
    # 使用环境变量控制GPU（多进程模式）
    CUDA_VISIBLE_DEVICES=0,1,2 python ingest_isaaclab.py \
        --base-url http://localhost:8090 \
        --out-dir ./rag_isaaclab \
        --use-multi-process

输出目录结构：
    rag_isaaclab/
      ├─ chunks.jsonl           # 每行一个分块文档，含元数据
      ├─ pages.csv              # 页级元数据清单
      ├─ api_symbols.json       # 从 objects.inv 解析的 API 符号到 URL 映射（可选）
      ├─ faiss.index            # FAISS 向量索引
      ├─ embeddings.npy         # （可选）嵌入矩阵（float32）
      ├─ manifest.json          # 元信息：模型、时间、源站等
      └─ *.checkpoint.json      # 断点续传检查点文件（自动生成）

断点续传功能：
    # 默认启用断点续传，会跳过已完成的步骤
    python ingest_isaaclab.py --base-url http://localhost:8090
    
    # 禁用断点续传，强制重新开始
    python ingest_isaaclab.py --base-url http://localhost:8090 --no-resume

注意：
- 本脚本只处理 IsaacLab 在 8090 端口（按你的要求），如需改为其他端口，改 --base-url 即可。
- 如果 docs 主题不同，正文容器可能变化；脚本已做多选择器兜底。
- 如遇 searchindex.js 结构差异，脚本提供多种解析模式。
"""

from __future__ import annotations
import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import urljoin

import numpy as np
import requests
from bs4 import BeautifulSoup, NavigableString, Tag
from tqdm import tqdm

# 可选依赖：若不可用则降级
try:
    import faiss  # type: ignore
except Exception as e:
    print(f"FAISS导入失败: {e}")
    print("可能的解决方案:")
    print("1. 降级NumPy: pip install 'numpy<2'")
    print("2. 升级FAISS: pip install faiss-cpu --upgrade")
    print("3. 使用兼容版本: pip install 'faiss-cpu>=1.8.0'")
    faiss = None  # noqa: F401

try:
    import sphobjinv as soi  # type: ignore
except Exception:
    soi = None  # noqa: F401

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:
    SentenceTransformer = None  # type: ignore


# ----------------------------- 工具与数据结构 ----------------------------- #

@dataclasses.dataclass
class PageMeta:
    url: str
    title: str
    docname: Optional[str] = None
    filename: Optional[str] = None


@dataclasses.dataclass
class Chunk:
    id: str
    text: str
    url: str
    page_url: str
    title: str
    section_path: str
    anchor: Optional[str]
    kind: str  # 'api' | 'guide' | 'tutorial' | 'reference' 等
    source: str  # 固定 'isaaclab'
    version: Optional[str]
    code_blocks: List[str]


USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def http_get(url: str, timeout: int = 20) -> requests.Response:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    return resp


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def load_checkpoint(out_dir: Path, checkpoint_name: str) -> Optional[dict]:
    """加载检查点文件"""
    checkpoint_path = out_dir / f"{checkpoint_name}.checkpoint.json"
    if checkpoint_path.exists():
        try:
            with checkpoint_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"加载检查点失败: {e}")
    return None


def save_checkpoint(out_dir: Path, checkpoint_name: str, data: dict) -> None:
    """保存检查点文件"""
    checkpoint_path = out_dir / f"{checkpoint_name}.checkpoint.json"
    try:
        with checkpoint_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存检查点失败: {e}")


def check_file_exists(out_dir: Path, filename: str) -> bool:
    """检查文件是否存在且不为空"""
    file_path = out_dir / filename
    return file_path.exists() and file_path.stat().st_size > 0


def approx_token_count(text: str) -> int:
    # 粗略估计：4 chars ≈ 1 token
    return max(1, len(text) // 4)


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8"), usedforsecurity=False).hexdigest()


# ----------------------------- searchindex.js 解析 ----------------------------- #

SEARCHINDEX_PATTERNS = [
    r"Search\.setIndex\((\{.*\})\);?",
    r"Documentation\.addSearchIndex\((\{.*\})\);?",
    r"window\.__SEARCH_INDEX__\s*=\s*(\{.*\});?",
    r"var\s+SearchIndex\s*=\s*(\{.*\});?",
    r"const\s+searchData\s*=\s*(\{.*\});?",
    r"var\s+searchData\s*=\s*(\{.*\});?",
    r"let\s+searchData\s*=\s*(\{.*\});?",
]


def parse_searchindex(js_text: str) -> dict:
    # 首先尝试现有的正则表达式模式（用于JavaScript包装的JSON）
    for i, pat in enumerate(SEARCHINDEX_PATTERNS):
        m = re.search(pat, js_text, re.S)
        if m:
            txt = m.group(1)
            print(f"匹配到模式 {i+1}: {pat[:50]}...")
            try:
                return json.loads(txt)
            except json.JSONDecodeError as e:
                print(f"JSON解析失败: {e}")
                # 有些构建会在 JSON 中包含单引号或尾逗号，尝试宽松修复
                txt2 = re.sub(r"([,{\[])\s*'([^']*)'\s*:\s*", r'\1"\\2\":', txt)
                txt2 = txt2.replace("\n", " ")
                try:
                    return json.loads(txt2)
                except json.JSONDecodeError as e2:
                    print(f"修复后JSON解析仍然失败: {e2}")
                    continue
    
    # 如果正则表达式失败，尝试直接解析为纯JSON
    print("尝试直接解析为纯JSON...")
    try:
        return json.loads(js_text)
    except json.JSONDecodeError as e:
        print(f"直接JSON解析失败: {e}")
    
    print(f"文件开头: {js_text[:200]}...")
    print(f"文件结尾: ...{js_text[-200:]}")
    raise ValueError("无法在 searchindex.js 中找到可解析的 JSON 数据")


def load_pages_from_searchindex(base_url: str) -> List[PageMeta]:
    if base_url.endswith('.html'):
        # Remove the file part
        root_url = base_url.rsplit('/', 1)[0]
    else:
        # Already a directory
        root_url = base_url.rstrip('/')
    print(f"Root URL: {root_url}")
    
    si_url = urljoin(root_url + "/", "searchindex.js")
    print(f"Searching for searchindex.js at: {si_url}")
    resp = http_get(si_url)
    data = parse_searchindex(resp.text)

    pages: List[PageMeta] = []
    
    # 检查是否是新的搜索数据格式（包含搜索条目数组）
    search_data = None
    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
        # 直接是数组格式
        search_data = data
    elif isinstance(data, dict) and 'data' in data:
        # 包含在 data 字段中
        search_data = data['data']
    
    if search_data and isinstance(search_data, list) and len(search_data) > 0:
        # 新格式：搜索条目数组
        print(f"检测到新格式搜索数据，包含 {len(search_data)} 个条目")
        
        # 收集所有唯一的文件名
        unique_files = set()
        for item in search_data:
            filename = item.get("filename")
            if filename:
                unique_files.add(filename)
        
        print(f"发现 {len(unique_files)} 个唯一文件")
        
        # 为每个唯一文件创建页面
        for filename in unique_files:
            # 确保文件名以 .html 结尾
            if not filename.endswith('.html'):
                if filename.endswith('.rst'):
                    filename = filename[:-4] + '.html'
                else:
                    filename = filename + '.html'
            
            url = urljoin(root_url + "/", filename)
            # 从文件名推断标题
            title = filename.split('/')[-1].replace('.html', '').replace('_', ' ').title()
            pages.append(PageMeta(url=url, title=title, filename=filename))
    
    else:
        # 传统格式：docnames, titles, filenames
        docnames = data.get("docnames") or []
        titles = data.get("titles") or []
        filenames = data.get("filenames") or None

        if filenames and len(filenames) == len(titles):
            for fn, title in zip(filenames, titles):
                # 将 .rst 文件转换为 .html
                if fn.endswith('.rst'):
                    html_fn = fn[:-4] + '.html'
                else:
                    html_fn = fn
                url = urljoin(root_url + "/", html_fn)
                pages.append(PageMeta(url=url, title=title, filename=fn))
        else:
            # 回退用 docnames + .html
            for dn, title in zip(docnames, titles):
                url = urljoin(root_url + "/", f"{dn}.html")
                pages.append(PageMeta(url=url, title=title, docname=dn))

    # 去重
    uniq: Dict[str, PageMeta] = {}
    for p in pages:
        uniq[p.url] = p
    return list(uniq.values())


# ----------------------------- objects.inv 解析（API 符号） ----------------------------- #

def load_api_inventory(base_url: str) -> Dict[str, str]:
    if soi is None:
        return {}
    inv_url = urljoin(base_url.rstrip("/") + "/", "objects.inv")
    try:
        inv = soi.Inventory(url=inv_url)
    except Exception:
        return {}
    mapping: Dict[str, str] = {}
    for obj in getattr(inv, "objects", []):
        # obj: name, uri, dispname, domain, role, priority
        # uri 可能是相对路径，拼接基地址
        mapping[obj.name] = urljoin(base_url.rstrip("/") + "/", obj.uri)
    return mapping


# ----------------------------- 网页正文抽取与分块 ----------------------------- #

MAIN_SELECTORS = [
    "main",  # HTML5 主体
    "div[role=main]",
    "div.bd-content",  # pydata-sphinx-theme
    "div#main-content",
    "div.document",
    "article#content",
    "div.body",
]


def pick_main_container(soup: BeautifulSoup) -> Tag:
    for sel in MAIN_SELECTORS:
        el = soup.select_one(sel)
        if el:
            return el
    # 兜底：取最大文本块
    candidates = soup.find_all("div")
    if not candidates:
        return soup
    best = max(candidates, key=lambda t: len(t.get_text(strip=True)))
    return best


HEADINGS = ["h1", "h2", "h3", "h4"]


@dataclasses.dataclass
class Section:
    title: str
    anchor: Optional[str]
    level: int  # 1..4
    text: str
    code_blocks: List[str]
    path: str  # 例如 "Page H1 > H2 > H3"


def extract_sections(html: str, page_title: str) -> List[Section]:
    soup = BeautifulSoup(html, "html.parser")
    main = pick_main_container(soup)

    # 预处理：移除不应进入正文的辅助节点（锚点/复制按钮等）
    for sel in [
        'a.headerlink',
        '.copybtn',
        '.copybutton',
        '.clipboard-copy',
        '.header-anchor',
    ]:
        for node in main.select(sel):
            try:
                node.decompose()
            except Exception:
                pass

    # 预处理：将内联 <code>（非 <pre> 内）替换为反引号包裹的纯文本，避免被段落 get_text 插入空格
    for code in main.select('code'):
        try:
            if code.find_parent('pre') is None and 'highlight' not in (code.get('class') or []):
                raw = code.get_text("", strip=True)
                code.replace_with(NavigableString(f"`{raw}`"))
        except Exception:
            continue

    # 以标题为边界滚动收集
    sections: List[Section] = []
    stack: List[Tuple[int, str, Optional[str]]] = []  # (level, title, anchor)

    def current_path() -> str:
        return " > ".join([t for (_, t, _) in stack]) or page_title

    cur_text: List[str] = []
    cur_code: List[str] = []
    cur_level: int = 0
    cur_anchor: Optional[str] = None
    cur_title: str = page_title

    def flush():
        nonlocal cur_text, cur_code, cur_level, cur_anchor, cur_title
        text = cleanup_text("\n".join(cur_text))
        text = normalize_code_like_spacing(text)
        if text.strip():
            sections.append(
                Section(
                    title=cur_title,
                    anchor=cur_anchor,
                    level=max(1, cur_level or 1),
                    text=text,
                    code_blocks=cur_code[:],
                    path=current_path(),
                )
            )
        cur_text = []
        cur_code = []

    # 遍历 main 的直接子孙，遇到标题则分段
    for el in main.descendants:
        if isinstance(el, Tag) and el.name in HEADINGS:
            level = int(el.name[1])
            anchor = (el.get("id") or (el.find("a", attrs={"class": "headerlink"}) or {}).get("href"))
            # headerlink 的 href 形如 "#section-name"
            if anchor and anchor.startswith("#"):
                anchor = anchor[1:]
            title = el.get_text(strip=True)

            # 新标题 → 刷新之前的内容
            flush()

            # 维护栈：比当前小/等 level 的弹出
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title, anchor))

            cur_level = level
            cur_anchor = anchor
            cur_title = title
        elif isinstance(el, Tag) and el.name == "pre":
            # 完整代码块
            code_text = el.get_text("\n", strip=False)
            code_text = normalize_code_like_spacing(code_text)
            cur_code.append(code_text)
            cur_text.append("\n\n```\n" + code_text + "\n```\n")
        elif isinstance(el, Tag) and (
            (el.name == 'div' and 'highlight' in (el.get('class') or []))
            or (el.name == 'code' and el.find_parent('pre') is not None)
        ):
            # 兼容高亮容器或 pre>code 结构
            code_text = el.get_text("\n", strip=False)
            code_text = normalize_code_like_spacing(code_text)
            cur_code.append(code_text)
            cur_text.append("\n\n```\n" + code_text + "\n```\n")
        elif isinstance(el, Tag) and el.name in {"p", "li"}:
            # 对普通段落用空格分隔抽取；内联 code 在预处理阶段已替换为反引号包裹文本
            cur_text.append(el.get_text(" ", strip=True))
        elif isinstance(el, NavigableString):
            # 避免把导航/脚注里的游离文本混入，做个简单长度阈值
            s = str(el).strip()
            if len(s) > 0 and len(s) < 2000:
                # 仅在段内补充，不单独收集
                pass
        else:
            # 其他标签（表格、警告等），尽量提取纯文本
            if isinstance(el, Tag) and el.name in {"div", "section", "article", "blockquote"}:
                txt = el.get_text(" ", strip=True)
                if txt and len(txt) > 0:
                    cur_text.append(txt)

    # 末尾刷新
    flush()
    return sections


def cleanup_text(s: str) -> str:
    s = re.sub(r"\u00a0", " ", s)  # nbsp
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def normalize_code_like_spacing(text: str) -> str:
    """修正常见的代码样式空格问题，不影响普通文本。
    仅在典型代码模式周围收紧空格，例如点号、括号、索引和逗号。
    """
    if not text:
        return text
    t = text
    # self . method -> self.method
    t = re.sub(r"(\w)\s*\.(\s*\w)", lambda m: m.group(1) + "." + m.group(2).replace(" ", ""), t)
    # name ( -> name(
    t = re.sub(r"(\w)\s*\(", r"\1(", t)
    # ) { -> ){
    t = re.sub(r"\)\s*\{", r")(", t)
    # ] = -> ]=
    t = re.sub(r"\]\s*=", r"]=", t)
    # : , -> : 
    t = re.sub(r":\s*,\s+", r": ", t)
    # a , b -> a, b
    t = re.sub(r"(\w)\s*,\s*(\w)", r"\1, \2", t)
    # 修复 ; 后面加换行用于可读性（仅在明显是代码块时更合适，但作为保守处理保持原样）
    return t


def chunk_sections(
    sections: List[Section],
    *,
    chunk_size_tokens: int = 1100,
    chunk_overlap_tokens: int = 150,
) -> List[Section]:
    """把较长的 section 再切成固定 token 大小的片段，保持标题/锚点关联。"""
    out: List[Section] = []
    
    # 使用进度条显示处理进度
    with tqdm(total=len(sections), desc="分块处理", unit="section", 
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}') as pbar:
        
        for sec_idx, sec in enumerate(sections):
            tokens = approx_token_count(sec.text)
            
            # 更新进度条描述
            pbar.set_postfix({
                '当前': sec.title[:30] + '...' if len(sec.title) > 30 else sec.title,
                'tokens': tokens
            })
            
            if tokens <= chunk_size_tokens:
                out.append(sec)
                pbar.update(1)
                continue
                
            # 按段落拆分再合并
            paras = [p.strip() for p in re.split(r"\n\n+", sec.text) if p.strip()]
            
            cur: List[str] = []
            cur_codes: List[str] = []
            cur_tok = 0
            i = 0
            chunk_count = 0
            
            while i < len(paras):
                p = paras[i]
                t = approx_token_count(p)
                
                # 如果单个段落就超过chunk_size，需要特殊处理
                if t > chunk_size_tokens:
                    # 先保存当前chunk（如果有的话）
                    if cur:
                        out.append(
                            Section(
                                title=sec.title,
                                anchor=sec.anchor,
                                level=sec.level,
                                text=cleanup_text("\n\n".join(cur)),
                                code_blocks=sec.code_blocks[:],
                                path=sec.path,
                            )
                        )
                        chunk_count += 1
                        cur = []
                        cur_tok = 0
                    
                    # 对于超大段落，直接作为一个独立的chunk
                    out.append(
                        Section(
                            title=sec.title,
                            anchor=sec.anchor,
                            level=sec.level,
                            text=cleanup_text(p),
                            code_blocks=sec.code_blocks[:],
                            path=sec.path,
                        )
                    )
                    chunk_count += 1
                    i += 1  # 重要：必须递增i
                    continue
                    
                if cur_tok + t <= chunk_size_tokens or not cur:
                    cur.append(p)
                    cur_tok += t
                    i += 1
                else:
                    out.append(
                        Section(
                            title=sec.title,
                            anchor=sec.anchor,
                            level=sec.level,
                            text=cleanup_text("\n\n".join(cur)),
                            code_blocks=sec.code_blocks[:],
                            path=sec.path,
                        )
                    )
                    chunk_count += 1
                    
                    # 重叠：从末尾回退若干 token
                    back = []
                    btok = 0
                    j = len(cur) - 1
                    while j >= 0 and btok < chunk_overlap_tokens:
                        back_piece = cur[j]
                        btok += approx_token_count(back_piece)
                        back.append(back_piece)
                        j -= 1
                    cur = list(reversed(back))
                    cur_tok = sum(approx_token_count(x) for x in cur)
                    # 重要：处理完重叠后，必须递增i移动到下一个段落
                    i += 1
                    
            if cur:
                out.append(
                    Section(
                        title=sec.title,
                        anchor=sec.anchor,
                        level=sec.level,
                        text=cleanup_text("\n\n".join(cur)),
                        code_blocks=sec.code_blocks[:],
                        path=sec.path,
                    )
                )
                
            # 更新进度条
            pbar.update(1)
    
    return out


def semantic_chunk_sections(
    sections: List[Section],
    *,
    semantic_model: "SentenceTransformer",
    chunk_size_tokens: int = 1100,
    chunk_overlap_tokens: int = 150,
    sim_threshold: float = 0.65,
) -> List[Section]:
    """按语义相似度进行连续段落聚类，再受 token 限制切分。
    - 连续段落两两相似度 < 阈值时强制断开。
    - 每个组内再根据 token 上限切分，并应用与规则型分块相同的重叠。
    """
    out: List[Section] = []

    def split_paragraphs(text: str) -> List[str]:
        paras = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
        return paras if paras else [text.strip()]

    for sec in sections:
        paras = split_paragraphs(sec.text)
        if len(paras) == 1:
            out.append(sec)
            continue

        # 编码段落并标准化
        embs = semantic_model.encode(paras, normalize_embeddings=True)

        # 1) 语义分组：按相邻相似度阈值切分
        groups: List[List[int]] = []
        current: List[int] = [0]
        for i in range(1, len(paras)):
            # 余弦相似度（已归一化，点积即可）
            sim = float(np.dot(embs[i - 1], embs[i]))
            if sim < sim_threshold:
                groups.append(current)
                current = [i]
            else:
                current.append(i)
        groups.append(current)

        # 2) 组内再按 token 上限切分 + 重叠
        for idxs in groups:
            group_paras = [paras[i] for i in idxs]
            # 线性扫描切分
            cur: List[str] = []
            cur_tok = 0
            i = 0
            while i < len(group_paras):
                p = group_paras[i]
                t = approx_token_count(p)
                if cur_tok + t <= chunk_size_tokens or not cur:
                    cur.append(p)
                    cur_tok += t
                    i += 1
                else:
                    # 输出当前块
                    text = cleanup_text("\n\n".join(cur))
                    text = normalize_code_like_spacing(text)
                    out.append(
                        Section(
                            title=sec.title,
                            anchor=sec.anchor,
                            level=sec.level,
                            text=text,
                            code_blocks=sec.code_blocks[:],
                            path=sec.path,
                        )
                    )
                    # 生成重叠
                    back = []
                    btok = 0
                    j = len(cur) - 1
                    while j >= 0 and btok < chunk_overlap_tokens:
                        back_piece = cur[j]
                        btok += approx_token_count(back_piece)
                        back.append(back_piece)
                        j -= 1
                    cur = list(reversed(back))
                    cur_tok = sum(approx_token_count(x) for x in cur)
                    i += 1
            if cur:
                text = cleanup_text("\n\n".join(cur))
                text = normalize_code_like_spacing(text)
                out.append(
                    Section(
                        title=sec.title,
                        anchor=sec.anchor,
                        level=sec.level,
                        text=text,
                        code_blocks=sec.code_blocks[:],
                        path=sec.path,
                    )
                )
    return out


def guess_kind(url: str) -> str:
    u = url.lower()
    if "/api/" in u or "/reference/" in u or "/classes/" in u:
        return "api"
    if "/tutorial" in u or "/examples/" in u or "/howto/" in u:
        return "tutorial"
    if "/guides/" in u:
        return "guide"
    return "reference"


# ----------------------------- 写入 JSONL / 构建向量索引 ----------------------------- #

def write_jsonl(path: Path, items: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def get_available_gpus() -> List[str]:
    """检测可用的GPU设备"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            return [f"cuda:{i}" for i in range(gpu_count)]
    except ImportError:
        pass
    return []


def build_embeddings(
    texts: List[str],
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 64,
    normalize: bool = True,
    devices: Optional[List[str]] = None,
    use_multi_process: bool = False,
) -> np.ndarray:
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers 未安装，请先 pip install sentence-transformers")
    
    import os
    
    # 检测可用GPU
    available_gpus = get_available_gpus()
    print(f"检测到可用GPU: {available_gpus}")
    
    # 确定使用的设备
    if devices is None:
        if available_gpus:
            devices = available_gpus
        else:
            devices = ["cpu"]
    
    print(f"使用设备: {devices}")
    
    # 首先尝试使用当前目录下的本地模型
    current_dir = Path(__file__).parent
    local_model_path = current_dir / model_name.split("/")[-1]
    print(f"本地模型路径: {local_model_path}")
    if local_model_path.exists():
        print(f"使用本地模型: {local_model_path}")
        try:
            model = SentenceTransformer(str(local_model_path))
            print(f"成功加载本地模型")
        except Exception as e:
            print(f"本地模型加载失败: {e}")
            print("尝试从网络下载模型...")
            # 如果本地模型加载失败，回退到网络下载
            model = _load_model_from_network(model_name)
    else:
        print(f"本地模型不存在: {local_model_path}")
        print("从网络下载模型...")
        model = _load_model_from_network(model_name)
    
    print(f"模型加载完成，开始计算嵌入向量...")
    
    # 多GPU并行处理
    if use_multi_process and len(devices) > 1 and all(device.startswith("cuda") for device in devices):
        print(f"使用多进程池在 {len(devices)} 个GPU上并行计算...")
        # 设置CUDA_VISIBLE_DEVICES环境变量
        import os
        original_cuda_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
        cuda_device_ids = [device.split(':')[1] for device in devices if device.startswith('cuda:')]
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(cuda_device_ids)
        
        try:
            pool = model.start_multi_process_pool()
            embs = model.encode(
                texts,
                pool=pool,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=normalize,
            )
            model.stop_multi_process_pool(pool)
        finally:
            # 恢复原始CUDA_VISIBLE_DEVICES设置
            if original_cuda_devices is not None:
                os.environ['CUDA_VISIBLE_DEVICES'] = original_cuda_devices
            elif 'CUDA_VISIBLE_DEVICES' in os.environ:
                del os.environ['CUDA_VISIBLE_DEVICES']
    else:
        # 单GPU或多GPU（非多进程模式）
        if len(devices) == 1:
            device = devices[0]
            print(f"使用单设备: {device}")
            embs = model.encode(
                texts,
                device=device,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=normalize,
            )
        else:
            # 多GPU但使用第一个GPU（sentence-transformers的默认行为）
            print(f"多GPU环境，使用第一个GPU: {devices[0]}")
            embs = model.encode(
                texts,
                device=devices[0],
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=normalize,
            )
    
    embs = np.asarray(embs, dtype=np.float32)
    return embs


def _load_model_from_network(model_name: str):
    """从网络加载模型的辅助函数"""
    import os
    
    # 设置多个相关的环境变量来确保使用镜像源
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.expanduser('~/.cache/huggingface/hub')
    
    # 尝试直接使用镜像URL
    try:
        print(f"正在从 hf-mirror.com 下载模型: {model_name}")
        
        # 方法1: 尝试使用镜像URL直接加载
        mirror_model_name = f"https://hf-mirror.com/{model_name}"
        model = SentenceTransformer(
            mirror_model_name,
            trust_remote_code=True,
            cache_folder=os.path.expanduser('~/.cache/huggingface/hub')
        )
        print(f"成功从 hf-mirror.com 加载模型")
        return model
        
    except Exception as e:
        print(f"从 hf-mirror.com 下载失败: {e}")
        print("尝试使用环境变量方式...")
        
        # 方法2: 使用环境变量
        try:
            os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
            model = SentenceTransformer(
                model_name,
                trust_remote_code=True,
                cache_folder=os.path.expanduser('~/.cache/huggingface/hub')
            )
            print(f"成功通过环境变量从 hf-mirror.com 加载模型")
            return model
        except Exception as e2:
            print(f"环境变量方式也失败: {e2}")
            print("尝试使用原始 HuggingFace 地址...")
            
            # 方法3: 回退到原始地址
            os.environ.pop('HF_ENDPOINT', None)
            model = SentenceTransformer(
                model_name,
                trust_remote_code=True,
                cache_folder=os.path.expanduser('~/.cache/huggingface/hub')
            )
            print(f"成功从原始地址加载模型")
            return model


def build_faiss_index(embs: np.ndarray, out_path: Path) -> None:
    if faiss is None:
        raise RuntimeError("faiss 未安装，请先 pip install faiss-cpu 或 faiss-gpu")
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    faiss.write_index(index, str(out_path))


# ----------------------------- 主流程 ----------------------------- #

def ingest(
    base_url: str,
    out_dir: Path,
    chunk_size: int = 1100,
    chunk_overlap: int = 150,
    embed_model: str = "BAAI/bge-m3",
    limit_pages: int = 0,
    devices: Optional[List[str]] = None,
    use_multi_process: bool = False,
    resume: bool = True,
) -> None:
    ensure_dir(out_dir)

    # 步骤1: 读取页面列表
    print(f"[1/5] 读取 searchindex.js: {base_url}")
    if resume and check_file_exists(out_dir, "pages.csv"):
        print("  - 发现已存在的页面列表，跳过下载")
        pages = []
        with (out_dir / "pages.csv").open("r", encoding="utf-8") as f:
            lines = f.readlines()[1:]  # 跳过标题行
            for line in lines:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    pages.append(PageMeta(url=parts[0], title=parts[1], 
                                        docname=parts[2] if len(parts) > 2 and parts[2] else None,
                                        filename=parts[3] if len(parts) > 3 and parts[3] else None))
    else:
        pages = load_pages_from_searchindex(base_url)
        if limit_pages > 0:
            pages = pages[:limit_pages]
        
        # 保存页清单
        pages_csv = out_dir / "pages.csv"
        with pages_csv.open("w", encoding="utf-8") as f:
            f.write("url\ttitle\tdocname\tfilename\n")
            for p in pages:
                f.write(f"{p.url}\t{p.title}\t{p.docname or ''}\t{p.filename or ''}\n")
    
    print(f"  - 共发现页面: {len(pages)}")

    # 步骤2: 读取API符号映射
    print("[2/5] 读取 objects.inv（API 符号映射）…")
    if resume and check_file_exists(out_dir, "api_symbols.json"):
        print("  - 发现已存在的API符号映射，跳过下载")
        with (out_dir / "api_symbols.json").open("r", encoding="utf-8") as f:
            api_map = json.load(f)
    else:
        api_map = load_api_inventory(base_url)
        if api_map:
            with (out_dir / "api_symbols.json").open("w", encoding="utf-8") as f:
                json.dump(api_map, f, ensure_ascii=False, indent=2)
    
    print(f"  - 符号数量: {len(api_map)}")

    # 步骤3: 抓取与分块
    print("[3/5] 抓取与分块…")
    chunks: List[Chunk] = []
    
    if resume and check_file_exists(out_dir, "chunks.jsonl"):
        print("  - 发现已存在的分块文件，跳过抓取与分块")
        # 从现有文件加载chunks
        with (out_dir / "chunks.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                chunk_data = json.loads(line.strip())
                chunks.append(Chunk(**chunk_data))
    else:
        # 检查是否有部分完成的检查点
        checkpoint = load_checkpoint(out_dir, "chunks") if resume else None
        processed_urls = set(checkpoint.get("processed_urls", [])) if checkpoint else set()
        
        # 准备语义分块模型（如启用）
        semantic_model = None
        if 'args' in globals() and args.semantic_chunk:
            # 语义分块默认使用嵌入模型名；若未提供则回退到 bge-m3
            sem_model_name = embed_model or "BAAI/bge-m3"
            try:
                current_dir = Path(__file__).parent
                local_model_path = current_dir / sem_model_name.split("/")[-1]
                if local_model_path.exists():
                    semantic_model = SentenceTransformer(str(local_model_path))
                else:
                    semantic_model = _load_model_from_network(sem_model_name)
            except Exception as e:
                print(f"⚠️ 语义分块模型加载失败，将回退到规则分块: {e}")
                semantic_model = None

        for p in tqdm(pages, desc="fetch+chunk", bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}'):
            if p.url in processed_urls:
                tqdm.write(f"跳过已处理: {p.url}")
                continue
                
            tqdm.write(f"Processing: {p.url}")
            try:
                html = http_get(p.url).text
            except Exception as e:
                # 跳过不可达页面
                sys.stderr.write(f"[WARN] 获取失败 {p.url}: {e}\n")
                continue
            secs = extract_sections(html, p.title)
            original_sections = len(secs)
            if semantic_model is not None and args.semantic_chunk:
                secs = semantic_chunk_sections(
                    secs,
                    semantic_model=semantic_model,
                    chunk_size_tokens=chunk_size,
                    chunk_overlap_tokens=chunk_overlap,
                    sim_threshold=args.semantic_sim_threshold,
                )
            else:
                secs = chunk_sections(secs, chunk_size_tokens=chunk_size, chunk_overlap_tokens=chunk_overlap)
            final_chunks = len(secs)
            if final_chunks > original_sections:
                tqdm.write(f"  {p.title[:50]}...: {original_sections} sections -> {final_chunks} chunks")
            # 生成 Chunk 列表
            for s in secs:
                anchor = s.anchor
                url = p.url + (f"#{anchor}" if anchor else "")
                kind = guess_kind(p.url)
                cid = sha1_hex(url + "\n" + s.text[:512])
                chunks.append(
                    Chunk(
                        id=cid,
                        text=s.text,
                        url=url,
                        page_url=p.url,
                        title=p.title,
                        section_path=s.path,
                        anchor=anchor,
                        kind=kind,
                        source="isaaclab",
                        version=None,
                        code_blocks=s.code_blocks,
                    )
                )
            
            # 更新检查点
            processed_urls.add(p.url)
            save_checkpoint(out_dir, "chunks", {"processed_urls": list(processed_urls)})

        # 写 JSONL
        chunks_path = out_dir / "chunks.jsonl"
        write_jsonl(
            chunks_path,
            (
                dataclasses.asdict(c)
                for c in chunks
            ),
        )

    print(f"  - 生成分块: {len(chunks)}")

    # 步骤4: 计算向量嵌入
    print("[4/5] 计算向量嵌入…")
    texts = [c.text for c in chunks]
    if not texts:
        raise RuntimeError("未生成任何分块，无法进行嵌入与建索引。请检查 base-url 是否正确。")
    
    if resume and check_file_exists(out_dir, "embeddings.npy"):
        print("  - 发现已存在的嵌入文件，跳过计算")
        embs = np.load(out_dir / "embeddings.npy")
    else:
        embs = build_embeddings(
            texts, 
            model_name=embed_model,
            devices=devices,
            use_multi_process=use_multi_process
        )
        np.save(out_dir / "embeddings.npy", embs)

    # 步骤5: 构建 FAISS 索引
    print("[5/5] 构建 FAISS 索引…")
    if resume and check_file_exists(out_dir, "faiss.index"):
        print("  - 发现已存在的FAISS索引，跳过构建")
    else:
        build_faiss_index(embs, out_dir / "faiss.index")

    # 推断嵌入维度
    inferred_dim = int(embs.shape[1]) if 'embs' in locals() and isinstance(embs, np.ndarray) else None
    manifest = {
        "base_url": base_url,
        "source": "isaaclab",
        "created_at": dt.datetime.now().isoformat(),
        "num_pages": len(pages),
        "num_chunks": len(chunks),
        "embed_model": embed_model,
        "embed_dim": inferred_dim,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("✅ 完成。输出目录：", out_dir)


# ----------------------------- CLI ----------------------------- #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest IsaacLab docs (Sphinx) into JSONL + FAISS")
    parser.add_argument("--base-url", type=str, default="https://isaac-sim.github.io/IsaacLab/main/", help="IsaacLab 文档根 URL")
    parser.add_argument("--out-dir", type=Path, default=Path("./rag_isaaclab_debug"))
    parser.add_argument("--chunk-size", type=int, default=1100)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--embed-config", type=Path, default=Path("embed_config.json"), help='JSON file specifying embedding model and dimension, e.g. {"model": "BAAI/bge-m3", "dimension": 1024}')
    parser.add_argument("--semantic-chunk", action="store_true", help="启用语义分块（相似段落合并，不相似断开）")
    parser.add_argument("--semantic-sim-threshold", type=float, default=0.65, help="相邻段落相似度阈值，低于该值则断开")
    parser.add_argument("--limit-pages", type=int, default=0, help="调试用：仅处理前 N 个页面（0 为全部）")
    parser.add_argument("--devices", type=str, nargs="+", default=None, 
                       help="指定GPU设备，如 --devices cuda:0 cuda:1 或 --devices cpu")
    parser.add_argument("--use-multi-process", action="store_true", 
                       help="使用多进程池进行多GPU并行计算（推荐用于多GPU环境）")
    parser.add_argument("--resume", action="store_true", 
                       help="启用断点续传，跳过已完成的步骤")

    args = parser.parse_args()

    # Load embed config if provided
    embed_model: Optional[str] = None
    embed_dim: Optional[int] = None
    if args.embed_config and Path(args.embed_config).exists():
        try:
            with Path(args.embed_config).open("r", encoding="utf-8") as f:
                cfg = json.load(f)
            embed_model = cfg.get("embed_model")
            embed_dim = cfg.get("embed_dim")
            print(f"使用嵌入配置: model={embed_model}, dim={embed_dim}")
        except Exception as e:
            print(f"读取嵌入配置失败，使用默认模型: {e}")

    ingest(
        base_url=args.base_url,
        out_dir=args.out_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embed_model=embed_model,
        limit_pages=args.limit_pages,
        devices=args.devices,
        use_multi_process=args.use_multi_process,
        resume=args.resume,
    )
