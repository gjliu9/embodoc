#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch evaluator for RAGQASystem
--------------------------------
Given a JSON file of questions, run batch QA using RAG and write results to a TXT file.

Usage examples:
  python batch_rag_eval.py \
      --input questions.json \
      --retrieval-groups-file ./retrieval_groups.json \
      --provider openai \
      --top-k 5 \
      --language zh

Input JSON format:
  - List of strings: ["question1", "question2", ...]
  - OR list of objects: [{"id": "q1", "question": "..."}, ...]

Output TXT format (append per question):
  === Q{n} =====================================
  ID: <id or n>
  Question: <text>
  Answer: <text>
  Sources:
    - <source1>
    - <source2>
  ---------------------------------------------
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import re
import sys
from utils.query_isaaclab import IsaacLabRAG
from utils.merged_rag_system import MergedRAGSystem, SearchResult
from utils.llm_integration import LLMFactory, PromptTemplate, load_llm_config, LLMResponse



def _clean_code_text(text: str) -> str:
    """Clean up weird spacing in code text that comes from RAG extraction.
    
    Fixes character-by-character spacing that appears when code is extracted from PDFs.
    """
    if not text:
        return text
    
    # Aggressively compress whitespace: multiple spaces/newlines -> single space
    text = re.sub(r'\s+', ' ', text)
    
    # Fix common patterns with better regex
    # Fix "self . method ()" -> "self.method()"
    text = re.sub(r'(\w+)\s*\.\s*(\w+)', r'\1.\2', text)
    
    # Fix "function (" -> "function("
    text = re.sub(r'(\w+)\s*\(', r'\1(', text)
    
    # Fix ") {", "] =", etc.
    text = re.sub(r'\)\s+\{', r'){', text)
    text = re.sub(r'\]\s*=', r']=', text)
    
    # Fix ": , " -> ": "
    text = re.sub(r':\s*,\s+', ': ', text)
    
    # Fix "= \n" or similar patterns
    text = re.sub(r'=\s*\n\s*', '= ', text)
    
    # Fix arrays/list separators "a , b" -> "a, b"
    text = re.sub(r'(\w)\s*,\s*(\w)', r'\1, \2', text)
    
    # Restore minimal line breaks for readability
    # Add line break after semicolon, colon (for YAML), and certain operators
    text = re.sub(r';(?!\w)', r';\n', text)
    
    return text.strip()


def load_questions(path: Path) -> List[Dict[str, Any]]:
    """Load questions from JSON.

    Supports two formats:
      1) ["q1", "q2", ...]
      2) [{"id": "q1", "question": "..."}, ...]
    Returns a normalized list of {id: str, question: str}.
    """
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    normalized: List[Dict[str, Any]] = []

    if isinstance(data, list):
        for idx, item in enumerate(data, start=1):
            if isinstance(item, str):
                normalized.append({"id": f"q{idx}", "question": item})
            elif isinstance(item, dict):
                qtext = item.get("question") or item.get("q") or item.get("text")
                if not qtext:
                    raise ValueError(f"Question object at index {idx} missing 'question' field: {item}")
                qid = str(item.get("id") or f"q{idx}")
                normalized.append({"id": qid, "question": qtext})
            else:
                raise ValueError(f"Unsupported question item at index {idx}: {type(item)}")
    else:
        raise ValueError("Input JSON must be a list of strings or list of objects")

    return normalized


def format_sources(sources: List[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    for src in sources[:5]:  # limit display
        if "title" in src:
            mark = f" [{src.get('source', '')}]" if src.get('source') else ""
            lines.append(f"- {src['title']} ({src['type']}){mark}")
        elif "symbol" in src:
            lines.append(f"- {src['symbol']} (API)")
        else:
            # Fallback minimal
            t = src.get("type", "src")
            lines.append(f"- {t}")
    return lines


def _preview_text(text: str, limit: int = 500) -> str:
    # 保留函数但不再使用预览逻辑（按需可恢复）
    return (text or "").strip()


def _normalize_rag_results(results: Any) -> List[Dict[str, Any]]:
    """Normalize various RAG result item shapes into a common dict schema.
    Output keys (best-effort):
      rank, type, title, symbol, kind, score, relevance, url, text, source, match_type, code_blocks
    """
    out: List[Dict[str, Any]] = []

    if not results:
        return out

    for i, item in enumerate(results, start=1):
        rec: Dict[str, Any] = {"rank": i}

        # Case 1: Original RAG dict results
        if isinstance(item, dict):
            rtype = item.get("type")
            rec["type"] = rtype or "unknown"

            if rtype == "semantic":
                chunk = item.get("chunk", {})
                rec.update({
                    "title": chunk.get("title"),
                    "kind": chunk.get("kind"),
                    "url": chunk.get("url") or chunk.get("page_url"),
                    "score": item.get("score"),
                    "text": (chunk.get("text") or ""),
                    "code_blocks": chunk.get("code_blocks", []),
                })
            elif rtype == "api":
                rec.update({
                    "symbol": item.get("symbol"),
                    "url": item.get("url"),
                    "match_type": item.get("match_type"),
                    "score": item.get("score"),
                })
            else:
                # Fallback for unknown dict type
                rec.update({k: v for k, v in item.items() if k not in rec})

        else:
            # Case 2: MergedRAG SearchResult object (duck-typing)
            try:
                title = getattr(item, "title", None)
                kind = getattr(item, "kind", None)
                relevance = getattr(item, "relevance", None)
                source = getattr(item, "source", None)
                content = getattr(item, "content", None)
                url = getattr(item, "url", None)
                if title is not None or kind is not None or relevance is not None:
                    rec.update({
                        "type": "merged",
                        "title": title,
                        "kind": kind,
                        "relevance": relevance,
                        "source": source,
                        "url": url,
                        "text": (content or ""),
                    })
                else:
                    rec["type"] = "unknown_obj"
            except Exception:
                rec["type"] = "unknown_obj"

        out.append(rec)

    return out


def _format_rag_results_text(norm: List[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    if not norm:
        lines.append("(no RAG results)\n")
        return lines

    for rec in norm:
        rtype = rec.get("type")
        rank = rec.get("rank")
        if rtype == "semantic":
            title = rec.get("title") or "(untitled)"
            kind = rec.get("kind") or "unknown"
            score = rec.get("score")
            url = rec.get("url") or ""
            text_full = rec.get("text") or ""
            # Clean up weird spacing in text (e.g., "self . method ()" -> "self.method()")
            text_full = _clean_code_text(text_full)
            lines.append(f"- [{rank}] [semantic] {title} (type={kind}, score={score})\n")
            if url:
                lines.append(f"  URL: {url}\n")
            if text_full:
                lines.append("  Content:\n")
                lines.append(text_full + "\n")
            code_blocks = rec.get("code_blocks") or []
            if code_blocks:
                lines.append("  Code blocks:\n")
                for j, cb in enumerate(code_blocks, 1):
                    cb_cleaned = _clean_code_text(cb)
                    lines.append(f"    ({j})\n{cb_cleaned}\n")
        elif rtype == "api":
            symbol = rec.get("symbol") or "(symbol)"
            match_type = rec.get("match_type") or "partial"
            score = rec.get("score")
            url = rec.get("url") or ""
            lines.append(f"- [{rank}] [api] {symbol} (match={match_type}, score={score})\n")
            if url:
                lines.append(f"  URL: {url}\n")
        elif rtype == "merged":
            title = rec.get("title") or "(untitled)"
            kind = rec.get("kind") or "unknown"
            rel = rec.get("relevance")
            source = rec.get("source") or ""
            url = rec.get("url") or ""
            text_full = rec.get("text") or ""
            src_mark = f" [{source}]" if source else ""
            lines.append(f"- [{rank}] [merged] {title}{src_mark} (type={kind}, rel={rel})\n")
            if url:
                lines.append(f"  URL: {url}\n")
            if text_full:
                lines.append("  Content:\n")
                lines.append(text_full + "\n")
        else:
            lines.append(f"- [{rank}] [{rtype}] {json.dumps(rec, ensure_ascii=False)}\n")

    return lines


def write_result_file(out_dir: Path, index: int, qid: str, question: str, result: Dict[str, Any], *, include_rag: bool = True) -> Path:
    """Write a single TXT file for one question. Returns path to file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{index:03d}_{qid}.txt"
    outfile = out_dir / filename

    lines: List[str] = []
    lines.append(f"ID: {qid}\n")
    lines.append(f"Question: {question}\n")
    lines.append(f"\nAnswer:\n{result.get('answer', '')}\n")
    if result.get("sources"):
        lines.append("\nSources:\n")
        for src_line in format_sources(result["sources"]):
            lines.append(f"  {src_line}\n")
    if include_rag:
        rag_results = result.get("rag_results")
        lines.append("\nRAG Results:\n")
        norm = _normalize_rag_results(rag_results)
        for rline in _format_rag_results_text(norm):
            lines.append(rline)
    if result.get("error"):
        lines.append(f"\nError: {result['error']}\n")

    outfile.write_text("".join(lines), encoding="utf-8")
    return outfile


class RAGQASystem:
    """Grouped RAG + LLM QA system.

    Initialized with groups where each group is a list of data directories
    that will be merged and searched together. Each group is searched
    independently and top-k results are returned per group.
    """

    def __init__(self, groups: List[List[Path]], llm_config_path: str = "llm_config.json", embed_config: Optional[Dict[str, Any]] = None) -> None:
        self.groups: List[List[Path]] = groups
        self.llm_config = load_llm_config(llm_config_path)
        self.llm = None
        self.conversation_history: List[Dict[str, str]] = []

        # Create a merged RAG backend per group (merge paths inside each group)
        self.group_rags: List[MergedRAGSystem] = []
        # Load a shared embedding model once from the first available manifest
        self.shared_embed_model_name: Optional[str] = None
        self.shared_embed_dim: Optional[int] = None
        self.shared_model = None

        # Prefer explicit embed_config; otherwise discover from manifests
        if embed_config:
            self.shared_embed_model_name = embed_config.get("embed_model") or embed_config.get("model")
            self.shared_embed_dim = embed_config.get("embed_dim") or embed_config.get("dimension")
        if not self.shared_embed_model_name:
            for group_paths in self.groups:
                for data_dir in group_paths:
                    manifest_path = Path(data_dir) / "manifest.json"
                    if manifest_path.exists():
                        with manifest_path.open("r", encoding="utf-8") as f:
                            manifest = json.load(f)
                        self.shared_embed_model_name = manifest.get("embed_model")
                        self.shared_embed_dim = manifest.get("embed_dim")
                        break
                if self.shared_embed_model_name:
                    break

        # Load shared SentenceTransformer model if name is known
        if self.shared_embed_model_name:
            print(f"加载共享嵌入模型: {self.shared_embed_model_name}")
            from sentence_transformers import SentenceTransformer
            if "bge-m3" in self.shared_embed_model_name:
                model_path = Path("./bge-m3")
                if model_path.exists():
                    self.shared_model = SentenceTransformer(str(model_path))
                    print(f"加载本地嵌入模型: {model_path}")
                else:
                    self.shared_model = SentenceTransformer(self.shared_embed_model_name)
            else:
                self.shared_model = SentenceTransformer(self.shared_embed_model_name)
            print(f"共享嵌入模型就绪: {self.shared_model}")

        print("Loading merged RAG data for groups...")
        for idx, group_paths in enumerate(self.groups, start=1):
            data_dirs = [Path(p) for p in group_paths]
            rag = MergedRAGSystem(data_dirs)
            # Inject shared model if available to avoid re-loading
            if self.shared_model is not None:
                rag.embed_model = self.shared_embed_model_name
                rag.model = self.shared_model
                if self.shared_embed_dim:
                    rag.embed_dim = int(self.shared_embed_dim)
            rag.load_rag_data()
            self.group_rags.append(rag)
            print(f"  ✓ Group {idx} loaded: {[str(p) for p in data_dirs]}")

    def setup_llm(self, provider: str = None, **kwargs) -> None:
        provider = provider or self.llm_config.get("default_provider", "openai")
        provider_config = self.llm_config["providers"].get(provider, {})
        config = {**provider_config, **kwargs}
        try:
            self.llm = LLMFactory.create_llm(provider, **config)
            print(f"✅ LLM loaded: {self.llm.get_model_name()}")
        except Exception as e:
            print(f"❌ LLM loading failed: {e}")
            print("Please check API key settings in configuration file")
            sys.exit(1)

    def format_context(self, results: List[Any], max_context_length: int = 32000) -> str:
        context_parts: List[str] = []
        current_length = 0
        for i, result in enumerate(results, 1):
            content = ""
            if isinstance(result, SearchResult):
                content = f"Document {i}: {result.title}"
                if getattr(result, "source", None):
                    content += f" [{result.source}]"
                content += f" (Type: {result.kind}, Relevance: {result.relevance:.3f})\n"
                result_content = result.content
                if len(result_content) > 8000:
                    result_content = result_content[:8000] + "...\n[Content truncated]"
                content += f"Content: {result_content}\n\n"
            elif isinstance(result, dict) and result.get("type") == "semantic":
                chunk = result.get("chunk", {})
                content = f"Document {i}: {chunk.get('title', '(untitled)')} (Type: {chunk.get('kind', 'unknown')})\n"
                chunk_text = chunk.get("text", "")
                if len(chunk_text) > 8000:
                    chunk_text = chunk_text[:8000] + "...\n[Content truncated]"
                content += f"Content: {chunk_text}\n\n"
            elif isinstance(result, dict) and result.get("type") == "api":
                content = f"API {i}: {result.get('symbol', '(symbol)')} (Match type: {result.get('match_type', 'partial')})\n"
                content += f"Content: {result.get('content', 'No content available')}\n\n"

            if content and current_length + len(content) <= max_context_length:
                context_parts.append(content)
                current_length += len(content)
            elif content:
                break
        return "".join(context_parts)

    def search_groups(self, question: str, top_k: int) -> List[Any]:
        """Search each group independently and tag results with group labels."""
        all_results: List[Any] = []
        for group_idx, rag in enumerate(self.group_rags, start=1):
            group_label = f"Group_{group_idx}"
            try:
                group_results = rag.search_hybrid(question, top_k=top_k)
                for r in group_results:
                    # Attach retrieval group label for downstream reporting
                    if isinstance(r, dict):
                        r["retrieval_group"] = group_label
                all_results.extend(group_results)
                print(f"    ✓ {group_label}: {len(group_results)} results")
            except Exception as e:
                print(f"    ⚠️ Error in {group_label}: {e}")
        return all_results

    def ask(self, question: str, top_k: int = 5, use_conversation: bool = True, language: str = "zh", debug_prompt: bool = False) -> Dict[str, Any]:
        if self.llm is None:
            raise ValueError("Please set up the LLM first")

        print("🔍 Searching per group...")
        rag_results = self.search_groups(question, top_k)

        if not rag_results:
            return {
                "question": question,
                "answer": "Sorry, no relevant documentation found to answer your question.",
                "sources": [],
                "model": self.llm.get_model_name(),
                "rag_results": []
            }

        context = self.format_context(rag_results)

        messages: List[Dict[str, str]] = []
        if use_conversation and self.conversation_history:
            messages.append({
                "role": "system",
                "content": f"You are an expert assistant for the IsaacLab robotics learning framework. Please answer user questions based on the provided documentation and conversation history.\n\nCurrent relevant documentation:\n{context}"
            })
            for hist in self.conversation_history[-6:]:
                messages.append(hist)
        else:
            messages = PromptTemplate.get_rag_prompt(question, context, language)

        messages.append({"role": "user", "content": question})

        if debug_prompt:
            print("\n🔍 Debug mode: Prompt sent to LLM")
            for i, msg in enumerate(messages, 1):
                print(f"\n📝 Message {i} ({msg['role']}):")
                print("-" * 40)
                content = msg['content']
                print(content[:500] + "..." if len(content) > 500 else content)
                print("-" * 40)

        response = self.llm.generate(messages)

        if use_conversation:
            self.conversation_history.append({"role": "user", "content": question})
            self.conversation_history.append({"role": "assistant", "content": response.content})
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]

        sources: List[Dict[str, Any]] = []
        for result in rag_results:
            if isinstance(result, SearchResult):
                sources.append({
                    "title": result.title,
                    "type": result.kind,
                    "score": result.relevance,
                    "source": result.source
                })
            elif isinstance(result, dict) and result.get("type") == "semantic":
                chunk = result.get("chunk", {})
                sources.append({
                    "title": chunk.get("title"),
                    "type": chunk.get("kind"),
                    "score": result.get("score"),
                    "group": result.get("retrieval_group", "unknown")
                })
            elif isinstance(result, dict) and result.get("type") == "api":
                sources.append({
                    "symbol": result.get("symbol"),
                    "type": "api",
                    "score": result.get("score"),
                    "group": result.get("retrieval_group", "unknown")
                })

        return {
            "question": question,
            "answer": response.content,
            "sources": sources,
            "model": response.model,
            "response_time": response.response_time,
            "usage": response.usage,
            "rag_results": rag_results,
            "retrieval_groups": [f"Group_{i+1}" for i in range(len(self.group_rags))]
        }

# (Old single-source helper functions removed in favor of grouped RAGQASystem)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch test RAGQASystem with questions JSON")
    parser.add_argument("--input", type=Path, required=False, default=Path("./questions.json"), help="Path to questions JSON file")
    parser.add_argument("--exp_name", type=str, required=False, default="test_isaaclab", help="Experiment name")
    parser.add_argument("--retrieval-groups-file", type=Path, required=False, default=Path("./retrieval_groups.json"), help="JSON file defining retrieval groups, e.g. retrieval_groups.json")
    parser.add_argument("--provider", type=str, default="openai", choices=["openai", "anthropic", "ollama", "qwen"], help="LLM provider")
    parser.add_argument("--embed-config", type=Path, default=Path("embed_config.json"), help="JSON file specifying embedding model and dimension, e.g. {\"embed_model\": \"BAAI/bge-m3\", \"embed_dim\": 1024}")
    parser.add_argument("--top-k", type=int, default=4, help="Top-K documents to retrieve per group")
    parser.add_argument("--language", type=str, default="zh", choices=["zh", "en"], help="Answer language")
    parser.add_argument("--use-conversation", action="store_true", help="Use multi-turn conversation mode")
    parser.add_argument("--debug-prompt", action="store_true", help="Print the prompt sent to LLM for each question")
    return parser.parse_args()


def load_retrieval_groups(json_file: Path) -> List[List[Path]]:
    """Load retrieval groups from a JSON file.
    
    Expected JSON format:
    {
      "groups": [
        ["rag_isaaclab"],
        ["rag_isaacsim"]
      ]
    }
    
    Or alternative format:
    {
      "groups": [
        ["rag_isaaclab", "rag_extras"],
        ["rag_isaacsim"]
      ]
    }
    """
    import json
    
    if not json_file.exists():
        raise FileNotFoundError(f"Retrieval groups file not found: {json_file}")
    
    with json_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    
    if "groups" not in data:
        raise ValueError(f"JSON file must contain a 'groups' field: {json_file}")
    
    groups = []
    for group in data["groups"]:
        if isinstance(group, list):
            groups.append([Path(str(d)) for d in group])
        else:
            groups.append([Path(str(group))])
    
    return groups


def main() -> None:
    args = parse_args()

    # Prepare output directories
    base_out_dir = Path(f"./results/{args.exp_name}")
    per_q_out_dir = base_out_dir / "answers"  # per-question files
    base_out_dir.mkdir(parents=True, exist_ok=True)
    per_q_out_dir.mkdir(parents=True, exist_ok=True)

    # Load questions
    questions = load_questions(args.input)
    print(f"📝 Loaded {len(questions)} questions from {args.input}")

    # Always use grouped retrieval
    groups = load_retrieval_groups(args.retrieval_groups_file)
    print(f"📋 Using grouped retrieval with {len(groups)} groups")
    for g_idx, group in enumerate(groups, 1):
        print(f"  Group {g_idx}: {[str(d) for d in group]}")
    
    # Initialize grouped RAGQASystem with groups
    if not groups or not groups[0]:
        raise SystemExit("❌ No groups defined in retrieval groups file")
    # Read optional embedding config
    embed_cfg = None
    if args.embed_config and Path(args.embed_config).exists():
        try:
            with Path(args.embed_config).open("r", encoding="utf-8") as f:
                embed_cfg = json.load(f)
            print(f"📦 使用嵌入配置: {embed_cfg}")
        except Exception as e:
            print(f"⚠️ 嵌入配置读取失败，将从清单中自动检测: {e}")

    qa = RAGQASystem(groups, llm_config_path="llm_config.json", embed_config=embed_cfg)
    qa.setup_llm(args.provider)

    # Prepare optional RAG JSONL
    rag_jsonl_fp: Optional[Any] = None
    rag_jsonl_path = Path(f"./results/{args.exp_name}/rag_results.jsonl")   
    if rag_jsonl_path:
        rag_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        rag_jsonl_fp = rag_jsonl_path.open("w", encoding="utf-8")

    # Run batch
    for idx, q in enumerate(questions, start=1):
        qid = q["id"]
        qtext = q["question"].strip()
        if not qtext:
            print(f"⚠️ Empty question skipped: {qid}")
            continue

        print(f"[{idx}/{len(questions)}] 🔍 Asking: {qtext}")
        try:
            # Ask using grouped RAG system
            result = qa.ask(
                qtext,
                top_k=args.top_k,
                use_conversation=args.use_conversation,
                language=args.language,
                debug_prompt=args.debug_prompt,
            )
        except Exception as e:
            result = {
                "question": qtext,
                "answer": "",
                "sources": [],
                "error": str(e),
            }

        # Write per-question TXT
        outfile = write_result_file(per_q_out_dir, idx, qid, qtext, result, include_rag=True)
        print(f"  ↳ saved: {outfile}")

        # Optional JSONL export of RAG results
        if rag_jsonl_fp is not None:
            norm = _normalize_rag_results(result.get("rag_results"))
            record = {
                "id": qid,
                "question": qtext,
                "rag_results": norm,
                "answer_model": result.get("model"),
            }
            rag_jsonl_fp.write(json.dumps(record, ensure_ascii=False) + "\n")

    if rag_jsonl_fp is not None:
        rag_jsonl_fp.close()

    print(f"✅ Done. Per-question TXT files in: {per_q_out_dir}")
    if rag_jsonl_path:
        print(f"✅ RAG results JSONL written to: {rag_jsonl_path}")


if __name__ == "__main__":
    main()


