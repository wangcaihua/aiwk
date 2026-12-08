"""细粒度词条构建与确定性自动织网（WikiWeaver）。

严格遵守两大原则：
1. Markdown 原生承载（单一事实源）：词条就是普通 docs/wiki/entities/<slug>.md，
   不引入额外图谱数据库表，不做重型 GraphRAG。
2. 零依赖 mem0：完全独立于 mem0，只依赖 parser / state_db / vault_ops / llm。
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from datetime import date
from pathlib import Path
from typing import Any, Callable

from aiwiki.markdown import normalize_math
from aiwiki.parser import (
    normalize_rel_path,
    parse_document,
    render_frontmatter,
    resolve_relative_path,
    sha256_text,
    split_frontmatter,
)
from aiwiki.state_db import StateDB
from aiwiki.vault_ops import (
    HumanEditGuard,
    git_commit_scoped,
    make_slug,
    parse_llm_json,
    relative_md_link,
)

VALID_ENTITY_TYPES = frozenset(
    {"concept", "method", "model", "project", "person", "decision", "paper"}
)
GENERIC_ENTITY_BLACKLIST = frozenset(
    {
        "方法",
        "实验",
        "结果",
        "系统",
        "模型",
        "概述",
        "总结",
        "背景",
        "参考",
        "引言",
        "结论",
        "附录",
        "method",
        "methods",
        "experiment",
        "experiments",
        "result",
        "results",
        "system",
        "model",
        "overview",
        "summary",
        "introduction",
        "conclusion",
        "background",
        "references",
    }
)
_WEAVER_CURSOR_KEY = "weaver_extracted_shas"
_MAX_EXTRACT_WINDOW_CHARS = 6000
_IGNORED_SCAN_DIRS = frozenset({".obsidian", "attachments", "stylesheets", "exports"})

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")

# 行内需要保护的片段：行内代码、行内公式、图片、Markdown 链接、Wikilink、裸 URL
_PROTECTED_INLINE_RE = re.compile(
    r"`[^`\n]+`"
    r"|\$[^$\n]+\$"
    r"|!\[[^\]]*\]\([^)]*\)"
    r"|\[[^\]]+\]\([^)]*\)"
    r"|\[\[[^\]]+\]\]"
    r"|https?://\S+"
)
_ASCII_WORD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-+/]*$")


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a same-directory hidden temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _norm_key(name: str) -> str:
    """归一化实体名/别名用于轻量去重（忽略大小写、空白与连字符）。"""
    return re.sub(r"[\s_\-]+", "", name.strip().lower())


def _term_pattern(term: str) -> re.Pattern[str]:
    """为术语构造安全正则：ASCII 词强制词边界，防止 DP 误命中 DDP/UDP。"""
    escaped = re.escape(term)
    if _ASCII_WORD_RE.fullmatch(term):
        return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])")
    return re.compile(escaped)


def auto_link_markdown(
    content: str,
    src_rel_path: str,
    term_to_path: dict[str, str],
) -> tuple[str, int]:
    """确定性扫描 Markdown 正文，将每 H2 节首次出现的已知词条转为标准相对链接。

    严格跳过：frontmatter、标题行、围栏代码块、行间公式 $$...$$、行内代码、
    行内公式 $...$、图片、已有 Markdown 链接、Wikilink、裸 URL 以及自链。
    """
    src_norm = normalize_rel_path(src_rel_path)
    candidates = [
        (term.strip(), normalize_rel_path(target))
        for term, target in term_to_path.items()
        if term and term.strip() and normalize_rel_path(target) != src_norm
    ]
    if not candidates:
        return content, 0

    # 长词优先匹配（如 FlashAttention-2 优先于 FlashAttention）
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    compiled = [(term, target, _term_pattern(term)) for term, target in candidates]

    fm_dict, body = split_frontmatter(content)
    # 保留原始 frontmatter 文本（含换行），仅处理正文部分
    fm_prefix = content[: len(content) - len(body)] if fm_dict or content != body else ""

    lines = body.splitlines(keepends=True)
    out_lines: list[str] = []
    in_fence = False
    in_display_math = False
    seen_targets_in_section: set[str] = set()
    total_links = 0

    for line in lines:
        stripped = line.strip()
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            out_lines.append(line)
            continue
        if in_fence:
            out_lines.append(line)
            continue

        if stripped.startswith("$$"):
            if stripped == "$$" or not stripped.endswith("$$") or len(stripped) == 2:
                in_display_math = not in_display_math
            out_lines.append(line)
            continue
        if in_display_math:
            out_lines.append(line)
            continue

        if _HEADING_RE.match(line):
            if line.lstrip().startswith("## "):
                seen_targets_in_section.clear()
            out_lines.append(line)
            continue

        if not stripped or _TABLE_SEP_RE.match(line) or stripped.startswith("<"):
            out_lines.append(line)
            continue

        # 保护行内敏感片段（代码/公式/已有链接/图片/URL），并记录本节已存在的目标链接（保证严格幂等）
        placeholders: list[str] = []

        def _mask(match: re.Match[str]) -> str:
            token = match.group(0)
            if token.startswith("[") and not token.startswith("[[") and "](" in token:
                url = token.rsplit("](", 1)[1].rstrip(")").split("#", 1)[0].strip()
                resolved = resolve_relative_path(src_norm, url)
                if resolved:
                    seen_targets_in_section.add(resolved)
            idx = len(placeholders)
            placeholders.append(token)
            return f"\x00MASK{idx}\x00"

        masked = _PROTECTED_INLINE_RE.sub(_mask, line)

        for term, target, pattern in compiled:
            if target in seen_targets_in_section:
                continue
            m = pattern.search(masked)
            if not m:
                continue
            rel_link = relative_md_link(src_norm, target)
            replacement = f"[{m.group(0)}]({rel_link})"
            # 替换后立刻 mask 掉新链接，防止短词再次命中刚生成的链接文本
            idx = len(placeholders)
            placeholders.append(replacement)
            masked = masked[: m.start()] + f"\x00MASK{idx}\x00" + masked[m.end() :]
            seen_targets_in_section.add(target)
            total_links += 1

        # 还原所有占位符
        restored = re.sub(
            r"\x00MASK(\d+)\x00",
            lambda m: placeholders[int(m.group(1))],
            masked,
        )
        out_lines.append(restored)

    return fm_prefix + "".join(out_lines), total_links


def _split_oversized_piece(text: str, max_chars: int) -> list[str]:
    """Split a single section exceeding `max_chars` along paragraph / line boundaries without losing text."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    cur_lines: list[str] = []
    cur_len = 0
    for line in text.splitlines():
        if len(line) > max_chars:
            if cur_lines:
                pieces.append("\n".join(cur_lines))
                cur_lines = []
                cur_len = 0
            for start in range(0, len(line), max_chars):
                pieces.append(line[start : start + max_chars])
            continue
        add_len = len(line) + (1 if cur_lines else 0)
        if cur_lines and cur_len + add_len > max_chars:
            pieces.append("\n".join(cur_lines))
            cur_lines = [line]
            cur_len = len(line)
        else:
            cur_lines.append(line)
            cur_len += add_len
    if cur_lines:
        pieces.append("\n".join(cur_lines))
    return pieces


def _window_h2_sections(body: str, max_chars: int = _MAX_EXTRACT_WINDOW_CHARS) -> list[str]:
    """Window Markdown `body` across `## ` H2 sections into batches of `<= max_chars` chars."""
    if len(body) <= max_chars:
        return [body]

    lines = body.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    raw_sections: list[str] = []
    buf: list[str] = []
    in_fence = False
    fence_marker = ""

    for line in lines:
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_marker = stripped[:3]
            buf.append(line)
            continue
        if in_fence:
            buf.append(line)
            if stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            continue
        if line.startswith("## ") and not line.startswith("### "):
            sec_text = "\n".join(buf).strip()
            if sec_text:
                raw_sections.append(sec_text)
            buf = [line]
            continue
        buf.append(line)

    tail_text = "\n".join(buf).strip()
    if tail_text:
        raw_sections.append(tail_text)

    if not raw_sections:
        return [body[:max_chars]]

    bounded_pieces: list[str] = []
    for sec in raw_sections:
        bounded_pieces.extend(_split_oversized_piece(sec, max_chars))

    windows: list[str] = []
    cur_batch: list[str] = []
    cur_len = 0
    for piece in bounded_pieces:
        sep_len = 2 if cur_batch else 0
        if cur_batch and cur_len + sep_len + len(piece) > max_chars:
            windows.append("\n\n".join(cur_batch))
            cur_batch = [piece]
            cur_len = len(piece)
        else:
            cur_batch.append(piece)
            cur_len += sep_len + len(piece)
    if cur_batch:
        windows.append("\n\n".join(cur_batch))
    return windows


def _is_blacklisted_generic_term(name: str) -> bool:
    return name.strip().lower() in GENERIC_ENTITY_BLACKLIST


def _verify_evidence_quote(quote: str, body: str) -> bool:
    """Verify via whitespace-normalized substring check that `quote` appears in `body`."""
    norm_q = re.sub(r"\s+", " ", quote).strip()
    if not norm_q:
        return True
    norm_b = re.sub(r"\s+", " ", body).strip()
    if norm_q in norm_b or norm_q.lower() in norm_b.lower():
        return True
    # Unwrap existing Markdown / Wiki links in body so re-extraction after auto-linking still matches
    unlinked_b = re.sub(r"(?<!!)\[([^\[\]\n]+)\]\([^)\n]+\)", r"\1", body)
    unlinked_b = re.sub(r"\[\[(?:[^\[\]\n|]+\|)?([^\[\]\n]+)\]\]", r"\1", unlinked_b)
    norm_unlinked = re.sub(r"\s+", " ", unlinked_b).strip()
    if norm_q in norm_unlinked or norm_q.lower() in norm_unlinked.lower():
        return True
    # Handle soft line wraps inside CJK sentences while still rejecting hallucinated phrases
    compact_q = re.sub(r"\s+", "", norm_q).lower()
    compact_b = re.sub(r"\s+", "", unlinked_b).lower()
    return len(compact_q) >= 4 and compact_q in compact_b


def _default_extract_llm(task: dict[str, Any]) -> dict[str, Any]:
    from aiwiki.llm import chat_json

    system = (
        "你是技术知识库词条编辑。请从给定文档中抽取值得建立独立 wiki 词条的核心专有术语"
        "（具体概念/算法方法/模型架构/系统组件/重要决策），严禁抽取“方法/实验/结果/系统/模型/概述/总结”等泛化章节词，返回 JSON："
        '{"entries": [{"title": "规范词条名", "entity_type": "concept|method|model|project|person|decision|paper", '
        '"aliases": ["常见别名或缩写"], "summary": "一句话精炼定义", '
        '"key_points": ["核心要点1", "核心要点2"], "related": ["相关词条名"], '
        '"evidence_quote": "原文逐字短引文"}]}。'
        "只抽取文档中有明确事实支撑的核心词条，每个词条必须提供在原文中真实逐字出现的短引文 evidence_quote，一般 3-10 个，不要编造。"
    )
    content = str(task.get("content") or "")
    windows = _window_h2_sections(content, max_chars=_MAX_EXTRACT_WINDOW_CHARS)
    if len(windows) <= 1:
        user = (
            f"来源路径：{task.get('source_path')}\n"
            f"标题：{task.get('title')}\n\n"
            f"正文节选：\n{windows[0] if windows else ''}"
        )
        return chat_json(system, user, temperature=0.1)

    merged_entries: list[Any] = []
    for idx, win in enumerate(windows, start=1):
        user = (
            f"来源路径：{task.get('source_path')}\n"
            f"标题：{task.get('title')}（分片 {idx}/{len(windows)}）\n\n"
            f"正文节选：\n{win}"
        )
        raw = chat_json(system, user, temperature=0.1)
        payload = parse_llm_json(raw, default={"entries": []}, list_key="entries")
        batch_entries = payload.get("entries")
        if isinstance(batch_entries, list):
            merged_entries.extend(batch_entries)
    return {"entries": merged_entries}


class WikiWeaver:
    """细粒度词条抽取与确定性自动织网引擎（线程安全、Markdown 原生、零 mem0 依赖）。"""

    def __init__(
        self,
        vault_root: Path | str,
        state_db: StateDB,
        search_index: Any | None = None,
        sync_engine: Any | None = None,
        llm_fn: Callable[[dict[str, Any]], dict[str, Any] | str] | None = None,
    ) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.docs_dir = self.vault_root / "docs"
        self.entities_dir = self.docs_dir / "wiki" / "entities"
        self.state_db = state_db
        self.search_index = search_index
        self.sync_engine = sync_engine
        self.llm_fn = llm_fn or _default_extract_llm
        self._guard = HumanEditGuard(self.vault_root, self.state_db)
        self._lock = threading.RLock()

    def _scan_entity_index(self) -> tuple[dict[str, str], dict[str, str]]:
        """扫描 docs/wiki/entities/*.md，返回：
        - norm_to_path: 归一化名/别名 -> 相对路径（用于去重合并）
        - term_to_path: 原始词条名/别名 -> 相对路径（用于正文自动加链）
        """
        norm_to_path: dict[str, str] = {}
        term_to_path: dict[str, str] = {}
        if not self.entities_dir.is_dir():
            return norm_to_path, term_to_path

        for md_file in sorted(self.entities_dir.glob("*.md")):
            rel = normalize_rel_path(str(md_file.relative_to(self.docs_dir)))
            parsed = parse_document(rel, md_file.read_text(encoding="utf-8"))
            names = [parsed.title, *parsed.aliases]
            for name in names:
                clean = str(name).strip()
                if len(clean) < 2:
                    continue
                nk = _norm_key(clean)
                if nk and nk not in norm_to_path:
                    norm_to_path[nk] = rel
                if clean not in term_to_path:
                    term_to_path[clean] = rel
        return norm_to_path, term_to_path

    def _list_source_docs(self, source_paths: list[str] | None) -> list[str]:
        if source_paths is not None:
            return [normalize_rel_path(p) for p in source_paths]
        results: list[str] = []
        if not self.docs_dir.is_dir():
            return results
        for md_file in sorted(self.docs_dir.rglob("*.md")):
            rel = normalize_rel_path(str(md_file.relative_to(self.docs_dir)))
            parts = Path(rel).parts
            if any(part in _IGNORED_SCAN_DIRS for part in parts):
                continue
            if rel.startswith("wiki/entities/") or rel in ("index.md", "source-catalog.md"):
                continue
            results.append(rel)
        return results

    def _list_wiki_docs(self, target_paths: list[str] | None) -> list[str]:
        if target_paths is not None:
            out = []
            for p in target_paths:
                rel = normalize_rel_path(p)
                if rel.startswith("notes/") or rel.startswith("sources/"):
                    continue
                out.append(rel)
            return out
        results: list[str] = []
        if not self.docs_dir.is_dir():
            return results
        for md_file in sorted(self.docs_dir.rglob("*.md")):
            rel = normalize_rel_path(str(md_file.relative_to(self.docs_dir)))
            parts = Path(rel).parts
            if any(part in _IGNORED_SCAN_DIRS for part in parts):
                continue
            # 绝不触碰 notes/ 和 sources/
            if rel.startswith("notes/") or rel.startswith("sources/"):
                continue
            results.append(rel)
        return results

    def _render_new_entity(
        self,
        *,
        rel_path: str,
        title: str,
        entity_type: str,
        aliases: list[str],
        summary: str,
        key_points: list[str],
        related: list[str],
        source_rel: str,
        source_title: str,
        norm_to_path: dict[str, str],
    ) -> str:
        fm: dict[str, Any] = {
            "title": title,
            "zone": "wiki",
            "kind": "entity",
            "entity_type": entity_type,
            "aliases": aliases,
            "status": "active",
            "updated_at": date.today().isoformat(),
        }
        lines = [f"# {title}", "", summary.strip() or f"{title} 相关词条。", ""]
        if key_points:
            lines.append("## 核心要点")
            lines.append("")
            for pt in key_points:
                clean = str(pt).strip()
                if clean:
                    lines.append(f"- {clean}")
            lines.append("")
        if related:
            lines.append("## 相关词条")
            lines.append("")
            for rel_name in related:
                rn = str(rel_name).strip()
                if not rn or _norm_key(rn) == _norm_key(title):
                    continue
                target = norm_to_path.get(_norm_key(rn))
                if target:
                    lines.append(f"- [{rn}]({relative_md_link(rel_path, target)})")
                else:
                    lines.append(f"- {rn}")
            lines.append("")
        lines.append("## 来源")
        lines.append("")
        lines.append(f"- [{source_title}]({relative_md_link(rel_path, source_rel)})")
        body = normalize_math("\n".join(lines).strip()) + "\n"
        return render_frontmatter(fm) + "\n" + body

    def _merge_existing_entity(
        self,
        *,
        existing_text: str,
        rel_path: str,
        aliases: list[str],
        key_points: list[str],
        source_rel: str,
        source_title: str,
    ) -> tuple[str, bool]:
        fm, body = split_frontmatter(existing_text)
        changed = False

        # 合并 aliases
        cur_aliases = [str(a).strip() for a in (fm.get("aliases") or []) if str(a).strip()]
        seen_norm = {_norm_key(str(fm.get("title") or ""))} | {_norm_key(a) for a in cur_aliases}
        for alias in aliases:
            clean = str(alias).strip()
            if clean and _norm_key(clean) not in seen_norm:
                cur_aliases.append(clean)
                seen_norm.add(_norm_key(clean))
                changed = True
        if cur_aliases:
            fm["aliases"] = cur_aliases

        # 合并未出现过的新要点
        new_points = [str(pt).strip() for pt in key_points if str(pt).strip() and str(pt).strip() not in body]
        if new_points:
            changed = True
            bullet_block = "\n".join(f"- {pt}" for pt in new_points)
            if "## 核心要点" in body:
                body = re.sub(
                    r"(## 核心要点\s*\n)",
                    rf"\1\n{bullet_block}\n",
                    body,
                    count=1,
                )
            else:
                body = body.rstrip() + f"\n\n## 核心要点\n\n{bullet_block}\n"

        # 合并来源链接
        src_link = f"- [{source_title}]({relative_md_link(rel_path, source_rel)})"
        if relative_md_link(rel_path, source_rel) not in body:
            changed = True
            if "## 来源" in body:
                body = body.rstrip() + f"\n{src_link}\n"
            else:
                body = body.rstrip() + f"\n\n## 来源\n\n{src_link}\n"

        if not changed:
            return existing_text, False

        fm["updated_at"] = date.today().isoformat()
        merged = render_frontmatter(fm) + "\n" + normalize_math(body.strip()) + "\n"
        return merged, True

    def _load_extracted_shas(self) -> dict[str, str]:
        raw = self.state_db.get_cursor(_WEAVER_CURSOR_KEY)
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        if not isinstance(parsed, dict):
            return {}
        out: dict[str, str] = {}
        for k, v in parsed.items():
            nk = normalize_rel_path(str(k or ""))
            if nk and isinstance(v, str) and v:
                out[nk] = v
        return out

    def _prune_extracted_shas(
        self,
        shas: dict[str, str],
        valid_vault_sources: set[str] | None = None,
    ) -> dict[str, str]:
        pruned: dict[str, str] = {}
        for rel, sha in shas.items():
            if rel.startswith("wiki/entities/") or rel in ("index.md", "source-catalog.md"):
                continue
            if valid_vault_sources is not None and rel not in valid_vault_sources:
                continue
            if not (self.docs_dir / rel).is_file():
                continue
            pruned[rel] = sha
        return pruned

    def _save_extracted_shas(self, shas: dict[str, str]) -> None:
        self.state_db.set_cursor(
            _WEAVER_CURSOR_KEY,
            json.dumps(shas, ensure_ascii=False, sort_keys=True),
        )

    def extract_and_upsert_entries(
        self,
        source_paths: list[str] | None = None,
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """从指定文档（或全库非词条页）抽取细粒度词条并去重落盘到 docs/wiki/entities/。"""
        with self._lock:
            norm_to_path, _ = self._scan_entity_index()
            explicit_sources = source_paths is not None
            sources = self._list_source_docs(source_paths)

            initial_shas = self._load_extracted_shas()
            extracted_shas = self._prune_extracted_shas(
                initial_shas,
                valid_vault_sources=None if explicit_sources else set(sources),
            )
            cursor_dirty = extracted_shas != initial_shas

            created: list[str] = []
            updated: list[str] = []
            commits: list[str] = []
            ai_written_hashes: dict[str, str] = {}
            touched_vault_rel: list[str] = []
            skipped_sources = 0

            for src_rel in sources:
                abs_src = self.docs_dir / src_rel
                if not abs_src.is_file():
                    if src_rel in extracted_shas:
                        del extracted_shas[src_rel]
                        cursor_dirty = True
                    continue
                raw_text = abs_src.read_text(encoding="utf-8")
                parsed_src = parse_document(src_rel, raw_text)

                if not explicit_sources and extracted_shas.get(src_rel) == parsed_src.file_sha256:
                    skipped_sources += 1
                    continue

                windows = _window_h2_sections(parsed_src.body, max_chars=_MAX_EXTRACT_WINDOW_CHARS)
                entries: list[Any] = []
                for win in windows:
                    raw_out = self.llm_fn(
                        {
                            "mode": "extract_entries",
                            "source_path": src_rel,
                            "title": parsed_src.title,
                            "content": win,
                        }
                    )
                    payload = parse_llm_json(raw_out, default={"entries": []}, list_key="entries")
                    batch_entries = payload.get("entries")
                    if isinstance(batch_entries, list):
                        entries.extend(batch_entries)

                if extracted_shas.get(src_rel) != parsed_src.file_sha256:
                    extracted_shas[src_rel] = parsed_src.file_sha256
                    cursor_dirty = True

                if not entries:
                    continue

                # 先过滤泛化词与幻觉引文，再预注册新词条路径并跨 H2 分片合并同目标词条
                pending_by_target: dict[str, dict[str, Any]] = {}
                pending_order: list[str] = []
                for item in entries:
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title") or "").strip()
                    if len(title) < 2 or _is_blacklisted_generic_term(title):
                        continue

                    raw_quote = item.get("evidence_quote")
                    if isinstance(raw_quote, str) and raw_quote.strip():
                        if not _verify_evidence_quote(raw_quote, parsed_src.body):
                            continue

                    etype = str(item.get("entity_type") or "concept").strip().lower()
                    if etype not in VALID_ENTITY_TYPES:
                        etype = "concept"
                    aliases = [
                        str(a).strip()
                        for a in (item.get("aliases") or [])
                        if str(a).strip() and not _is_blacklisted_generic_term(str(a))
                    ]
                    key_points = [str(p).strip() for p in (item.get("key_points") or []) if str(p).strip()]
                    related = [
                        str(r).strip()
                        for r in (item.get("related") or [])
                        if str(r).strip() and not _is_blacklisted_generic_term(str(r))
                    ]
                    summary = str(item.get("summary") or "").strip()

                    # 查找是否已存在（匹配 title 或任意 alias）
                    existing_rel = norm_to_path.get(_norm_key(title))
                    if not existing_rel:
                        for al in aliases:
                            if _norm_key(al) in norm_to_path:
                                existing_rel = norm_to_path[_norm_key(al)]
                                break

                    if existing_rel:
                        target_rel = existing_rel
                        is_new = False
                    else:
                        slug = make_slug(title, default="entity")
                        target_rel = f"wiki/entities/{slug}.md"
                        norm_to_path[_norm_key(title)] = target_rel
                        for al in aliases:
                            norm_to_path.setdefault(_norm_key(al), target_rel)
                        is_new = True

                    if target_rel in pending_by_target:
                        prev = pending_by_target[target_rel]
                        seen_al = {_norm_key(prev["title"])} | {_norm_key(a) for a in prev["aliases"]}
                        for cand_al in [title, *aliases]:
                            nk_al = _norm_key(cand_al)
                            if cand_al and nk_al and nk_al not in seen_al:
                                prev["aliases"].append(cand_al)
                                seen_al.add(nk_al)
                                norm_to_path.setdefault(nk_al, target_rel)
                        for pt in key_points:
                            if pt not in prev["key_points"]:
                                prev["key_points"].append(pt)
                        seen_rel = {_norm_key(r) for r in prev["related"]}
                        for rel_item in related:
                            nk_r = _norm_key(rel_item)
                            if nk_r and nk_r not in seen_rel:
                                prev["related"].append(rel_item)
                                seen_rel.add(nk_r)
                        if not prev["summary"] and summary:
                            prev["summary"] = summary
                    else:
                        pending_order.append(target_rel)
                        pending_by_target[target_rel] = {
                            "title": title,
                            "entity_type": etype,
                            "aliases": aliases,
                            "summary": summary,
                            "key_points": key_points,
                            "related": related,
                            "target_rel": target_rel,
                            "is_new": is_new,
                        }

                for target_rel in pending_order:
                    entry = pending_by_target[target_rel]
                    abs_target = self.docs_dir / target_rel
                    if entry["is_new"] and not abs_target.exists():
                        if dry_run:
                            created.append(target_rel)
                            continue
                        new_content = self._render_new_entity(
                            rel_path=target_rel,
                            title=entry["title"],
                            entity_type=entry["entity_type"],
                            aliases=entry["aliases"],
                            summary=entry["summary"],
                            key_points=entry["key_points"],
                            related=entry["related"],
                            source_rel=src_rel,
                            source_title=parsed_src.title,
                            norm_to_path=norm_to_path,
                        )
                        _atomic_write_text(abs_target, new_content)
                        created.append(target_rel)
                        ai_written_hashes[target_rel] = sha256_text(new_content)
                        touched_vault_rel.append(f"docs/{target_rel}")
                    elif abs_target.exists():
                        cur_text = abs_target.read_text(encoding="utf-8")
                        merged, changed = self._merge_existing_entity(
                            existing_text=cur_text,
                            rel_path=target_rel,
                            aliases=[entry["title"], *entry["aliases"]],
                            key_points=entry["key_points"],
                            source_rel=src_rel,
                            source_title=parsed_src.title,
                        )
                        if not changed:
                            continue
                        if dry_run:
                            updated.append(target_rel)
                            continue
                        self._guard.snapshot_if_human_edited(
                            target_rel, cur_text, commits=commits, reason_prefix="entity weave"
                        )
                        _atomic_write_text(abs_target, merged)
                        updated.append(target_rel)
                        ai_written_hashes[target_rel] = sha256_text(merged)
                        touched_vault_rel.append(f"docs/{target_rel}")

            if not dry_run:
                if touched_vault_rel:
                    sha = git_commit_scoped(
                        self.vault_root,
                        touched_vault_rel,
                        f"chore(wiki): weave {len(created)} created, {len(updated)} updated entities",
                    )
                    if sha:
                        commits.append(sha)
                    for rel_p, h in ai_written_hashes.items():
                        self._guard.record_ai_write(rel_p, h, is_sha=True)
                if cursor_dirty:
                    self._save_extracted_shas(extracted_shas)

            return {
                "dry_run": dry_run,
                "scanned_sources": len(sources),
                "skipped_sources": skipped_sources,
                "created_entities": sorted(set(created)),
                "updated_entities": sorted(set(updated)),
                "commits": commits,
            }

    def auto_link_wiki(
        self,
        target_paths: list[str] | None = None,
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """纯确定性（0 LLM）自动将 docs/wiki/ 正文中的词条名转为相对 Markdown 链接。"""
        with self._lock:
            _, term_to_path = self._scan_entity_index()
            if not term_to_path:
                return {
                    "dry_run": dry_run,
                    "entity_terms": 0,
                    "autolinked_files": [],
                    "links_added": 0,
                    "commits": [],
                }

            targets = self._list_wiki_docs(target_paths)
            autolinked: list[str] = []
            total_links = 0
            commits: list[str] = []
            touched_vault_rel: list[str] = []
            ai_written_hashes: dict[str, str] = {}
            extracted_shas = self._load_extracted_shas() if not dry_run else {}
            cursor_dirty = False

            for rel in targets:
                abs_path = self.docs_dir / rel
                if not abs_path.is_file():
                    continue
                cur_text = abs_path.read_text(encoding="utf-8")
                new_text, added = auto_link_markdown(cur_text, rel, term_to_path)
                if added <= 0 or new_text == cur_text:
                    continue
                total_links += added
                autolinked.append(rel)
                if dry_run:
                    continue
                cur_sha = sha256_text(cur_text)
                self._guard.snapshot_if_human_edited(
                    rel, cur_text, commits=commits, reason_prefix="auto-link"
                )
                _atomic_write_text(abs_path, new_text)
                new_sha = sha256_text(new_text)
                touched_vault_rel.append(f"docs/{rel}")
                ai_written_hashes[rel] = new_sha
                if extracted_shas.get(rel) == cur_sha:
                    extracted_shas[rel] = new_sha
                    cursor_dirty = True

            if not dry_run and touched_vault_rel:
                sha = git_commit_scoped(
                    self.vault_root,
                    touched_vault_rel,
                    f"chore(wiki): auto-link {total_links} entity references across {len(autolinked)} pages",
                )
                if sha:
                    commits.append(sha)
                for rel_p, h in ai_written_hashes.items():
                    self._guard.record_ai_write(rel_p, h, is_sha=True)
                if cursor_dirty:
                    self._save_extracted_shas(extracted_shas)

            return {
                "dry_run": dry_run,
                "entity_terms": len(term_to_path),
                "autolinked_files": autolinked,
                "links_added": total_links,
                "commits": commits,
            }

    def weave(
        self,
        source_paths: list[str] | None = None,
        *,
        extract: bool = True,
        autolink: bool = True,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """一站式词条构建 + 确定性自动织网 + 快轨索引刷新。"""
        with self._lock:
            extract_res = (
                self.extract_and_upsert_entries(source_paths=source_paths, dry_run=dry_run)
                if extract
                else {
                    "dry_run": dry_run,
                    "scanned_sources": 0,
                    "created_entities": [],
                    "updated_entities": [],
                    "commits": [],
                }
            )
            link_res = (
                self.auto_link_wiki(dry_run=dry_run)
                if autolink
                else {
                    "dry_run": dry_run,
                    "entity_terms": 0,
                    "autolinked_files": [],
                    "links_added": 0,
                    "commits": [],
                }
            )

            any_written = bool(
                extract_res["created_entities"]
                or extract_res["updated_entities"]
                or link_res["autolinked_files"]
            )
            if not dry_run and any_written and self.sync_engine is not None:
                self.sync_engine.sync(full=False, dry_run=False, explain=False)
                touched_docs = set(extract_res["created_entities"]) | set(
                    extract_res["updated_entities"]
                ) | set(link_res["autolinked_files"])
                for rel_p in touched_docs:
                    abs_p = self.docs_dir / rel_p
                    if abs_p.is_file():
                        self._guard.record_ai_write(
                            rel_p, abs_p.read_text(encoding="utf-8")
                        )

            return {
                "dry_run": dry_run,
                "scanned_sources": extract_res["scanned_sources"],
                "skipped_sources": extract_res.get("skipped_sources", 0),
                "created_entities": extract_res["created_entities"],
                "updated_entities": extract_res["updated_entities"],
                "entity_terms": link_res["entity_terms"],
                "autolinked_files": link_res["autolinked_files"],
                "links_added": link_res["links_added"],
                "commits": [*extract_res["commits"], *link_res["commits"]],
            }
