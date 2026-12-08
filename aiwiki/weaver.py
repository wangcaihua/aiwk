"""细粒度词条构建与确定性自动织网（WikiWeaver）。

严格遵守两大原则：
1. Markdown 原生承载（单一事实源）：词条就是普通 docs/wiki/entities/<slug>.md，
   不引入额外图谱数据库表，不做重型 GraphRAG。
2. 零依赖 mem0：完全独立于 mem0，只依赖 parser / state_db / vault_ops / llm。
"""

from __future__ import annotations

import re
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


def _default_extract_llm(task: dict[str, Any]) -> dict[str, Any]:
    from aiwiki.llm import chat_json

    system = (
        "你是技术知识库词条编辑。请从给定文档中抽取值得建立独立 wiki 词条的核心术语"
        "（概念/方法/模型/系统组件/重要决策），返回 JSON："
        '{"entries": [{"title": "规范词条名", "entity_type": "concept|method|model|project|person|decision|paper", '
        '"aliases": ["常见别名或缩写"], "summary": "一句话精炼定义", '
        '"key_points": ["核心要点1", "核心要点2"], "related": ["相关词条名"]}]}。'
        "只抽取文档中有明确事实支撑的核心词条，一般 3-10 个，不要编造。"
    )
    user = (
        f"来源路径：{task.get('source_path')}\n"
        f"标题：{task.get('title')}\n\n"
        f"正文节选：\n{str(task.get('content') or '')[:6000]}"
    )
    return chat_json(system, user, temperature=0.1)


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

    def extract_and_upsert_entries(
        self,
        source_paths: list[str] | None = None,
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """从指定文档（或全库非词条页）抽取细粒度词条并去重落盘到 docs/wiki/entities/。"""
        with self._lock:
            norm_to_path, _ = self._scan_entity_index()
            sources = self._list_source_docs(source_paths)
            created: list[str] = []
            updated: list[str] = []
            commits: list[str] = []
            ai_written_hashes: dict[str, str] = {}
            touched_vault_rel: list[str] = []

            for src_rel in sources:
                abs_src = self.docs_dir / src_rel
                if not abs_src.is_file():
                    continue
                raw_text = abs_src.read_text(encoding="utf-8")
                parsed_src = parse_document(src_rel, raw_text)
                raw_out = self.llm_fn(
                    {
                        "mode": "extract_entries",
                        "source_path": src_rel,
                        "title": parsed_src.title,
                        "content": parsed_src.body,
                    }
                )
                payload = parse_llm_json(raw_out, default={"entries": []}, list_key="entries")
                entries = payload.get("entries")
                if not isinstance(entries, list):
                    continue

                # 先预注册新词条路径，方便同批次相关词条互链
                pending_entries: list[dict[str, Any]] = []
                for item in entries:
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title") or "").strip()
                    if len(title) < 2:
                        continue
                    etype = str(item.get("entity_type") or "concept").strip().lower()
                    if etype not in VALID_ENTITY_TYPES:
                        etype = "concept"
                    aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()]
                    key_points = [str(p).strip() for p in (item.get("key_points") or []) if str(p).strip()]
                    related = [str(r).strip() for r in (item.get("related") or []) if str(r).strip()]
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

                    pending_entries.append(
                        {
                            "title": title,
                            "entity_type": etype,
                            "aliases": aliases,
                            "summary": summary,
                            "key_points": key_points,
                            "related": related,
                            "target_rel": target_rel,
                            "is_new": is_new,
                        }
                    )

                for entry in pending_entries:
                    target_rel = entry["target_rel"]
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
                        abs_target.parent.mkdir(parents=True, exist_ok=True)
                        abs_target.write_text(new_content, encoding="utf-8")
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
                        abs_target.write_text(merged, encoding="utf-8")
                        updated.append(target_rel)
                        ai_written_hashes[target_rel] = sha256_text(merged)
                        touched_vault_rel.append(f"docs/{target_rel}")

            if not dry_run and touched_vault_rel:
                sha = git_commit_scoped(
                    self.vault_root,
                    touched_vault_rel,
                    f"chore(wiki): weave {len(created)} created, {len(updated)} updated entities",
                )
                if sha:
                    commits.append(sha)
                for rel_p, h in ai_written_hashes.items():
                    self._guard.record_ai_write(rel_p, h, is_sha=True)

            return {
                "dry_run": dry_run,
                "scanned_sources": len(sources),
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
                self._guard.snapshot_if_human_edited(
                    rel, cur_text, commits=commits, reason_prefix="auto-link"
                )
                abs_path.write_text(new_text, encoding="utf-8")
                touched_vault_rel.append(f"docs/{rel}")
                ai_written_hashes[rel] = sha256_text(new_text)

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
                "created_entities": extract_res["created_entities"],
                "updated_entities": extract_res["updated_entities"],
                "entity_terms": link_res["entity_terms"],
                "autolinked_files": link_res["autolinked_files"],
                "links_added": link_res["links_added"],
                "commits": [*extract_res["commits"], *link_res["commits"]],
            }
