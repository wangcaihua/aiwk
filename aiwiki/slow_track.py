"""AIWiki Phase 2 Slow-Track Engine: coalesced impact mapping, wiki/ fusion, human-edit protection, broken-link repair, and scoped git commits."""

from __future__ import annotations

import os
import re
import sys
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
    replace_frontmatter,
    resolve_relative_path,
    sha256_text,
    split_frontmatter,
)
from aiwiki.search_index import WikiSearchIndex
from aiwiki.state_db import StateDB
from aiwiki.sync_engine import SyncEngine
from aiwiki.vault_ops import (
    HumanEditGuard,
    git_commit_scoped,
    make_slug,
    relative_md_link,
)

_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+\.)[ \t]+(.*)$")
_MD_LINK_ANY_RE = re.compile(r"(?<!!)\[([^\[\]\n]*)\]\(([^)\n]+)\)")
_MD_IMG_RE = re.compile(r"!\[([^\[\]\n]*)\]\(([^)\n]+)\)")
_WIKI_LINK_ANY_RE = re.compile(r"\[\[([^\[\]\n|]+)(?:\|([^\[\]\n]*))?\]\]")
_HEADING_PREFIX_RE = re.compile(r"(?m)^[ \t]*#{1,6}[ \t]+")


def _flatten_summary_text(text: str, max_len: int = 300) -> str:
    """Flatten arbitrary Markdown into clean single-line plain text (no headings or broken relative links)."""
    _, body = split_frontmatter(text or "")
    cleaned = _HEADING_PREFIX_RE.sub("", body)
    cleaned = _MD_IMG_RE.sub(lambda m: m.group(1).strip(), cleaned)
    cleaned = _MD_LINK_ANY_RE.sub(lambda m: m.group(1).strip(), cleaned)
    cleaned = _WIKI_LINK_ANY_RE.sub(lambda m: (m.group(2) or m.group(1)).strip(), cleaned)
    flat = re.sub(r"\s+", " ", cleaned).strip()
    if len(flat) > max_len:
        return flat[:max_len].rstrip() + "…"
    return flat


def _rewrite_renamed_link_in_markdown(
    content: str,
    src_path: str,
    old_path: str,
    new_path: str,
    raw_target: str | None = None,
) -> tuple[str, bool]:
    """Rewrite relative Markdown links in `wiki/` pointing to `old_path` so they point to `new_path`."""
    old_norm = normalize_rel_path(old_path)
    new_norm = normalize_rel_path(new_path)
    no_ext = old_norm[:-3] if old_norm.endswith(".md") else old_norm
    base_new_rel = relative_md_link(src_path, new_norm)
    changed = False

    def _repl(m: re.Match[str]) -> str:
        nonlocal changed
        label = m.group(1)
        dest = m.group(2).strip()
        dest_path, hash_sep, frag = dest.partition("#")
        dest_clean = dest_path.strip()
        resolved = resolve_relative_path(src_path, dest_clean)
        matches_old = (
            (raw_target is not None and dest_clean == raw_target)
            or resolved in (old_norm, no_ext)
            or (resolved is not None and f"{resolved}.md" == old_norm)
        )
        if not matches_old:
            return m.group(0)
        new_rel = base_new_rel
        if dest_clean.startswith("./") and not new_rel.startswith(("./", "../")):
            new_rel = f"./{new_rel}"
        if new_rel == dest_clean:
            return m.group(0)
        suffix = f"{hash_sep}{frag}" if hash_sep else ""
        changed = True
        return f"[{label}]({new_rel}{suffix})"

    updated = _MD_LINK_ANY_RE.sub(_repl, content)
    return updated, changed


def _repair_broken_link_in_markdown(
    content: str,
    raw_target: str,
    deleted_title: str | None = None,
) -> tuple[str, bool]:
    """Repair a broken link in a wiki/ Markdown file.

    - Bullet/list items whose primary content is just the dead link are removed cleanly.
    - Inline links in prose are downgraded to plain text `<label>（已删除）`.
    """
    escaped_target = re.escape(raw_target)
    md_link_re = re.compile(rf"\[([^\[\]\n]*)\]\({escaped_target}(?:#[^)\n]*)?\)")
    wiki_link_re = re.compile(rf"\[\[{escaped_target}(?:\|([^\[\]\n]*))?\]\]")

    extra_wiki_re = (
        re.compile(rf"\[\[{re.escape(deleted_title)}(?:\|([^\[\]\n]*))?\]\]")
        if deleted_title and deleted_title != raw_target
        else None
    )

    changed = False
    new_lines: list[str] = []
    for line in content.splitlines(keepends=True):
        has_match = bool(
            md_link_re.search(line)
            or wiki_link_re.search(line)
            or (extra_wiki_re and extra_wiki_re.search(line))
        )
        if not has_match:
            new_lines.append(line)
            continue

        changed = True
        stripped_line = line.rstrip("\r\n")
        list_m = _LIST_ITEM_RE.match(stripped_line)
        if list_m:
            item_body = list_m.group(1).strip()
            residual = md_link_re.sub("", item_body)
            residual = wiki_link_re.sub("", residual)
            if extra_wiki_re:
                residual = extra_wiki_re.sub("", residual)
            residual = re.sub(
                r"^(?:参见|相关|参考|See|Related|Ref)\s*[:：]?\s*",
                "",
                residual,
                flags=re.IGNORECASE,
            )
            residual = residual.strip(" -—–:;,.，。：；")
            if not residual:
                continue

        def _md_repl(m: re.Match[str]) -> str:
            label = m.group(1).strip() or deleted_title or Path(raw_target).stem
            return f"{label}（已删除）"

        def _wiki_repl(m: re.Match[str]) -> str:
            label = (m.group(1) or "").strip() or deleted_title or raw_target
            return f"{label}（已删除）"

        updated = md_link_re.sub(_md_repl, line)
        updated = wiki_link_re.sub(_wiki_repl, updated)
        if extra_wiki_re:
            updated = extra_wiki_re.sub(_wiki_repl, updated)
        new_lines.append(updated)

    return "".join(new_lines), changed


def _append_conflict_callout(
    existing_content: str,
    target_path: str,
    source_path: str,
    source_title: str,
    note: str,
) -> str:
    rel_link = relative_md_link(target_path, source_path)
    note_lines = [line.strip() for line in note.strip().splitlines() if line.strip()]
    quoted_note = (
        "\n".join(f"> {line}" for line in note_lines)
        if note_lines
        else "> 请人工核对后手动合并。"
    )
    callout = (
        "\n\n> [!WARNING] 待合并冲突\n"
        f"> 来源：[{source_title}]({rel_link})\n"
        f"{quoted_note}\n"
    )
    return existing_content.rstrip() + callout


def _default_create_topic(task: dict[str, Any]) -> str:
    title = task["source_title"]
    source_path = task["source_path"]
    target_path = task["target_path"]
    rel_link = relative_md_link(target_path, source_path)
    summary = _flatten_summary_text(
        task.get("changes_summary") or task.get("source_content") or "",
        max_len=1200,
    )
    fm = render_frontmatter(
        {
            "title": title,
            "zone": "wiki",
            "kind": "topic",
            "status": "active",
            "updated_at": date.today().isoformat(),
        }
    )
    return (
        f"{fm}\n"
        f"# {title}\n\n"
        "## 概述\n\n"
        f"{summary}\n\n"
        "## 来源\n\n"
        f"- [{title}]({rel_link})\n"
    )


def _default_merge(task: dict[str, Any]) -> str:
    existing = task["existing_content"].rstrip()
    source_path = task["source_path"]
    source_title = task["source_title"]
    target_path = task["target_path"]
    rel_link = relative_md_link(target_path, source_path)
    summary = _flatten_summary_text(task.get("changes_summary") or "", max_len=240) or f"同步来自 {source_path} 的更新。"
    today = date.today().isoformat()
    entry = f"- {today}：融合 [{source_title}]({rel_link}) — {summary}"
    if "## 演进记录" in existing:
        return existing + f"\n{entry}\n"
    return existing + f"\n\n## 演进记录\n\n{entry}\n"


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


def _should_use_live_llm() -> bool:
    """Return True when live LLM fusion is enabled and an API_KEY is configured."""
    provider = os.environ.get("AIWIKI_LLM_PROVIDER", "").strip().lower()
    if provider in ("echo", "none", "off", "0"):
        return False
    if "API_KEY" in os.environ:
        return bool(os.environ["API_KEY"].strip())
    was_loaded = "aiwiki.llm" in sys.modules
    try:
        import aiwiki.llm as _llm
    except Exception:
        return False
    if not was_loaded and "API_KEY" in os.environ:
        return bool(os.environ["API_KEY"].strip())
    llm_key = getattr(_llm, "api_key", None)
    cfg_mod = sys.modules.get("aiwiki.config") or sys.modules.get("envcfg")
    cfg_key = getattr(cfg_mod, "api_key", None) if cfg_mod is not None else None
    if was_loaded and llm_key == cfg_key:
        # load_dotenv already ran on first import; absence in os.environ means unset/delenv
        return False
    return bool((llm_key or "").strip())


def _default_llm_fuse(task: dict[str, Any]) -> dict[str, Any] | str:
    """Synthesize or fuse a wiki topic page via `aiwiki.llm.chat_json`."""
    from aiwiki import llm as aiwiki_llm

    mode = str(task.get("mode") or "merge")
    source_path = str(task.get("source_path") or "")
    source_title = str(task.get("source_title") or Path(source_path).stem or "来源")
    source_content = str(task.get("source_content") or "")
    target_path = str(task.get("target_path") or "")
    rel_link = (
        relative_md_link(target_path, source_path)
        if target_path and source_path
        else source_path
    )
    today = date.today().isoformat()

    if mode == "create_topic":
        system = (
            "你是 AIWiki 知识库主题架构师。请将给定的笔记/资料提炼重组为一篇结构清晰、事实准确的"
            " Markdown 主题综述页（Topic Page），返回 JSON 对象：\n"
            '{"title": "规范主题标题", "content": "完整 Markdown 文档（含 YAML frontmatter）"}。\n'
            "严格要求：\n"
            "1. YAML frontmatter 必须包含 `title`、`zone: wiki`、`kind: topic`、`status: active`、`updated_at`。\n"
            "2. 正文以唯一的一级标题 `# <主题标题>` 开头，随后包含 `## 概述`，再按知识逻辑组织若干主题鲜明的"
            " `## <二级标题>` 章节（切勿照搬原始笔记的流水账标题或压成无标题单段），完整保留核心公式"
            "（`$...$` / `$$...$$`）、数据表格、定量指标与关键结论。\n"
            f"3. 末尾必须包含 `## 来源` 章节，并使用相对链接引用来源：`- [{source_title}]({rel_link})`。"
        )
        user = (
            f"目标路径：{target_path}\n"
            f"来源路径：{source_path}\n"
            f"来源标题：{source_title}\n"
            f"相对来源链接：[{source_title}]({rel_link})\n"
            f"当前日期：{today}\n\n"
            f"来源全文：\n{source_content[:16000]}"
        )
        resp = aiwiki_llm.chat_json(system, user, temperature=0.2)
        if not isinstance(resp, dict):
            raise ValueError("chat_json did not return a dict for create_topic")
        topic_title = str(resp.get("title") or source_title).strip() or source_title
        md = str(resp.get("content") or resp.get("markdown") or "").strip()
        if not md:
            raise ValueError("chat_json returned empty content for create_topic")
        md = replace_frontmatter(
            md,
            {
                "title": topic_title,
                "zone": "wiki",
                "kind": "topic",
                "status": "active",
                "updated_at": today,
            },
        )
        fm, body = split_frontmatter(md)
        body_stripped = body.lstrip()
        if not re.search(r"(?m)^#\s+\S", body_stripped):
            body_stripped = f"# {topic_title}\n\n{body_stripped}"
        if "## 概述" not in body_stripped:
            lines = body_stripped.splitlines()
            if lines and lines[0].startswith("# "):
                rest = "\n".join(lines[1:]).lstrip()
                body_stripped = f"{lines[0]}\n\n## 概述\n\n{rest}"
            else:
                body_stripped = f"## 概述\n\n{body_stripped}"
        if rel_link and rel_link not in body_stripped:
            src_bullet = f"- [{source_title}]({rel_link})"
            if "## 来源" in body_stripped:
                body_stripped = body_stripped.rstrip() + f"\n{src_bullet}\n"
            else:
                body_stripped = body_stripped.rstrip() + f"\n\n## 来源\n\n{src_bullet}\n"
        return f"{render_frontmatter(fm)}\n{body_stripped.strip()}\n"

    # mode in ("merge", "patch")
    human_edited = bool(task.get("human_edited") or mode == "patch")
    target_title = str(task.get("target_title") or Path(target_path).stem or source_title)
    existing_content = str(task.get("existing_content") or "")
    changed_h2 = task.get("changed_h2") or []
    changes_summary = str(task.get("changes_summary") or "")

    system = (
        "你是 AIWiki 知识库慢轨融合编辑。请将新来源文档中的事实、公式、表格与结论有机融合进现有"
        " wiki 主题页中，返回 JSON 对象：\n"
        '{"conflict": false, "content": "融合后的完整 Markdown（含 YAML frontmatter）", "conflict_note": ""}。\n'
        "严格遵守以下规则：\n"
        "1. 将新增事实融合到对应的主题 `## H2` 章节中；若新旧结论存在演进/指标更新，在正文中就地更新被取代的旧结论，"
        f"并在末尾 `## 演进记录` 中记录旧结论摘要、日期（{today}）与相对来源链接 `[{source_title}]({rel_link})`。\n"
        "2. 当 `human_edited=true`（patch 模式）时，必须严密保留人工撰写的章节、段落与洞见原文，不得静默删改人工内容；"
        "仅当新来源与人工修订的事实断言存在真正不可调和的直接矛盾时，才返回 "
        '{"conflict": true, "conflict_note": "具体矛盾说明"}。\n'
        "3. 当 `human_edited=false`（merge 模式）时，绝不返回 `conflict: true`，始终输出完整融合后的页面。\n"
        "4. 保持 YAML frontmatter 合法（`zone: wiki`, `kind: topic`, `status: active`）及全文唯一 `# H1`。"
    )
    user = (
        f"融合模式：{mode} (human_edited={human_edited})\n"
        f"目标页面：{target_path}（标题：{target_title}）\n"
        f"来源文档：{source_path}（标题：{source_title}，相对链接：[{source_title}]({rel_link})）\n"
        f"变更章节：{', '.join(str(h) for h in changed_h2) if changed_h2 else '全文'}\n"
        f"变更摘要：{changes_summary}\n"
        f"当前日期：{today}\n\n"
        f"=== 现有 Wiki 页面全文 ===\n{existing_content[:16000]}\n\n"
        f"=== 新来源文档全文 ===\n{source_content[:16000]}"
    )
    resp = aiwiki_llm.chat_json(system, user, temperature=0.2)
    if not isinstance(resp, dict):
        raise ValueError(f"chat_json did not return a dict for {mode}")

    is_conflict = bool(resp.get("conflict"))
    conflict_note = str(resp.get("conflict_note") or resp.get("reason") or "").strip()
    if is_conflict and human_edited:
        return {
            "conflict": True,
            "conflict_note": conflict_note or "新来源与人工编辑内容存在事实冲突，待人工核对合并。",
        }

    merged_md = str(resp.get("content") or resp.get("markdown") or "").strip()
    if not merged_md:
        if is_conflict:
            return {
                "conflict": True,
                "conflict_note": conflict_note or "合并器报告冲突且未返回可合并正文。",
            }
        raise ValueError(f"chat_json returned empty content for {mode}")

    existing_fm, _ = split_frontmatter(existing_content)
    merged_fm, _ = split_frontmatter(merged_md)
    final_md = replace_frontmatter(
        merged_md,
        {
            "title": str(merged_fm.get("title") or existing_fm.get("title") or target_title),
            "zone": "wiki",
            "kind": str(existing_fm.get("kind") or merged_fm.get("kind") or "topic"),
            "status": str(existing_fm.get("status") or merged_fm.get("status") or "active"),
            "updated_at": today,
        },
    )
    return {"conflict": False, "content": final_md}


def _ensure_topic_frontmatter(content: str, title: str) -> str:
    existing_fm, _ = split_frontmatter(content)
    if existing_fm:
        return content
    fm = render_frontmatter(
        {
            "title": title,
            "zone": "wiki",
            "kind": "topic",
            "status": "active",
            "updated_at": date.today().isoformat(),
        }
    )
    return f"{fm}\n{content.lstrip()}"


class SlowTrackEngine:
    """Consumes pending_impacts in batches to fuse notes/sources into wiki/ safely."""

    def __init__(
        self,
        vault_root: Path | str,
        state_db: StateDB,
        search_index: WikiSearchIndex,
        sync_engine: SyncEngine | None = None,
        llm_fn: Callable[[dict[str, Any]], str | dict[str, Any] | None] | None = None,
        relevance_threshold: float = 0.35,
        max_targets: int = 5,
    ) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.docs_dir = self.vault_root / "docs"
        self.state_db = state_db
        self.search_index = search_index
        self.sync_engine = sync_engine
        self.llm_fn = llm_fn
        self.relevance_threshold = float(relevance_threshold)
        self.max_targets = max(1, int(max_targets))
        self._guard = HumanEditGuard(self.vault_root, self.state_db)
        self._lock = threading.RLock()

    def _coalesce_pending(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Coalesce multiple pending_impacts for the same source_path into one net event."""
        grouped: dict[str, list[dict[str, Any]]] = {}
        order: list[str] = []
        for row in rows:
            sp = normalize_rel_path(str(row["source_path"]))
            if sp not in grouped:
                grouped[sp] = []
                order.append(sp)
            grouped[sp].append(row)

        coalesced: list[dict[str, Any]] = []
        for sp in order:
            items = grouped[sp]
            ids = [int(r["id"]) for r in items]
            types = [str(r["event_type"]) for r in items]
            last_type = types[-1]

            if last_type == "delete":
                merged_inlinks: list[dict[str, Any]] = []
                seen_inlinks: set[tuple[str, str, str]] = set()
                deleted_title: str | None = None
                for r in items:
                    detail = r.get("detail") or {}
                    if detail.get("deleted_title"):
                        deleted_title = str(detail["deleted_title"])
                    for lk in detail.get("inlinks") or []:
                        key = (
                            normalize_rel_path(str(lk.get("src_path", ""))),
                            str(lk.get("raw_target", "")),
                            str(lk.get("link_type", "")),
                        )
                        if key[0] and key not in seen_inlinks:
                            seen_inlinks.add(key)
                            merged_inlinks.append(
                                {
                                    "src_path": key[0],
                                    "raw_target": key[1],
                                    "link_type": key[2],
                                }
                            )
                coalesced.append(
                    {
                        "kind": "delete",
                        "source_path": sp,
                        "impact_ids": ids,
                        "deleted_title": deleted_title or Path(sp).stem,
                        "inlinks": merged_inlinks,
                    }
                )
            elif last_type == "rename":
                old_path = ""
                merged_inlinks_ren: list[dict[str, Any]] = []
                seen_ren: set[tuple[str, str, str]] = set()
                for r in items:
                    detail = r.get("detail") or {}
                    if not old_path and detail.get("old_path"):
                        old_path = normalize_rel_path(str(detail["old_path"]))
                    for lk in detail.get("inlinks") or []:
                        key = (
                            normalize_rel_path(str(lk.get("src_path", ""))),
                            str(lk.get("raw_target", "")),
                            str(lk.get("link_type", "")),
                        )
                        if key[0] and key not in seen_ren:
                            seen_ren.add(key)
                            merged_inlinks_ren.append(
                                {
                                    "src_path": key[0],
                                    "raw_target": key[1],
                                    "link_type": key[2],
                                }
                            )
                coalesced.append(
                    {
                        "kind": "rename",
                        "source_path": sp,
                        "old_path": old_path,
                        "new_path": sp,
                        "impact_ids": ids,
                        "inlinks": merged_inlinks_ren,
                    }
                )
            elif any(t in ("create", "update_t2", "update_t3") for t in types) and (
                sp.startswith("notes/") or sp.startswith("sources/")
            ):
                changed_h2: list[str] = []
                summaries: list[str] = []
                for r in items:
                    detail = r.get("detail") or {}
                    for h in detail.get("changed_h2") or []:
                        if h and h not in changed_h2:
                            changed_h2.append(str(h))
                    if detail.get("summary"):
                        summaries.append(str(detail["summary"]))
                    elif detail.get("reason"):
                        summaries.append(str(detail["reason"]))
                coalesced.append(
                    {
                        "kind": "fuse",
                        "source_path": sp,
                        "impact_ids": ids,
                        "event_types": types,
                        "changed_h2": changed_h2,
                        "summary": " | ".join(summaries[-2:]) if summaries else "",
                    }
                )
            else:
                coalesced.append(
                    {
                        "kind": "skip",
                        "source_path": sp,
                        "impact_ids": ids,
                        "event_types": types,
                    }
                )
        return coalesced

    def _find_wiki_targets(self, query_text: str) -> list[tuple[str, float]]:
        """Query WikiSearchIndex(scope='wiki') and return [(doc_path, score)] >= relevance_threshold.

        Excludes `wiki/entities/*` so fine-grained entity cards managed by WikiWeaver
        never hijack topic fusion or block `wiki/topics/<slug>.md` creation.
        """
        fetch_k = max(self.max_targets * 8, 40)
        hits = self.search_index.search(
            query_text,
            mode="hybrid",
            scope="wiki",
            top_k=fetch_k,
            threshold=0.0,
        )
        best_by_doc: dict[str, float] = {}
        for hit in hits:
            payload = hit.get("payload") or {}
            doc_path = normalize_rel_path(str(payload.get("doc_path") or ""))
            if not doc_path or doc_path == "index.md":
                continue
            if not doc_path.startswith("wiki/") or doc_path.startswith("wiki/entities/"):
                continue
            rel_under_wiki = doc_path[len("wiki/") :]
            if not (doc_path.startswith("wiki/topics/") or "/" not in rel_under_wiki):
                continue
            if not (self.docs_dir / doc_path).is_file():
                continue
            score = float(hit.get("score") or 0.0)
            if score > best_by_doc.get(doc_path, -1.0):
                best_by_doc[doc_path] = score

        ranked = [
            (p, s) for p, s in best_by_doc.items() if s >= self.relevance_threshold
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[: self.max_targets]

    def _allocate_topic_path(self, source_path: str, source_title: str) -> str:
        base_slug = make_slug(Path(source_path).stem or source_title)
        candidate = f"wiki/topics/{base_slug}.md"
        idx = 2
        while (self.docs_dir / candidate).exists():
            candidate = f"wiki/topics/{base_slug}-{idx}.md"
            idx += 1
        return candidate

    def _update_index_md(self, topic_rel_path: str, topic_title: str) -> bool:
        index_file = self.docs_dir / "index.md"
        link_entry = f"- [{topic_title}]({topic_rel_path})"
        if index_file.exists():
            text = index_file.read_text(encoding="utf-8")
            if topic_rel_path in text:
                return False
            new_text = text.rstrip() + f"\n{link_entry}\n"
        else:
            new_text = f"# AIWiki Index\n\n## Topics\n\n{link_entry}\n"
        _atomic_write_text(index_file, new_text)
        return True

    def _offline_fallback(
        self, task: dict[str, Any], reason: str | None = None
    ) -> tuple[str | None, bool, str]:
        mode = task["mode"]
        if mode == "create_topic":
            return _default_create_topic(task), False, ""
        if mode == "merge":
            return _default_merge(task), False, ""
        return (
            None,
            True,
            reason or task.get("changes_summary") or "检测到人工修改，待手动核对合并。",
        )

    def _invoke_llm(self, task: dict[str, Any]) -> tuple[str | None, bool, str]:
        """Invoke injectable llm_fn (or live LLM / offline fallback) and normalize return into (content, is_conflict, conflict_note)."""
        if self.llm_fn is None:
            if not _should_use_live_llm():
                return self._offline_fallback(task)
            try:
                res = _default_llm_fuse(task)
            except Exception as exc:
                return self._offline_fallback(task, reason=f"LLM 融合异常，待手动核对合并：{exc}")
            if isinstance(res, dict):
                is_conflict = bool(res.get("conflict"))
                note = str(res.get("conflict_note") or res.get("reason") or "")
                content = res.get("content")
                if not is_conflict and not content:
                    return self._offline_fallback(task)
                return (str(content) if content is not None else None), is_conflict, note
            if res:
                return str(res), False, ""
            return self._offline_fallback(task)

        try:
            res = self.llm_fn(task)
        except Exception as exc:
            return None, True, f"合并器返回异常：{exc}"

        if res is None:
            return None, True, "合并器未能安全生成局部补丁。"
        if isinstance(res, dict):
            is_conflict = bool(res.get("conflict"))
            note = str(res.get("conflict_note") or res.get("reason") or "")
            content = res.get("content")
            return (str(content) if content is not None else None), is_conflict, note
        return str(res), False, ""

    def process_pending(
        self,
        dry_run: bool = False,
        explain: bool = False,
    ) -> dict[str, Any]:
        """Coalesce and process all pending_impacts in StateDB (thread-safe)."""
        with self._lock:
            return self._process_pending_unlocked(dry_run=dry_run, explain=explain)

    def _process_pending_unlocked(
        self,
        dry_run: bool = False,
        explain: bool = False,
    ) -> dict[str, Any]:
        pending_rows = self.state_db.list_pending_impacts(status="pending")
        groups = self._coalesce_pending(pending_rows)

        updated_wiki: list[str] = []
        created_topics: list[str] = []
        repaired_wiki: list[str] = []
        conflicts: list[str] = []
        notes_warnings: list[dict[str, Any]] = []
        commits: list[str] = []
        events: list[dict[str, Any]] = []

        ai_touched_files: list[str] = []
        ai_written_hashes: dict[str, str] = {}
        done_ids: list[int] = []
        skipped_ids: list[int] = []

        for grp in groups:
            kind = grp["kind"]
            source_path = grp["source_path"]
            impact_ids = grp["impact_ids"]

            if kind == "skip":
                skipped_ids.extend(impact_ids)
                if explain:
                    events.append(
                        {"op": "skip", "source_path": source_path, "reason": "非 notes/sources 融合或删除事件"}
                    )
                continue

            if kind == "rename":
                old_path = str(grp.get("old_path") or "")
                new_path = str(grp.get("new_path") or source_path)
                inlinks_ren = list(grp.get("inlinks") or [])
                seen_ren_keys = {(lk["src_path"], lk["raw_target"]) for lk in inlinks_ren}
                for lk in self.state_db.get_inlinks(new_path, only_valid=True):
                    key = (lk["src_path"], lk["raw_target"])
                    if key not in seen_ren_keys:
                        seen_ren_keys.add(key)
                        inlinks_ren.append(lk)

                if old_path and old_path != new_path:
                    for lk in inlinks_ren:
                        src = normalize_rel_path(str(lk.get("src_path") or ""))
                        if not src.startswith("wiki/") or lk.get("link_type") != "md_link":
                            continue
                        wiki_file = self.docs_dir / src
                        if not wiki_file.is_file():
                            continue
                        current = wiki_file.read_text(encoding="utf-8")
                        rewritten, changed = _rewrite_renamed_link_in_markdown(
                            current,
                            src_path=src,
                            old_path=old_path,
                            new_path=new_path,
                            raw_target=str(lk.get("raw_target") or ""),
                        )
                        if not changed:
                            continue
                        if not dry_run:
                            self._guard.snapshot_if_human_edited(src, current, commits)
                            rewritten_norm = normalize_math(rewritten)
                            _atomic_write_text(wiki_file, rewritten_norm)
                            ai_written_hashes[src] = sha256_text(rewritten_norm)
                            ai_touched_files.append(f"docs/{src}")
                        if src not in repaired_wiki:
                            repaired_wiki.append(src)

                done_ids.extend(impact_ids)
                if explain:
                    events.append(
                        {
                            "op": "rename_rewrite",
                            "old_path": old_path,
                            "new_path": new_path,
                            "repaired_wiki": list(repaired_wiki),
                        }
                    )
                continue

            if kind == "delete":
                deleted_title = grp["deleted_title"]
                inlinks = list(grp["inlinks"])
                stem_lower = Path(source_path).stem.lower()
                seen_keys = {(lk["src_path"], lk["raw_target"]) for lk in inlinks}
                for bl in self.state_db.list_broken_links():
                    rt = str(bl["raw_target"])
                    ltype = str(bl.get("link_type") or "")
                    matched = False
                    if ltype == "md_link":
                        resolved = resolve_relative_path(bl["src_path"], rt)
                        no_ext = source_path[:-3] if source_path.endswith(".md") else source_path
                        if resolved in (source_path, no_ext) or (
                            resolved and f"{resolved}.md" == source_path
                        ):
                            matched = True
                    elif ltype == "wikilink":
                        if (
                            rt.endswith(source_path)
                            or Path(rt).stem.lower() == stem_lower
                            or rt.strip().lower() == deleted_title.lower()
                        ):
                            matched = True
                    if matched:
                        key = (bl["src_path"], rt)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            inlinks.append(
                                {
                                    "src_path": bl["src_path"],
                                    "raw_target": rt,
                                    "link_type": ltype,
                                }
                            )

                for lk in inlinks:
                    src = normalize_rel_path(lk["src_path"])
                    raw_target = lk["raw_target"]
                    if not src.startswith("wiki/"):
                        notes_warnings.append(
                            {
                                "src_path": src,
                                "deleted_path": source_path,
                                "raw_target": raw_target,
                                "link_type": lk.get("link_type", ""),
                                "message": f"{src} 包含指向已删除文档 {source_path} 的断链 ({raw_target})，需人工确认",
                            }
                        )
                        continue

                    wiki_file = self.docs_dir / src
                    if not wiki_file.is_file():
                        continue
                    current = wiki_file.read_text(encoding="utf-8")
                    repaired, changed = _repair_broken_link_in_markdown(
                        current, raw_target, deleted_title=deleted_title
                    )
                    if not changed:
                        continue
                    if not dry_run:
                        self._guard.snapshot_if_human_edited(src, current, commits)
                        repaired_norm = normalize_math(repaired)
                        _atomic_write_text(wiki_file, repaired_norm)
                        ai_written_hashes[src] = sha256_text(repaired_norm)
                        ai_touched_files.append(f"docs/{src}")
                    if src not in repaired_wiki:
                        repaired_wiki.append(src)

                done_ids.extend(impact_ids)
                if explain:
                    events.append(
                        {
                            "op": "delete_repair",
                            "source_path": source_path,
                            "inlinks_checked": len(inlinks),
                            "repaired_wiki": list(repaired_wiki),
                            "notes_warnings": len(notes_warnings),
                        }
                    )
                continue

            # kind == "fuse"
            src_file = self.docs_dir / source_path
            if not src_file.is_file():
                skipped_ids.extend(impact_ids)
                continue

            src_content = src_file.read_text(encoding="utf-8")
            parsed_src = parse_document(source_path, src_content)
            query_parts = [parsed_src.title]
            if grp.get("changed_h2"):
                query_parts.extend(grp["changed_h2"][:4])
            query_parts.append(parsed_src.body[:500])
            query_text = " ".join(p for p in query_parts if p).strip()

            targets = self._find_wiki_targets(query_text)

            if not targets:
                new_topic_rel = self._allocate_topic_path(source_path, parsed_src.title)
                task = {
                    "mode": "create_topic",
                    "human_edited": False,
                    "source_path": source_path,
                    "source_title": parsed_src.title,
                    "source_content": src_content,
                    "target_path": new_topic_rel,
                    "suggested_slug": Path(new_topic_rel).stem,
                    "changes_summary": grp.get("summary") or parsed_src.body[:300].strip(),
                }
                if not dry_run:
                    new_content, _, _ = self._invoke_llm(task)
                    if not new_content:
                        new_content = _default_create_topic(task)
                    new_content = normalize_math(
                        _ensure_topic_frontmatter(new_content, parsed_src.title)
                    )
                    topic_file = self.docs_dir / new_topic_rel
                    _atomic_write_text(topic_file, new_content)
                    ai_written_hashes[new_topic_rel] = sha256_text(new_content)
                    ai_touched_files.append(f"docs/{new_topic_rel}")
                    if self._update_index_md(new_topic_rel, parsed_src.title):
                        ai_touched_files.append("docs/index.md")
                        ai_written_hashes["index.md"] = sha256_text(
                            (self.docs_dir / "index.md").read_text(encoding="utf-8")
                        )
                created_topics.append(new_topic_rel)
                done_ids.extend(impact_ids)
                if explain:
                    events.append(
                        {
                            "op": "create_topic",
                            "source_path": source_path,
                            "target_path": new_topic_rel,
                            "reason": f"无现有 wiki/ 页面达到相关度阈值 {self.relevance_threshold}",
                        }
                    )
                continue

            for target_path, score in targets:
                wiki_file = self.docs_dir / target_path
                if not wiki_file.is_file():
                    continue
                current = wiki_file.read_text(encoding="utf-8")
                parsed_target = parse_document(target_path, current)
                human_edited = self._guard.is_human_edited(target_path, current)

                task = {
                    "mode": "patch" if human_edited else "merge",
                    "human_edited": human_edited,
                    "source_path": source_path,
                    "source_title": parsed_src.title,
                    "source_content": src_content,
                    "target_path": target_path,
                    "target_title": parsed_target.title,
                    "existing_content": current,
                    "changes_summary": grp.get("summary") or parsed_src.body[:300].strip(),
                    "changed_h2": grp.get("changed_h2") or [],
                    "relevance_score": score,
                }

                if not dry_run:
                    if human_edited:
                        self._guard.snapshot_if_human_edited(target_path, current, commits)
                    merged_content, is_conflict, conflict_note = self._invoke_llm(task)
                    if human_edited and (is_conflict or not merged_content):
                        final_content = _append_conflict_callout(
                            current,
                            target_path=target_path,
                            source_path=source_path,
                            source_title=parsed_src.title,
                            note=conflict_note or task["changes_summary"],
                        )
                        if target_path not in conflicts:
                            conflicts.append(target_path)
                    else:
                        final_content = normalize_math(
                            merged_content if merged_content else _default_merge(task)
                        )
                    _atomic_write_text(wiki_file, final_content)
                    ai_written_hashes[target_path] = sha256_text(final_content)
                    ai_touched_files.append(f"docs/{target_path}")

                if target_path not in updated_wiki:
                    updated_wiki.append(target_path)
                if explain:
                    events.append(
                        {
                            "op": "patch" if human_edited else "merge",
                            "source_path": source_path,
                            "target_path": target_path,
                            "score": round(score, 4),
                            "human_edited": human_edited,
                        }
                    )
            done_ids.extend(impact_ids)

        if not dry_run:
            if ai_touched_files:
                commit_sha = git_commit_scoped(
                    self.vault_root,
                    ai_touched_files,
                    f"chore(wiki): slow-track merge ({len(set(ai_touched_files))} files)",
                )
                if commit_sha:
                    commits.append(commit_sha)

                if self.sync_engine is not None:
                    self.sync_engine.sync()

                for rel_path, new_sha in ai_written_hashes.items():
                    self._guard.record_ai_write(rel_path, new_sha, is_sha=True)

            for impact_id in done_ids:
                self.state_db.update_pending_impact_status(impact_id, "done")
            for impact_id in skipped_ids:
                self.state_db.update_pending_impact_status(impact_id, "skipped")

        return {
            "dry_run": dry_run,
            "pending_count": len(pending_rows),
            "coalesced_count": len(groups),
            "processed_impacts": len(done_ids),
            "skipped_impacts": len(skipped_ids),
            "updated_wiki": updated_wiki,
            "created_topics": created_topics,
            "repaired_wiki": repaired_wiki,
            "conflicts": conflicts,
            "notes_warnings": notes_warnings,
            "commits": commits,
            "events": events,
        }
