"""Three-level progressive disclosure engine (L1 SQLite Catalog/Search, L2 Outline, L3 Raw Section Read)
with parallel per-document L3 -> (smart) -> L2 -> L1 cascading updates.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import difflib
import os
from pathlib import Path
import re
from typing import Any, Callable

from aiwiki.embeddings import embed_text
from aiwiki.index_store import (
    IndexStore,
    build_bm25_profile,
    build_l1_embed_input,
    pack_embedding,
)
from aiwiki.llm import chat_json, chat_text_sync
from aiwiki.parser import (
    IGNORED_DIRS,
    AmbiguousSectionError,
    FoldUnit,
    ParsedDocumentTree,
    has_redline_change,
    is_indexable_doc_rel_path,
    normalize_rel_path,
    parse_document_tree,
    resolve_section_node,
    sha256_text,
)
from aiwiki.vault_ops import resolve_vault_doc_path

MINOR_EDIT_SIMILARITY_MIN = 0.88
MINOR_EDIT_LEN_DELTA_MAX = 0.15
SHORT_DOC_DIRECT_SUMMARY_CHARS = 180
SECTION_BATCH_MAX_CHARS = 10000
SECTION_BATCH_MAX_ITEMS = 6
DEFAULT_INDEX_WORKERS = 6


# ---------- File Discovery ----------


def iter_indexable_docs(vault_root: Path | str) -> list[tuple[Path, str]]:
    """Return sorted `(abs_path, rel_path_from_docs)` for all user Markdown files in `docs/`."""
    docs_root = (Path(vault_root).resolve() / "docs").resolve()
    if not docs_root.is_dir():
        return []
    found: list[tuple[Path, str]] = []
    for root, dirs, files in os.walk(docs_root):
        dirs[:] = sorted(
            d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".")
        )
        for fname in sorted(files):
            if not fname.endswith(".md") or fname.startswith("."):
                continue
            abs_p = Path(root) / fname
            rel_p = normalize_rel_path(abs_p.relative_to(docs_root).as_posix())
            if is_indexable_doc_rel_path(rel_p):
                found.append((abs_p, rel_p))
    found.sort(key=lambda item: item[1])
    return found


# ---------- LLM Summarizers ----------


def _clean_one_line_summary(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "").strip())
    cleaned = re.sub(r"^(?:摘要|总结|概述|summary)\s*[:：]\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _fallback_extractive_summary(raw_text: str, max_chars: int = 180) -> str:
    """Deterministic fallback summary if text is tiny or an entry is omitted."""
    no_code = re.sub(r"```.*?```|~~~.*?~~~", " [代码段] ", raw_text, flags=re.DOTALL)
    compact = re.sub(r"\s+", " ", no_code).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"


def default_batch_section_summarizer(
    doc_title: str, units: list[FoldUnit]
) -> dict[str, str]:
    """Summarize dirty FoldUnits of a document in compact JSON batches."""
    if not units:
        return {}

    results: dict[str, str] = {}
    batches: list[list[FoldUnit]] = []
    cur_batch: list[FoldUnit] = []
    cur_chars = 0

    for u in units:
        snippet_len = min(len(u.raw_text), 4000)
        if cur_batch and (
            len(cur_batch) >= SECTION_BATCH_MAX_ITEMS
            or cur_chars + snippet_len > SECTION_BATCH_MAX_CHARS
        ):
            batches.append(cur_batch)
            cur_batch = []
            cur_chars = 0
        cur_batch.append(u)
        cur_chars += snippet_len
    if cur_batch:
        batches.append(cur_batch)

    system_prompt = (
        "你是技术知识库渐进式披露摘要引擎。请为给定的各个章节分别生成 1~3 句高信息密度的中文摘要（80~180字）。"
        "必须保留核心术语、公式含义、关键参数/形状、结论与边界条件，不要说“本节介绍了”等空话。"
        '严格输出 JSON：{"summaries": {"<section_key>": "<该节摘要>"}}。'
    )

    for batch in batches:
        blocks: list[str] = [f"文档标题: {doc_title}\n"]
        for u in batch:
            truncated = u.raw_text[:4000]
            sub_hint = f"\n包含子标题: {', '.join(u.subheadings)}" if u.subheadings else ""
            blocks.append(
                f"[SECTION {u.section_key}]\n"
                f"章节路径: {u.heading_path}{sub_hint}\n"
                f"正文:\n{truncated}\n"
            )
        user_prompt = "\n".join(blocks)
        resp = chat_json(system_prompt, user_prompt, temperature=0.2, max_tokens=2048)
        raw_map = resp.get("summaries") if isinstance(resp, dict) else None
        if isinstance(raw_map, dict):
            for u in batch:
                val = raw_map.get(u.section_key)
                if isinstance(val, str) and val.strip():
                    results[u.section_key] = _clean_one_line_summary(val)

        for u in batch:
            if u.section_key not in results:
                single_text = chat_text_sync(
                    "请用 1~3 句高信息密度中文概括以下技术章节核心机制、参数与结论（不要写“本节介绍了”）：",
                    f"文档：{doc_title}\n章节：{u.heading_path}\n\n{u.raw_text[:4000]}",
                    temperature=0.2,
                    max_tokens=320,
                )
                results[u.section_key] = _clean_one_line_summary(single_text) or _fallback_extractive_summary(u.raw_text)

    return results


def default_doc_summarizer(
    tree: ParsedDocumentTree, section_summary_map: dict[str, str]
) -> str:
    """Synthesize L1 full-document summary purely from document structure + L2 summaries."""
    if tree.char_count <= SHORT_DOC_DIRECT_SUMMARY_CHARS:
        return _fallback_extractive_summary(tree.body, max_chars=200) or tree.title

    lines: list[str] = [f"# {tree.title}"]
    if tree.tags:
        lines.append(f"标签: {', '.join(tree.tags)}")
    if tree.aliases:
        lines.append(f"别名: {', '.join(tree.aliases)}")
    if tree.h2_titles:
        lines.append(f"一级章节(H2): {' | '.join(tree.h2_titles)}")
    lines.append("\n各部分要点:")

    for u in tree.fold_units:
        text = section_summary_map.get(u.section_key) or _fallback_extractive_summary(u.raw_text, 200)
        lines.append(f"- [{u.heading_path}] {text}")

    digest = "\n".join(lines)[:8000]
    system_prompt = (
        "你是技术知识库全局索引摘要器。请根据文档标题大纲与各小节要点，生成一段 2~4 句（100~220字）的高信息密度全文摘要，"
        "用于让检索系统和阅读 Agent 一眼判断该文档覆盖哪些核心技术概念、机制对比与适用场景。"
        "严禁使用“本文介绍了/本篇文档主要讲解”等废话开头，直接陈述核心内容。"
        '严格输出 JSON：{"summary": "<全文摘要>"}。'
    )
    resp = chat_json(system_prompt, digest, temperature=0.2, max_tokens=600)
    if isinstance(resp, dict) and isinstance(resp.get("summary"), str) and resp["summary"].strip():
        return _clean_one_line_summary(resp["summary"])

    txt = chat_text_sync(
        "请用 2~4 句（100~220字）高信息密度中文概括该文档覆盖的核心技术概念、机制与结论：",
        digest,
        temperature=0.2,
        max_tokens=400,
    )
    return _clean_one_line_summary(txt) or _fallback_extractive_summary(tree.body, 200)


# ---------- Smart Anti-Churn Similarity ----------


def _text_similarity(a: str, b: str) -> float:
    """Fast, periodic-safe similarity stripping exact common prefix/suffix before SequenceMatcher."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    la, lb = len(a), len(b)
    limit = min(la, lb)
    p = 0
    while p < limit and a[p] == b[p]:
        p += 1
    s = 0
    while s < (limit - p) and a[la - 1 - s] == b[lb - 1 - s]:
        s += 1
    mid_a = a[p : la - s]
    mid_b = b[p : lb - s]
    mid_matches = sum(
        blk.size
        for blk in difflib.SequenceMatcher(None, mid_a, mid_b, autojunk=False).get_matching_blocks()
    )
    return (2.0 * (p + s + mid_matches)) / (la + lb)


def is_minor_text_edit(
    anchor_norm_text: str,
    current_norm_text: str,
    *,
    min_similarity: float = MINOR_EDIT_SIMILARITY_MIN,
    max_len_delta: float = MINOR_EDIT_LEN_DELTA_MAX,
    check_redlines: bool = True,
) -> bool:
    """Return True iff `current_norm_text` is a minor prose edit relative to `anchor_norm_text`
    with NO hard semantic red-line changes (negation, numbers/metrics, math, code/operators).
    """
    if anchor_norm_text == current_norm_text:
        return True
    if not anchor_norm_text or not current_norm_text:
        return False
    base_len = max(len(anchor_norm_text), 1)
    len_delta = abs(len(current_norm_text) - len(anchor_norm_text)) / base_len
    if len_delta > max_len_delta:
        return False
    if _text_similarity(anchor_norm_text, current_norm_text) < min_similarity:
        return False
    if check_redlines:
        vetoed, _ = has_redline_change(anchor_norm_text, current_norm_text)
        if vetoed:
            return False
    return True


# ---------- L1 SQLite Catalog Viewer ----------


def render_catalog_markdown(docs: list[dict[str, Any]]) -> str:
    """Format L1 document summaries stored in SQLite into clean Markdown for CLI viewing."""
    lines: list[str] = [
        "# 知识库全局摘要目录 (L1 Catalog)",
        "",
        f"> 共收录 **{len(docs)}** 篇文档（存储于 `.aiwiki/index.db`，不污染 Obsidian `docs/` 目录）。",
        "> 渐进式披露下一步：`aiwiki outline <路径>` 查看 L2 文档骨架与 H3 摘要 → `aiwiki read <路径> --section \"...\"` 读取 L3 原文。",
        "",
    ]
    if not docs:
        lines.append("*当前索引为空，请先运行 `aiwiki index`。*")
        lines.append("")
        return "\n".join(lines)

    groups: dict[str, list[dict[str, Any]]] = {}
    for d in docs:
        groups.setdefault(d.get("top_dir") or "", []).append(d)

    ordered_keys = sorted(groups.keys(), key=lambda k: (0, "") if k == "" else (1, k))
    for top_dir in ordered_keys:
        heading_label = "根目录" if top_dir == "" else f"`{top_dir}/`"
        lines.append(f"## {heading_label}")
        lines.append("")
        for d in sorted(groups[top_dir], key=lambda item: item["doc_path"]):
            doc_path = d["doc_path"]
            title = d["title"]
            char_count = int(d.get("char_count") or 0)
            h2_titles: list[str] = d.get("h2_titles") or []
            fm = d.get("frontmatter") or {}
            tags = fm.get("tags") or []
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",") if t.strip()]

            meta_parts = [
                f"**路径**: `{doc_path}`",
                f"**规模**: {char_count:,} 字" + (f" · {len(h2_titles)} 节" if h2_titles else ""),
            ]
            if tags:
                tag_str = ", ".join(f"`{t}`" for t in tags[:8])
                meta_parts.append(f"**标签**: {tag_str}")

            lines.append(f"### {title}")
            lines.append("- " + " | ".join(meta_parts))
            if h2_titles:
                preview_h2 = " / ".join(h2_titles[:8])
                if len(h2_titles) > 8:
                    preview_h2 += f" … (+{len(h2_titles) - 8})"
                lines.append(f"- **结构**: {preview_h2}")
            lines.append(f"- **摘要**: {d.get('doc_summary') or ''}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_catalog_view(
    vault_root: Path | str,
    *,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Read L1 global catalog records from SQLite without touching Obsidian `docs/`."""
    vault = Path(vault_root).resolve()
    store = IndexStore(vault)
    docs = store.list_docs(prefix=prefix)
    items = [
        {
            "path": d["doc_path"],
            "top_dir": d["top_dir"],
            "title": d["title"],
            "tags": (d.get("frontmatter") or {}).get("tags") or [],
            "char_count": d["char_count"],
            "h2_sections": d["h2_titles"],
            "summary": d["doc_summary"],
            "updated_at": d["updated_at"],
        }
        for d in docs
    ]
    return {
        "vault_root": str(vault),
        "prefix": prefix,
        "total_docs": len(items),
        "documents": items,
        "catalog_markdown": render_catalog_markdown(docs),
    }


# ---------- Per-Document Independent Cascading Pipeline (L3 -> L2 -> L1) ----------


def _process_single_document(
    *,
    rel_path: str,
    normalized_raw: str,
    file_sha: str,
    existing_doc: dict[str, Any] | None,
    old_sections: dict[str, dict[str, Any]],
    full: bool,
    dry_run: bool,
    sec_sum_fn: Callable[[str, list[FoldUnit]], dict[str, str]],
    doc_sum_fn: Callable[[ParsedDocumentTree, dict[str, str]], str],
    emb_fn: Callable[[str], list[float]],
) -> dict[str, Any]:
    """Pure, thread-safe per-document cascading pipeline:
    1. L3 -> (smart anti-churn check) -> L2 section summaries
    2. L2 updated (or title/structure/inline substantively changed) -> unconditionally cascade to L1
    """
    tree = parse_document_tree(rel_path, normalized_raw)

    dirty_units: list[FoldUnit] = []
    section_records: dict[str, dict[str, Any]] = {}
    inline_substantive_changed = False
    claimed_old_keys: set[str] = set()

    local_stats = {
        "sections_summarized": 0,
        "sections_reused_exact": 0,
        "sections_reused_minor": 0,
        "sections_reused_fuzzy_move": 0,
        "sections_redline_vetoed": 0,
        "sections_inline_short": 0,
        "l1_summaries_generated": 0,
        "l1_embeddings_generated": 0,
    }

    # Build list of unclaimed summarized old sections (supporting duplicate SHAs safely)
    unclaimed_by_sha: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for old_k, old_s in old_sections.items():
        if old_s.get("is_summarized") and old_s.get("summary"):
            unclaimed_by_sha.setdefault(old_s["anchor_norm_sha"], []).append((old_k, old_s))

    pending_long_units: list[FoldUnit] = []

    # Pass 1: Short inline units + Exact SHA matches (same-path first, then exact-SHA move/rename)
    for unit in tree.fold_units:
        old_sec = old_sections.get(unit.section_key)
        if not unit.needs_summary:
            local_stats["sections_inline_short"] += 1
            if old_sec is not None:
                claimed_old_keys.add(unit.section_key)
            if existing_doc is not None:
                if old_sec is None or not is_minor_text_edit(
                    old_sec.get("anchor_norm_text", ""), unit.norm_text
                ):
                    inline_substantive_changed = True
            section_records[unit.section_key] = {
                "section_key": unit.section_key,
                "heading_path": unit.heading_path,
                "level": unit.level,
                "anchor_norm_sha": unit.norm_sha256,
                "anchor_norm_text": unit.norm_text,
                "char_count": unit.char_count,
                "is_summarized": False,
                "summary": unit.raw_text,
            }
            continue

        if (
            old_sec
            and unit.section_key not in claimed_old_keys
            and old_sec.get("is_summarized")
            and old_sec["anchor_norm_sha"] == unit.norm_sha256
        ):
            claimed_old_keys.add(unit.section_key)
            local_stats["sections_reused_exact"] += 1
            section_records[unit.section_key] = {
                "section_key": unit.section_key,
                "heading_path": unit.heading_path,
                "level": unit.level,
                "anchor_norm_sha": old_sec["anchor_norm_sha"],
                "anchor_norm_text": old_sec["anchor_norm_text"],
                "char_count": unit.char_count,
                "is_summarized": True,
                "summary": old_sec["summary"],
            }
            continue

        pending_long_units.append(unit)

    # Pass 1b: Exact-SHA move/rename match against remaining unclaimed old sections
    still_pending_units: list[FoldUnit] = []
    for unit in pending_long_units:
        sha_candidates = [
            (ok, os_row)
            for ok, os_row in unclaimed_by_sha.get(unit.norm_sha256, [])
            if ok not in claimed_old_keys
        ]
        if sha_candidates:
            matched_key, moved_sec = sha_candidates[0]
            claimed_old_keys.add(matched_key)
            local_stats["sections_reused_exact"] += 1
            section_records[unit.section_key] = {
                "section_key": unit.section_key,
                "heading_path": unit.heading_path,
                "level": unit.level,
                "anchor_norm_sha": moved_sec["anchor_norm_sha"],
                "anchor_norm_text": moved_sec["anchor_norm_text"],
                "char_count": unit.char_count,
                "is_summarized": True,
                "summary": moved_sec["summary"],
            }
        else:
            still_pending_units.append(unit)

    # Pass 2: Same-path minor edit OR Fuzzy move/rename alignment, gated by Semantic Red-Line Guard
    for unit in still_pending_units:
        candidate_key: str | None = None
        candidate_sec: dict[str, Any] | None = None
        is_fuzzy_move = False

        same_path_old = old_sections.get(unit.section_key)
        if (
            same_path_old is not None
            and unit.section_key not in claimed_old_keys
            and same_path_old.get("is_summarized")
            and same_path_old.get("anchor_norm_text")
        ):
            candidate_key = unit.section_key
            candidate_sec = same_path_old
        else:
            # Search unclaimed summarized old sections for best similarity match (rename + minor edit)
            best_sim = 0.0
            for ok, os_row in old_sections.items():
                if ok in claimed_old_keys or not os_row.get("is_summarized"):
                    continue
                anchor_txt = os_row.get("anchor_norm_text") or ""
                if not anchor_txt:
                    continue
                base_len = max(len(anchor_txt), 1)
                if abs(len(unit.norm_text) - len(anchor_txt)) / base_len > MINOR_EDIT_LEN_DELTA_MAX:
                    continue
                sim = _text_similarity(anchor_txt, unit.norm_text)
                if sim > best_sim:
                    best_sim = sim
                    candidate_key = ok
                    candidate_sec = os_row
                    is_fuzzy_move = True

        if candidate_sec is not None and candidate_key is not None:
            anchor_txt = candidate_sec["anchor_norm_text"]
            base_len = max(len(anchor_txt), 1)
            len_ok = (abs(len(unit.norm_text) - len(anchor_txt)) / base_len) <= MINOR_EDIT_LEN_DELTA_MAX
            sim_ok = len_ok and (_text_similarity(anchor_txt, unit.norm_text) >= MINOR_EDIT_SIMILARITY_MIN)

            if sim_ok:
                vetoed, _ = has_redline_change(anchor_txt, unit.norm_text)
                if vetoed:
                    # Claim the old key so it isn't double-counted as a deleted section, then force re-summarize!
                    claimed_old_keys.add(candidate_key)
                    local_stats["sections_redline_vetoed"] += 1
                    dirty_units.append(unit)
                    continue

                # Passed both similarity & red-line guard -> reuse cached summary & keep anchor pinned!
                claimed_old_keys.add(candidate_key)
                if is_fuzzy_move:
                    local_stats["sections_reused_fuzzy_move"] += 1
                else:
                    local_stats["sections_reused_minor"] += 1
                section_records[unit.section_key] = {
                    "section_key": unit.section_key,
                    "heading_path": unit.heading_path,
                    "level": unit.level,
                    "anchor_norm_sha": candidate_sec["anchor_norm_sha"],
                    "anchor_norm_text": anchor_txt,
                    "char_count": unit.char_count,
                    "is_summarized": True,
                    "summary": candidate_sec["summary"],
                }
                continue

            if not is_fuzzy_move:
                # Same-path section underwent a major rewrite; mark old key claimed (replaced, not deleted)
                claimed_old_keys.add(candidate_key)

        dirty_units.append(unit)

    if dirty_units:
        if dry_run:
            generated_map = {u.section_key: "[dry-run summary]" for u in dirty_units}
        else:
            generated_map = sec_sum_fn(tree.title, dirty_units)
        local_stats["sections_summarized"] += len(dirty_units)
        for u in dirty_units:
            section_records[u.section_key] = {
                "section_key": u.section_key,
                "heading_path": u.heading_path,
                "level": u.level,
                "anchor_norm_sha": u.norm_sha256,
                "anchor_norm_text": u.norm_text,
                "char_count": u.char_count,
                "is_summarized": True,
                "summary": generated_map.get(u.section_key) or _fallback_extractive_summary(u.raw_text),
            }

    # Only truly unclaimed old sections were deleted (renamed sections were already claimed above!)
    sections_deleted = bool(set(old_sections.keys()) - claimed_old_keys)
    structure_changed = existing_doc is not None and existing_doc.get("structure_sig") != tree.structure_sig

    # Strict L2 -> L1 cascade: whenever L2 updated (or structure/inline substantively changed), always update L1!
    l2_updated = (
        bool(dirty_units)
        or sections_deleted
        or inline_substantive_changed
        or structure_changed
    )
    need_l1_refresh = (
        full
        or existing_doc is None
        or not existing_doc.get("doc_summary")
        or l2_updated
    )

    if need_l1_refresh:
        summary_lookup = {k: v["summary"] for k, v in section_records.items()}
        if dry_run:
            doc_summary = "[dry-run document summary]"
            embedding_blob = existing_doc.get("embedding_blob") if existing_doc else None
        else:
            doc_summary = doc_sum_fn(tree, summary_lookup)
            embed_input = build_l1_embed_input(
                title=tree.title,
                aliases=tree.aliases,
                tags=tree.tags,
                h2_titles=tree.h2_titles,
                doc_summary=doc_summary,
            )
            embedding_blob = pack_embedding(emb_fn(embed_input))
        local_stats["l1_summaries_generated"] += 1
        local_stats["l1_embeddings_generated"] += 1
    else:
        doc_summary = str(existing_doc["doc_summary"])
        embedding_blob = existing_doc.get("embedding_blob")

    bm25_profile = build_bm25_profile(
        doc_path=rel_path,
        title=tree.title,
        aliases=tree.aliases,
        tags=tree.tags,
        h2_titles=tree.h2_titles,
        doc_summary=doc_summary,
    )

    ordered_sections = [section_records[u.section_key] for u in tree.fold_units]
    return {
        "rel_path": rel_path,
        "is_created": existing_doc is None,
        "l1_refreshed": need_l1_refresh,
        "local_stats": local_stats,
        "upsert_kwargs": {
            "doc_path": rel_path,
            "top_dir": tree.top_dir,
            "title": tree.title,
            "frontmatter": tree.frontmatter,
            "h2_titles": tree.h2_titles,
            "file_sha256": file_sha,
            "structure_sig": tree.structure_sig,
            "char_count": tree.char_count,
            "doc_summary": doc_summary,
            "embedding_blob": embedding_blob,
            "bm25_profile": bm25_profile,
            "sections": ordered_sections,
        },
    }


def index_vault(
    vault_root: Path | str,
    *,
    paths: list[str] | None = None,
    full: bool = False,
    dry_run: bool = False,
    workers: int = DEFAULT_INDEX_WORKERS,
    section_summarizer: Callable[[str, list[FoldUnit]], dict[str, str]] | None = None,
    doc_summarizer: Callable[[ParsedDocumentTree, dict[str, str]], str] | None = None,
    embed_fn: Callable[[str], list[float]] | None = None,
) -> dict[str, Any]:
    """Parallel per-document incremental indexer (`L3 -> smart L2 -> L1`), persisted strictly in SQLite."""
    vault = Path(vault_root).resolve()
    store = IndexStore(vault)

    sec_sum_fn = section_summarizer or default_batch_section_summarizer
    doc_sum_fn = doc_summarizer or default_doc_summarizer
    emb_fn = embed_fn or embed_text

    deleted_paths: list[str] = []
    if paths:
        targets: list[tuple[Path, str]] = []
        for raw_p in paths:
            abs_p, rel_p = resolve_vault_doc_path(vault, raw_p)
            if not is_indexable_doc_rel_path(rel_p):
                continue
            if abs_p.is_file():
                targets.append((abs_p, rel_p))
            else:
                if store.get_doc(rel_p) is not None:
                    deleted_paths.append(rel_p)
    else:
        targets = iter_indexable_docs(vault)
        on_disk_set = {rel_p for _, rel_p in targets}
        indexed_set = {d["doc_path"] for d in store.list_docs()}
        deleted_paths = sorted(indexed_set - on_disk_set)

    if not dry_run and deleted_paths:
        store.delete_docs(deleted_paths)

    skipped_docs: list[str] = []
    work_items: list[dict[str, Any]] = []

    # Step 1 (Filter): Fast whole-file SHA-256 short-circuit & snapshot previous SQLite state
    for abs_path, rel_path in targets:
        raw_text = abs_path.read_text(encoding="utf-8")
        normalized_raw = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        file_sha = sha256_text(normalized_raw)
        existing_doc = store.get_doc(rel_path)

        if not full and existing_doc is not None and existing_doc["file_sha256"] == file_sha:
            skipped_docs.append(rel_path)
            continue

        old_sections = (
            {}
            if (full or existing_doc is None)
            else store.get_section_summaries(rel_path)
        )
        work_items.append(
            {
                "rel_path": rel_path,
                "normalized_raw": normalized_raw,
                "file_sha": file_sha,
                "existing_doc": existing_doc,
                "old_sections": old_sections,
            }
        )

    # Step 2 (Map): Execute independent per-document L3 -> L2 -> L1 pipelines in parallel
    max_w = max(1, min(int(workers or 1), len(work_items))) if work_items else 1
    if len(work_items) <= 1 or max_w == 1:
        processed_results = [
            _process_single_document(
                **item,
                full=full,
                dry_run=dry_run,
                sec_sum_fn=sec_sum_fn,
                doc_sum_fn=doc_sum_fn,
                emb_fn=emb_fn,
            )
            for item in work_items
        ]
    else:
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            processed_results = list(
                pool.map(
                    lambda item: _process_single_document(
                        **item,
                        full=full,
                        dry_run=dry_run,
                        sec_sum_fn=sec_sum_fn,
                        doc_sum_fn=doc_sum_fn,
                        emb_fn=emb_fn,
                    ),
                    work_items,
                )
            )

    # Step 3 (Reduce): Deterministic single-writer SQLite persistence & stats aggregation
    created_docs: list[str] = []
    updated_docs: list[str] = []
    l1_refreshed_docs: list[str] = []
    l1_reused_docs: list[str] = []
    stats = {
        "sections_summarized": 0,
        "sections_reused_exact": 0,
        "sections_reused_minor": 0,
        "sections_reused_fuzzy_move": 0,
        "sections_redline_vetoed": 0,
        "sections_inline_short": 0,
        "l1_summaries_generated": 0,
        "l1_embeddings_generated": 0,
    }

    for res in processed_results:
        rel_p = res["rel_path"]
        if res["is_created"]:
            created_docs.append(rel_p)
        else:
            updated_docs.append(rel_p)

        if res["l1_refreshed"]:
            l1_refreshed_docs.append(rel_p)
        else:
            l1_reused_docs.append(rel_p)

        for k, v in res["local_stats"].items():
            stats[k] += v

        if not dry_run:
            store.upsert_doc_and_sections(**res["upsert_kwargs"])

    return {
        "vault_root": str(vault),
        "db_path": str(store.db_path),
        "dry_run": dry_run,
        "full": full,
        "workers": max_w if work_items else 0,
        "created": created_docs,
        "updated": updated_docs,
        "deleted": deleted_paths,
        "skipped": skipped_docs,
        "l1_refreshed": l1_refreshed_docs,
        "l1_reused": l1_reused_docs,
        "stats": stats,
    }


# ---------- L2 Outline View ----------


def _resolve_unit_display_text(
    unit: FoldUnit,
    cached_sections: dict[str, dict[str, Any]],
    cached_by_sha: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Return `(mode, display_text)` where mode is `'inline' | 'summary' | 'unindexed_preview'`."""
    if not unit.needs_summary:
        return "inline", unit.raw_text

    sec = cached_sections.get(unit.section_key) or cached_by_sha.get(unit.norm_sha256)
    if sec and sec.get("summary"):
        return "summary", str(sec["summary"])

    return "unindexed_preview", _fallback_extractive_summary(unit.raw_text, max_chars=200)


def build_document_outline(
    vault_root: Path | str,
    path: str,
    *,
    auto_index: bool = False,
) -> dict[str, Any]:
    """Render Level-2 progressive disclosure view: full heading structure + H3/long-H2 summaries."""
    vault = Path(vault_root).resolve()
    target, rel_path = resolve_vault_doc_path(vault, path)
    if not target.is_file():
        raise FileNotFoundError(f"Document not found: {rel_path}")

    if auto_index and is_indexable_doc_rel_path(rel_path):
        index_vault(vault, paths=[rel_path])

    raw_text = target.read_text(encoding="utf-8")
    tree = parse_document_tree(rel_path, raw_text)
    store = IndexStore(vault)
    doc_row = store.get_doc(rel_path)
    cached_sections = store.get_section_summaries(rel_path)
    cached_by_sha = {
        s["anchor_norm_sha"]: s
        for s in cached_sections.values()
        if s.get("is_summarized") and s.get("summary")
    }

    md_lines: list[str] = [
        f"# {tree.title} [path: {rel_path} | L1-L{tree.total_lines} | {tree.char_count} chars]",
        "",
    ]
    if doc_row and doc_row.get("doc_summary"):
        md_lines.append(f"> **[全文摘要]** {doc_row['doc_summary']}")
        md_lines.append("")

    sections_out: list[dict[str, Any]] = []

    if tree.lead_unit is not None:
        mode, disp = _resolve_unit_display_text(tree.lead_unit, cached_sections, cached_by_sha)
        if mode == "inline":
            md_lines.append(disp)
        elif mode == "summary":
            md_lines.append(
                f"> **[导语摘要 | L{tree.lead_unit.start_line}-L{tree.lead_unit.end_line} | {tree.lead_unit.char_count} chars]** {disp}"
            )
        else:
            md_lines.append(
                f"> **[导语预览 (未建摘要索引) | L{tree.lead_unit.start_line}-L{tree.lead_unit.end_line}]** {disp}"
            )
        md_lines.append("")

    for block in tree.h2_blocks:
        if block.heading is not None:
            h2 = block.heading
            prefix_hashes = "#" * h2.level
            md_lines.append(
                f'{prefix_hashes} {h2.title} [section: "{h2.heading_path}" | L{h2.start_line}-L{h2.end_line} | {len(h2.subtree_text)} chars]'
            )
            h2_entry: dict[str, Any] = {
                "level": h2.level,
                "title": h2.title,
                "section": h2.heading_path,
                "start_line": h2.start_line,
                "end_line": h2.end_line,
                "char_count": len(h2.subtree_text),
                "children": [],
            }
            if block.direct_unit is not None:
                mode, disp = _resolve_unit_display_text(block.direct_unit, cached_sections, cached_by_sha)
                h2_entry["direct_mode"] = mode
                h2_entry["direct_text"] = disp
                if mode == "inline":
                    md_lines.append(disp)
                elif mode == "summary":
                    md_lines.append(f"> [摘要] {disp}")
                else:
                    md_lines.append(f"> [预览·未索引] {disp}")
                md_lines.append("")
            else:
                md_lines.append("")
        else:
            h2_entry = {
                "level": 2,
                "title": "",
                "section": "",
                "start_line": 1,
                "end_line": tree.total_lines,
                "char_count": tree.char_count,
                "children": [],
            }

        for h3_node, h3_unit in block.h3_units:
            mode, disp = _resolve_unit_display_text(h3_unit, cached_sections, cached_by_sha)
            md_lines.append(
                f'### {h3_node.title} [section: "{h3_node.heading_path}" | L{h3_node.start_line}-L{h3_node.end_line} | {h3_unit.char_count} chars]'
            )
            if h3_unit.subheadings:
                md_lines.append(f"> *(含子节: {', '.join(h3_unit.subheadings)})*")
            if mode == "inline":
                if disp:
                    md_lines.append(disp)
            elif mode == "summary":
                md_lines.append(f"> [摘要] {disp}")
            else:
                md_lines.append(f"> [预览·未索引] {disp}")
            md_lines.append("")

            h2_entry["children"].append(
                {
                    "level": h3_node.level,
                    "title": h3_node.title,
                    "section": h3_node.heading_path,
                    "start_line": h3_node.start_line,
                    "end_line": h3_node.end_line,
                    "char_count": h3_unit.char_count,
                    "subheadings": h3_unit.subheadings,
                    "mode": mode,
                    "text": disp,
                }
            )

        sections_out.append(h2_entry)

    return {
        "path": rel_path,
        "title": tree.title,
        "frontmatter": tree.frontmatter,
        "indexed": doc_row is not None,
        "doc_summary": doc_row.get("doc_summary") if doc_row else None,
        "total_lines": tree.total_lines,
        "char_count": tree.char_count,
        "sections": sections_out,
        "outline_markdown": "\n".join(md_lines).rstrip() + "\n",
    }


# ---------- L3 Raw Document / Section / Line Reader ----------


def _parse_line_range(spec: str, total_lines: int) -> tuple[int, int]:
    m = re.fullmatch(r"[ \t]*L?(\d+)(?:[ \t]*-[ \t]*L?(\d+))?[ \t]*", spec, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"Invalid --lines format {spec!r}; expected 'START-END' (e.g. '42-108')")
    start = max(1, int(m.group(1)))
    end = int(m.group(2)) if m.group(2) is not None else start
    if end < start:
        raise ValueError(f"Invalid --lines range {spec!r}: end ({end}) < start ({start})")
    start = min(start, max(1, total_lines))
    end = min(end, max(1, total_lines))
    return start, end


def read_document(
    vault_root: Path | str,
    path: str,
    *,
    section: str | None = None,
    lines: str | None = None,
) -> dict[str, Any]:
    """Read Level-3 raw Markdown: full document, specific section path ('H2 > H3'), or 1-based line range."""
    target, rel_path = resolve_vault_doc_path(vault_root, path)
    if not target.is_file():
        raise FileNotFoundError(f"Document not found: {rel_path}")

    raw_text = target.read_text(encoding="utf-8")
    tree = parse_document_tree(rel_path, raw_text)
    available_sections = [
        n.heading_path
        for n in tree.headings
        if not (n.level == 1 and len(tree.headings) > 1 and n == tree.headings[0])
    ]

    if lines is not None:
        raw_lines = tree.raw_text.splitlines()
        start_ln, end_ln = _parse_line_range(lines, len(raw_lines))
        sliced = "\n".join(raw_lines[start_ln - 1 : end_ln])
        return {
            "path": rel_path,
            "title": tree.title,
            "frontmatter": tree.frontmatter,
            "section": None,
            "start_line": start_ln,
            "end_line": end_ln,
            "sections": available_sections,
            "content": sliced,
        }

    if section is not None:
        node = resolve_section_node(tree, section)
        return {
            "path": rel_path,
            "title": tree.title,
            "frontmatter": tree.frontmatter,
            "section": node.heading_path,
            "start_line": node.start_line,
            "end_line": node.end_line,
            "sections": available_sections,
            "content": node.subtree_text,
        }

    return {
        "path": rel_path,
        "title": tree.title,
        "frontmatter": tree.frontmatter,
        "section": None,
        "start_line": tree.body_start_line,
        "end_line": tree.total_lines,
        "sections": available_sections,
        "content": tree.body.strip(),
    }


__all__ = [
    "AmbiguousSectionError",
    "DEFAULT_INDEX_WORKERS",
    "MINOR_EDIT_LEN_DELTA_MAX",
    "MINOR_EDIT_SIMILARITY_MIN",
    "build_catalog_view",
    "build_document_outline",
    "default_batch_section_summarizer",
    "default_doc_summarizer",
    "index_vault",
    "is_minor_text_edit",
    "iter_indexable_docs",
    "read_document",
    "render_catalog_markdown",
]
