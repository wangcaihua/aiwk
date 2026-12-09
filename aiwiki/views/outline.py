"""L2 document outline renderer combining parsed structure with SQLite summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aiwiki.fs_utils import is_indexable_doc_rel_path, resolve_vault_doc_path, sha256_text
from aiwiki.parsing import (
    FoldUnit,
    HeadingNode,
    OutlineBlock,
    ParsedDocumentTree,
    normalize_crlf,
    parse_document_tree,
)
from aiwiki.settings import Settings
from aiwiki.storage import IndexStore, SectionRecord


def _resolve_unit_display_text(
    unit: FoldUnit,
    cached_sections: dict[str, SectionRecord],
    cached_by_sha: dict[str, SectionRecord],
) -> tuple[str, str]:
    """Return `(mode, display_text)` where mode is `'inline' | 'summary' | 'unindexed_preview'`."""
    if not unit.needs_summary:
        return "inline", unit.raw_text
    sec = cached_sections.get(unit.section_key) or cached_by_sha.get(unit.norm_sha256)
    if sec is not None and sec.summary:
        return "summary", sec.summary
    from aiwiki.indexing.summarizers import fallback_extractive_summary

    return "unindexed_preview", fallback_extractive_summary(unit.raw_text, max_chars=200)


def _render_lead_lines(
    lead_unit: FoldUnit,
    cached_sections: dict[str, SectionRecord],
    cached_by_sha: dict[str, SectionRecord],
) -> list[str]:
    mode, disp = _resolve_unit_display_text(lead_unit, cached_sections, cached_by_sha)
    if mode == "inline":
        line = disp
    elif mode == "summary":
        line = (
            f"> **[导语摘要 | L{lead_unit.start_line}-L{lead_unit.end_line} | "
            f"{lead_unit.char_count} chars]** {disp}"
        )
    else:
        line = (
            f"> **[导语预览 (未建摘要索引) | L{lead_unit.start_line}-L{lead_unit.end_line}]** {disp}"
        )
    return [line, ""]


def _render_h3_unit(
    h3_node: HeadingNode,
    h3_unit: FoldUnit,
    cached_sections: dict[str, SectionRecord],
    cached_by_sha: dict[str, SectionRecord],
) -> tuple[list[str], dict[str, Any]]:
    mode, disp = _resolve_unit_display_text(h3_unit, cached_sections, cached_by_sha)
    lines = [
        f'### {h3_node.title} [section: "{h3_node.heading_path}" | '
        f"L{h3_node.start_line}-L{h3_node.end_line} | {h3_unit.char_count} chars]"
    ]
    if h3_unit.subheadings:
        lines.append(f"> *(含子节: {', '.join(h3_unit.subheadings)})*")
    if mode == "inline":
        if disp:
            lines.append(disp)
    elif mode == "summary":
        lines.append(f"> [摘要] {disp}")
    else:
        lines.append(f"> [预览·未索引] {disp}")
    lines.append("")

    entry = {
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
    return lines, entry


def _render_h2_block(
    block: OutlineBlock,
    tree: ParsedDocumentTree,
    cached_sections: dict[str, SectionRecord],
    cached_by_sha: dict[str, SectionRecord],
) -> tuple[list[str], dict[str, Any]]:
    lines: list[str] = []
    if block.heading is not None:
        h2 = block.heading
        lines.append(
            f'{"#" * h2.level} {h2.title} [section: "{h2.heading_path}" | '
            f"L{h2.start_line}-L{h2.end_line} | {len(h2.subtree_text)} chars]"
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
            mode, disp = _resolve_unit_display_text(
                block.direct_unit, cached_sections, cached_by_sha
            )
            h2_entry["direct_mode"] = mode
            h2_entry["direct_text"] = disp
            if mode == "inline":
                lines.append(disp)
            elif mode == "summary":
                lines.append(f"> [摘要] {disp}")
            else:
                lines.append(f"> [预览·未索引] {disp}")
        lines.append("")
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
        h3_lines, h3_entry = _render_h3_unit(h3_node, h3_unit, cached_sections, cached_by_sha)
        lines.extend(h3_lines)
        h2_entry["children"].append(h3_entry)

    return lines, h2_entry


def build_document_outline(
    vault_root: Path | str,
    path: str,
    *,
    auto_index: bool = False,
) -> dict[str, Any]:
    """Render Level-2 progressive disclosure view: heading structure + cached summaries."""
    vault = Path(vault_root).resolve()
    target, rel_path = resolve_vault_doc_path(vault, path)
    if not target.is_file():
        raise FileNotFoundError(f"Document not found: {rel_path}")

    if auto_index and is_indexable_doc_rel_path(rel_path):
        from aiwiki.indexing.pipeline import index_vault

        index_vault(vault, paths=[rel_path])

    idx_cfg = Settings.load(vault).indexing
    raw_text = target.read_text(encoding="utf-8")
    current_sha = sha256_text(normalize_crlf(raw_text))
    tree = parse_document_tree(
        rel_path,
        raw_text,
        min_h3_summary_chars=idx_cfg.min_h3_summary_chars,
        min_direct_summary_chars=idx_cfg.min_direct_summary_chars,
    )
    with IndexStore(vault, create_if_missing=False) as store:
        doc_row = store.get_doc(rel_path)
        cached_sections = store.get_section_summaries(rel_path)

    is_stale = doc_row is not None and doc_row.file_sha256 != current_sha
    cached_by_sha = {
        s.anchor_norm_sha: s
        for s in cached_sections.values()
        if s.is_summarized and s.summary
    }
    md_lines: list[str] = [
        f"# {tree.title} [path: {rel_path} | L1-L{tree.total_lines} | {tree.char_count} chars]",
        "",
    ]
    if is_stale:
        md_lines.extend(
            [
                f"> **[索引已过期]** 原文已变更，以下摘要可能滞后，建议运行 `aiwiki index -p {rel_path}`。",
                "",
            ]
        )
    if doc_row is not None and doc_row.doc_summary:
        md_lines.extend([f"> **[全文摘要]** {doc_row.doc_summary}", ""])
    if tree.lead_unit is not None:
        md_lines.extend(_render_lead_lines(tree.lead_unit, cached_sections, cached_by_sha))

    sections_out: list[dict[str, Any]] = []
    for block in tree.h2_blocks:
        block_lines, h2_entry = _render_h2_block(block, tree, cached_sections, cached_by_sha)
        md_lines.extend(block_lines)
        sections_out.append(h2_entry)

    return {
        "path": rel_path,
        "title": tree.title,
        "frontmatter": tree.frontmatter,
        "indexed": doc_row is not None,
        "stale": is_stale,
        "doc_summary": doc_row.doc_summary if doc_row is not None else None,
        "total_lines": tree.total_lines,
        "char_count": tree.char_count,
        "sections": sections_out,
        "outline_markdown": "\n".join(md_lines).rstrip() + "\n",
    }
