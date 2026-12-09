"""L3 raw document, section, and line-range reader."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from aiwiki.fs_utils import resolve_vault_doc_path
from aiwiki.parsing import parse_document_tree, resolve_section_node

_LINE_RANGE_RE = re.compile(
    r"[ \t]*L?(\d+)(?:[ \t]*-[ \t]*L?(\d+))?[ \t]*", flags=re.IGNORECASE
)


def _parse_line_range(spec: str, total_lines: int) -> tuple[int, int]:
    m = _LINE_RANGE_RE.fullmatch(spec)
    if not m:
        raise ValueError(
            f"Invalid --lines format {spec!r}; expected 'START-END' (e.g. '42-108')"
        )
    start = max(1, int(m.group(1)))
    end = int(m.group(2)) if m.group(2) is not None else start
    if end < start:
        raise ValueError(f"Invalid --lines range {spec!r}: end ({end}) < start ({start})")
    upper = max(1, total_lines)
    return min(start, upper), min(end, upper)


def read_document(
    vault_root: Path | str,
    path: str,
    *,
    section: str | None = None,
    lines: str | None = None,
) -> dict[str, Any]:
    """Read Level-3 raw Markdown: full body, specific section path, or 1-based line range."""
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
        return {
            "path": rel_path,
            "title": tree.title,
            "frontmatter": tree.frontmatter,
            "section": None,
            "start_line": start_ln,
            "end_line": end_ln,
            "sections": available_sections,
            "content": "\n".join(raw_lines[start_ln - 1 : end_ln]),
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
