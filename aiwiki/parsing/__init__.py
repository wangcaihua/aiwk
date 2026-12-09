"""Code-fence-aware Markdown parsing, normalization, red-line diffing, and tree extraction."""

from __future__ import annotations

from aiwiki.parsing.fences import (
    iter_lines_with_fence_state,
    split_fenced_blocks,
    strip_code_fences,
)
from aiwiki.parsing.frontmatter import (
    parse_str_list,
    render_frontmatter,
    replace_frontmatter,
    split_frontmatter,
    split_frontmatter_with_offset,
)
from aiwiki.parsing.links import ParsedLink, extract_links
from aiwiki.parsing.models import (
    FoldKind,
    FoldUnit,
    HeadingNode,
    OutlineBlock,
    ParsedDocumentTree,
)
from aiwiki.parsing.normalize import (
    compact_display_math,
    normalize_chunk_text,
    normalize_crlf,
    normalize_math,
    normalize_section_text,
)
from aiwiki.parsing.redline import extract_redline_signature, has_redline_change
from aiwiki.parsing.tree import (
    parse_document_tree,
    resolve_section_node,
    scan_headings,
)

__all__ = [
    "FoldKind",
    "FoldUnit",
    "HeadingNode",
    "OutlineBlock",
    "ParsedDocumentTree",
    "ParsedLink",
    "compact_display_math",
    "extract_links",
    "extract_redline_signature",
    "has_redline_change",
    "iter_lines_with_fence_state",
    "normalize_chunk_text",
    "normalize_crlf",
    "normalize_math",
    "normalize_section_text",
    "parse_document_tree",
    "parse_str_list",
    "render_frontmatter",
    "replace_frontmatter",
    "resolve_section_node",
    "scan_headings",
    "split_fenced_blocks",
    "split_frontmatter",
    "split_frontmatter_with_offset",
    "strip_code_fences",
]
