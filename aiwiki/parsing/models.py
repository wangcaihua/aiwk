"""Data models for parsed Markdown structure and progressive-disclosure fold units."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
from typing import Any

from aiwiki.fs_utils import sha256_text
from aiwiki.parsing.links import ParsedLink, extract_links
from aiwiki.parsing.normalize import normalize_section_text


class FoldKind(str, Enum):
    """Granularity kind of a FoldUnit in an L2 document outline."""

    LEAD = "lead"
    H2_DIRECT = "h2_direct"
    H3_SUBTREE = "h3_subtree"


@dataclass
class HeadingNode:
    """A single ATX heading (H1..H6) outside fenced code blocks with 1-based line spans."""

    level: int
    title: str
    heading_path: str
    start_line: int
    end_line: int
    direct_end_line: int
    subtree_text: str
    body_text: str
    direct_body_text: str
    child_titles: list[str] = field(default_factory=list)


@dataclass
class FoldUnit:
    """A section unit in the L2 progressive-disclosure view."""

    section_key: str
    heading_path: str
    kind: FoldKind | str
    level: int
    title: str
    start_line: int
    end_line: int
    raw_text: str
    char_count: int
    needs_summary: bool
    subheadings: list[str] = field(default_factory=list)

    @cached_property
    def norm_text(self) -> str:
        """Lazily normalized L0 text for anti-churn edit comparison."""
        return normalize_section_text(self.raw_text)

    @cached_property
    def norm_sha256(self) -> str:
        """Lazily computed SHA-256 of `norm_text`."""
        return sha256_text(self.norm_text)


@dataclass
class OutlineBlock:
    """Structured H2 block (or synthetic orphan block) for L2 outline rendering."""

    heading: HeadingNode | None
    direct_unit: FoldUnit | None
    h3_units: list[tuple[HeadingNode, FoldUnit]] = field(default_factory=list)


@dataclass
class ParsedDocumentTree:
    """Complete parsed representation of a Markdown document."""

    path: str
    top_dir: str
    title: str
    aliases: list[str]
    tags: list[str]
    frontmatter: dict[str, Any]
    raw_text: str
    body: str
    body_start_line: int
    total_lines: int
    char_count: int
    structure_sig: str
    h2_titles: list[str]
    headings: list[HeadingNode]
    lead_unit: FoldUnit | None
    h2_blocks: list[OutlineBlock]
    fold_units: list[FoldUnit]

    @cached_property
    def file_sha256(self) -> str:
        """Lazily computed SHA-256 of normalized document text."""
        return sha256_text(self.raw_text)

    @cached_property
    def links(self) -> list[ParsedLink]:
        """Lazily extracted Markdown links, wikilinks, and attachments."""
        return extract_links(self.body)
