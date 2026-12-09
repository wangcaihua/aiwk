"""Immutable data records for AIWiki SQLite L1/L2 storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SectionRecord:
    """Cached L2 summary and anti-churn anchor for a single document section."""

    section_key: str
    heading_path: str
    level: int
    anchor_norm_sha: str
    anchor_norm_text: str
    char_count: int
    is_summarized: bool
    summary: str
    updated_at: str = ""
    raw_text: str = ""
    embedding_blob: bytes | None = None


@dataclass(frozen=True)
class DocCatalogItem:
    """Lightweight L1 catalog projection excluding heavy embedding/BM25 blobs."""

    doc_path: str
    top_dir: str
    title: str
    frontmatter: dict[str, Any]
    h2_titles: list[str]
    char_count: int
    doc_summary: str
    updated_at: str = ""


@dataclass(frozen=True)
class DocRecord:
    """Full L1 document index record including embedding and BM25 profile."""

    doc_path: str
    top_dir: str
    title: str
    frontmatter: dict[str, Any]
    h2_titles: list[str]
    file_sha256: str
    structure_sig: str
    char_count: int
    doc_summary: str
    embedding_blob: bytes | None
    bm25_profile: dict[str, Any]
    updated_at: str = ""
    embed_sig: str = ""
    summary_sig: str = ""


__all__ = [
    "SectionRecord",
    "DocCatalogItem",
    "DocRecord",
]
