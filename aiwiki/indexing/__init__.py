"""Incremental L3 -> L2 -> L1 indexing engine, anti-churn matching, and summarizers."""

from __future__ import annotations

from aiwiki.indexing.antichurn import (
    IndexStats,
    SectionMatcher,
    check_similarity_threshold,
    is_minor_text_edit,
    text_similarity,
)
from aiwiki.indexing.pipeline import (
    DocWorkResult,
    index_vault,
    process_single_document,
)
from aiwiki.indexing.summarizers import (
    clean_one_line_summary,
    default_batch_section_summarizer,
    default_doc_summarizer,
    fallback_extractive_summary,
    get_summary_signature,
)

__all__ = [
    "DocWorkResult",
    "IndexStats",
    "SectionMatcher",
    "check_similarity_threshold",
    "clean_one_line_summary",
    "default_batch_section_summarizer",
    "default_doc_summarizer",
    "fallback_extractive_summary",
    "get_summary_signature",
    "index_vault",
    "is_minor_text_edit",
    "process_single_document",
    "text_similarity",
]
