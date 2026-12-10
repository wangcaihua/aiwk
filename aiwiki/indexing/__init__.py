"""Incremental L3 -> L2 -> L1 indexing engine, anti-churn matching, and summarizers."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "IndexStats": "aiwiki.indexing.antichurn",
    "SectionMatcher": "aiwiki.indexing.antichurn",
    "check_similarity_threshold": "aiwiki.indexing.antichurn",
    "is_minor_text_edit": "aiwiki.indexing.antichurn",
    "text_similarity": "aiwiki.indexing.antichurn",
    "DocWorkResult": "aiwiki.indexing.models",
    "index_vault": "aiwiki.indexing.pipeline",
    "process_single_document": "aiwiki.indexing.doc_processor",
    "render_index_output": "aiwiki.indexing.commit",
    "clean_one_line_summary": "aiwiki.indexing.summarizers",
    "default_batch_section_summarizer": "aiwiki.indexing.summarizers",
    "default_doc_summarizer": "aiwiki.indexing.summarizers",
    "fallback_extractive_summary": "aiwiki.indexing.summarizers",
    "get_summary_signature": "aiwiki.indexing.summarizers",
}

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
    "render_index_output",
    "text_similarity",
]


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(mod_name), name)
