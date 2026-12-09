"""L1 search package (BM25, vector cosine scoring, and hybrid RRF fusion)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "build_bm25_profile": "aiwiki.search.bm25",
    "score_bm25": "aiwiki.search.bm25",
    "tokenize_for_bm25": "aiwiki.search.bm25",
    "render_search_table": "aiwiki.search.hybrid",
    "search_l1": "aiwiki.search.hybrid",
    "build_l1_embed_input": "aiwiki.search.vectors",
    "pack_embedding": "aiwiki.search.vectors",
    "score_cosine_batch": "aiwiki.search.vectors",
    "score_section_cosine_batch": "aiwiki.search.vectors",
    "unpack_embedding": "aiwiki.search.vectors",
}

__all__ = [
    "build_bm25_profile",
    "score_bm25",
    "tokenize_for_bm25",
    "build_l1_embed_input",
    "pack_embedding",
    "score_cosine_batch",
    "score_section_cosine_batch",
    "unpack_embedding",
    "render_search_table",
    "search_l1",
]


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(mod_name), name)
