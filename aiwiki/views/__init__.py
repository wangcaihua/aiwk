"""Three-level progressive disclosure viewers (L1 catalog, L2 outline, L3 reader)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "build_catalog_view": "aiwiki.views.catalog",
    "render_catalog_markdown": "aiwiki.views.catalog",
    "render_catalog_table": "aiwiki.views.catalog",
    "build_document_outline": "aiwiki.views.outline",
    "read_document": "aiwiki.views.reader",
}

__all__ = [
    "build_catalog_view",
    "build_document_outline",
    "read_document",
    "render_catalog_markdown",
    "render_catalog_table",
]


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(mod_name), name)
