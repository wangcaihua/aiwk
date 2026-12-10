"""Phase 1 target discovery and work-item preparation."""

from __future__ import annotations

from pathlib import Path

from aiwiki.fs_utils import (
    exact_case_doc_exists,
    is_indexable_doc_rel_path,
    iter_indexable_docs,
    resolve_vault_doc_path,
    sha256_text,
)
from aiwiki.indexing.models import WorkItem, is_doc_summary_stale
from aiwiki.parsing import normalize_crlf
from aiwiki.storage import DocRecord, IndexStore


def discover_targets(
    vault: Path, store: IndexStore, paths: list[str] | None
) -> tuple[list[tuple[Path, str]], list[str]]:
    """Discover indexable Markdown paths on disk and deleted paths in SQLite."""
    if paths:
        targets, deleted = [], []
        for raw_p in paths:
            abs_p, rel_p = resolve_vault_doc_path(vault, raw_p)
            if not is_indexable_doc_rel_path(rel_p):
                continue
            if exact_case_doc_exists(vault, rel_p):
                targets.append((abs_p, rel_p))
            elif store.get_doc(rel_p) is not None:
                deleted.append(rel_p)
        return targets, sorted(dict.fromkeys(deleted))

    targets = iter_indexable_docs(vault)
    on_disk = {rel_p for _, rel_p in targets}
    indexed = {item.doc_path for item in store.list_catalog_items()}
    return targets, sorted(indexed - on_disk)


def prepare_work_items(
    targets: list[tuple[Path, str]],
    existing_docs: dict[str, DocRecord],
    *,
    full: bool,
    use_default_llm: bool,
    prev_meta_summary_sig: str,
    summary_sig: str,
) -> tuple[list[WorkItem], list[str], list[dict[str, str]], dict[str, str]]:
    """Read target files, filter SHA-unchanged skips, and queue dirty/new `WorkItem`s."""
    work_items: list[WorkItem] = []
    skipped: list[str] = []
    failed: list[dict[str, str]] = []
    phase1_shas: dict[str, str] = {}
    for abs_path, rel_path in targets:
        existing_doc = existing_docs.get(rel_path)
        try:
            norm_raw = normalize_crlf(abs_path.read_text(encoding="utf-8"))
        except Exception as exc:
            failed.append({"path": rel_path, "error": str(exc)})
            continue
        file_sha = sha256_text(norm_raw)
        phase1_shas[rel_path] = file_sha
        doc_summary_stale = is_doc_summary_stale(
            existing_doc,
            use_default_llm=use_default_llm,
            prev_meta_summary_sig=prev_meta_summary_sig,
            summary_sig=summary_sig,
        )
        if not full and not doc_summary_stale and existing_doc is not None and existing_doc.file_sha256 == file_sha:
            skipped.append(rel_path)
            continue
        work_items.append(
            WorkItem(
                abs_path=abs_path,
                rel_path=rel_path,
                existing_doc=existing_doc,
                normalized_raw=norm_raw,
                file_sha=file_sha,
                force_full=full or doc_summary_stale,
            )
        )
    return work_items, skipped, failed, phase1_shas


def read_fresh_work_items(
    rel_paths: list[str],
    disk_map: dict[str, Path],
    failed: list[dict[str, str]],
) -> list[WorkItem]:
    """Read disk files into fresh (`existing_doc=None`) `WorkItem`s, recording read failures."""
    items: list[WorkItem] = []
    for rel_p in rel_paths:
        abs_p = disk_map[rel_p]
        try:
            norm_raw = normalize_crlf(abs_p.read_text(encoding="utf-8"))
        except Exception as exc:
            failed.append({"path": rel_p, "error": str(exc)})
            continue
        items.append(
            WorkItem(
                abs_path=abs_p,
                rel_path=rel_p,
                existing_doc=None,
                normalized_raw=norm_raw,
                file_sha=sha256_text(norm_raw),
                force_full=False,
            )
        )
    return items
