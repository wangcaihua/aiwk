"""Shared dataclasses, execution context, and pure helpers for the indexing pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, TypeVar

from aiwiki.fs_utils import exact_case_doc_exists, sha256_text
from aiwiki.indexing.antichurn import IndexStats
from aiwiki.parsing import FoldUnit, ParsedDocumentTree, normalize_crlf
from aiwiki.settings import Settings
from aiwiki.storage import DocRecord, SectionRecord

_T = TypeVar("_T")
_R = TypeVar("_R")


@dataclass
class DocWorkResult:
    """Output of processing a single Markdown document in the indexing pipeline."""

    rel_path: str
    status: Literal["skipped", "created", "updated", "moved"]
    l1_refreshed: bool
    stats: IndexStats
    doc: DocRecord | None
    sections: list[SectionRecord]
    moved_from: str | None = None
    fresh_embed_dims: int | None = None


@dataclass(frozen=True)
class WorkItem:
    """In-memory snapshot of a candidate document queued for indexing."""

    abs_path: Path
    rel_path: str
    existing_doc: DocRecord | None
    normalized_raw: str
    file_sha: str
    force_full: bool
    moved_from: str | None = None


@dataclass(frozen=True)
class IndexRunContext:
    """Resolved providers, model signatures, and runtime options for one `index_vault` call."""

    vault: Path
    cfg: Settings
    sec_sum_fn: Callable[[str, list[FoldUnit]], dict[str, str]]
    doc_sum_fn: Callable[[ParsedDocumentTree, dict[str, str]], str]
    emb_fn: Callable[[str], list[float]]
    batch_emb_fn: Callable[[list[str]], list[list[float]]]
    use_default_llm: bool
    use_default_embed: bool
    sig_prov: str
    sig_model: str
    sig_dims: int
    embed_sig: str
    expected_embed_bytes: int | None
    summary_sig: str
    prev_meta_summary_sig: str = ""
    dry_run: bool = False
    requested_embed_dims: int = 0


@dataclass
class ReconcileSummary:
    """Structured report of Phase 4 post-index vault reconciliation repairs."""

    deleted: list[str] = field(default_factory=list)
    created: list[str] = field(default_factory=list)
    moved: list[dict[str, str]] = field(default_factory=list)
    rebuilt: list[str] = field(default_factory=list)
    orphan_sections_purged: int = 0
    orphan_fts_purged: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize reconciliation counts and path lists for `index_vault` output."""
        return {
            "deleted": sorted(self.deleted),
            "created": sorted(self.created),
            "moved": sorted(self.moved, key=lambda m: (m["to"], m["from"])),
            "rebuilt": sorted(self.rebuilt),
            "orphan_sections_purged": self.orphan_sections_purged,
            "orphan_fts_purged": self.orphan_fts_purged,
        }


def empty_reconciled_payload() -> dict[str, Any]:
    """Return an empty `reconciled` summary payload (e.g. for dry-run)."""
    return ReconcileSummary().to_dict()


def map_isolated(
    items: list[_T],
    key_fn: Callable[[_T], str],
    work_fn: Callable[[_T], _R],
    max_w: int,
    on_ok: Callable[[_R], None],
    failed: list[dict[str, str]],
    *,
    on_progress: Callable[[str, int, int, str], None] | None = None,
) -> None:
    """Execute `work_fn` across `items` sequentially or in parallel with per-item error isolation."""
    total = len(items)
    done = 0

    def _record(key: str, get_val: Callable[[], _R]) -> None:
        nonlocal done
        counted = False
        try:
            on_ok(get_val())
            done += 1
            counted = True
            if on_progress is not None:
                on_progress(key, done, total, "ok")
        except Exception as exc:
            failed.append({"path": key, "error": str(exc)})
            if not counted:
                done += 1
            if on_progress is not None:
                try:
                    on_progress(key, done, total, "failed")
                except Exception:
                    pass

    if len(items) <= 1 or max_w <= 1:
        for item in items:
            _record(key_fn(item), lambda it=item: work_fn(it))
        return

    pool = ThreadPoolExecutor(max_workers=min(max_w, len(items)))
    cancelled = False
    try:
        fut_map = {pool.submit(work_fn, item): key_fn(item) for item in items}
        for fut in as_completed(fut_map):
            _record(fut_map[fut], fut.result)
    except BaseException:
        cancelled = True
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if not cancelled:
            pool.shutdown(wait=True)


def read_live_doc_sha(
    vault: Path,
    abs_path: Path,
    rel_path: str,
    *,
    dir_cache: dict[Path, dict[str, str]] | None = None,
) -> str | None:
    """Return current CRLF-normalized SHA-256 on disk if `rel_path` exists with exact case."""
    exists = (
        exact_case_doc_exists(vault, rel_path, dir_cache=dir_cache)
        if dir_cache is not None
        else exact_case_doc_exists(vault, rel_path)
    )
    if not exists:
        return None
    try:
        return sha256_text(normalize_crlf(abs_path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError):
        return None


def is_doc_summary_stale(
    existing_doc: DocRecord | None,
    *,
    use_default_llm: bool,
    prev_meta_summary_sig: str,
    summary_sig: str,
) -> bool:
    """Return True if `existing_doc` needs re-summarization due to LLM/prompt signature drift."""
    return (
        use_default_llm
        and existing_doc is not None
        and (
            (bool(prev_meta_summary_sig) and prev_meta_summary_sig != summary_sig and not existing_doc.summary_sig)
            or (bool(existing_doc.summary_sig) and existing_doc.summary_sig != summary_sig)
        )
    )


def build_section_embed_input(sec: SectionRecord) -> str:
    """Compose the concise L2 text payload sent to the section embedding model."""
    body = sec.summary if sec.is_summarized else sec.raw_text
    snippet = (sec.raw_text or "")[:1200]
    if sec.is_summarized and snippet and snippet != body:
        return f"{sec.heading_path}\n{body}\n{snippet}"
    return f"{sec.heading_path}\n{body}"
