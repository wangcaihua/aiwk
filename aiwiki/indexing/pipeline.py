"""Parallel per-document incremental L3 -> L2 -> L1 indexing pipeline orchestrator."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
import threading
from typing import Any, Callable

from aiwiki.fs_utils import file_lock
from aiwiki.indexing.antichurn import IndexStats
from aiwiki.indexing.commit import (
    commit_computed_batch,
    commit_phase3,
    render_index_output,
    save_staged_sections_batch,
)
from aiwiki.indexing.discovery import discover_targets, prepare_work_items
from aiwiki.indexing.doc_processor import process_single_document
from aiwiki.indexing.healing import compute_auto_heal_updates
from aiwiki.indexing.models import (
    DocWorkResult,
    IndexRunContext,
    WorkItem,
    empty_reconciled_payload,
)
from aiwiki.indexing.moves import match_moved_docs
from aiwiki.indexing.reconcile import reconcile_vault_index
from aiwiki.indexing.runner import merge_staged_l2_snapshot, run_work_items
from aiwiki.indexing.summarizers import (
    default_batch_section_summarizer,
    default_doc_summarizer,
    get_summary_signature,
)
from aiwiki.parsing import FoldUnit, ParsedDocumentTree
from aiwiki.settings import Settings
from aiwiki.storage import INDEX_DB_REL_PATH, DocRecord, IndexStore, SectionRecord

_WorkItem = WorkItem
_discover_targets = discover_targets
_prepare_work_items = prepare_work_items

__all__ = [
    "DocWorkResult",
    "embed_text",
    "embed_texts",
    "index_vault",
    "process_single_document",
    "render_index_output",
]


def embed_text(*args: Any, **kwargs: Any) -> list[float]:
    """Lazily delegate embed_text to avoid importing providers/openai at module load."""
    from aiwiki.providers.embeddings import embed_text as _embed_text

    return _embed_text(*args, **kwargs)


def embed_texts(*args: Any, **kwargs: Any) -> list[list[float]]:
    """Lazily delegate embed_texts to avoid importing providers/openai at module load."""
    from aiwiki.providers.embeddings import embed_texts as _embed_texts

    return _embed_texts(*args, **kwargs)


@dataclass
class _Phase1:
    """Snapshot read under a brief lock before the lock-free compute phase."""

    ctx: IndexRunContext
    meta: dict[str, str]
    existing_docs: dict[str, DocRecord]
    work_items: list[WorkItem]
    skipped_docs: list[str]
    dirty_failed: list[dict[str, str]]
    phase1_shas: dict[str, str]
    unclaimed_deleted: list[str]
    old_secs: dict[str, dict[str, SectionRecord]]
    skipped_secs: dict[str, dict[str, SectionRecord]]
    staged_secs: dict[str, dict[str, SectionRecord]]


@dataclass
class _Phase2:
    """Outputs of lock-free Phase 2 compute and any periodic checkpoint commits."""

    ctx: IndexRunContext
    computed: list[tuple[WorkItem, DocWorkResult]]
    pending_commit: list[tuple[WorkItem, DocWorkResult]]
    heal: tuple[Any, Any, list[dict[str, str]]]
    max_w: int
    heal_w: int
    buckets: dict[str, list[str]]
    stats: IndexStats
    moved_entries: list[dict[str, str]]
    stale_warnings: list[str]
    stale_paths: set[str]
    staged_on_failure: dict[str, list[SectionRecord]]


@dataclass
class _Outcome:
    """Everything `index_vault` reports after Phase 3/4."""

    buckets: dict[str, list[str]]
    stats: IndexStats
    deleted: list[str]
    moved: list[dict[str, str]]
    reembedded: list[str]
    warnings: list[str]
    failed: list[dict[str, str]]
    reconciled: dict[str, Any]


def _build_context(
    vault: Path,
    cfg: Settings,
    section_summarizer: Callable[[str, list[FoldUnit]], dict[str, str]] | None,
    doc_summarizer: Callable[[ParsedDocumentTree, dict[str, str]], str] | None,
    embed_fn: Callable[[str], list[float]] | None,
    dry_run: bool,
) -> IndexRunContext:
    from aiwiki.providers.embeddings import get_embedding_signature

    use_default_llm = section_summarizer is None and doc_summarizer is None
    use_default_embed = embed_fn is None
    sec_sum_fn = section_summarizer or (lambda t, u: default_batch_section_summarizer(t, u, settings=cfg))
    doc_sum_fn = doc_summarizer or (lambda tr, m: default_doc_summarizer(tr, m, settings=cfg))
    emb_fn = embed_fn or (lambda txt: embed_text(txt, settings=cfg))
    batch_emb_fn: Callable[[list[str]], list[list[float]]] = (
        (lambda txts: embed_texts(txts, settings=cfg))
        if use_default_embed
        else (lambda txts: [emb_fn(t) for t in txts])
    )
    sig_prov, sig_model, sig_dims = get_embedding_signature(cfg)
    req_dims = cfg.providers.embed_dims if cfg.providers.embed_dims > 0 else sig_dims
    return IndexRunContext(
        vault=vault, cfg=cfg, sec_sum_fn=sec_sum_fn, doc_sum_fn=doc_sum_fn,
        emb_fn=emb_fn, batch_emb_fn=batch_emb_fn,
        use_default_llm=use_default_llm, use_default_embed=use_default_embed,
        sig_prov=sig_prov, sig_model=sig_model, sig_dims=sig_dims,
        embed_sig=f"{sig_prov}:{sig_model}:{sig_dims}" if use_default_embed else "",
        expected_embed_bytes=4 * sig_dims if use_default_embed else None,
        summary_sig=get_summary_signature(cfg) if use_default_llm else "",
        dry_run=dry_run,
        requested_embed_dims=req_dims,
    )


def _phase1_snapshot(ctx: IndexRunContext, paths: list[str] | None, full: bool) -> _Phase1:
    """Phase 1: brief read & in-memory snapshot (no lock held during Phase 2 compute)."""
    vault = ctx.vault
    db_path = vault / INDEX_DB_REL_PATH
    read_lock = nullcontext() if (ctx.dry_run or not db_path.is_file()) else file_lock(vault / ".aiwiki" / "index.lock")
    with read_lock, IndexStore(vault, create_if_missing=False) as store:
        targets, deleted_paths = _discover_targets(vault, store, paths)
        existing_docs = store.get_docs_map([rel_p for _, rel_p in targets])
        meta = store.get_meta()
        ctx = replace(ctx, prev_meta_summary_sig=meta.get("summary_sig", ""))
        if (
            ctx.use_default_embed
            and meta.get("embed_provider") == ctx.sig_prov
            and meta.get("embed_model") == ctx.sig_model
            and meta.get("embed_requested_dims") == str(ctx.requested_embed_dims)
        ):
            try:
                eff_dims = int(meta.get("embed_dims", ""))
            except (TypeError, ValueError):
                eff_dims = 0
            if eff_dims > 0 and eff_dims != ctx.sig_dims:
                ctx = replace(
                    ctx,
                    sig_dims=eff_dims,
                    embed_sig=f"{ctx.sig_prov}:{ctx.sig_model}:{eff_dims}",
                    expected_embed_bytes=4 * eff_dims,
                )
        work_items, skipped_docs, dirty_failed, phase1_shas = _prepare_work_items(
            targets, existing_docs,
            full=full, use_default_llm=ctx.use_default_llm,
            prev_meta_summary_sig=ctx.prev_meta_summary_sig, summary_sig=ctx.summary_sig,
        )
        work_items, claimed_deleted = match_moved_docs(
            work_items, deleted_paths, store,
            idx_cfg=ctx.cfg.indexing, full=full, use_default_llm=ctx.use_default_llm,
            prev_meta_summary_sig=ctx.prev_meta_summary_sig, summary_sig=ctx.summary_sig,
        )
        lookup_paths = [
            it.existing_doc.doc_path for it in work_items
            if not it.force_full and it.existing_doc is not None
        ]
        old_secs = store.get_sections_for_docs(lookup_paths) if lookup_paths else {}
        need_skipped_secs = not ctx.dry_run and ctx.use_default_embed and skipped_docs
        skipped_secs = store.get_sections_for_docs(skipped_docs) if need_skipped_secs else {}
        staged_secs = (
            store.get_staged_sections([it.rel_path for it in work_items], summary_sig=ctx.summary_sig)
            if (work_items and not ctx.dry_run and not full)
            else {}
        )
    return _Phase1(
        ctx=ctx, meta=meta, existing_docs=existing_docs, work_items=work_items,
        skipped_docs=skipped_docs, dirty_failed=dirty_failed, phase1_shas=phase1_shas,
        unclaimed_deleted=[p for p in deleted_paths if p not in claimed_deleted],
        old_secs=old_secs, skipped_secs=skipped_secs, staged_secs=staged_secs,
    )


def _phase2_compute(
    p1: _Phase1,
    workers: int | None,
    on_progress: Callable[[str, int, int, str], None] | None,
) -> _Phase2:
    """Phase 2: lock-free parallel compute (LLM summarization & embeddings)."""
    ctx = p1.ctx
    eff_w = workers if workers is not None else ctx.cfg.indexing.default_workers
    max_w = max(1, min(int(eff_w or 1), len(p1.work_items))) if p1.work_items else 1
    if max_w > 1 and len(p1.work_items) > 1:
        p1.work_items.sort(key=lambda it: -len(it.normalized_raw))
    heal_w = max(1, int(eff_w or 1))

    buckets, stats = _new_buckets(p1.skipped_docs), IndexStats()
    pending_commit: list[tuple[WorkItem, DocWorkResult]] = []
    moved_entries: list[dict[str, str]] = []
    stale_warnings: list[str] = []
    stale_paths: set[str] = set()
    staged_on_failure: dict[str, list[SectionRecord]] = {}
    in_flight_l2: dict[str, list[SectionRecord]] = {}
    in_flight_lock = threading.Lock()
    ctx_lock = threading.Lock()
    live_ctx = ctx
    batch_size = max(1, ctx.cfg.indexing.commit_batch_size)

    def _effective_ctx() -> IndexRunContext:
        with ctx_lock:
            return live_ctx

    def _calibrate_dims(fresh_dims: int | None) -> None:
        nonlocal live_ctx
        if not ctx.use_default_embed or fresh_dims is None or fresh_dims <= 0:
            return
        with ctx_lock:
            if fresh_dims != live_ctx.sig_dims:
                live_ctx = replace(
                    live_ctx,
                    sig_dims=fresh_dims,
                    embed_sig=f"{live_ctx.sig_prov}:{live_ctx.sig_model}:{fresh_dims}",
                    expected_embed_bytes=4 * fresh_dims,
                )

    def _observe_blob(blob: bytes | None) -> None:
        if blob is not None and len(blob) >= 4 and len(blob) % 4 == 0:
            _calibrate_dims(len(blob) // 4)

    def _on_result(item: WorkItem, res: DocWorkResult) -> None:
        _calibrate_dims(res.fresh_embed_dims)
        if ctx.dry_run:
            return
        pending_commit.append((item, res))
        if len(pending_commit) >= batch_size:
            try:
                commit_computed_batch(
                    _effective_ctx(), pending_commit,
                    buckets=buckets, stats=stats,
                    moved_entries=moved_entries,
                    stale_warnings=stale_warnings,
                    stale_paths=stale_paths,
                )
            except Exception:
                pass
            else:
                pending_commit.clear()

    try:
        computed = run_work_items(
            live_ctx, p1.work_items, p1.old_secs,
            max_workers=max_w, failed=p1.dirty_failed, on_progress=on_progress,
            staged_secs=p1.staged_secs,
            on_result=_on_result,
            staged_on_failure=staged_on_failure if not ctx.dry_run else None,
            in_flight_l2=in_flight_l2 if not ctx.dry_run else None,
            in_flight_lock=in_flight_lock,
            effective_ctx_fn=_effective_ctx,
        )
    except BaseException:
        if not ctx.dry_run:
            staged_flush = merge_staged_l2_snapshot(in_flight_l2, in_flight_lock, staged_on_failure)
            if pending_commit:
                try:
                    commit_computed_batch(
                        _effective_ctx(), pending_commit,
                        buckets=buckets, stats=stats,
                        moved_entries=moved_entries,
                        stale_warnings=stale_warnings,
                        stale_paths=stale_paths,
                    )
                except Exception:
                    pass
                else:
                    pending_commit.clear()
            if staged_flush:
                try:
                    save_staged_sections_batch(_effective_ctx(), staged_flush)
                except Exception:
                    pass
        raise

    heal_ctx = _effective_ctx()
    heal: tuple[Any, Any, list[dict[str, str]]] = ([], [], [])
    if not ctx.dry_run and ctx.use_default_embed and p1.skipped_docs:
        heal = compute_auto_heal_updates(
            heal_ctx, skipped_docs=p1.skipped_docs, existing_docs=p1.existing_docs,
            skipped_secs=p1.skipped_secs, meta=p1.meta, max_w=heal_w,
        )
        for _, blob in heal[0]:
            _observe_blob(blob)
        for _, _, blob in heal[1]:
            _observe_blob(blob)

    return _Phase2(
        ctx=_effective_ctx(),
        computed=computed,
        pending_commit=pending_commit,
        heal=heal,
        max_w=max_w,
        heal_w=heal_w,
        buckets=buckets,
        stats=stats,
        moved_entries=moved_entries,
        stale_warnings=stale_warnings,
        stale_paths=stale_paths,
        staged_on_failure=staged_on_failure,
    )


def _new_buckets(skipped_docs: list[str]) -> dict[str, list[str]]:
    return {"created": [], "updated": [], "skipped": skipped_docs, "l1_refreshed": [], "l1_reused": []}


def _finalize_dry_run(
    p1: _Phase1,
    computed: list[tuple[WorkItem, DocWorkResult]],
    heal_failed: list[dict[str, str]],
) -> _Outcome:
    buckets, stats = _new_buckets(p1.skipped_docs), IndexStats()
    moved: list[dict[str, str]] = []
    for _, res in computed:
        if res.status == "moved" and res.moved_from is not None:
            moved.append({"from": res.moved_from, "to": res.rel_path})
        else:
            buckets[res.status].append(res.rel_path)
        buckets["l1_refreshed" if res.l1_refreshed else "l1_reused"].append(res.rel_path)
        stats.add_inplace(res.stats)
    return _Outcome(
        buckets, stats, p1.unclaimed_deleted,
        sorted(moved, key=lambda m: (m["to"], m["from"])), [], [],
        sorted(p1.dirty_failed + heal_failed, key=lambda item: item["path"]),
        empty_reconciled_payload(),
    )


def _finalize_commit(
    p1: _Phase1,
    paths: list[str] | None,
    p2: _Phase2,
) -> _Outcome:
    """Phase 3 SQLite commit followed (for full-vault runs) by Phase 4 reconciliation."""
    ctx = p2.ctx
    heal_doc_updates, heal_sec_updates, heal_failed = p2.heal
    buckets, stats = p2.buckets, p2.stats
    if p2.staged_on_failure:
        save_staged_sections_batch(ctx, p2.staged_on_failure)
    deleted, moved, reembedded, warnings, stale_paths = commit_phase3(
        ctx, paths=paths, deleted_paths=p1.unclaimed_deleted, computed_results=p2.pending_commit,
        heal_doc_updates=heal_doc_updates, heal_sec_updates=heal_sec_updates,
        dirty_failed=p1.dirty_failed, heal_failed=heal_failed, buckets=buckets, stats=stats,
        prior_moved=p2.moved_entries, prior_stale_warnings=p2.stale_warnings,
        prior_stale_paths=p2.stale_paths,
        existing_docs=p1.existing_docs, skipped_secs=p1.skipped_secs,
    )
    prior_failed = p1.dirty_failed + heal_failed
    reconciled = empty_reconciled_payload()
    failed = sorted(prior_failed, key=lambda item: item["path"])
    if paths is None:
        summary, rec_failed = reconcile_vault_index(
            ctx, work_items=p1.work_items, phase1_shas=p1.phase1_shas,
            already_failed_paths={item["path"] for item in prior_failed if item.get("path")},
            stale_paths=stale_paths, stale_warnings=warnings, prior_failed=bool(prior_failed),
            max_workers=p2.heal_w, buckets=buckets, stats=stats,
        )
        deleted = sorted(set(deleted) | set(summary.deleted))
        moved = sorted(moved + summary.moved, key=lambda m: (m["to"], m["from"]))
        failed = sorted(prior_failed + rec_failed, key=lambda item: item["path"])
        reconciled = summary.to_dict()
    return _Outcome(buckets, stats, deleted, moved, reembedded, warnings, failed, reconciled)


def index_vault(
    vault_root: Path | str, *, paths: list[str] | None = None, full: bool = False,
    dry_run: bool = False, workers: int | None = None,
    section_summarizer: Callable[[str, list[FoldUnit]], dict[str, str]] | None = None,
    doc_summarizer: Callable[[ParsedDocumentTree, dict[str, str]], str] | None = None,
    embed_fn: Callable[[str], list[float]] | None = None, settings: Settings | None = None,
    on_progress: Callable[[str, int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Parallel per-document incremental indexer (L3 -> smart L2 -> L1) in SQLite."""
    vault = Path(vault_root).resolve()
    cfg = settings if settings is not None else Settings.load(vault)
    ctx = _build_context(vault, cfg, section_summarizer, doc_summarizer, embed_fn, dry_run)
    p1 = _phase1_snapshot(ctx, paths, full)
    p2 = _phase2_compute(p1, workers, on_progress)
    if dry_run:
        out = _finalize_dry_run(p1, p2.computed, p2.heal[2])
    else:
        out = _finalize_commit(p1, paths, p2)
    buckets = out.buckets
    return {
        "vault_root": str(vault), "db_path": str(vault / INDEX_DB_REL_PATH), "dry_run": dry_run,
        "full": full, "workers": p2.max_w if p1.work_items else 0,
        "created": sorted(buckets["created"]), "updated": sorted(buckets["updated"]),
        "moved": out.moved,
        "deleted": out.deleted, "skipped": sorted(buckets["skipped"]), "reembedded": out.reembedded,
        "reconciled": out.reconciled,
        "failed": out.failed,
        "warnings": out.warnings,
        "l1_refreshed": sorted(buckets["l1_refreshed"]),
        "l1_reused": sorted(buckets["l1_reused"]), "stats": out.stats.to_dict(),
    }
