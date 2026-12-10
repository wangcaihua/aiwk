"""Phase 4 post-index vault reconciliation to keep SQLite aligned with Markdown on disk."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import threading

from aiwiki.fs_utils import file_lock, iter_indexable_docs, sha256_text
from aiwiki.indexing.antichurn import IndexStats
from aiwiki.indexing.commit import (
    _merge_buckets_and_stats,
    _new_tmp_buckets,
    commit_doc_result,
    commit_index_meta_if_clean,
    save_staged_sections_batch,
)
from aiwiki.indexing.discovery import read_fresh_work_items
from aiwiki.indexing.models import (
    DocWorkResult,
    IndexRunContext,
    ReconcileSummary,
    WorkItem,
    is_doc_summary_stale,
    read_live_doc_sha,
)
from aiwiki.indexing.moves import match_moved_docs
from aiwiki.indexing.runner import merge_staged_l2_snapshot, run_work_items
from aiwiki.parsing import normalize_crlf
from aiwiki.storage import DocRecord, IndexStore, SectionRecord


@dataclass
class _Phase4Scan:
    disk_map: dict[str, Path]
    extra_db_docs: list[str]
    missing_paths: list[str]
    sha_mismatch_paths: list[str]
    mismatch_docs: dict[str, DocRecord]
    rec_missing_items: list[WorkItem]
    rec_old_secs: dict[str, dict[str, SectionRecord]]
    read_missing_in_step4a: bool
    orphan_secs: int
    orphan_fts: int
    early_done: bool
    staged_secs: dict[str, dict[str, SectionRecord]]


def _detect_sha_mismatches(
    disk_map: dict[str, Path],
    disk_paths: set[str],
    db_shas: dict[str, str],
    db_paths: set[str],
    protected: set[str],
    phase1_shas: dict[str, str],
    *,
    rec_failed: list[dict[str, str]] | None = None,
) -> list[str]:
    """Compare DB SHAs against Phase 1 snapshots, re-reading disk only on divergence."""
    sha_mismatch_paths: list[str] = []
    for rel_p in sorted((disk_paths & db_paths) - protected):
        expected_sha = phase1_shas.get(rel_p)
        if expected_sha is not None and db_shas[rel_p] == expected_sha:
            continue
        try:
            live_sha = sha256_text(normalize_crlf(disk_map[rel_p].read_text(encoding="utf-8")))
        except UnicodeDecodeError as exc:
            if rec_failed is not None:
                rec_failed.append({"path": rel_p, "error": str(exc)})
            continue
        except OSError:
            continue
        if db_shas[rel_p] != live_sha:
            sha_mismatch_paths.append(rel_p)
    return sha_mismatch_paths


def _pair_missing_with_extra(
    ctx: IndexRunContext,
    store: IndexStore,
    missing_paths: list[str],
    extra_db_docs: list[str],
    disk_map: dict[str, Path],
    rec_failed: list[dict[str, str]],
) -> tuple[list[WorkItem], list[str], dict[str, dict[str, SectionRecord]]]:
    """Read missing files and bind those that are moves of `extra_db_docs` rows."""
    items = read_fresh_work_items(missing_paths, disk_map, rec_failed)
    if not items:
        return items, extra_db_docs, {}
    items, claimed = match_moved_docs(
        items, extra_db_docs, store,
        idx_cfg=ctx.cfg.indexing, full=False,
        use_default_llm=ctx.use_default_llm,
        prev_meta_summary_sig=ctx.prev_meta_summary_sig,
        summary_sig=ctx.summary_sig,
    )
    if not claimed:
        return items, extra_db_docs, {}
    remaining = [p for p in extra_db_docs if p not in claimed]
    lookup_paths = [
        it.existing_doc.doc_path for it in items
        if not it.force_full and it.existing_doc is not None
    ]
    old_secs = store.get_sections_for_docs(lookup_paths) if lookup_paths else {}
    return items, remaining, old_secs


def _scan_and_prune_phase4(
    ctx: IndexRunContext,
    *,
    work_items: list[WorkItem] | tuple[WorkItem, ...],
    phase1_shas: dict[str, str],
    protected: set[str],
    prior_failed: bool,
    stale_warnings: list[str],
    rec_failed: list[dict[str, str]],
) -> _Phase4Scan:
    preserved_moved_from = {
        it.moved_from for it in work_items
        if it.moved_from is not None and it.rel_path in protected
    }
    rec_missing_items: list[WorkItem] = []
    rec_old_secs: dict[str, dict[str, SectionRecord]] = {}
    read_missing_in_step4a = False

    with file_lock(ctx.vault / ".aiwiki" / "index.lock"), IndexStore(ctx.vault, create_if_missing=True) as store:
        disk_map = {rel_p: abs_p for abs_p, rel_p in iter_indexable_docs(ctx.vault)}
        disk_paths = set(disk_map)
        db_shas = store.list_doc_shas()
        db_paths = set(db_shas)
        extra_db_docs = sorted(db_paths - disk_paths - preserved_moved_from)
        missing_paths = sorted(disk_paths - db_paths - protected)

        if missing_paths and extra_db_docs:
            read_missing_in_step4a = True
            rec_missing_items, extra_db_docs, rec_old_secs = _pair_missing_with_extra(
                ctx, store, missing_paths, extra_db_docs, disk_map, rec_failed
            )
        if extra_db_docs:
            store.delete_docs(extra_db_docs)
        store.purge_orphan_staged_sections(disk_paths)
        orphan_secs, orphan_fts = store.purge_orphan_sections()
        sha_mismatch_paths = _detect_sha_mismatches(
            disk_map, disk_paths, db_shas, db_paths, protected, phase1_shas,
            rec_failed=rec_failed,
        )
        mismatch_docs: dict[str, DocRecord] = {}
        if sha_mismatch_paths:
            mismatch_docs = store.get_docs_map(sha_mismatch_paths)
            reuse_paths = [
                p for p in sha_mismatch_paths
                if (doc := mismatch_docs.get(p)) is not None
                and not is_doc_summary_stale(
                    doc,
                    use_default_llm=ctx.use_default_llm,
                    prev_meta_summary_sig=ctx.prev_meta_summary_sig,
                    summary_sig=ctx.summary_sig,
                )
            ]
            if reuse_paths:
                rec_old_secs.update(store.get_sections_for_docs(reuse_paths))
        early_done = not missing_paths and not sha_mismatch_paths and not rec_failed
        staged_secs: dict[str, dict[str, SectionRecord]] = {}
        if not early_done and not ctx.dry_run:
            staged_targets = list(dict.fromkeys(missing_paths + sha_mismatch_paths))
            if staged_targets:
                staged_secs = store.get_staged_sections(staged_targets, summary_sig=ctx.summary_sig)
        if early_done and not prior_failed and not stale_warnings:
            commit_index_meta_if_clean(store, ctx, paths=None)

    return _Phase4Scan(
        disk_map=disk_map, extra_db_docs=extra_db_docs, missing_paths=missing_paths,
        sha_mismatch_paths=sha_mismatch_paths, mismatch_docs=mismatch_docs,
        rec_missing_items=rec_missing_items, rec_old_secs=rec_old_secs,
        read_missing_in_step4a=read_missing_in_step4a,
        orphan_secs=orphan_secs, orphan_fts=orphan_fts, early_done=early_done,
        staged_secs=staged_secs,
    )


def _commit_reconciled_results(
    ctx: IndexRunContext,
    *,
    rec_results: list[tuple[WorkItem, DocWorkResult]],
    missing_set: set[str],
    mismatch_set: set[str],
    prior_failed: bool,
    rec_failed: list[dict[str, str]],
    stale_warnings: list[str],
    buckets: dict[str, list[str]],
    stats: IndexStats,
) -> tuple[list[str], list[dict[str, str]], list[str]]:
    rec_created: list[str] = []
    rec_moved: list[dict[str, str]] = []
    rec_rebuilt: list[str] = []
    tmp_buckets = _new_tmp_buckets()
    tmp_stats = IndexStats()
    tmp_warnings: list[str] = []

    def _on_upsert(res: DocWorkResult) -> None:
        if res.rel_path in missing_set:
            rec_created.append(res.rel_path)
            tmp_buckets["created"].append(res.rel_path)
        elif res.rel_path in mismatch_set:
            rec_rebuilt.append(res.rel_path)
            tmp_buckets["updated"].append(res.rel_path)

    if rec_results or (not prior_failed and not rec_failed and not stale_warnings):
        with file_lock(ctx.vault / ".aiwiki" / "index.lock"), IndexStore(ctx.vault, create_if_missing=True) as store:
            dir_cache: dict[Path, dict[str, str]] = {}
            with store.transaction():
                for item, res in rec_results:
                    disk_sha = read_live_doc_sha(
                        ctx.vault, item.abs_path, item.rel_path, dir_cache=dir_cache
                    )
                    if disk_sha is None or disk_sha != item.file_sha:
                        tmp_warnings.append(
                            f"Skipped committing {item.rel_path}: file modified or removed on disk during reconciliation."
                        )
                        continue
                    if res.doc is not None:
                        commit_doc_result(
                            store, ctx.vault, res,
                            buckets=tmp_buckets, stats=tmp_stats, moved_entries=rec_moved,
                            on_upsert=_on_upsert, dir_cache=dir_cache,
                        )
                if not prior_failed and not rec_failed and not stale_warnings and not tmp_warnings:
                    commit_index_meta_if_clean(store, ctx, paths=None)
        stale_warnings.extend(tmp_warnings)
        _merge_buckets_and_stats(buckets, stats, tmp_buckets, tmp_stats)
        if rec_rebuilt:
            rebuilt_set = set(rec_rebuilt)
            buckets["skipped"][:] = [p for p in buckets["skipped"] if p not in rebuilt_set]

    return rec_created, rec_moved, rec_rebuilt


def _collect_rebuild_items(
    ctx: IndexRunContext,
    scan: _Phase4Scan,
    rec_failed: list[dict[str, str]],
) -> list[WorkItem]:
    """Gather already-read missing items plus freshly read items that still need indexing."""
    items: list[WorkItem] = (
        list(scan.rec_missing_items)
        if scan.read_missing_in_step4a
        else read_fresh_work_items(scan.missing_paths, scan.disk_map, rec_failed)
    )
    if scan.sha_mismatch_paths:
        for it in read_fresh_work_items(scan.sha_mismatch_paths, scan.disk_map, rec_failed):
            existing_doc = scan.mismatch_docs.get(it.rel_path)
            force_full = is_doc_summary_stale(
                existing_doc,
                use_default_llm=ctx.use_default_llm,
                prev_meta_summary_sig=ctx.prev_meta_summary_sig,
                summary_sig=ctx.summary_sig,
            )
            items.append(replace(it, existing_doc=existing_doc, force_full=force_full))
    return items


def reconcile_vault_index(
    ctx: IndexRunContext,
    *,
    work_items: list[WorkItem] | tuple[WorkItem, ...] = (),
    phase1_shas: dict[str, str],
    already_failed_paths: set[str],
    stale_paths: set[str],
    stale_warnings: list[str],
    prior_failed: bool,
    max_workers: int,
    buckets: dict[str, list[str]],
    stats: IndexStats,
) -> tuple[ReconcileSummary, list[dict[str, str]]]:
    """Reconcile SQLite index against on-disk Markdown files after Phase 3 commit."""
    rec_failed: list[dict[str, str]] = []
    scan = _scan_and_prune_phase4(
        ctx, work_items=work_items, phase1_shas=phase1_shas,
        protected=already_failed_paths | stale_paths, prior_failed=prior_failed,
        stale_warnings=stale_warnings, rec_failed=rec_failed,
    )
    summary = ReconcileSummary(
        deleted=scan.extra_db_docs,
        orphan_sections_purged=scan.orphan_secs,
        orphan_fts_purged=scan.orphan_fts,
    )
    if scan.early_done:
        return summary, []

    rec_items = _collect_rebuild_items(ctx, scan, rec_failed)
    staged_on_failure: dict[str, list[SectionRecord]] = {}
    in_flight_l2: dict[str, list[SectionRecord]] = {}
    in_flight_lock = threading.Lock()
    try:
        rec_results = run_work_items(
            ctx, rec_items, scan.rec_old_secs,
            max_workers=max(1, min(max_workers, len(rec_items))) if rec_items else 1,
            failed=rec_failed,
            staged_secs=scan.staged_secs,
            staged_on_failure=staged_on_failure if not ctx.dry_run else None,
            in_flight_l2=in_flight_l2 if not ctx.dry_run else None,
            in_flight_lock=in_flight_lock,
        )
    except BaseException:
        if not ctx.dry_run:
            staged_flush = merge_staged_l2_snapshot(in_flight_l2, in_flight_lock, staged_on_failure)
            if staged_flush:
                try:
                    save_staged_sections_batch(ctx, staged_flush)
                except Exception:
                    pass
        raise
    if staged_on_failure and not ctx.dry_run:
        save_staged_sections_batch(ctx, staged_on_failure)
    failed_rec_paths = {item["path"] for item in rec_failed if item.get("path")}
    if failed_rec_paths:
        buckets["skipped"][:] = [p for p in buckets["skipped"] if p not in failed_rec_paths]

    summary.created, summary.moved, summary.rebuilt = _commit_reconciled_results(
        ctx, rec_results=rec_results,
        missing_set=set(scan.missing_paths), mismatch_set=set(scan.sha_mismatch_paths),
        prior_failed=prior_failed, rec_failed=rec_failed, stale_warnings=stale_warnings,
        buckets=buckets, stats=stats,
    )
    return summary, rec_failed
