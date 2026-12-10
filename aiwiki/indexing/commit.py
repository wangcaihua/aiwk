"""Phase 3 SQLite commit helpers, index_meta persistence, and Rich output rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from aiwiki.fs_utils import exact_case_doc_exists, file_lock
from aiwiki.indexing.antichurn import IndexStats
from aiwiki.indexing.models import DocWorkResult, IndexRunContext, WorkItem, read_live_doc_sha
from aiwiki.storage import DocRecord, IndexStore, SectionRecord


def commit_index_meta_if_clean(
    store: IndexStore,
    ctx: IndexRunContext,
    *,
    paths: list[str] | None,
) -> None:
    """Persist active embedding/summary signatures to `index_meta` when safe."""
    if ctx.use_default_embed:
        can_commit_embed_meta = paths is None or store.all_embeddings_match(
            ctx.embed_sig, 4 * ctx.sig_dims
        )
        if can_commit_embed_meta:
            store.set_meta(
                {
                    "embed_provider": ctx.sig_prov,
                    "embed_model": ctx.sig_model,
                    "embed_dims": str(ctx.sig_dims),
                    "embed_requested_dims": str(ctx.requested_embed_dims or ctx.sig_dims),
                }
            )
    if ctx.use_default_llm:
        can_commit_summary_meta = (
            paths is None
            or not ctx.prev_meta_summary_sig
            or ctx.prev_meta_summary_sig == ctx.summary_sig
            or store.all_summaries_match(ctx.summary_sig)
        )
        if can_commit_summary_meta:
            store.set_meta({"summary_sig": ctx.summary_sig})


def _new_tmp_buckets() -> dict[str, list[str]]:
    return {"created": [], "updated": [], "skipped": [], "l1_refreshed": [], "l1_reused": []}


def _merge_buckets_and_stats(
    buckets: dict[str, list[str]],
    stats: IndexStats,
    tmp_buckets: dict[str, list[str]],
    tmp_stats: IndexStats,
) -> None:
    for key, paths_list in tmp_buckets.items():
        if paths_list:
            buckets.setdefault(key, []).extend(paths_list)
    stats.add_inplace(tmp_stats)


def commit_doc_result(
    store: IndexStore,
    vault: Path,
    res: DocWorkResult,
    *,
    buckets: dict[str, list[str]],
    stats: IndexStats,
    moved_entries: list[dict[str, str]],
    on_upsert: Callable[[DocWorkResult], None] | None = None,
    dir_cache: dict[Path, dict[str, str]] | None = None,
) -> None:
    """Commit one `DocWorkResult` (`move_doc` or `upsert_doc`) and update summary buckets/stats."""
    buckets["l1_refreshed" if res.l1_refreshed else "l1_reused"].append(res.rel_path)
    stats.add_inplace(res.stats)
    if res.doc is None:
        buckets[res.status].append(res.rel_path)
        return
    moved_src_exists = (
        exact_case_doc_exists(vault, res.moved_from, dir_cache=dir_cache)
        if dir_cache is not None
        else exact_case_doc_exists(vault, res.moved_from)
    ) if res.moved_from is not None else False
    if res.moved_from is not None and not moved_src_exists:
        store.move_doc(res.moved_from, res.doc, res.sections)
        moved_entries.append({"from": res.moved_from, "to": res.rel_path})
        return
    store.upsert_doc(res.doc, res.sections)
    if on_upsert is not None:
        on_upsert(res)
    else:
        buckets["created" if res.moved_from is not None else res.status].append(res.rel_path)


def _commit_computed(
    store: IndexStore,
    ctx: IndexRunContext,
    computed_results: list[tuple[WorkItem, DocWorkResult]],
    buckets: dict[str, list[str]],
    stats: IndexStats,
    *,
    dir_cache: dict[Path, dict[str, str]] | None = None,
) -> tuple[list[dict[str, str]], list[str], set[str]]:
    """Commit each result whose file is unchanged on disk; report stale ones as warnings."""
    moved_entries: list[dict[str, str]] = []
    stale_warnings: list[str] = []
    stale_paths: set[str] = set()
    for item, res in computed_results:
        disk_sha = read_live_doc_sha(ctx.vault, item.abs_path, item.rel_path, dir_cache=dir_cache)
        if disk_sha is None or disk_sha != item.file_sha:
            stale_paths.add(item.rel_path)
            stale_warnings.append(
                f"Skipped committing {item.rel_path}: file modified or removed on disk during indexing."
            )
            continue
        commit_doc_result(
            store, ctx.vault, res,
            buckets=buckets, stats=stats, moved_entries=moved_entries,
            dir_cache=dir_cache,
        )
    return moved_entries, stale_warnings, stale_paths


def commit_computed_batch(
    ctx: IndexRunContext,
    batch: list[tuple[WorkItem, DocWorkResult]],
    *,
    buckets: dict[str, list[str]],
    stats: IndexStats,
    moved_entries: list[dict[str, str]],
    stale_warnings: list[str],
    stale_paths: set[str],
) -> None:
    """Persist a batch of Phase 2 results under a brief write lock (checkpoint commit)."""
    if not batch:
        return
    tmp_buckets = _new_tmp_buckets()
    tmp_stats = IndexStats()
    with file_lock(ctx.vault / ".aiwiki" / "index.lock"), IndexStore(ctx.vault, create_if_missing=True) as store:
        dir_cache: dict[Path, dict[str, str]] = {}
        with store.transaction():
            batch_moved, batch_warnings, batch_stale = _commit_computed(
                store, ctx, batch, tmp_buckets, tmp_stats, dir_cache=dir_cache
            )
    _merge_buckets_and_stats(buckets, stats, tmp_buckets, tmp_stats)
    moved_entries.extend(batch_moved)
    stale_warnings.extend(batch_warnings)
    stale_paths.update(batch_stale)


def save_staged_sections_batch(
    ctx: IndexRunContext,
    staged_by_path: dict[str, list[SectionRecord]],
) -> None:
    """Persist staged L2 sections for failed or interrupted documents under a brief lock."""
    if not staged_by_path:
        return
    with file_lock(ctx.vault / ".aiwiki" / "index.lock"), IndexStore(ctx.vault, create_if_missing=True) as store:
        with store.transaction():
            for rel_path, sections in staged_by_path.items():
                if sections:
                    store.save_staged_sections(rel_path, sections, summary_sig=ctx.summary_sig)


def _apply_heal_updates(
    store: IndexStore,
    ctx: IndexRunContext,
    heal_doc_updates: list[tuple[str, bytes | None]],
    heal_sec_updates: list[tuple[str, str, bytes | None]],
    stats: IndexStats,
    *,
    existing_docs: dict[str, DocRecord] | None = None,
    skipped_secs: dict[str, dict[str, SectionRecord]] | None = None,
) -> list[str]:
    reembedded: list[str] = []
    if heal_doc_updates:
        if existing_docs is not None:
            guarded_doc_updates = [
                (p, blob, doc.file_sha256, doc.doc_summary)
                for p, blob in heal_doc_updates
                if (doc := existing_docs.get(p)) is not None
            ]
            updated_paths = store.update_embeddings_batch_guarded(
                guarded_doc_updates, embed_sig=ctx.embed_sig
            )
            stats.l1_embeddings_generated += len(updated_paths)
            reembedded = sorted(updated_paths)
        else:
            store.update_embeddings_batch(heal_doc_updates, embed_sig=ctx.embed_sig)
            stats.l1_embeddings_generated += len(heal_doc_updates)
            reembedded = sorted(p for p, _ in heal_doc_updates)
    if heal_sec_updates:
        if existing_docs is not None and skipped_secs is not None:
            guarded_sec_updates = [
                (p, sk, blob, sec.anchor_norm_sha, sec.summary, doc.file_sha256)
                for p, sk, blob in heal_sec_updates
                if (doc := existing_docs.get(p)) is not None
                and (sec := skipped_secs.get(p, {}).get(sk)) is not None
            ]
            store.update_section_embeddings_batch_guarded(guarded_sec_updates)
        else:
            store.update_section_embeddings_batch(heal_sec_updates)
    return reembedded


def commit_phase3(
    ctx: IndexRunContext,
    *,
    paths: list[str] | None,
    deleted_paths: list[str],
    computed_results: list[tuple[WorkItem, DocWorkResult]],
    heal_doc_updates: list[tuple[str, bytes | None]],
    heal_sec_updates: list[tuple[str, str, bytes | None]],
    dirty_failed: list[dict[str, str]],
    heal_failed: list[dict[str, str]],
    buckets: dict[str, list[str]],
    stats: IndexStats,
    prior_moved: list[dict[str, str]] | None = None,
    prior_stale_warnings: list[str] | None = None,
    prior_stale_paths: set[str] | None = None,
    existing_docs: dict[str, DocRecord] | None = None,
    skipped_secs: dict[str, dict[str, SectionRecord]] | None = None,
) -> tuple[list[str], list[dict[str, str]], list[str], list[str], set[str]]:
    """Persist Phase 2 document/heal updates and deletions under a brief SQLite write lock."""
    tmp_buckets = _new_tmp_buckets()
    tmp_stats = IndexStats()
    with file_lock(ctx.vault / ".aiwiki" / "index.lock"), IndexStore(ctx.vault, create_if_missing=True) as store:
        dir_cache: dict[Path, dict[str, str]] = {}
        with store.transaction():
            live_deleted = [
                rp for rp in deleted_paths
                if not exact_case_doc_exists(ctx.vault, rp, dir_cache=dir_cache)
            ]
            if live_deleted:
                store.delete_docs(live_deleted)
            batch_moved, batch_warnings, batch_stale = _commit_computed(
                store, ctx, computed_results, tmp_buckets, tmp_stats, dir_cache=dir_cache
            )
            moved_entries = list(prior_moved or []) + batch_moved
            stale_warnings = list(prior_stale_warnings or []) + batch_warnings
            stale_paths = set(prior_stale_paths or ()) | batch_stale
            reembedded = _apply_heal_updates(
                store, ctx, heal_doc_updates, heal_sec_updates, tmp_stats,
                existing_docs=existing_docs, skipped_secs=skipped_secs,
            )
            if paths is not None and not (dirty_failed + heal_failed) and not stale_warnings:
                commit_index_meta_if_clean(store, ctx, paths=paths)
    _merge_buckets_and_stats(buckets, stats, tmp_buckets, tmp_stats)

    return (
        live_deleted,
        sorted(moved_entries, key=lambda m: (m["to"], m["from"])),
        reembedded,
        stale_warnings,
        stale_paths,
    )


def render_index_output(
    res: dict[str, Any], *, full: bool, dry_run: bool, console: Any | None = None
) -> bool:
    """Render indexing stats to a Rich console; return True if any document failed."""
    if console is None:
        from rich.console import Console

        console = Console()
    stats = res["stats"]
    mode_label = "DRY-RUN" if dry_run else ("FULL" if full else "INCREMENTAL")
    moved_cnt = len(res.get("moved") or [])
    console.print(
        f"[green]索引完成 ({mode_label}, workers={res['workers']})：[/green]"
        f"created={len(res['created'])}, updated={len(res['updated'])}, "
        f"moved={moved_cnt}, deleted={len(res['deleted'])}, skipped={len(res['skipped'])}"
    )
    console.print(
        f"  [dim]L2 小节：重算={stats['sections_summarized']} (红线触发={stats.get('sections_redline_vetoed', 0)}), "
        f"精确复用={stats['sections_reused_exact']}, 微改防抖={stats['sections_reused_minor']}, "
        f"模糊搬移复用={stats.get('sections_reused_fuzzy_move', 0)}, 短节直出={stats['sections_inline_short']} | "
        f"L1 级联重算={stats['l1_summaries_generated']}[/dim]"
    )
    rec = res.get("reconciled")
    if isinstance(rec, dict) and (
        rec.get("deleted")
        or rec.get("created")
        or rec.get("moved")
        or rec.get("rebuilt")
        or rec.get("orphan_sections_purged")
        or rec.get("orphan_fts_purged")
    ):
        rec_moved = rec.get("moved") or []
        moved_part = f"moved={len(rec_moved)}, " if rec_moved else ""
        console.print(
            f"  [yellow]保底对齐：deleted={len(rec.get('deleted') or [])}, "
            f"created={len(rec.get('created') or [])}, {moved_part}rebuilt={len(rec.get('rebuilt') or [])}, "
            f"orphan_sections={rec.get('orphan_sections_purged', 0)}, "
            f"orphan_fts={rec.get('orphan_fts_purged', 0)}[/yellow]"
        )
    failed = res.get("failed") or []
    if failed:
        for item in failed:
            path_label = item.get("path", "") if isinstance(item, dict) else ""
            err_msg = item.get("error", str(item)) if isinstance(item, dict) else str(item)
            console.print(f"[red]索引失败：{path_label}: {err_msg}[/red]")
        return True
    return False
