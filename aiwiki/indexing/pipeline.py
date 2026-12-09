"""Parallel per-document incremental L3 -> L2 -> L1 indexing pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Literal, TypeVar

from aiwiki.fs_utils import file_lock, is_indexable_doc_rel_path, iter_indexable_docs, resolve_vault_doc_path, sha256_text
from aiwiki.indexing.antichurn import IndexStats, SectionMatcher
from aiwiki.indexing.summarizers import (
    default_batch_section_summarizer,
    default_doc_summarizer,
    fallback_extractive_summary,
    get_summary_signature,
)
from aiwiki.parsing import FoldUnit, ParsedDocumentTree, normalize_crlf, parse_document_tree, parse_str_list
from aiwiki.providers import embed_text, embed_texts, get_embedding_signature
from aiwiki.search import build_bm25_profile, build_l1_embed_input, pack_embedding
from aiwiki.settings import IndexingSettings, SearchSettings, Settings
from aiwiki.storage import INDEX_DB_REL_PATH, DocRecord, IndexStore, SectionRecord

_T = TypeVar("_T")
_R = TypeVar("_R")


@dataclass
class DocWorkResult:
    """Output of processing a single Markdown document in the indexing pipeline."""

    rel_path: str
    status: Literal["skipped", "created", "updated"]
    l1_refreshed: bool
    stats: IndexStats
    doc: DocRecord | None
    sections: list[SectionRecord]


def _map_isolated(
    items: list[_T], key_fn: Callable[[_T], str], work_fn: Callable[[_T], _R], max_w: int,
    on_ok: Callable[[_R], None], failed: list[dict[str, str]],
) -> None:
    if len(items) <= 1 or max_w <= 1:
        for item in items:
            try:
                on_ok(work_fn(item))
            except Exception as exc:
                failed.append({"path": key_fn(item), "error": str(exc)})
        return
    with ThreadPoolExecutor(max_workers=min(max_w, len(items))) as pool:
        fut_map = {pool.submit(work_fn, item): key_fn(item) for item in items}
        for fut in as_completed(fut_map):
            try:
                on_ok(fut.result())
            except Exception as exc:
                failed.append({"path": fut_map[fut], "error": str(exc)})


@dataclass(frozen=True)
class _WorkItem:
    abs_path: Path
    rel_path: str
    existing_doc: DocRecord | None
    normalized_raw: str
    file_sha: str
    force_full: bool


def _build_section_embed_input(sec: SectionRecord) -> str:
    body = sec.summary if sec.is_summarized else sec.raw_text
    snippet = (sec.raw_text or "")[:1200]
    if sec.is_summarized and snippet and snippet != body:
        return f"{sec.heading_path}\n{body}\n{snippet}"
    return f"{sec.heading_path}\n{body}"


def _populate_section_embeddings(
    sections: list[SectionRecord],
    *,
    existing_doc: DocRecord | None,
    full: bool,
    dry_run: bool,
    embed_sig: str,
    batch_emb_fn: Callable[[list[str]], list[list[float]]],
) -> list[SectionRecord]:
    if dry_run or not sections:
        return sections
    can_reuse = (
        not full
        and existing_doc is not None
        and existing_doc.embed_sig == embed_sig
    )
    need_idx: list[int] = []
    inputs: list[str] = []
    for idx, sec in enumerate(sections):
        if can_reuse and sec.embedding_blob:
            continue
        need_idx.append(idx)
        inputs.append(_build_section_embed_input(sec))
    if not need_idx:
        return sections
    vectors = batch_emb_fn(inputs)
    updated = list(sections)
    for idx, vec in zip(need_idx, vectors):
        updated[idx] = replace(updated[idx], embedding_blob=pack_embedding(vec))
    return updated


def _summarize_dirty_units(
    tree: ParsedDocumentTree, dirty_units: list[FoldUnit], matcher: SectionMatcher,
    dry_run: bool, sec_sum_fn: Callable[[str, list[FoldUnit]], dict[str, str]],
) -> None:
    if not dirty_units:
        return
    generated = (
        {u.section_key: "[dry-run summary]" for u in dirty_units}
        if dry_run else sec_sum_fn(tree.title, dirty_units)
    )
    matcher.stats.sections_summarized += len(dirty_units)
    for unit in dirty_units:
        summary = generated.get(unit.section_key) or fallback_extractive_summary(unit.raw_text)
        matcher.matched[unit.section_key] = SectionRecord(
            section_key=unit.section_key, heading_path=unit.heading_path, level=unit.level,
            anchor_norm_sha=unit.norm_sha256, anchor_norm_text=unit.norm_text,
            char_count=unit.char_count, is_summarized=True, summary=summary,
            raw_text=unit.raw_text,
        )


def _compute_l1(
    tree: ParsedDocumentTree, matcher: SectionMatcher, existing_doc: DocRecord | None,
    need_l1_refresh: bool, dry_run: bool,
    doc_sum_fn: Callable[[ParsedDocumentTree, dict[str, str]], str],
    emb_fn: Callable[[str], list[float]],
    *,
    embed_sig: str = "",
    expected_embed_bytes: int | None = None,
) -> tuple[str, bytes | None]:
    if not need_l1_refresh:
        assert existing_doc is not None
        if dry_run:
            return existing_doc.doc_summary, existing_doc.embedding_blob
        embed_stale = bool(embed_sig) and existing_doc.embed_sig != embed_sig
        blob_invalid = existing_doc.embedding_blob is None or (
            expected_embed_bytes is not None and len(existing_doc.embedding_blob) != expected_embed_bytes
        )
        if not embed_stale and not blob_invalid:
            return existing_doc.doc_summary, existing_doc.embedding_blob
        matcher.stats.l1_embeddings_generated += 1
        embed_input = build_l1_embed_input(
            title=tree.title, aliases=tree.aliases, tags=tree.tags,
            h2_titles=tree.h2_titles, doc_summary=existing_doc.doc_summary,
        )
        return existing_doc.doc_summary, pack_embedding(emb_fn(embed_input))
    matcher.stats.l1_summaries_generated += 1
    matcher.stats.l1_embeddings_generated += 1
    if dry_run:
        return "[dry-run document summary]", existing_doc.embedding_blob if existing_doc else None
    doc_summary = doc_sum_fn(tree, {k: rec.summary for k, rec in matcher.matched.items()})
    embed_input = build_l1_embed_input(
        title=tree.title, aliases=tree.aliases, tags=tree.tags,
        h2_titles=tree.h2_titles, doc_summary=doc_summary,
    )
    return doc_summary, pack_embedding(emb_fn(embed_input))


def process_single_document(
    *, rel_path: str, abs_path: Path | None = None, normalized_raw: str | None = None,
    existing_doc: DocRecord | None, old_sections: dict[str, SectionRecord],
    full: bool, dry_run: bool,
    sec_sum_fn: Callable[[str, list[FoldUnit]], dict[str, str]],
    doc_sum_fn: Callable[[ParsedDocumentTree, dict[str, str]], str],
    emb_fn: Callable[[str], list[float]], settings: Settings | None = None,
    batch_emb_fn: Callable[[list[str]], list[list[float]]] | None = None,
    embed_sig: str = "", summary_sig: str = "",
    expected_embed_bytes: int | None = None,
) -> DocWorkResult:
    """Thread-safe per-document cascading pipeline: L3 -> (anti-churn) -> L2 -> L1."""
    if normalized_raw is None:
        if abs_path is None:
            raise ValueError(f"Either abs_path or normalized_raw is required for {rel_path}")
        raw_text = abs_path.read_text(encoding="utf-8")
    else:
        raw_text = normalized_raw
    norm_raw = normalize_crlf(raw_text)
    file_sha = sha256_text(norm_raw)
    if not full and existing_doc is not None and existing_doc.file_sha256 == file_sha:
        return DocWorkResult(rel_path, "skipped", False, IndexStats(), None, [])

    idx_cfg = settings.indexing if settings is not None else IndexingSettings()
    srch_cfg = settings.search if settings is not None else SearchSettings()
    tree = parse_document_tree(
        rel_path, norm_raw, min_h3_summary_chars=idx_cfg.min_h3_summary_chars,
        min_direct_summary_chars=idx_cfg.min_direct_summary_chars,
    )
    matcher = SectionMatcher(old_sections, existing_doc is not None, idx_cfg)
    dirty_units = matcher.match(tree.fold_units)
    _summarize_dirty_units(tree, dirty_units, matcher, dry_run, sec_sum_fn)

    struct_chg = existing_doc is not None and existing_doc.structure_sig != tree.structure_sig
    l2_updated = (
        bool(dirty_units) or bool(matcher.deleted_keys())
        or matcher.inline_substantive_changed or struct_chg
    )
    need_l1 = full or existing_doc is None or not existing_doc.doc_summary or l2_updated
    doc_summary, emb_blob = _compute_l1(
        tree, matcher, existing_doc, need_l1, dry_run, doc_sum_fn, emb_fn,
        embed_sig=embed_sig, expected_embed_bytes=expected_embed_bytes,
    )
    ordered_sections = [matcher.matched[u.section_key] for u in tree.fold_units]
    eff_batch_emb = batch_emb_fn or (lambda txts: [emb_fn(t) for t in txts])
    final_sections = _populate_section_embeddings(
        ordered_sections,
        existing_doc=existing_doc,
        full=full,
        dry_run=dry_run,
        embed_sig=embed_sig,
        batch_emb_fn=eff_batch_emb,
    )
    bm25 = build_bm25_profile(
        doc_path=rel_path, title=tree.title, aliases=tree.aliases, tags=tree.tags,
        h2_titles=tree.h2_titles, doc_summary=doc_summary, settings=srch_cfg,
    )
    doc_rec = DocRecord(
        doc_path=rel_path, top_dir=tree.top_dir, title=tree.title, frontmatter=tree.frontmatter,
        h2_titles=tree.h2_titles, file_sha256=file_sha, structure_sig=tree.structure_sig,
        char_count=tree.char_count, doc_summary=doc_summary, embedding_blob=emb_blob,
        bm25_profile=bm25, embed_sig=embed_sig, summary_sig=summary_sig,
    )
    return DocWorkResult(
        rel_path=rel_path, status="created" if existing_doc is None else "updated",
        l1_refreshed=need_l1, stats=matcher.stats, doc=doc_rec,
        sections=final_sections,
    )


def _discover_targets(
    vault: Path, store: IndexStore, paths: list[str] | None
) -> tuple[list[tuple[Path, str]], list[str]]:
    if paths:
        targets, deleted = [], []
        for raw_p in paths:
            abs_p, rel_p = resolve_vault_doc_path(vault, raw_p)
            if not is_indexable_doc_rel_path(rel_p):
                continue
            if abs_p.is_file():
                targets.append((abs_p, rel_p))
            elif store.get_doc(rel_p) is not None:
                deleted.append(rel_p)
        return targets, sorted(dict.fromkeys(deleted))

    targets = iter_indexable_docs(vault)
    on_disk = {rel_p for _, rel_p in targets}
    indexed = {item.doc_path for item in store.list_catalog_items()}
    return targets, sorted(indexed - on_disk)


def _prepare_work_items(
    targets: list[tuple[Path, str]],
    existing_docs: dict[str, DocRecord],
    *,
    full: bool,
    use_default_llm: bool,
    prev_meta_summary_sig: str,
    summary_sig: str,
) -> tuple[list[_WorkItem], list[str], list[dict[str, str]]]:
    work_items: list[_WorkItem] = []
    skipped: list[str] = []
    failed: list[dict[str, str]] = []
    for abs_path, rel_path in targets:
        existing_doc = existing_docs.get(rel_path)
        try:
            norm_raw = normalize_crlf(abs_path.read_text(encoding="utf-8"))
        except Exception as exc:
            failed.append({"path": rel_path, "error": str(exc)})
            continue
        file_sha = sha256_text(norm_raw)
        doc_summary_stale = (
            use_default_llm
            and existing_doc is not None
            and (
                (bool(prev_meta_summary_sig) and prev_meta_summary_sig != summary_sig and not existing_doc.summary_sig)
                or (bool(existing_doc.summary_sig) and existing_doc.summary_sig != summary_sig)
            )
        )
        if not full and not doc_summary_stale and existing_doc is not None and existing_doc.file_sha256 == file_sha:
            skipped.append(rel_path)
            continue
        work_items.append(
            _WorkItem(
                abs_path=abs_path,
                rel_path=rel_path,
                existing_doc=existing_doc,
                normalized_raw=norm_raw,
                file_sha=file_sha,
                force_full=full or doc_summary_stale,
            )
        )
    return work_items, skipped, failed


def _compute_auto_heal_updates(
    *,
    skipped_docs: list[str],
    existing_docs: dict[str, DocRecord],
    skipped_secs: dict[str, dict[str, SectionRecord]],
    meta: dict[str, str],
    emb_fn: Callable[[str], list[float]],
    batch_emb_fn: Callable[[list[str]], list[list[float]]],
    sig_prov: str,
    sig_model: str,
    sig_dims: int,
    embed_sig: str,
    max_w: int,
) -> tuple[list[tuple[str, bytes | None]], list[tuple[str, str, bytes | None]], list[dict[str, str]]]:
    has_meta = all(k in meta for k in ("embed_provider", "embed_model", "embed_dims"))
    meta_differs = has_meta and (meta["embed_provider"], meta["embed_model"], meta["embed_dims"]) != (
        sig_prov, sig_model, str(sig_dims),
    )
    expected_bytes = 4 * sig_dims
    doc_targets = [
        doc for p in skipped_docs
        if (doc := existing_docs.get(p)) is not None
        and doc.doc_summary
        and (
            (meta_differs and not doc.embed_sig)
            or (bool(doc.embed_sig) and doc.embed_sig != embed_sig)
            or doc.embedding_blob is None
            or len(doc.embedding_blob) != expected_bytes
        )
    ]

    heal_doc_updates: list[tuple[str, bytes | None]] = []
    heal_sec_updates: list[tuple[str, str, bytes | None]] = []
    heal_failed: list[dict[str, str]] = []

    if doc_targets:
        def _embed_doc(doc: DocRecord) -> tuple[str, bytes | None]:
            fm = doc.frontmatter or {}
            txt = build_l1_embed_input(
                title=doc.title, aliases=parse_str_list(fm.get("aliases")),
                tags=parse_str_list(fm.get("tags")), h2_titles=doc.h2_titles, doc_summary=doc.doc_summary,
            )
            return doc.doc_path, pack_embedding(emb_fn(txt))

        _map_isolated(doc_targets, lambda d: d.doc_path, _embed_doc, max_w, heal_doc_updates.append, heal_failed)

    failed_heal_paths = {item["path"] for item in heal_failed}
    sec_jobs: list[tuple[str, list[SectionRecord]]] = []
    for p in skipped_docs:
        if p in failed_heal_paths:
            continue
        secs = list(skipped_secs.get(p, {}).values())
        if not secs:
            continue
        doc = existing_docs.get(p)
        doc_sig_differs = doc is not None and bool(doc.embed_sig) and doc.embed_sig != embed_sig
        doc_meta_stale = meta_differs and (doc is None or not doc.embed_sig)
        need_secs = [
            s for s in secs
            if doc_meta_stale or doc_sig_differs or s.embedding_blob is None or len(s.embedding_blob) != expected_bytes
        ]
        if need_secs:
            sec_jobs.append((p, need_secs))

    if sec_jobs:
        def _embed_doc_secs(job: tuple[str, list[SectionRecord]]) -> list[tuple[str, str, bytes | None]]:
            doc_path, secs = job
            vecs = batch_emb_fn([_build_section_embed_input(s) for s in secs])
            return [(doc_path, s.section_key, pack_embedding(v)) for s, v in zip(secs, vecs)]

        _map_isolated(sec_jobs, lambda j: j[0], _embed_doc_secs, max_w, heal_sec_updates.extend, heal_failed)

    return heal_doc_updates, heal_sec_updates, heal_failed


def _commit_phase3(
    *,
    vault: Path,
    paths: list[str] | None,
    deleted_paths: list[str],
    computed_results: list[tuple[_WorkItem, DocWorkResult]],
    heal_doc_updates: list[tuple[str, bytes | None]],
    heal_sec_updates: list[tuple[str, str, bytes | None]],
    dirty_failed: list[dict[str, str]],
    heal_failed: list[dict[str, str]],
    use_default_embed: bool,
    use_default_llm: bool,
    sig_prov: str,
    sig_model: str,
    sig_dims: int,
    embed_sig: str,
    prev_meta_summary_sig: str,
    summary_sig: str,
    buckets: dict[str, list[str]],
    stats: IndexStats,
) -> tuple[list[str], list[str], list[str]]:
    stale_warnings: list[str] = []
    reembedded: list[str] = []
    with file_lock(vault / ".aiwiki" / "index.lock"), IndexStore(vault, create_if_missing=True) as store:
        live_deleted = [
            rp for rp in deleted_paths
            if not resolve_vault_doc_path(vault, rp)[0].is_file()
        ]
        if live_deleted:
            store.delete_docs(live_deleted)

        for item, res in computed_results:
            try:
                disk_sha = sha256_text(normalize_crlf(item.abs_path.read_text(encoding="utf-8")))
            except OSError:
                disk_sha = None
            if disk_sha is None or disk_sha != item.file_sha:
                stale_warnings.append(
                    f"Skipped committing {item.rel_path}: file modified or removed on disk during indexing."
                )
                continue
            buckets[res.status].append(res.rel_path)
            buckets["l1_refreshed" if res.l1_refreshed else "l1_reused"].append(res.rel_path)
            stats.add_inplace(res.stats)
            if res.doc is not None:
                store.upsert_doc(res.doc, res.sections)

        if heal_doc_updates:
            store.update_embeddings_batch(heal_doc_updates, embed_sig=embed_sig)
            stats.l1_embeddings_generated += len(heal_doc_updates)
            reembedded = sorted(p for p, _ in heal_doc_updates)
        if heal_sec_updates:
            store.update_section_embeddings_batch(heal_sec_updates)

        all_failed = dirty_failed + heal_failed
        if not all_failed and not stale_warnings:
            all_docs_cache: list[DocRecord] | None = None
            if use_default_embed:
                can_commit_embed_meta = paths is None
                if not can_commit_embed_meta:
                    all_docs_cache = store.list_search_records()
                    expected_bytes = 4 * sig_dims
                    can_commit_embed_meta = all(
                        d.embed_sig == embed_sig
                        and (d.embedding_blob is None or len(d.embedding_blob) == expected_bytes)
                        for d in all_docs_cache
                    )
                if can_commit_embed_meta:
                    store.set_meta(
                        {
                            "embed_provider": sig_prov,
                            "embed_model": sig_model,
                            "embed_dims": str(sig_dims),
                        }
                    )
            if use_default_llm:
                can_commit_summary_meta = (
                    paths is None
                    or not prev_meta_summary_sig
                    or prev_meta_summary_sig == summary_sig
                )
                if not can_commit_summary_meta:
                    if all_docs_cache is None:
                        all_docs_cache = store.list_search_records()
                    can_commit_summary_meta = all(d.summary_sig == summary_sig for d in all_docs_cache)
                if can_commit_summary_meta:
                    store.set_meta({"summary_sig": summary_sig})

    return live_deleted, reembedded, stale_warnings


def index_vault(
    vault_root: Path | str, *, paths: list[str] | None = None, full: bool = False,
    dry_run: bool = False, workers: int | None = None,
    section_summarizer: Callable[[str, list[FoldUnit]], dict[str, str]] | None = None,
    doc_summarizer: Callable[[ParsedDocumentTree, dict[str, str]], str] | None = None,
    embed_fn: Callable[[str], list[float]] | None = None, settings: Settings | None = None,
) -> dict[str, Any]:
    """Parallel per-document incremental indexer (L3 -> smart L2 -> L1) in SQLite."""
    vault = Path(vault_root).resolve()
    cfg = settings if settings is not None else Settings.load(vault)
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
    embed_sig = f"{sig_prov}:{sig_model}:{sig_dims}" if use_default_embed else ""
    expected_embed_bytes = 4 * sig_dims if use_default_embed else None
    summary_sig = get_summary_signature(cfg) if use_default_llm else ""

    # Phase 1: brief read & in-memory snapshot (no lock held during Phase 2 compute).
    db_path = vault / INDEX_DB_REL_PATH
    read_lock = nullcontext() if (dry_run or not db_path.is_file()) else file_lock(vault / ".aiwiki" / "index.lock")
    with read_lock, IndexStore(vault, create_if_missing=False) as store:
        targets, deleted_paths = _discover_targets(vault, store, paths)
        existing_docs = store.get_docs_map([rel_p for _, rel_p in targets])
        meta = store.get_meta()
        prev_meta_summary_sig = meta.get("summary_sig", "")
        work_items, skipped_docs, dirty_failed = _prepare_work_items(
            targets,
            existing_docs,
            full=full,
            use_default_llm=use_default_llm,
            prev_meta_summary_sig=prev_meta_summary_sig,
            summary_sig=summary_sig,
        )
        dirty_paths = [it.rel_path for it in work_items if not it.force_full and it.existing_doc is not None]
        old_secs = store.get_sections_for_docs(dirty_paths) if dirty_paths else {}
        skipped_secs = (
            store.get_sections_for_docs(skipped_docs)
            if (not dry_run and use_default_embed and skipped_docs)
            else {}
        )

    # Phase 2: lock-free parallel compute (LLM summarization & embeddings).
    eff_w = workers if workers is not None else cfg.indexing.default_workers
    max_w = max(1, min(int(eff_w or 1), len(work_items))) if work_items else 1
    heal_w = max(1, int(eff_w or 1))
    computed_results: list[tuple[_WorkItem, DocWorkResult]] = []

    def _run_item(item: _WorkItem) -> tuple[_WorkItem, DocWorkResult]:
        res = process_single_document(
            rel_path=item.rel_path,
            normalized_raw=item.normalized_raw,
            existing_doc=item.existing_doc,
            old_sections={} if item.force_full else old_secs.get(item.rel_path, {}),
            full=item.force_full,
            dry_run=dry_run,
            sec_sum_fn=sec_sum_fn,
            doc_sum_fn=doc_sum_fn,
            emb_fn=emb_fn,
            batch_emb_fn=batch_emb_fn,
            settings=cfg,
            embed_sig=embed_sig,
            summary_sig=summary_sig,
            expected_embed_bytes=expected_embed_bytes,
        )
        return item, res

    _map_isolated(work_items, lambda it: it.rel_path, _run_item, max_w, computed_results.append, dirty_failed)

    heal_doc_updates: list[tuple[str, bytes | None]] = []
    heal_sec_updates: list[tuple[str, str, bytes | None]] = []
    heal_failed: list[dict[str, str]] = []
    if not dry_run and use_default_embed and skipped_docs:
        heal_doc_updates, heal_sec_updates, heal_failed = _compute_auto_heal_updates(
            skipped_docs=skipped_docs,
            existing_docs=existing_docs,
            skipped_secs=skipped_secs,
            meta=meta,
            emb_fn=emb_fn,
            batch_emb_fn=batch_emb_fn,
            sig_prov=sig_prov,
            sig_model=sig_model,
            sig_dims=sig_dims,
            embed_sig=embed_sig,
            max_w=heal_w,
        )

    # Phase 3: brief lock only around SQLite writes & disk-SHA staleness check.
    buckets: dict[str, list[str]] = {
        "created": [], "updated": [], "skipped": skipped_docs, "l1_refreshed": [], "l1_reused": [],
    }
    stats = IndexStats()
    if dry_run:
        for _, res in computed_results:
            buckets[res.status].append(res.rel_path)
            buckets["l1_refreshed" if res.l1_refreshed else "l1_reused"].append(res.rel_path)
            stats.add_inplace(res.stats)
        final_deleted: list[str] = deleted_paths
        reembedded: list[str] = []
        stale_warnings: list[str] = []
    else:
        final_deleted, reembedded, stale_warnings = _commit_phase3(
            vault=vault,
            paths=paths,
            deleted_paths=deleted_paths,
            computed_results=computed_results,
            heal_doc_updates=heal_doc_updates,
            heal_sec_updates=heal_sec_updates,
            dirty_failed=dirty_failed,
            heal_failed=heal_failed,
            use_default_embed=use_default_embed,
            use_default_llm=use_default_llm,
            sig_prov=sig_prov,
            sig_model=sig_model,
            sig_dims=sig_dims,
            embed_sig=embed_sig,
            prev_meta_summary_sig=prev_meta_summary_sig,
            summary_sig=summary_sig,
            buckets=buckets,
            stats=stats,
        )

    return {
        "vault_root": str(vault), "db_path": str(db_path), "dry_run": dry_run,
        "full": full, "workers": max_w if work_items else 0,
        "created": sorted(buckets["created"]), "updated": sorted(buckets["updated"]),
        "deleted": final_deleted, "skipped": sorted(buckets["skipped"]), "reembedded": reembedded,
        "failed": sorted(dirty_failed + heal_failed, key=lambda item: item["path"]),
        "warnings": stale_warnings,
        "l1_refreshed": sorted(buckets["l1_refreshed"]),
        "l1_reused": sorted(buckets["l1_reused"]), "stats": stats.to_dict(),
    }
