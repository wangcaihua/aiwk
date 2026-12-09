"""Parallel per-document incremental L3 -> L2 -> L1 indexing pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Literal, TypeVar

from aiwiki.fs_utils import (
    exact_case_doc_exists,
    file_lock,
    is_indexable_doc_rel_path,
    iter_indexable_docs,
    resolve_vault_doc_path,
    sha256_text,
)
from aiwiki.indexing.antichurn import IndexStats, SectionMatcher
from aiwiki.indexing.summarizers import (
    default_batch_section_summarizer,
    default_doc_summarizer,
    fallback_extractive_summary,
    get_summary_signature,
)
from aiwiki.parsing import (
    FoldUnit,
    ParsedDocumentTree,
    normalize_crlf,
    normalize_section_text,
    parse_document_tree,
    parse_str_list,
)
from aiwiki.search import build_bm25_profile, build_l1_embed_input, pack_embedding
from aiwiki.settings import IndexingSettings, SearchSettings, Settings
from aiwiki.storage import INDEX_DB_REL_PATH, DocRecord, IndexStore, SectionRecord

_T = TypeVar("_T")
_R = TypeVar("_R")


def embed_text(*args: Any, **kwargs: Any) -> list[float]:
    """Lazily delegate embed_text to avoid importing providers/openai at module load."""
    from aiwiki.providers.embeddings import embed_text as _embed_text

    return _embed_text(*args, **kwargs)


def embed_texts(*args: Any, **kwargs: Any) -> list[list[float]]:
    """Lazily delegate embed_texts to avoid importing providers/openai at module load."""
    from aiwiki.providers.embeddings import embed_texts as _embed_texts

    return _embed_texts(*args, **kwargs)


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


def _map_isolated(
    items: list[_T],
    key_fn: Callable[[_T], str],
    work_fn: Callable[[_T], _R],
    max_w: int,
    on_ok: Callable[[_R], None],
    failed: list[dict[str, str]],
    *,
    on_progress: Callable[[str, int, int, str], None] | None = None,
) -> None:
    total = len(items)
    done = 0
    if len(items) <= 1 or max_w <= 1:
        for item in items:
            key = key_fn(item)
            try:
                on_ok(work_fn(item))
                done += 1
                if on_progress is not None:
                    on_progress(key, done, total, "ok")
            except Exception as exc:
                failed.append({"path": key, "error": str(exc)})
                done += 1
                if on_progress is not None:
                    on_progress(key, done, total, "failed")
        return
    with ThreadPoolExecutor(max_workers=min(max_w, len(items))) as pool:
        fut_map = {pool.submit(work_fn, item): key_fn(item) for item in items}
        for fut in as_completed(fut_map):
            key = fut_map[fut]
            try:
                on_ok(fut.result())
                done += 1
                if on_progress is not None:
                    on_progress(key, done, total, "ok")
            except Exception as exc:
                failed.append({"path": key, "error": str(exc)})
                done += 1
                if on_progress is not None:
                    on_progress(key, done, total, "failed")


@dataclass(frozen=True)
class _WorkItem:
    abs_path: Path
    rel_path: str
    existing_doc: DocRecord | None
    normalized_raw: str
    file_sha: str
    force_full: bool
    moved_from: str | None = None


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
    use_default_llm: bool = False,
    short_doc_max_chars: int = 300,
) -> tuple[str, bytes | None]:
    if not need_l1_refresh:
        assert existing_doc is not None
        if use_default_llm and tree.char_count <= short_doc_max_chars:
            reused_summary = fallback_extractive_summary(tree.body, max_chars=200) or tree.title
        elif not tree.body.strip() and existing_doc.doc_summary == existing_doc.title and tree.title:
            reused_summary = tree.title
        else:
            reused_summary = existing_doc.doc_summary
        if dry_run:
            return reused_summary, existing_doc.embedding_blob
        embed_stale = bool(embed_sig) and existing_doc.embed_sig != embed_sig
        blob_invalid = existing_doc.embedding_blob is None or (
            expected_embed_bytes is not None and len(existing_doc.embedding_blob) != expected_embed_bytes
        )
        if not embed_stale and not blob_invalid:
            return reused_summary, existing_doc.embedding_blob
        matcher.stats.l1_embeddings_generated += 1
        embed_input = build_l1_embed_input(
            title=tree.title, aliases=tree.aliases, tags=tree.tags,
            h2_titles=tree.h2_titles, doc_summary=reused_summary,
        )
        return reused_summary, pack_embedding(emb_fn(embed_input))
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
    use_default_llm: bool = False,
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
    is_relocated = existing_doc is not None and existing_doc.doc_path != rel_path
    if not full and existing_doc is not None and not is_relocated and existing_doc.file_sha256 == file_sha:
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

    l2_updated = (
        bool(dirty_units) or bool(matcher.deleted_keys())
        or matcher.inline_substantive_changed
    )
    need_l1 = full or existing_doc is None or not existing_doc.doc_summary or l2_updated
    ordered_sections = [matcher.matched[u.section_key] for u in tree.fold_units]
    eff_batch_emb = batch_emb_fn or (lambda txts: [emb_fn(t) for t in txts])
    if not dry_run and batch_emb_fn is not None and ordered_sections:
        with ThreadPoolExecutor(max_workers=1) as emb_pool:
            sec_fut = emb_pool.submit(
                _populate_section_embeddings,
                ordered_sections,
                existing_doc=existing_doc,
                full=full,
                dry_run=dry_run,
                embed_sig=embed_sig,
                batch_emb_fn=eff_batch_emb,
            )
            try:
                doc_summary, emb_blob = _compute_l1(
                    tree, matcher, existing_doc, need_l1, dry_run, doc_sum_fn, emb_fn,
                    embed_sig=embed_sig, expected_embed_bytes=expected_embed_bytes,
                    use_default_llm=use_default_llm,
                    short_doc_max_chars=idx_cfg.short_doc_direct_summary_chars,
                )
            except BaseException:
                sec_fut.cancel()
                raise
            final_sections = sec_fut.result()
    else:
        doc_summary, emb_blob = _compute_l1(
            tree, matcher, existing_doc, need_l1, dry_run, doc_sum_fn, emb_fn,
            embed_sig=embed_sig, expected_embed_bytes=expected_embed_bytes,
            use_default_llm=use_default_llm,
            short_doc_max_chars=idx_cfg.short_doc_direct_summary_chars,
        )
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
    status: Literal["created", "updated", "moved"] = (
        "moved" if is_relocated else ("created" if existing_doc is None else "updated")
    )
    return DocWorkResult(
        rel_path=rel_path, status=status,
        l1_refreshed=need_l1, stats=matcher.stats, doc=doc_rec,
        sections=final_sections,
        moved_from=existing_doc.doc_path if is_relocated else None,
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
            if exact_case_doc_exists(vault, rel_p):
                targets.append((abs_p, rel_p))
            elif store.get_doc(rel_p) is not None:
                deleted.append(rel_p)
        return targets, sorted(dict.fromkeys(deleted))

    targets = iter_indexable_docs(vault)
    on_disk = {rel_p for _, rel_p in targets}
    indexed = {item.doc_path for item in store.list_catalog_items()}
    return targets, sorted(indexed - on_disk)


def _is_doc_summary_stale(
    existing_doc: DocRecord | None,
    *,
    use_default_llm: bool,
    prev_meta_summary_sig: str,
    summary_sig: str,
) -> bool:
    return (
        use_default_llm
        and existing_doc is not None
        and (
            (bool(prev_meta_summary_sig) and prev_meta_summary_sig != summary_sig and not existing_doc.summary_sig)
            or (bool(existing_doc.summary_sig) and existing_doc.summary_sig != summary_sig)
        )
    )


def _prepare_work_items(
    targets: list[tuple[Path, str]],
    existing_docs: dict[str, DocRecord],
    *,
    full: bool,
    use_default_llm: bool,
    prev_meta_summary_sig: str,
    summary_sig: str,
) -> tuple[list[_WorkItem], list[str], list[dict[str, str]], dict[str, str]]:
    work_items: list[_WorkItem] = []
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
        doc_summary_stale = _is_doc_summary_stale(
            existing_doc,
            use_default_llm=use_default_llm,
            prev_meta_summary_sig=prev_meta_summary_sig,
            summary_sig=summary_sig,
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
    return work_items, skipped, failed, phase1_shas


def _move_rank(old_path: str, new_path: str) -> tuple[int, int, str]:
    old_p, new_p = Path(old_path), Path(new_path)
    return (0 if old_p.name == new_p.name else 1, 0 if old_p.parent == new_p.parent else 1, old_path)


def _match_moved_docs(
    work_items: list[_WorkItem],
    deleted_paths: list[str],
    store: IndexStore,
    *,
    idx_cfg: IndexingSettings,
    full: bool,
    use_default_llm: bool,
    prev_meta_summary_sig: str,
    summary_sig: str,
) -> tuple[list[_WorkItem], set[str]]:
    if full or not deleted_paths or not work_items:
        return work_items, set()
    deleted_docs = store.get_docs_map(deleted_paths)
    if not deleted_docs:
        return work_items, set()

    updated = list(work_items)
    claimed_deleted: set[str] = set()

    by_sha: dict[str, list[str]] = {}
    for op in deleted_paths:
        doc = deleted_docs.get(op)
        if doc is not None:
            by_sha.setdefault(doc.file_sha256, []).append(op)

    new_indices = [i for i, it in enumerate(updated) if it.existing_doc is None]
    for i in sorted(new_indices, key=lambda idx: updated[idx].rel_path):
        item = updated[i]
        cands = [op for op in by_sha.get(item.file_sha, []) if op not in claimed_deleted]
        if not cands:
            continue
        best_old = min(cands, key=lambda op: _move_rank(op, item.rel_path))
        claimed_deleted.add(best_old)
        old_doc = deleted_docs[best_old]
        stale = _is_doc_summary_stale(
            old_doc,
            use_default_llm=use_default_llm,
            prev_meta_summary_sig=prev_meta_summary_sig,
            summary_sig=summary_sig,
        )
        updated[i] = replace(
            item,
            existing_doc=old_doc,
            moved_from=best_old,
            force_full=full or stale,
        )

    overwrite_indices = [
        i
        for i, it in enumerate(updated)
        if it.existing_doc is not None
        and it.moved_from is None
        and it.existing_doc.file_sha256 != it.file_sha
    ]
    for i in sorted(overwrite_indices, key=lambda idx: updated[idx].rel_path):
        item = updated[i]
        cands = [op for op in by_sha.get(item.file_sha, []) if op not in claimed_deleted]
        if not cands:
            continue
        best_old = min(cands, key=lambda op: _move_rank(op, item.rel_path))
        claimed_deleted.add(best_old)
        old_doc = deleted_docs[best_old]
        stale = _is_doc_summary_stale(
            old_doc,
            use_default_llm=use_default_llm,
            prev_meta_summary_sig=prev_meta_summary_sig,
            summary_sig=summary_sig,
        )
        updated[i] = replace(
            item,
            existing_doc=old_doc,
            moved_from=best_old,
            force_full=full or stale,
        )

    rem_new = [i for i in new_indices if updated[i].moved_from is None]
    rem_del = [p for p in deleted_paths if p not in claimed_deleted and p in deleted_docs]
    if rem_new and rem_del:
        del_secs_map = store.get_sections_for_docs(rem_del)
        del_profiles: dict[str, tuple[dict[str, list[int]], int]] = {}
        for op in rem_del:
            sha_to_indices: dict[str, list[int]] = {}
            total_chars = 0
            sec_idx = 0
            for sec in del_secs_map.get(op, {}).values():
                if sec.char_count <= 0:
                    continue
                sigs: set[str] = set()
                if sec.anchor_norm_sha:
                    sigs.add(sec.anchor_norm_sha)
                if sec.raw_text:
                    sigs.add(sha256_text(normalize_section_text(sec.raw_text)))
                if not sigs:
                    continue
                for s in sigs:
                    sha_to_indices.setdefault(s, []).append(sec_idx)
                sec_idx += 1
                total_chars += sec.char_count
            if total_chars > 0:
                del_profiles[op] = (sha_to_indices, total_chars)

        if del_profiles:
            scored_pairs: list[tuple[float, tuple[int, int, str], str, int, str]] = []
            for i in rem_new:
                item = updated[i]
                tree = parse_document_tree(
                    item.rel_path,
                    item.normalized_raw,
                    min_h3_summary_chars=idx_cfg.min_h3_summary_chars,
                    min_direct_summary_chars=idx_cfg.min_direct_summary_chars,
                )
                new_units = [(u.norm_sha256, u.char_count) for u in tree.fold_units if u.raw_text]
                new_total = sum(c for _, c in new_units)
                if new_total <= 0:
                    continue
                for op, (sha_to_indices, old_total) in del_profiles.items():
                    used_old: set[int] = set()
                    matched_chars = 0
                    for sha, chars in new_units:
                        oidx = next(
                            (idx for idx in sha_to_indices.get(sha, ()) if idx not in used_old),
                            None,
                        )
                        if oidx is not None:
                            used_old.add(oidx)
                            matched_chars += chars
                    ratio = matched_chars / max(new_total, old_total)
                    if ratio >= 0.6:
                        scored_pairs.append(
                            (-ratio, _move_rank(op, item.rel_path), item.rel_path, i, op)
                        )

            scored_pairs.sort()
            assigned_new: set[int] = set()
            for _, _, _, i, op in scored_pairs:
                if i in assigned_new or op in claimed_deleted:
                    continue
                assigned_new.add(i)
                claimed_deleted.add(op)
                old_doc = deleted_docs[op]
                stale = _is_doc_summary_stale(
                    old_doc,
                    use_default_llm=use_default_llm,
                    prev_meta_summary_sig=prev_meta_summary_sig,
                    summary_sig=summary_sig,
                )
                updated[i] = replace(
                    updated[i],
                    existing_doc=old_doc,
                    moved_from=op,
                    force_full=full or stale,
                )

    return updated, claimed_deleted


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


def _commit_index_meta_if_clean(
    store: IndexStore,
    *,
    paths: list[str] | None,
    use_default_embed: bool,
    use_default_llm: bool,
    sig_prov: str,
    sig_model: str,
    sig_dims: int,
    embed_sig: str,
    prev_meta_summary_sig: str,
    summary_sig: str,
) -> None:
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
) -> tuple[list[str], list[dict[str, str]], list[str], list[str], set[str]]:
    stale_warnings: list[str] = []
    stale_paths: set[str] = set()
    reembedded: list[str] = []
    moved_entries: list[dict[str, str]] = []
    with file_lock(vault / ".aiwiki" / "index.lock"), IndexStore(vault, create_if_missing=True) as store:
        live_deleted = [
            rp for rp in deleted_paths
            if not exact_case_doc_exists(vault, rp)
        ]
        if live_deleted:
            store.delete_docs(live_deleted)

        for item, res in computed_results:
            if not exact_case_doc_exists(vault, item.rel_path):
                disk_sha = None
            else:
                try:
                    disk_sha = sha256_text(normalize_crlf(item.abs_path.read_text(encoding="utf-8")))
                except OSError:
                    disk_sha = None
            if disk_sha is None or disk_sha != item.file_sha:
                stale_paths.add(item.rel_path)
                stale_warnings.append(
                    f"Skipped committing {item.rel_path}: file modified or removed on disk during indexing."
                )
                continue
            buckets["l1_refreshed" if res.l1_refreshed else "l1_reused"].append(res.rel_path)
            stats.add_inplace(res.stats)
            if res.doc is not None:
                if (
                    res.moved_from is not None
                    and not exact_case_doc_exists(vault, res.moved_from)
                ):
                    store.move_doc(res.moved_from, res.doc, res.sections)
                    moved_entries.append({"from": res.moved_from, "to": res.rel_path})
                else:
                    store.upsert_doc(res.doc, res.sections)
                    buckets["created" if res.moved_from is not None else res.status].append(res.rel_path)
            else:
                buckets[res.status].append(res.rel_path)

        if heal_doc_updates:
            store.update_embeddings_batch(heal_doc_updates, embed_sig=embed_sig)
            stats.l1_embeddings_generated += len(heal_doc_updates)
            reembedded = sorted(p for p, _ in heal_doc_updates)
        if heal_sec_updates:
            store.update_section_embeddings_batch(heal_sec_updates)

        all_failed = dirty_failed + heal_failed
        if paths is not None and not all_failed and not stale_warnings:
            _commit_index_meta_if_clean(
                store,
                paths=paths,
                use_default_embed=use_default_embed,
                use_default_llm=use_default_llm,
                sig_prov=sig_prov,
                sig_model=sig_model,
                sig_dims=sig_dims,
                embed_sig=embed_sig,
                prev_meta_summary_sig=prev_meta_summary_sig,
                summary_sig=summary_sig,
            )

    return (
        live_deleted,
        sorted(moved_entries, key=lambda m: (m["to"], m["from"])),
        reembedded,
        stale_warnings,
        stale_paths,
    )


def _reconcile_vault_index(
    *,
    vault: Path,
    phase1_shas: dict[str, str],
    already_failed_paths: set[str],
    stale_paths: set[str],
    stale_warnings: list[str],
    prior_failed: bool,
    max_workers: int,
    sec_sum_fn: Callable[[str, list[FoldUnit]], dict[str, str]],
    doc_sum_fn: Callable[[ParsedDocumentTree, dict[str, str]], str],
    emb_fn: Callable[[str], list[float]],
    batch_emb_fn: Callable[[list[str]], list[list[float]]],
    cfg: Settings,
    embed_sig: str,
    summary_sig: str,
    expected_embed_bytes: int | None,
    use_default_embed: bool,
    use_default_llm: bool,
    sig_prov: str,
    sig_model: str,
    sig_dims: int,
    prev_meta_summary_sig: str,
    buckets: dict[str, list[str]],
    stats: IndexStats,
) -> tuple[list[str], list[str], list[str], int, int, list[dict[str, str]]]:
    protected = already_failed_paths | stale_paths
    with file_lock(vault / ".aiwiki" / "index.lock"), IndexStore(vault, create_if_missing=True) as store:
        disk_docs = iter_indexable_docs(vault)
        disk_map = {rel_p: abs_p for abs_p, rel_p in disk_docs}
        disk_paths = set(disk_map.keys())
        db_shas = store.list_doc_shas()
        db_paths = set(db_shas.keys())

        extra_db_docs = sorted(db_paths - disk_paths)
        if extra_db_docs:
            store.delete_docs(extra_db_docs)
        orphan_secs, orphan_fts = store.purge_orphan_sections()

        missing_paths = sorted(disk_paths - db_paths - protected)
        sha_mismatch_paths: list[str] = []
        for rel_p in sorted((disk_paths & db_paths) - protected):
            expected_sha = phase1_shas.get(rel_p)
            if expected_sha is None:
                try:
                    expected_sha = sha256_text(normalize_crlf(disk_map[rel_p].read_text(encoding="utf-8")))
                except OSError:
                    continue
            if db_shas[rel_p] != expected_sha:
                sha_mismatch_paths.append(rel_p)

        if not missing_paths and not sha_mismatch_paths:
            if not prior_failed and not stale_warnings:
                _commit_index_meta_if_clean(
                    store,
                    paths=None,
                    use_default_embed=use_default_embed,
                    use_default_llm=use_default_llm,
                    sig_prov=sig_prov,
                    sig_model=sig_model,
                    sig_dims=sig_dims,
                    embed_sig=embed_sig,
                    prev_meta_summary_sig=prev_meta_summary_sig,
                    summary_sig=summary_sig,
                )
            return extra_db_docs, [], [], orphan_secs, orphan_fts, []

    rec_items: list[_WorkItem] = []
    rec_failed: list[dict[str, str]] = []
    for rel_p in missing_paths + sha_mismatch_paths:
        abs_p = disk_map[rel_p]
        try:
            norm_raw = normalize_crlf(abs_p.read_text(encoding="utf-8"))
        except Exception as exc:
            rec_failed.append({"path": rel_p, "error": str(exc)})
            continue
        rec_items.append(
            _WorkItem(
                abs_path=abs_p,
                rel_path=rel_p,
                existing_doc=None,
                normalized_raw=norm_raw,
                file_sha=sha256_text(norm_raw),
                force_full=False,
            )
        )

    rec_results: list[tuple[_WorkItem, DocWorkResult]] = []

    def _run_fresh_item(item: _WorkItem) -> tuple[_WorkItem, DocWorkResult]:
        res = process_single_document(
            rel_path=item.rel_path,
            normalized_raw=item.normalized_raw,
            existing_doc=None,
            old_sections={},
            full=False,
            dry_run=False,
            sec_sum_fn=sec_sum_fn,
            doc_sum_fn=doc_sum_fn,
            emb_fn=emb_fn,
            batch_emb_fn=batch_emb_fn,
            settings=cfg,
            embed_sig=embed_sig,
            summary_sig=summary_sig,
            expected_embed_bytes=expected_embed_bytes,
            use_default_llm=use_default_llm,
        )
        return item, res

    _map_isolated(
        rec_items,
        lambda it: it.rel_path,
        _run_fresh_item,
        max(1, min(max_workers, len(rec_items))) if rec_items else 1,
        rec_results.append,
        rec_failed,
    )

    missing_set = set(missing_paths)
    mismatch_set = set(sha_mismatch_paths)
    rec_created: list[str] = []
    rec_rebuilt: list[str] = []

    with file_lock(vault / ".aiwiki" / "index.lock"), IndexStore(vault, create_if_missing=True) as store:
        for item, res in rec_results:
            if not exact_case_doc_exists(vault, item.rel_path):
                disk_sha = None
            else:
                try:
                    disk_sha = sha256_text(normalize_crlf(item.abs_path.read_text(encoding="utf-8")))
                except OSError:
                    disk_sha = None
            if disk_sha is None or disk_sha != item.file_sha:
                stale_warnings.append(
                    f"Skipped committing {item.rel_path}: file modified or removed on disk during reconciliation."
                )
                continue
            if res.doc is not None:
                store.upsert_doc(res.doc, res.sections)
                buckets["l1_refreshed" if res.l1_refreshed else "l1_reused"].append(res.rel_path)
                stats.add_inplace(res.stats)
                if item.rel_path in missing_set:
                    rec_created.append(item.rel_path)
                    buckets["created"].append(item.rel_path)
                elif item.rel_path in mismatch_set:
                    rec_rebuilt.append(item.rel_path)
                    buckets["updated"].append(item.rel_path)
                    if item.rel_path in buckets["skipped"]:
                        buckets["skipped"].remove(item.rel_path)

        if not prior_failed and not rec_failed and not stale_warnings:
            _commit_index_meta_if_clean(
                store,
                paths=None,
                use_default_embed=use_default_embed,
                use_default_llm=use_default_llm,
                sig_prov=sig_prov,
                sig_model=sig_model,
                sig_dims=sig_dims,
                embed_sig=embed_sig,
                prev_meta_summary_sig=prev_meta_summary_sig,
                summary_sig=summary_sig,
            )

    return extra_db_docs, sorted(rec_created), sorted(rec_rebuilt), orphan_secs, orphan_fts, rec_failed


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

    from aiwiki.providers.embeddings import get_embedding_signature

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
        work_items, skipped_docs, dirty_failed, phase1_shas = _prepare_work_items(
            targets,
            existing_docs,
            full=full,
            use_default_llm=use_default_llm,
            prev_meta_summary_sig=prev_meta_summary_sig,
            summary_sig=summary_sig,
        )
        work_items, claimed_deleted = _match_moved_docs(
            work_items,
            deleted_paths,
            store,
            idx_cfg=cfg.indexing,
            full=full,
            use_default_llm=use_default_llm,
            prev_meta_summary_sig=prev_meta_summary_sig,
            summary_sig=summary_sig,
        )
        unclaimed_deleted = [p for p in deleted_paths if p not in claimed_deleted]
        lookup_paths = [
            it.existing_doc.doc_path
            for it in work_items
            if not it.force_full and it.existing_doc is not None
        ]
        old_secs = store.get_sections_for_docs(lookup_paths) if lookup_paths else {}
        skipped_secs = (
            store.get_sections_for_docs(skipped_docs)
            if (not dry_run and use_default_embed and skipped_docs)
            else {}
        )

    # Phase 2: lock-free parallel compute (LLM summarization & embeddings).
    eff_w = workers if workers is not None else cfg.indexing.default_workers
    max_w = max(1, min(int(eff_w or 1), len(work_items))) if work_items else 1
    if max_w > 1 and len(work_items) > 1:
        work_items.sort(key=lambda it: -len(it.normalized_raw))
    heal_w = max(1, int(eff_w or 1))
    computed_results: list[tuple[_WorkItem, DocWorkResult]] = []

    def _run_item(item: _WorkItem) -> tuple[_WorkItem, DocWorkResult]:
        res = process_single_document(
            rel_path=item.rel_path,
            normalized_raw=item.normalized_raw,
            existing_doc=item.existing_doc,
            old_sections={} if (item.force_full or item.existing_doc is None) else old_secs.get(item.existing_doc.doc_path, {}),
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
            use_default_llm=use_default_llm,
        )
        return item, res

    _map_isolated(
        work_items,
        lambda it: it.rel_path,
        _run_item,
        max_w,
        computed_results.append,
        dirty_failed,
        on_progress=on_progress,
    )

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
        moved_entries: list[dict[str, str]] = []
        for _, res in computed_results:
            if res.status == "moved" and res.moved_from is not None:
                moved_entries.append({"from": res.moved_from, "to": res.rel_path})
            else:
                buckets[res.status].append(res.rel_path)
            buckets["l1_refreshed" if res.l1_refreshed else "l1_reused"].append(res.rel_path)
            stats.add_inplace(res.stats)
        final_deleted: list[str] = unclaimed_deleted
        final_moved = sorted(moved_entries, key=lambda m: (m["to"], m["from"]))
        reembedded: list[str] = []
        stale_warnings: list[str] = []
        all_failed = sorted(dirty_failed + heal_failed, key=lambda item: item["path"])
        reconciled_payload: dict[str, Any] = {
            "deleted": [],
            "created": [],
            "rebuilt": [],
            "orphan_sections_purged": 0,
            "orphan_fts_purged": 0,
        }
    else:
        final_deleted, final_moved, reembedded, stale_warnings, stale_paths = _commit_phase3(
            vault=vault,
            paths=paths,
            deleted_paths=unclaimed_deleted,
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
        prior_failed_list = dirty_failed + heal_failed
        if paths is None:
            already_failed_paths = {
                item["path"]
                for item in prior_failed_list
                if isinstance(item, dict) and item.get("path")
            }
            rec_deleted, rec_created, rec_rebuilt, rec_orphan_secs, rec_orphan_fts, rec_failed = _reconcile_vault_index(
                vault=vault,
                phase1_shas=phase1_shas,
                already_failed_paths=already_failed_paths,
                stale_paths=stale_paths,
                stale_warnings=stale_warnings,
                prior_failed=bool(prior_failed_list),
                max_workers=heal_w,
                sec_sum_fn=sec_sum_fn,
                doc_sum_fn=doc_sum_fn,
                emb_fn=emb_fn,
                batch_emb_fn=batch_emb_fn,
                cfg=cfg,
                embed_sig=embed_sig,
                summary_sig=summary_sig,
                expected_embed_bytes=expected_embed_bytes,
                use_default_embed=use_default_embed,
                use_default_llm=use_default_llm,
                sig_prov=sig_prov,
                sig_model=sig_model,
                sig_dims=sig_dims,
                prev_meta_summary_sig=prev_meta_summary_sig,
                buckets=buckets,
                stats=stats,
            )
            final_deleted = sorted(set(final_deleted) | set(rec_deleted))
            all_failed = sorted(prior_failed_list + rec_failed, key=lambda item: item["path"])
        else:
            rec_deleted, rec_created, rec_rebuilt, rec_orphan_secs, rec_orphan_fts = [], [], [], 0, 0
            all_failed = sorted(prior_failed_list, key=lambda item: item["path"])

        reconciled_payload = {
            "deleted": sorted(rec_deleted),
            "created": sorted(rec_created),
            "rebuilt": sorted(rec_rebuilt),
            "orphan_sections_purged": rec_orphan_secs,
            "orphan_fts_purged": rec_orphan_fts,
        }

    return {
        "vault_root": str(vault), "db_path": str(db_path), "dry_run": dry_run,
        "full": full, "workers": max_w if work_items else 0,
        "created": sorted(buckets["created"]), "updated": sorted(buckets["updated"]),
        "moved": final_moved,
        "deleted": final_deleted, "skipped": sorted(buckets["skipped"]), "reembedded": reembedded,
        "reconciled": reconciled_payload,
        "failed": all_failed,
        "warnings": stale_warnings,
        "l1_refreshed": sorted(buckets["l1_refreshed"]),
        "l1_reused": sorted(buckets["l1_reused"]), "stats": stats.to_dict(),
    }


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
        or rec.get("rebuilt")
        or rec.get("orphan_sections_purged")
        or rec.get("orphan_fts_purged")
    ):
        console.print(
            f"  [yellow]保底对齐：deleted={len(rec.get('deleted') or [])}, "
            f"created={len(rec.get('created') or [])}, rebuilt={len(rec.get('rebuilt') or [])}, "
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
