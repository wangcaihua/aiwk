"""Single-document L3 -> anti-churn -> L2 -> L1 processing and parallel work runner."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Callable, Literal

from aiwiki.fs_utils import sha256_text
from aiwiki.indexing.antichurn import IndexStats, SectionMatcher
from aiwiki.indexing.models import DocWorkResult, build_section_embed_input
from aiwiki.indexing.summarizers import fallback_extractive_summary
from aiwiki.parsing import FoldUnit, ParsedDocumentTree, normalize_crlf, parse_document_tree
from aiwiki.search import build_bm25_profile, build_l1_embed_input, pack_embedding
from aiwiki.settings import IndexingSettings, SearchSettings, Settings
from aiwiki.storage import DocRecord, SectionRecord


def _populate_section_embeddings(
    sections: list[SectionRecord],
    *,
    existing_doc: DocRecord | None,
    full: bool,
    dry_run: bool,
    embed_sig: str,
    batch_emb_fn: Callable[[list[str]], list[list[float]]],
) -> tuple[list[SectionRecord], int | None]:
    if dry_run or not sections:
        return sections, None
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
        inputs.append(build_section_embed_input(sec))
    if not need_idx:
        return sections, None
    vectors = batch_emb_fn(inputs)
    fresh_dims = len(vectors[0]) if vectors and vectors[0] else None
    updated = list(sections)
    for idx, vec in zip(need_idx, vectors):
        updated[idx] = replace(updated[idx], embedding_blob=pack_embedding(vec))
    return updated, fresh_dims


def _summarize_dirty_units(
    tree: ParsedDocumentTree,
    dirty_units: list[FoldUnit],
    matcher: SectionMatcher,
    dry_run: bool,
    sec_sum_fn: Callable[[str, list[FoldUnit]], dict[str, str]],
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
    tree: ParsedDocumentTree,
    matcher: SectionMatcher,
    existing_doc: DocRecord | None,
    need_l1_refresh: bool,
    dry_run: bool,
    doc_sum_fn: Callable[[ParsedDocumentTree, dict[str, str]], str],
    emb_fn: Callable[[str], list[float]],
    *,
    embed_sig: str = "",
    expected_embed_bytes: int | None = None,
    use_default_llm: bool = False,
    short_doc_max_chars: int = 300,
) -> tuple[str, bytes | None, int | None]:
    if not need_l1_refresh:
        if existing_doc is None:
            raise ValueError("existing_doc is required when need_l1_refresh is False")
        if use_default_llm and tree.char_count <= short_doc_max_chars:
            reused_summary = fallback_extractive_summary(tree.body, max_chars=200) or tree.title
        elif not tree.body.strip() and existing_doc.doc_summary == existing_doc.title and tree.title:
            reused_summary = tree.title
        else:
            reused_summary = existing_doc.doc_summary
        if dry_run:
            return reused_summary, existing_doc.embedding_blob, None
        embed_stale = bool(embed_sig) and existing_doc.embed_sig != embed_sig
        blob_invalid = existing_doc.embedding_blob is None or (
            expected_embed_bytes is not None and len(existing_doc.embedding_blob) != expected_embed_bytes
        )
        if not embed_stale and not blob_invalid:
            return reused_summary, existing_doc.embedding_blob, None
        matcher.stats.l1_embeddings_generated += 1
        embed_input = build_l1_embed_input(
            title=tree.title, aliases=tree.aliases, tags=tree.tags,
            h2_titles=tree.h2_titles, doc_summary=reused_summary,
        )
        vec = emb_fn(embed_input)
        return reused_summary, pack_embedding(vec), (len(vec) if vec else None)
    matcher.stats.l1_summaries_generated += 1
    matcher.stats.l1_embeddings_generated += 1
    if dry_run:
        return "[dry-run document summary]", existing_doc.embedding_blob if existing_doc else None, None
    doc_summary = doc_sum_fn(tree, {k: rec.summary for k, rec in matcher.matched.items()})
    embed_input = build_l1_embed_input(
        title=tree.title, aliases=tree.aliases, tags=tree.tags,
        h2_titles=tree.h2_titles, doc_summary=doc_summary,
    )
    vec = emb_fn(embed_input)
    return doc_summary, pack_embedding(vec), (len(vec) if vec else None)


def _read_normalized(rel_path: str, abs_path: Path | None, normalized_raw: str | None) -> str:
    if normalized_raw is None:
        if abs_path is None:
            raise ValueError(f"Either abs_path or normalized_raw is required for {rel_path}")
        return normalize_crlf(abs_path.read_text(encoding="utf-8"))
    return normalize_crlf(normalized_raw)


def _run_l1_and_sections(
    tree: ParsedDocumentTree,
    matcher: SectionMatcher,
    existing_doc: DocRecord | None,
    need_l1: bool,
    *,
    full: bool,
    dry_run: bool,
    doc_sum_fn: Callable[[ParsedDocumentTree, dict[str, str]], str],
    emb_fn: Callable[[str], list[float]],
    batch_emb_fn: Callable[[list[str]], list[list[float]]] | None,
    embed_sig: str,
    expected_embed_bytes: int | None,
    use_default_llm: bool,
    short_doc_max_chars: int,
) -> tuple[str, bytes | None, list[SectionRecord], int | None]:
    """Compute the L1 summary/embedding and L2 section embeddings, overlapping them when possible."""
    ordered_sections = [matcher.matched[u.section_key] for u in tree.fold_units]
    eff_batch_emb = batch_emb_fn or (lambda txts: [emb_fn(t) for t in txts])

    def _run_l1() -> tuple[str, bytes | None, int | None]:
        return _compute_l1(
            tree, matcher, existing_doc, need_l1, dry_run, doc_sum_fn, emb_fn,
            embed_sig=embed_sig, expected_embed_bytes=expected_embed_bytes,
            use_default_llm=use_default_llm, short_doc_max_chars=short_doc_max_chars,
        )

    def _run_sec_emb() -> tuple[list[SectionRecord], int | None]:
        return _populate_section_embeddings(
            ordered_sections, existing_doc=existing_doc, full=full,
            dry_run=dry_run, embed_sig=embed_sig, batch_emb_fn=eff_batch_emb,
        )

    if dry_run or batch_emb_fn is None or not ordered_sections:
        doc_summary, emb_blob, l1_dims = _run_l1()
        final_sections, sec_dims = _run_sec_emb()
        return doc_summary, emb_blob, final_sections, (l1_dims if l1_dims is not None else sec_dims)
    with ThreadPoolExecutor(max_workers=1) as emb_pool:
        sec_fut = emb_pool.submit(_run_sec_emb)
        try:
            doc_summary, emb_blob, l1_dims = _run_l1()
        except BaseException:
            sec_fut.cancel()
            raise
        final_sections, sec_dims = sec_fut.result()
        return doc_summary, emb_blob, final_sections, (l1_dims if l1_dims is not None else sec_dims)


def _make_staged_section_record(unit: FoldUnit, summary: str) -> SectionRecord:
    return SectionRecord(
        section_key=unit.section_key,
        heading_path=unit.heading_path,
        level=unit.level,
        anchor_norm_sha=unit.norm_sha256,
        anchor_norm_text=unit.norm_text,
        char_count=unit.char_count,
        is_summarized=True,
        summary=summary,
        raw_text=unit.raw_text,
    )


def _match_staged_sections(
    dirty_units: list[FoldUnit],
    staged_sections: dict[str, SectionRecord] | None,
    matcher: SectionMatcher,
) -> tuple[list[FoldUnit], int]:
    if not staged_sections:
        return list(dirty_units), 0
    claimed: set[str] = set()
    remaining: list[FoldUnit] = []
    staged_hits = 0
    for unit in dirty_units:
        staged = staged_sections.get(unit.section_key)
        if staged is not None and staged.anchor_norm_sha == unit.norm_sha256 and staged.summary:
            matcher.matched[unit.section_key] = _make_staged_section_record(unit, staged.summary)
            matcher.stats.sections_reused_exact += 1
            staged_hits += 1
            claimed.add(unit.section_key)
        else:
            remaining.append(unit)
    to_summarize: list[FoldUnit] = []
    for unit in remaining:
        hit = next(
            (
                (sk, st) for sk, st in staged_sections.items()
                if sk not in claimed and st.anchor_norm_sha == unit.norm_sha256 and st.summary
            ),
            None,
        )
        if hit is not None:
            hit_key, hit_staged = hit
            matcher.matched[unit.section_key] = _make_staged_section_record(unit, hit_staged.summary)
            matcher.stats.sections_reused_exact += 1
            staged_hits += 1
            claimed.add(hit_key)
        else:
            to_summarize.append(unit)
    return to_summarize, staged_hits


def _reconcile_embed_sig(embed_sig: str, emb_blob: bytes | None) -> str:
    """Ensure stored embed_sig reflects the actual embedding vector dimensionality."""
    if embed_sig and emb_blob is not None and len(emb_blob) % 4 == 0:
        actual_dims = len(emb_blob) // 4
        if actual_dims > 0 and embed_sig.count(":") >= 2:
            prefix, _, trailing = embed_sig.rpartition(":")
            if trailing != str(actual_dims):
                return f"{prefix}:{actual_dims}"
    return embed_sig


def _build_doc_record(
    rel_path: str,
    tree: ParsedDocumentTree,
    file_sha: str,
    doc_summary: str,
    emb_blob: bytes | None,
    *,
    embed_sig: str,
    summary_sig: str,
    srch_cfg: SearchSettings,
) -> DocRecord:
    bm25 = build_bm25_profile(
        doc_path=rel_path, title=tree.title, aliases=tree.aliases, tags=tree.tags,
        h2_titles=tree.h2_titles, doc_summary=doc_summary, settings=srch_cfg,
    )
    return DocRecord(
        doc_path=rel_path, top_dir=tree.top_dir, title=tree.title, frontmatter=tree.frontmatter,
        h2_titles=tree.h2_titles, file_sha256=file_sha, structure_sig=tree.structure_sig,
        char_count=tree.char_count, doc_summary=doc_summary, embedding_blob=emb_blob,
        bm25_profile=bm25, embed_sig=embed_sig, summary_sig=summary_sig,
    )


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
    staged_sections: dict[str, SectionRecord] | None = None,
    on_l2_ready: Callable[[list[SectionRecord]], None] | None = None,
) -> DocWorkResult:
    """Thread-safe per-document cascading pipeline: L3 -> (anti-churn) -> L2 -> L1."""
    norm_raw = _read_normalized(rel_path, abs_path, normalized_raw)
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
    to_summarize, staged_hits = _match_staged_sections(dirty_units, staged_sections, matcher)

    try:
        _summarize_dirty_units(tree, to_summarize, matcher, dry_run, sec_sum_fn)
    except Exception as exc:
        partial = getattr(exc, "_partial_summaries", None)
        partial_map = partial if isinstance(partial, dict) else {}
        if not dry_run and on_l2_ready is not None and (partial_map or staged_hits):
            partial_records: list[SectionRecord] = []
            for unit in dirty_units:
                if unit.section_key in matcher.matched:
                    partial_records.append(matcher.matched[unit.section_key])
                else:
                    summary = partial_map.get(unit.section_key)
                    if isinstance(summary, str) and summary.strip():
                        partial_records.append(_make_staged_section_record(unit, summary))
            if partial_records:
                on_l2_ready(partial_records)
        raise
    if not dry_run and on_l2_ready is not None and (to_summarize or staged_hits):
        on_l2_ready([matcher.matched[u.section_key] for u in dirty_units])
    l2_updated = bool(dirty_units) or bool(matcher.deleted_keys()) or matcher.inline_substantive_changed
    need_l1 = full or existing_doc is None or not existing_doc.doc_summary or l2_updated

    doc_summary, emb_blob, final_sections, fresh_embed_dims = _run_l1_and_sections(
        tree, matcher, existing_doc, need_l1,
        full=full, dry_run=dry_run, doc_sum_fn=doc_sum_fn, emb_fn=emb_fn,
        batch_emb_fn=batch_emb_fn, embed_sig=embed_sig,
        expected_embed_bytes=expected_embed_bytes, use_default_llm=use_default_llm,
        short_doc_max_chars=idx_cfg.short_doc_direct_summary_chars,
    )
    effective_embed_sig = _reconcile_embed_sig(embed_sig, emb_blob)
    doc_rec = _build_doc_record(
        rel_path, tree, file_sha, doc_summary, emb_blob,
        embed_sig=effective_embed_sig, summary_sig=summary_sig, srch_cfg=srch_cfg,
    )
    status: Literal["created", "updated", "moved"] = (
        "moved" if is_relocated else ("created" if existing_doc is None else "updated")
    )
    return DocWorkResult(
        rel_path=rel_path, status=status, l1_refreshed=need_l1,
        stats=matcher.stats, doc=doc_rec, sections=final_sections,
        moved_from=existing_doc.doc_path if is_relocated else None,
        fresh_embed_dims=fresh_embed_dims,
    )
