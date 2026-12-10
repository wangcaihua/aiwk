"""Auto-healing of stale or missing embeddings on skipped documents."""

from __future__ import annotations

from aiwiki.indexing.models import IndexRunContext, build_section_embed_input, map_isolated
from aiwiki.parsing import parse_str_list
from aiwiki.search import build_l1_embed_input, pack_embedding
from aiwiki.storage import DocRecord, SectionRecord


def _select_stale_doc_targets(
    skipped_docs: list[str],
    existing_docs: dict[str, DocRecord],
    *,
    meta_differs: bool,
    embed_sig: str,
    expected_bytes: int,
) -> list[DocRecord]:
    return [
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


def _select_stale_section_jobs(
    skipped_docs: list[str],
    existing_docs: dict[str, DocRecord],
    skipped_secs: dict[str, dict[str, SectionRecord]],
    failed_heal_paths: set[str],
    *,
    meta_differs: bool,
    embed_sig: str,
    expected_bytes: int,
) -> list[tuple[str, list[SectionRecord]]]:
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
    return sec_jobs


def _heal_doc_embeddings(
    ctx: IndexRunContext,
    doc_targets: list[DocRecord],
    max_w: int,
    updates: list[tuple[str, bytes | None]],
    failed: list[dict[str, str]],
) -> None:
    def _embed_doc(doc: DocRecord) -> tuple[str, bytes | None]:
        fm = doc.frontmatter or {}
        txt = build_l1_embed_input(
            title=doc.title, aliases=parse_str_list(fm.get("aliases")),
            tags=parse_str_list(fm.get("tags")), h2_titles=doc.h2_titles, doc_summary=doc.doc_summary,
        )
        return doc.doc_path, pack_embedding(ctx.emb_fn(txt))

    map_isolated(doc_targets, lambda d: d.doc_path, _embed_doc, max_w, updates.append, failed)


def _heal_section_embeddings(
    ctx: IndexRunContext,
    sec_jobs: list[tuple[str, list[SectionRecord]]],
    max_w: int,
    updates: list[tuple[str, str, bytes | None]],
    failed: list[dict[str, str]],
) -> None:
    def _embed_doc_secs(job: tuple[str, list[SectionRecord]]) -> list[tuple[str, str, bytes | None]]:
        doc_path, secs = job
        vecs = ctx.batch_emb_fn([build_section_embed_input(s) for s in secs])
        return [(doc_path, s.section_key, pack_embedding(v)) for s, v in zip(secs, vecs)]

    map_isolated(sec_jobs, lambda j: j[0], _embed_doc_secs, max_w, updates.extend, failed)


def compute_auto_heal_updates(
    ctx: IndexRunContext,
    *,
    skipped_docs: list[str],
    existing_docs: dict[str, DocRecord],
    skipped_secs: dict[str, dict[str, SectionRecord]],
    meta: dict[str, str],
    max_w: int,
) -> tuple[list[tuple[str, bytes | None]], list[tuple[str, str, bytes | None]], list[dict[str, str]]]:
    """Re-embed skipped L1 docs and L2 sections whose embedding signature or dimensions drifted."""
    has_meta = all(k in meta for k in ("embed_provider", "embed_model", "embed_dims"))
    meta_differs = has_meta and (meta["embed_provider"], meta["embed_model"], meta["embed_dims"]) != (
        ctx.sig_prov, ctx.sig_model, str(ctx.sig_dims),
    )
    expected_bytes = 4 * ctx.sig_dims
    doc_targets = _select_stale_doc_targets(
        skipped_docs, existing_docs,
        meta_differs=meta_differs, embed_sig=ctx.embed_sig, expected_bytes=expected_bytes,
    )
    doc_updates: list[tuple[str, bytes | None]] = []
    sec_updates: list[tuple[str, str, bytes | None]] = []
    failed: list[dict[str, str]] = []
    if doc_targets:
        _heal_doc_embeddings(ctx, doc_targets, max_w, doc_updates, failed)

    sec_jobs = _select_stale_section_jobs(
        skipped_docs, existing_docs, skipped_secs, {item["path"] for item in failed},
        meta_differs=meta_differs, embed_sig=ctx.embed_sig, expected_bytes=expected_bytes,
    )
    if sec_jobs:
        _heal_section_embeddings(ctx, sec_jobs, max_w, sec_updates, failed)
    return doc_updates, sec_updates, failed
