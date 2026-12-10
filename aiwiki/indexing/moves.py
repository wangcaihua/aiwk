"""Two-stage detection of moved/renamed/overwritten documents against deleted index rows."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from aiwiki.fs_utils import sha256_text
from aiwiki.indexing.models import WorkItem, is_doc_summary_stale
from aiwiki.parsing import normalize_section_text, parse_document_tree
from aiwiki.settings import IndexingSettings
from aiwiki.storage import DocRecord, IndexStore, SectionRecord

_MIN_OVERLAP_RATIO = 0.6


@dataclass(frozen=True)
class _SigOpts:
    """Staleness inputs forwarded when binding a moved document."""

    full: bool
    use_default_llm: bool
    prev_meta_summary_sig: str
    summary_sig: str


def _move_rank(old_path: str, new_path: str) -> tuple[int, int, str]:
    old_p, new_p = Path(old_path), Path(new_path)
    return (0 if old_p.name == new_p.name else 1, 0 if old_p.parent == new_p.parent else 1, old_path)


def _bind_move(item: WorkItem, old_path: str, old_doc: DocRecord, opts: _SigOpts) -> WorkItem:
    stale = is_doc_summary_stale(
        old_doc,
        use_default_llm=opts.use_default_llm,
        prev_meta_summary_sig=opts.prev_meta_summary_sig,
        summary_sig=opts.summary_sig,
    )
    return replace(item, existing_doc=old_doc, moved_from=old_path, force_full=opts.full or stale)


def _match_exact_sha_group(
    indices: list[int],
    updated: list[WorkItem],
    by_sha: dict[str, list[str]],
    deleted_docs: dict[str, DocRecord],
    claimed: set[str],
    opts: _SigOpts,
) -> None:
    for i in sorted(indices, key=lambda idx: updated[idx].rel_path):
        item = updated[i]
        cands = [op for op in by_sha.get(item.file_sha, []) if op not in claimed]
        if not cands:
            continue
        best_old = min(cands, key=lambda op: _move_rank(op, item.rel_path))
        claimed.add(best_old)
        updated[i] = _bind_move(item, best_old, deleted_docs[best_old], opts)


def _doc_section_profile(
    sections: dict[str, SectionRecord],
) -> tuple[dict[str, list[int]], int]:
    """Map each section signature to section ordinals and sum the section characters."""
    sha_to_indices: dict[str, list[int]] = {}
    total_chars = 0
    sec_idx = 0
    for sec in sections.values():
        if sec.char_count <= 0:
            continue
        sigs = {s for s in (sec.anchor_norm_sha,) if s}
        if sec.raw_text:
            sigs.add(sha256_text(normalize_section_text(sec.raw_text)))
        if not sigs:
            continue
        for sig in sigs:
            sha_to_indices.setdefault(sig, []).append(sec_idx)
        sec_idx += 1
        total_chars += sec.char_count
    return sha_to_indices, total_chars


def _build_deleted_section_profiles(
    rem_del: list[str],
    del_secs_map: dict[str, dict[str, SectionRecord]],
) -> dict[str, tuple[dict[str, list[int]], int]]:
    profiles = {op: _doc_section_profile(del_secs_map.get(op, {})) for op in rem_del}
    return {op: prof for op, prof in profiles.items() if prof[1] > 0}


def _overlap_ratio(
    new_units: list[tuple[str, int]],
    sha_to_indices: dict[str, list[int]],
    old_total: int,
) -> float:
    new_total = sum(c for _, c in new_units)
    used_old: set[int] = set()
    matched_chars = 0
    for sha, chars in new_units:
        oidx = next((idx for idx in sha_to_indices.get(sha, ()) if idx not in used_old), None)
        if oidx is not None:
            used_old.add(oidx)
            matched_chars += chars
    return matched_chars / max(new_total, old_total)


def _score_overlap_pairs(
    rem_new: list[int],
    updated: list[WorkItem],
    del_profiles: dict[str, tuple[dict[str, list[int]], int]],
    idx_cfg: IndexingSettings,
) -> list[tuple[float, tuple[int, int, str], str, int, str]]:
    scored: list[tuple[float, tuple[int, int, str], str, int, str]] = []
    for i in rem_new:
        item = updated[i]
        try:
            tree = parse_document_tree(
                item.rel_path,
                item.normalized_raw,
                min_h3_summary_chars=idx_cfg.min_h3_summary_chars,
                min_direct_summary_chars=idx_cfg.min_direct_summary_chars,
            )
        except Exception:
            continue
        new_units = [(u.norm_sha256, u.char_count) for u in tree.fold_units if u.raw_text]
        if sum(c for _, c in new_units) <= 0:
            continue
        for op, (sha_to_indices, old_total) in del_profiles.items():
            ratio = _overlap_ratio(new_units, sha_to_indices, old_total)
            if ratio >= _MIN_OVERLAP_RATIO:
                scored.append((-ratio, _move_rank(op, item.rel_path), item.rel_path, i, op))
    return scored


def _match_section_overlap_moves(
    rem_new: list[int],
    rem_del: list[str],
    updated: list[WorkItem],
    deleted_docs: dict[str, DocRecord],
    claimed: set[str],
    store: IndexStore,
    idx_cfg: IndexingSettings,
    opts: _SigOpts,
) -> None:
    del_profiles = _build_deleted_section_profiles(rem_del, store.get_sections_for_docs(rem_del))
    if not del_profiles:
        return
    assigned_new: set[int] = set()
    for _, _, _, i, op in sorted(_score_overlap_pairs(rem_new, updated, del_profiles, idx_cfg)):
        if i in assigned_new or op in claimed:
            continue
        assigned_new.add(i)
        claimed.add(op)
        updated[i] = _bind_move(updated[i], op, deleted_docs[op], opts)


def _index_by_sha(deleted_paths: list[str], deleted_docs: dict[str, DocRecord]) -> dict[str, list[str]]:
    by_sha: dict[str, list[str]] = {}
    for op in deleted_paths:
        doc = deleted_docs.get(op)
        if doc is not None:
            by_sha.setdefault(doc.file_sha256, []).append(op)
    return by_sha


def match_moved_docs(
    work_items: list[WorkItem],
    deleted_paths: list[str],
    store: IndexStore,
    *,
    idx_cfg: IndexingSettings,
    full: bool,
    use_default_llm: bool,
    prev_meta_summary_sig: str,
    summary_sig: str,
) -> tuple[list[WorkItem], set[str]]:
    """Match moved/renamed/overwritten docs across `work_items` and `deleted_paths`."""
    if full or not deleted_paths or not work_items:
        return work_items, set()
    deleted_docs = store.get_docs_map(deleted_paths)
    if not deleted_docs:
        return work_items, set()

    opts = _SigOpts(full, use_default_llm, prev_meta_summary_sig, summary_sig)
    updated = list(work_items)
    claimed: set[str] = set()
    by_sha = _index_by_sha(deleted_paths, deleted_docs)

    new_indices = [i for i, it in enumerate(updated) if it.existing_doc is None]
    _match_exact_sha_group(new_indices, updated, by_sha, deleted_docs, claimed, opts)
    overwrite_indices = [
        i for i, it in enumerate(updated)
        if it.existing_doc is not None and it.moved_from is None and it.existing_doc.file_sha256 != it.file_sha
    ]
    _match_exact_sha_group(overwrite_indices, updated, by_sha, deleted_docs, claimed, opts)

    rem_new = [i for i in new_indices if updated[i].moved_from is None]
    rem_del = [p for p in deleted_paths if p not in claimed and p in deleted_docs]
    if rem_new and rem_del:
        _match_section_overlap_moves(rem_new, rem_del, updated, deleted_docs, claimed, store, idx_cfg, opts)
    return updated, claimed
