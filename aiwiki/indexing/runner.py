"""Parallel, error-isolated execution of `process_single_document` over queued work items."""

from __future__ import annotations

import threading
from typing import Callable

from aiwiki.indexing.doc_processor import process_single_document
from aiwiki.indexing.models import DocWorkResult, IndexRunContext, WorkItem, map_isolated
from aiwiki.storage import SectionRecord


def merge_staged_l2_snapshot(
    in_flight_l2: dict[str, list[SectionRecord]],
    in_flight_lock: threading.Lock,
    staged_on_failure: dict[str, list[SectionRecord]],
) -> dict[str, list[SectionRecord]]:
    """Combine active in-flight L2 records and failed-doc L2 records for interrupt flush."""
    with in_flight_lock:
        merged: dict[str, list[SectionRecord]] = {
            k: list(v) for k, v in in_flight_l2.items() if v
        }
    for k, v in staged_on_failure.items():
        if v:
            merged[k] = list(v)
    return merged


def run_work_items(
    ctx: IndexRunContext,
    items: list[WorkItem],
    old_secs: dict[str, dict[str, SectionRecord]],
    *,
    max_workers: int,
    failed: list[dict[str, str]],
    on_progress: Callable[[str, int, int, str], None] | None = None,
    staged_secs: dict[str, dict[str, SectionRecord]] | None = None,
    on_result: Callable[[WorkItem, DocWorkResult], None] | None = None,
    staged_on_failure: dict[str, list[SectionRecord]] | None = None,
    in_flight_l2: dict[str, list[SectionRecord]] | None = None,
    in_flight_lock: threading.Lock | None = None,
    effective_ctx_fn: Callable[[], IndexRunContext] | None = None,
) -> list[tuple[WorkItem, DocWorkResult]]:
    """Process a batch of `WorkItem`s using `ctx` with per-item error isolation."""
    results: list[tuple[WorkItem, DocWorkResult]] = []
    stage_lock = threading.Lock()
    flight_lock = in_flight_lock or stage_lock

    def _run_item(item: WorkItem) -> tuple[WorkItem, DocWorkResult]:
        cur_ctx = effective_ctx_fn() if effective_ctx_fn is not None else ctx
        item_old_secs = (
            {}
            if (item.force_full or item.existing_doc is None)
            else old_secs.get(item.existing_doc.doc_path, {})
        )
        item_staged_secs = (staged_secs or {}).get(item.rel_path) if staged_secs else None
        ready_l2: list[SectionRecord] = []

        def _on_l2_ready(secs: list[SectionRecord]) -> None:
            ready_l2.clear()
            ready_l2.extend(secs)
            if in_flight_l2 is not None and ready_l2:
                with flight_lock:
                    in_flight_l2[item.rel_path] = list(ready_l2)

        need_l2_cb = staged_on_failure is not None or in_flight_l2 is not None
        try:
            res = process_single_document(
                rel_path=item.rel_path,
                normalized_raw=item.normalized_raw,
                existing_doc=item.existing_doc,
                old_sections=item_old_secs,
                full=item.force_full,
                dry_run=cur_ctx.dry_run,
                sec_sum_fn=cur_ctx.sec_sum_fn,
                doc_sum_fn=cur_ctx.doc_sum_fn,
                emb_fn=cur_ctx.emb_fn,
                batch_emb_fn=cur_ctx.batch_emb_fn,
                settings=cur_ctx.cfg,
                embed_sig=cur_ctx.embed_sig,
                summary_sig=cur_ctx.summary_sig,
                expected_embed_bytes=cur_ctx.expected_embed_bytes,
                use_default_llm=cur_ctx.use_default_llm,
                staged_sections=item_staged_secs,
                on_l2_ready=_on_l2_ready if need_l2_cb else None,
            )
        except BaseException:
            if staged_on_failure is not None and ready_l2:
                with stage_lock:
                    staged_on_failure[item.rel_path] = list(ready_l2)
            if in_flight_l2 is not None:
                with flight_lock:
                    in_flight_l2.pop(item.rel_path, None)
            raise
        if in_flight_l2 is not None:
            with flight_lock:
                in_flight_l2.pop(item.rel_path, None)
        return item, res

    def _on_ok(pair: tuple[WorkItem, DocWorkResult]) -> None:
        results.append(pair)
        if on_result is not None:
            on_result(pair[0], pair[1])

    map_isolated(
        items,
        lambda it: it.rel_path,
        _run_item,
        max_workers,
        _on_ok,
        failed,
        on_progress=on_progress,
    )
    return results
