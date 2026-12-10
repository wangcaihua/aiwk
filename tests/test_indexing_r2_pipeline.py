"""Round-2 TDD tests for pipeline hardening (models, doc_processor, runner, commit, pipeline, reconcile)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import sqlite3
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from aiwiki.errors import ProviderRateLimitError
from aiwiki.fs_utils import sha256_text
from aiwiki.indexing import get_summary_signature, index_vault, process_single_document
from aiwiki.indexing.antichurn import IndexStats
from aiwiki.indexing.commit import commit_computed_batch, commit_index_meta_if_clean
from aiwiki.indexing.models import DocWorkResult, WorkItem, map_isolated
import aiwiki.indexing.models as models_mod
import aiwiki.indexing.pipeline as pipeline_mod
import aiwiki.indexing.summarizers as summarizers_mod
from aiwiki.parsing import normalize_crlf
from aiwiki.providers.rpc import clear_provider_caches
from aiwiki.settings import IndexingSettings, ProviderSettings, Settings
from aiwiki.storage import IndexStore


def _long_doc(title: str, *tags: str) -> str:
    sections = []
    for tag in tags:
        body = (
            f"Detailed technical discussion about {tag} covering architecture, memory layout, "
            f"quantization bounds, and runtime tradeoffs across kernels. " * 6
        )
        sections.append(f"## {tag}\n\n{body}\n")
    return f"# {title}\n\n" + "\n".join(sections)


# ---------------------------------------------------------------------------
# 1. Checkpoint failure safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: TimeoutError("lock timeout"),
        lambda: sqlite3.OperationalError("database is locked"),
    ],
)
def test_r2_checkpoint_failure_retains_pending_and_commits_in_phase3(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
    exc_factory: Any,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    for name in ("a", "b", "c"):
        (temp_vault / "docs" / f"{name}.md").write_text(
            _long_doc(f"Title {name.upper()}", f"Topic{name.upper()}"),
            encoding="utf-8",
        )

    base_cfg = Settings.load(temp_vault)
    cfg = replace(base_cfg, indexing=replace(base_cfg.indexing, commit_batch_size=2))

    orig_commit_batch = pipeline_mod.commit_computed_batch
    calls = 0

    def flaky_commit_batch(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise exc_factory()
        orig_commit_batch(*args, **kwargs)

    monkeypatch.setattr(pipeline_mod, "commit_computed_batch", flaky_commit_batch)

    res = index_vault(temp_vault, workers=1, settings=cfg)
    assert calls >= 1
    assert res["failed"] == []
    assert sorted(res["created"]) == ["a.md", "b.md", "c.md"]
    assert res["stats"]["l1_summaries_generated"] == 3

    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert sorted(store.list_doc_shas()) == ["a.md", "b.md", "c.md"]
        meta = store.get_meta()
        assert meta["embed_dims"] == "16"
        assert meta["summary_sig"]


# ---------------------------------------------------------------------------
# 2. Atomic batch commit
# ---------------------------------------------------------------------------


def test_r2_atomic_batch_commit_rolls_back_sqlite_and_stats_on_error(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    cfg = Settings.load(temp_vault)
    ctx = pipeline_mod._build_context(temp_vault, cfg, None, None, None, False)

    batch: list[tuple[WorkItem, DocWorkResult]] = []
    for name in ("a.md", "b.md"):
        p = temp_vault / "docs" / name
        raw = normalize_crlf(_long_doc(name, f"Sec{name}"))
        p.write_text(raw, encoding="utf-8")
        res = process_single_document(
            rel_path=name,
            normalized_raw=raw,
            existing_doc=None,
            old_sections={},
            full=False,
            dry_run=False,
            sec_sum_fn=ctx.sec_sum_fn,
            doc_sum_fn=ctx.doc_sum_fn,
            emb_fn=ctx.emb_fn,
            batch_emb_fn=ctx.batch_emb_fn,
            settings=cfg,
            embed_sig=ctx.embed_sig,
            summary_sig=ctx.summary_sig,
            expected_embed_bytes=ctx.expected_embed_bytes,
            use_default_llm=ctx.use_default_llm,
        )
        item = WorkItem(
            abs_path=p,
            rel_path=name,
            existing_doc=None,
            normalized_raw=raw,
            file_sha=sha256_text(raw),
            force_full=False,
        )
        batch.append((item, res))

    orig_upsert = IndexStore.upsert_doc
    upsert_count = 0

    def fail_on_second(self: IndexStore, doc: Any, sections: Any) -> None:
        nonlocal upsert_count
        upsert_count += 1
        if upsert_count == 2:
            raise RuntimeError("boom on second doc")
        orig_upsert(self, doc, sections)

    monkeypatch.setattr(IndexStore, "upsert_doc", fail_on_second)

    buckets: dict[str, list[str]] = {
        "created": [], "updated": [], "skipped": [], "l1_refreshed": [], "l1_reused": [],
    }
    stats = IndexStats()
    moved: list[dict[str, str]] = []
    warnings: list[str] = []
    stale_paths: set[str] = set()

    with pytest.raises(RuntimeError, match="boom on second doc"):
        commit_computed_batch(
            ctx, batch,
            buckets=buckets, stats=stats,
            moved_entries=moved, stale_warnings=warnings, stale_paths=stale_paths,
        )

    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.list_doc_shas() == {}
    assert buckets == {
        "created": [], "updated": [], "skipped": [], "l1_refreshed": [], "l1_reused": [],
    }
    assert stats.l1_summaries_generated == 0
    assert stats.sections_summarized == 0
    assert moved == [] and warnings == [] and stale_paths == set()

    monkeypatch.setattr(IndexStore, "upsert_doc", orig_upsert)
    commit_computed_batch(
        ctx, batch,
        buckets=buckets, stats=stats,
        moved_entries=moved, stale_warnings=warnings, stale_paths=stale_paths,
    )
    assert sorted(buckets["created"]) == ["a.md", "b.md"]
    assert stats.l1_summaries_generated == 2
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert sorted(store.list_doc_shas()) == ["a.md", "b.md"]


# ---------------------------------------------------------------------------
# 3. Fast KeyboardInterrupt + in-flight L2 flush
# ---------------------------------------------------------------------------


def test_r2_map_isolated_keyboard_interrupt_does_not_wait_for_blocked_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_calls: list[tuple[bool, bool]] = []

    class SpyExecutor(ThreadPoolExecutor):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(models_mod, "ThreadPoolExecutor", SpyExecutor)

    started_blocked = threading.Event()
    release_blocked = threading.Event()

    def work(x: int) -> int:
        if x == 1:
            started_blocked.set()
            release_blocked.wait(timeout=5.0)
            return x
        if x == 0:
            assert started_blocked.wait(timeout=2.0)
            raise KeyboardInterrupt("abort")
        return x

    ok: list[int] = []
    failed: list[dict[str, str]] = []
    t0 = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            map_isolated([1, 0, 2, 3], lambda x: f"k{x}", work, 2, ok.append, failed)
        elapsed = time.monotonic() - t0
    finally:
        release_blocked.set()

    assert elapsed < 0.5
    assert shutdown_calls == [(False, True)]
    assert failed == []


def test_r2_interrupt_flushes_completed_doc_and_in_flight_l2_mid_l1(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    (temp_vault / "docs" / "a.md").write_text(_long_doc("Doc A", "Alpha"), encoding="utf-8")
    (temp_vault / "docs" / "b.md").write_text(_long_doc("Doc B", "Beta1", "Beta2"), encoding="utf-8")
    (temp_vault / "docs" / "c.md").write_text(_long_doc("Doc C", "Gamma"), encoding="utf-8")

    orig_sec_sum = pipeline_mod.default_batch_section_summarizer
    orig_doc_sum = pipeline_mod.default_doc_summarizer

    a_committed = threading.Event()
    b_in_l1 = threading.Event()
    release_b = threading.Event()

    sec_calls: list[str] = []

    def spy_sec_sum(title: str, units: Any, *, settings: Any = None) -> dict[str, str]:
        sec_calls.append(title)
        return orig_sec_sum(title, units, settings=settings)

    def racing_doc_sum(tree: Any, sec_map: dict[str, str], *, settings: Any = None) -> str:
        if tree.title == "Doc B":
            b_in_l1.set()
            release_b.wait(timeout=5.0)
        elif tree.title == "Doc C":
            assert a_committed.wait(timeout=5.0)
            assert b_in_l1.wait(timeout=5.0)
            raise KeyboardInterrupt("interrupt while B is mid-L1")
        return orig_doc_sum(tree, sec_map, settings=settings)

    def on_progress(key: str, _done: int, _total: int, status: str) -> None:
        if key == "a.md" and status == "ok":
            a_committed.set()

    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", spy_sec_sum)
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", racing_doc_sum)

    try:
        with pytest.raises(KeyboardInterrupt):
            index_vault(temp_vault, workers=3, on_progress=on_progress)
    finally:
        release_b.set()

    sig = get_summary_signature(Settings.load(temp_vault))
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert "a.md" in store.list_doc_shas()
        assert store.get_doc("b.md") is None
        staged = store.get_staged_sections(["b.md"], summary_sig=sig)
        assert sorted(staged.get("b.md", {})) == ["h2:Beta1", "h2:Beta2"]

    sec_calls.clear()
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", orig_doc_sum)
    res2 = index_vault(temp_vault, workers=1)
    assert res2["skipped"] == ["a.md"]
    assert sorted(res2["created"]) == ["b.md", "c.md"]
    assert "Doc B" not in sec_calls
    assert sec_calls == []
    assert res2["stats"]["sections_summarized"] == 0
    assert res2["stats"]["sections_reused_exact"] == 3


# ---------------------------------------------------------------------------
# 4. Single-doc partial L2 batch failure
# ---------------------------------------------------------------------------


def test_r2_partial_l2_batch_failure_saves_completed_batches_for_retry(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    (temp_vault / "docs" / "doc.md").write_text(
        _long_doc("MultiBatch", "Sec1", "Sec2", "Sec3", "Sec4", "Sec5", "Sec6"),
        encoding="utf-8",
    )

    base_cfg = Settings.load(temp_vault)
    cfg = replace(
        base_cfg,
        indexing=replace(base_cfg.indexing, section_batch_max_items=2, section_batch_max_chars=50000),
        providers=replace(base_cfg.providers, llm_concurrency=1),
    )

    batch_calls: list[list[str]] = []

    def flaky_chat_json(
        _system: str, user_prompt: str, **_kwargs: Any
    ) -> dict[str, Any]:
        import re

        keys = re.findall(r"\[SECTION ([^\]]+)\]", user_prompt)
        if keys:
            batch_calls.append(keys)
            if len(batch_calls) == 3:
                raise ProviderRateLimitError("429 rate limited")
            return {"summaries": {k: f"Summary for {k}" for k in keys}}
        return {"summary": "Document summary"}

    monkeypatch.setattr(summarizers_mod, "chat_json", flaky_chat_json)

    res1 = index_vault(temp_vault, workers=1, settings=cfg)
    assert len(res1["failed"]) == 1
    assert res1["failed"][0]["path"] == "doc.md"
    assert len(batch_calls) == 3

    sig = get_summary_signature(cfg)
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_doc("doc.md") is None
        staged = store.get_staged_sections(["doc.md"], summary_sig=sig)
        assert sorted(staged.get("doc.md", {})) == [
            "h2:Sec1", "h2:Sec2", "h2:Sec3", "h2:Sec4",
        ]

    # Retry -> only remaining 2 sections are summarized; first 4 are reused with 0 LLM calls
    retry_keys: list[str] = []

    def ok_chat_json(_system: str, user_prompt: str, **_kwargs: Any) -> dict[str, Any]:
        import re

        keys = re.findall(r"\[SECTION ([^\]]+)\]", user_prompt)
        if keys:
            retry_keys.extend(keys)
            return {"summaries": {k: f"Summary for {k}" for k in keys}}
        return {"summary": "Document summary"}

    monkeypatch.setattr(summarizers_mod, "chat_json", ok_chat_json)

    res2 = index_vault(temp_vault, workers=1, settings=cfg)
    assert res2["created"] == ["doc.md"]
    assert res2["failed"] == []
    assert retry_keys == ["h2:Sec5", "h2:Sec6"]
    assert res2["stats"]["sections_reused_exact"] == 4
    assert res2["stats"]["sections_summarized"] == 2
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_staged_sections(["doc.md"], summary_sig=sig) == {}


# ---------------------------------------------------------------------------
# 5. map_isolated progress error safety
# ---------------------------------------------------------------------------


def test_r2_map_isolated_progress_error_safety() -> None:
    events: list[tuple[str, int, int, str]] = []

    def cb_ok_raises(key: str, done: int, total: int, status: str) -> None:
        events.append((key, done, total, status))
        if key == "a" and status == "ok":
            raise RuntimeError("ok callback failed")

    ok: list[str] = []
    failed: list[dict[str, str]] = []
    map_isolated(["a", "b"], lambda x: x, lambda x: x, 1, ok.append, failed, on_progress=cb_ok_raises)
    assert ok == ["a", "b"]
    assert failed == [{"path": "a", "error": "ok callback failed"}]
    assert events == [("a", 1, 2, "ok"), ("a", 1, 2, "failed"), ("b", 2, 2, "ok")]
    assert all(done <= total for _, done, total, _ in events)

    # Second raise inside on_progress(..., "failed") must NOT crash map_isolated
    events2: list[tuple[str, int, int, str]] = []

    def cb_both_raise(key: str, done: int, total: int, status: str) -> None:
        events2.append((key, done, total, status))
        if key == "a":
            raise RuntimeError(f"{status} boom")

    ok2: list[str] = []
    failed2: list[dict[str, str]] = []
    map_isolated(["a", "b"], lambda x: x, lambda x: x, 1, ok2.append, failed2, on_progress=cb_both_raise)
    assert ok2 == ["a", "b"]
    assert failed2 == [{"path": "a", "error": "ok boom"}]
    assert all(done <= total for _, done, total, _ in events2)


# ---------------------------------------------------------------------------
# 6. Actual dims calibration
# ---------------------------------------------------------------------------


def test_r2_reused_legacy_blob_does_not_pollute_observed_actual_dims(
    temp_vault: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_caches()
    try:
        (temp_vault / "docs" / "legacy.md").write_text(_long_doc("Legacy Old", "Alpha"), encoding="utf-8")
        # Create initial index at dim 16
        monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "echo")
        monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "openai")
        monkeypatch.setenv("AIWIKI_EMBED_MODEL", "text-embedding-3-small")
        monkeypatch.setenv("AIWIKI_API_KEY", "test-key")
        monkeypatch.setenv("AIWIKI_BASE_URL", "https://mock.local/v1")
        monkeypatch.setenv("EMBED_DIMS", "16")

        with IndexStore(temp_vault, create_if_missing=True) as store:
            pass

        # Direct unit check: reusing existing L1 & L2 blobs yields fresh_embed_dims is None
        cfg = Settings.load(temp_vault)
        ctx = pipeline_mod._build_context(temp_vault, cfg, None, None, None, False)
        raw = normalize_crlf(_long_doc("Legacy Old", "Alpha"))
        res_create = process_single_document(
            rel_path="legacy.md",
            normalized_raw=raw,
            existing_doc=None,
            old_sections={},
            full=False,
            dry_run=False,
            sec_sum_fn=lambda _t, u: {x.section_key: "sum" for x in u},
            doc_sum_fn=lambda _tr, _m: "doc sum",
            emb_fn=lambda _s: [0.5] * 16,
            batch_emb_fn=lambda txts: [[0.5] * 16 for _ in txts],
            settings=cfg,
            embed_sig=ctx.embed_sig,
            summary_sig=ctx.summary_sig,
            expected_embed_bytes=64,
            use_default_llm=False,
        )
        assert res_create.fresh_embed_dims == 16
        assert res_create.doc is not None

        # Title-only edit reuses L1 & L2 blobs without calling emb_fn -> fresh_embed_dims is None
        edited_raw = normalize_crlf(_long_doc("Legacy Renamed", "Alpha"))
        old_secs = {s.section_key: s for s in res_create.sections}
        res_reuse = process_single_document(
            rel_path="legacy.md",
            normalized_raw=edited_raw,
            existing_doc=res_create.doc,
            old_sections=old_secs,
            full=False,
            dry_run=False,
            sec_sum_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("no sec sum")),
            doc_sum_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("no doc sum")),
            emb_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("no emb_fn")),
            batch_emb_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("no batch_emb_fn")),
            settings=cfg,
            embed_sig=ctx.embed_sig,
            summary_sig=ctx.summary_sig,
            expected_embed_bytes=64,
            use_default_llm=False,
        )
        assert res_reuse.fresh_embed_dims is None
    finally:
        clear_provider_caches()


def test_r2_mid_phase2_fresh_dims_calibrates_subsequent_docs_and_healing(
    temp_vault: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_caches()
    try:
        (temp_vault / "docs" / "skip.md").write_text(_long_doc("Skip Doc", "SkipSec"), encoding="utf-8")
        (temp_vault / "docs" / "minor.md").write_text(_long_doc("Minor Old", "MinorSec"), encoding="utf-8")

        monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "echo")
        monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "openai")
        monkeypatch.setenv("AIWIKI_EMBED_MODEL", "text-embedding-3-small")
        monkeypatch.setenv("AIWIKI_API_KEY", "test-key")
        monkeypatch.setenv("AIWIKI_BASE_URL", "https://mock.local/v1")
        monkeypatch.setenv("EMBED_DIMS", "8")

        embed_calls: list[list[str]] = []

        class FakeEmbeddings:
            def create(self, **kwargs: Any) -> Any:
                embed_calls.append(list(kwargs["input"]))
                # Silently ignores requested dimensions and always returns 8-dim vectors
                items = [
                    SimpleNamespace(index=i, embedding=[0.1] * 8)
                    for i, _ in enumerate(kwargs["input"])
                ]
                return SimpleNamespace(data=items)

        fake_client = SimpleNamespace(embeddings=FakeEmbeddings())
        monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: fake_client)

        res1 = index_vault(temp_vault, workers=1)
        assert sorted(res1["created"]) == ["minor.md", "skip.md"]

        # Simulate cold process with EMBED_DIMS=32 (so initial ctx has sig_dims=32)
        clear_provider_caches()
        monkeypatch.setenv("EMBED_DIMS", "32")
        embed_calls.clear()

        # Make minor.md title-only edited (reuses L1/L2 blobs if calibrated to 8-dim!)
        (temp_vault / "docs" / "minor.md").write_text(
            _long_doc("Minor New Title", "MinorSec"), encoding="utf-8"
        )
        # Add a large new doc so descending sort runs fresh_first.md BEFORE minor.md
        (temp_vault / "docs" / "fresh_first.md").write_text(
            _long_doc("Fresh First", "LongA", "LongB", "LongC"), encoding="utf-8"
        )

        res2 = index_vault(temp_vault, workers=1)
        assert res2["created"] == ["fresh_first.md"]
        assert res2["updated"] == ["minor.md"]
        assert res2["skipped"] == ["skip.md"]
        assert res2["reembedded"] == []
        # Only fresh_first.md should have triggered embedding calls (no duplicate re-embeds on minor.md or skip.md!)
        embedded_texts = [t for batch in embed_calls for t in batch]
        assert embedded_texts
        assert not any("Minor" in t for t in embedded_texts)
        assert not any("Skip Doc" in t for t in embedded_texts)
    finally:
        clear_provider_caches()


# ---------------------------------------------------------------------------
# 7. staged_sections cross-heading reuse, Phase 4 reuse/save & orphan purge
# ---------------------------------------------------------------------------


def test_r2_staged_sections_cross_heading_sha_reuse(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    body = "Exact section content about attention tiling and SRAM bandwidth bounds. " * 6
    doc_p = temp_vault / "docs" / "doc.md"
    doc_p.write_text(f"# Title\n\n## Old Heading\n\n{body}\n", encoding="utf-8")

    orig_sec = pipeline_mod.default_batch_section_summarizer
    orig_doc = pipeline_mod.default_doc_summarizer
    sec_calls: list[int] = []

    def spy_sec(t: str, u: Any, *, settings: Any = None) -> dict[str, str]:
        sec_calls.append(len(u))
        return orig_sec(t, u, settings=settings)

    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", spy_sec)
    monkeypatch.setattr(
        pipeline_mod,
        "default_doc_summarizer",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("L1 fail")),
    )

    res1 = index_vault(temp_vault, workers=1)
    assert len(res1["failed"]) == 1
    assert sec_calls == [1]

    # Rename heading while keeping exact body, then restore L1 summarizer
    doc_p.write_text(f"# Title\n\n## New Heading\n\n{body}\n", encoding="utf-8")
    sec_calls.clear()
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", orig_doc)

    res2 = index_vault(temp_vault, workers=1)
    assert res2["created"] == ["doc.md"]
    assert sec_calls == []
    assert res2["stats"]["sections_summarized"] == 0
    assert res2["stats"]["sections_reused_exact"] == 1


def test_r2_phase4_reconcile_reuses_and_saves_staged_sections(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    (temp_vault / "docs" / "ok.md").write_text(_long_doc("OK", "Alpha"), encoding="utf-8")
    index_vault(temp_vault, workers=1)

    (temp_vault / "docs" / "missed.md").write_text(
        _long_doc("Missed", "Beta", "Gamma"), encoding="utf-8"
    )
    orig_prepare = pipeline_mod._prepare_work_items
    orig_sec = pipeline_mod.default_batch_section_summarizer
    orig_doc = pipeline_mod.default_doc_summarizer

    def drop_missed(*a: Any, **kw: Any) -> Any:
        items, skipped, failed, shas = orig_prepare(*a, **kw)
        return [it for it in items if it.rel_path != "missed.md"], skipped, failed, shas

    sec_calls: list[str] = []

    def spy_sec(t: str, u: Any, *, settings: Any = None) -> dict[str, str]:
        sec_calls.append(t)
        return orig_sec(t, u, settings=settings)

    def fail_missed_l1(tr: Any, m: dict[str, str], *, settings: Any = None) -> str:
        if tr.title == "Missed":
            raise RuntimeError("Phase 4 L1 fail")
        return orig_doc(tr, m, settings=settings)

    monkeypatch.setattr(pipeline_mod, "_prepare_work_items", drop_missed)
    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", spy_sec)
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", fail_missed_l1)

    res1 = index_vault(temp_vault, workers=1)
    assert res1["failed"] == [{"path": "missed.md", "error": "Phase 4 L1 fail"}]
    assert sec_calls == ["Missed"]

    sig = get_summary_signature(Settings.load(temp_vault))
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_doc("missed.md") is None
        staged = store.get_staged_sections(["missed.md"], summary_sig=sig)
        assert sorted(staged.get("missed.md", {})) == ["h2:Beta", "h2:Gamma"]

    # Retry still via Phase 4 -> reuses staged_sections with 0 L2 LLM calls and clears staged_sections
    sec_calls.clear()
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", orig_doc)

    res2 = index_vault(temp_vault, workers=1)
    assert res2["reconciled"]["created"] == ["missed.md"]
    assert sec_calls == []
    assert res2["stats"]["sections_reused_exact"] == 2
    assert res2["stats"]["sections_summarized"] == 0
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_doc("missed.md") is not None
        assert store.get_staged_sections(["missed.md"], summary_sig=sig) == {}


def test_r2_phase4_purges_orphaned_staged_sections_of_deleted_unindexed_doc(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    (temp_vault / "docs" / "ok.md").write_text(_long_doc("OK", "Alpha"), encoding="utf-8")
    ghost = temp_vault / "docs" / "ghost.md"
    ghost.write_text(_long_doc("Ghost", "Phantom"), encoding="utf-8")

    orig_doc = pipeline_mod.default_doc_summarizer

    def fail_ghost_l1(tr: Any, m: dict[str, str], *, settings: Any = None) -> str:
        if tr.title == "Ghost":
            raise RuntimeError("ghost L1 fail")
        return orig_doc(tr, m, settings=settings)

    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", fail_ghost_l1)
    res1 = index_vault(temp_vault, workers=1)
    assert res1["failed"] == [{"path": "ghost.md", "error": "ghost L1 fail"}]

    sig = get_summary_signature(Settings.load(temp_vault))
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_doc("ghost.md") is None
        assert "ghost.md" in store.get_staged_sections(["ghost.md"], summary_sig=sig)

    ghost.unlink()
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", orig_doc)
    index_vault(temp_vault, workers=1)

    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_staged_sections(["ghost.md"], summary_sig=sig) == {}


# ---------------------------------------------------------------------------
# 8. commit_index_meta_if_clean in paths mode
# ---------------------------------------------------------------------------


def test_r2_commit_index_meta_paths_mode_uses_sql_checks_and_checks_section_blobs(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    (temp_vault / "docs" / "a.md").write_text(_long_doc("Doc A", "Alpha"), encoding="utf-8")
    (temp_vault / "docs" / "b.md").write_text(_long_doc("Doc B", "Beta"), encoding="utf-8")
    index_vault(temp_vault, workers=1)

    ctx = pipeline_mod._build_context(temp_vault, Settings.load(temp_vault), None, None, None, False)

    def forbid_list_search(_self: IndexStore, _prefix: str | None = None) -> list[Any]:
        raise AssertionError("commit_index_meta_if_clean must not call list_search_records()")

    monkeypatch.setattr(IndexStore, "list_search_records", forbid_list_search)

    with IndexStore(temp_vault, create_if_missing=False) as store:
        store.set_meta({"embed_dims": "sentinel", "summary_sig": "sentinel"})
        # Corrupt b.md's section embedding_blob (set to NULL) while doc_index blobs stay valid
        store._require_conn().execute(
            "UPDATE section_summaries SET embedding_blob = NULL WHERE doc_path = 'b.md'"
        )
        store._require_conn().commit()

        commit_index_meta_if_clean(store, replace(ctx, prev_meta_summary_sig="old"), paths=["a.md"])
        meta = store.get_meta()
        assert meta["embed_dims"] == "sentinel"
        assert meta["summary_sig"] == ctx.summary_sig

        # Restore valid 16-dim (64-byte) section embedding blob
        store._require_conn().execute(
            "UPDATE section_summaries SET embedding_blob = ? WHERE doc_path = 'b.md'",
            (b"\x00" * (16 * 4),),
        )
        store._require_conn().commit()

        commit_index_meta_if_clean(store, replace(ctx, prev_meta_summary_sig="old"), paths=["a.md"])
        meta2 = store.get_meta()
        assert meta2["embed_dims"] == "16"


# ---------------------------------------------------------------------------
# 9. dir_cache through read_live_doc_sha during batch commits
# ---------------------------------------------------------------------------


def test_r2_dir_cache_reduces_os_listdir_during_batch_commit(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    cfg = Settings.load(temp_vault)
    ctx = pipeline_mod._build_context(temp_vault, cfg, None, None, None, False)

    sub_dir = (temp_vault / "docs" / "sub").resolve()
    sub_dir.mkdir(parents=True, exist_ok=True)
    batch: list[tuple[WorkItem, DocWorkResult]] = []
    for i in range(8):
        rel = f"sub/d{i}.md"
        p = temp_vault / "docs" / rel
        raw = normalize_crlf(_long_doc(f"Doc {i}", f"Sec{i}"))
        p.write_text(raw, encoding="utf-8")
        res = process_single_document(
            rel_path=rel,
            normalized_raw=raw,
            existing_doc=None,
            old_sections={},
            full=False,
            dry_run=False,
            sec_sum_fn=ctx.sec_sum_fn,
            doc_sum_fn=ctx.doc_sum_fn,
            emb_fn=ctx.emb_fn,
            batch_emb_fn=ctx.batch_emb_fn,
            settings=cfg,
            embed_sig=ctx.embed_sig,
            summary_sig=ctx.summary_sig,
            expected_embed_bytes=ctx.expected_embed_bytes,
            use_default_llm=ctx.use_default_llm,
        )
        batch.append((
            WorkItem(p, rel, None, raw, sha256_text(raw), False),
            res,
        ))

    listdir_counts: dict[Path, int] = {}
    orig_listdir = os.listdir

    def spy_listdir(path: Any = ".") -> list[str]:
        p = Path(path).resolve()
        listdir_counts[p] = listdir_counts.get(p, 0) + 1
        return orig_listdir(path)

    monkeypatch.setattr("aiwiki.fs_utils.os.listdir", spy_listdir)

    buckets: dict[str, list[str]] = {
        "created": [], "updated": [], "skipped": [], "l1_refreshed": [], "l1_reused": [],
    }
    commit_computed_batch(
        ctx, batch,
        buckets=buckets, stats=IndexStats(),
        moved_entries=[], stale_warnings=[], stale_paths=set(),
    )

    assert len(buckets["created"]) == 8
    assert listdir_counts.get(sub_dir, 0) == 1
    assert listdir_counts.get((temp_vault / "docs").resolve(), 0) == 1
