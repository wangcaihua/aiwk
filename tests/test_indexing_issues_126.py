"""TDD tests for indexing Issues 1, 2, 3, 4, and 6 (pipeline-core)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any

import httpx
from openai import APIStatusError
import pytest

from aiwiki.fs_utils import sha256_text
from aiwiki.indexing import get_summary_signature, index_vault
from aiwiki.indexing.models import map_isolated, read_live_doc_sha
import aiwiki.indexing.pipeline as pipeline_mod
from aiwiki.parsing import normalize_crlf
from aiwiki.providers.rpc import clear_provider_caches
from aiwiki.search import pack_embedding, unpack_embedding
from aiwiki.settings import IndexingSettings, Settings
from aiwiki.storage import IndexStore


def _long_doc(title: str, tag: str) -> str:
    body = f"Detailed technical discussion about {tag} covering architecture and benchmarks. " * 8
    return f"# {title}\n\n## {tag}\n\n{body}\n"


def _status_err(status_code: int, message: str) -> APIStatusError:
    req = httpx.Request("POST", "https://mock.local/v1/embeddings")
    resp = httpx.Response(status_code, request=req)
    return APIStatusError(message, response=resp, body=None)


# ---------------------------------------------------------------------------
# Issue 1: Actual embedding dimensions propagation & persistence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["reject_400", "silent_ignore", "larger_than_requested"])
def test_issue1_index_vault_records_actual_dims_and_skips_after_cache_clear(
    temp_vault: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    clear_provider_caches()
    try:
        (temp_vault / "docs" / "a.md").write_text(_long_doc("Alpha", "TopicA"), encoding="utf-8")
        (temp_vault / "docs" / "b.md").write_text(_long_doc("Beta", "TopicB"), encoding="utf-8")

        requested_dims = 8 if mode == "larger_than_requested" else 32
        actual_dims = 16 if mode == "larger_than_requested" else 8

        monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "echo")
        monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "openai")
        monkeypatch.setenv("AIWIKI_EMBED_MODEL", "text-embedding-3-small")
        monkeypatch.setenv("AIWIKI_API_KEY", "test-key")
        monkeypatch.setenv("AIWIKI_BASE_URL", "https://mock.local/v1")
        monkeypatch.setenv("EMBED_DIMS", str(requested_dims))

        embed_calls: list[dict[str, Any]] = []

        class FakeEmbeddings:
            def create(self, **kwargs: Any) -> Any:
                embed_calls.append(kwargs)
                if mode == "reject_400" and "dimensions" in kwargs:
                    raise _status_err(400, "Unknown parameter: dimensions")
                items = [
                    SimpleNamespace(index=i, embedding=[0.1 * (i + 1)] * actual_dims)
                    for i, _ in enumerate(kwargs["input"])
                ]
                return SimpleNamespace(data=items)

        fake_client = SimpleNamespace(embeddings=FakeEmbeddings())
        monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: fake_client)

        res1 = index_vault(temp_vault, workers=1)
        assert sorted(res1["created"]) == ["a.md", "b.md"]
        assert res1["failed"] == []

        with IndexStore(temp_vault, create_if_missing=False) as store:
            doc_a = store.get_doc("a.md")
            doc_b = store.get_doc("b.md")
            assert doc_a is not None and doc_b is not None
            expected_sig = f"openai:text-embedding-3-small:{actual_dims}"
            assert doc_a.embed_sig == expected_sig
            assert doc_b.embed_sig == expected_sig
            assert doc_a.embedding_blob is not None
            assert len(doc_a.embedding_blob) == actual_dims * 4
            secs_a = store.get_section_summaries("a.md")
            assert secs_a
            assert all(
                s.embedding_blob is not None and len(s.embedding_blob) == actual_dims * 4
                for s in secs_a.values()
            )
            meta = store.get_meta()
            assert meta["embed_dims"] == str(actual_dims)
            assert meta["embed_requested_dims"] == str(requested_dims)

        clear_provider_caches()
        embed_calls.clear()

        res2 = index_vault(temp_vault, workers=1)
        assert res2["reembedded"] == []
        assert sorted(res2["skipped"]) == ["a.md", "b.md"]
        assert embed_calls == []
    finally:
        clear_provider_caches()


def test_issue1_changing_embed_dims_on_dims_supporting_provider_triggers_auto_heal(
    temp_vault: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_caches()
    try:
        (temp_vault / "docs" / "a.md").write_text(_long_doc("Alpha", "TopicA"), encoding="utf-8")
        (temp_vault / "docs" / "b.md").write_text(_long_doc("Beta", "TopicB"), encoding="utf-8")

        monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "echo")
        monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "openai")
        monkeypatch.setenv("AIWIKI_EMBED_MODEL", "text-embedding-3-small")
        monkeypatch.setenv("AIWIKI_API_KEY", "test-key")
        monkeypatch.setenv("AIWIKI_BASE_URL", "https://mock.local/v1")
        monkeypatch.setenv("EMBED_DIMS", "16")

        class FakeEmbeddings:
            def create(self, **kwargs: Any) -> Any:
                dims = int(kwargs.get("dimensions", 16))
                items = [
                    SimpleNamespace(index=i, embedding=[0.25] * dims)
                    for i, _ in enumerate(kwargs["input"])
                ]
                return SimpleNamespace(data=items)

        fake_client = SimpleNamespace(embeddings=FakeEmbeddings())
        monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: fake_client)

        res1 = index_vault(temp_vault, workers=1)
        assert sorted(res1["created"]) == ["a.md", "b.md"]

        clear_provider_caches()
        monkeypatch.setenv("EMBED_DIMS", "32")

        res2 = index_vault(temp_vault, workers=1)
        assert sorted(res2["reembedded"]) == ["a.md", "b.md"]
        with IndexStore(temp_vault, create_if_missing=False) as store:
            doc_a = store.get_doc("a.md")
            assert doc_a is not None
            assert doc_a.embed_sig == "openai:text-embedding-3-small:32"
            assert doc_a.embedding_blob is not None and len(doc_a.embedding_blob) == 32 * 4
            meta = store.get_meta()
            assert meta["embed_dims"] == "32"
            assert meta["embed_requested_dims"] == "32"
    finally:
        clear_provider_caches()


# ---------------------------------------------------------------------------
# Issue 2: KeyboardInterrupt cancellation & periodic checkpoint commit
# ---------------------------------------------------------------------------


def test_issue2_map_isolated_keyboard_interrupt_cancels_queued_futures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import aiwiki.indexing.models as models_mod

    shutdown_calls: list[tuple[bool, bool]] = []

    class SpyExecutor(ThreadPoolExecutor):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(models_mod, "ThreadPoolExecutor", SpyExecutor)

    executed: list[int] = []

    def work(x: int) -> int:
        if x == 0:
            raise KeyboardInterrupt()
        time.sleep(0.05)
        executed.append(x)
        return x

    ok: list[int] = []
    failed: list[dict[str, str]] = []
    with pytest.raises(KeyboardInterrupt):
        map_isolated(list(range(20)), lambda x: f"k{x}", work, 2, ok.append, failed)

    assert shutdown_calls == [(False, True)]
    assert len(executed) < 5
    assert failed == []


def test_issue2_index_vault_checkpoint_commits_batches_and_flushes_on_interrupt(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    for i in range(1, 6):
        (temp_vault / "docs" / f"doc{i}.md").write_text(
            _long_doc(f"Title {i}", f"Section{i}"), encoding="utf-8"
        )

    base_cfg = Settings.load(temp_vault)
    cfg = replace(base_cfg, indexing=replace(base_cfg.indexing, commit_batch_size=2))

    orig_doc_sum = pipeline_mod.default_doc_summarizer
    orig_sec_sum = pipeline_mod.default_batch_section_summarizer
    llm_doc_calls: list[str] = []
    llm_sec_calls: list[str] = []
    batch1_flushed_mid_run = False

    def spy_sec_sum(title: str, units: Any, *, settings: Any = None) -> dict[str, str]:
        llm_sec_calls.append(title)
        return orig_sec_sum(title, units, settings=settings)

    def interrupt_on_4th(tree: Any, sec_map: dict[str, str], *, settings: Any = None) -> str:
        nonlocal batch1_flushed_mid_run
        llm_doc_calls.append(tree.title)
        if len(llm_doc_calls) == 3:
            # First batch of 2 docs must already be flushed to SQLite mid-run
            with IndexStore(temp_vault, create_if_missing=False) as store:
                if len(store.list_doc_shas()) == 2:
                    batch1_flushed_mid_run = True
        if len(llm_doc_calls) == 4:
            raise KeyboardInterrupt("user aborted")
        return orig_doc_sum(tree, sec_map, settings=settings)

    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", spy_sec_sum)
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", interrupt_on_4th)

    with pytest.raises(KeyboardInterrupt):
        index_vault(temp_vault, workers=1, settings=cfg)

    assert batch1_flushed_mid_run is True

    # 3 completed docs should be flushed (2 in batch 1 + 1 remaining buffered doc on interrupt),
    # while index_meta must NOT be committed yet.
    with IndexStore(temp_vault, create_if_missing=False) as store:
        committed_shas = store.list_doc_shas()
        assert len(committed_shas) == 3
        meta = store.get_meta()
        assert "embed_dims" not in meta
        assert "summary_sig" not in meta

    # Next run skips the 3 already-committed docs with 0 LLM calls for them
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", lambda tr, m, settings=None: (
        llm_doc_calls.append(tr.title) or orig_doc_sum(tr, m, settings=settings)
    ))
    llm_doc_calls.clear()
    llm_sec_calls.clear()

    res2 = index_vault(temp_vault, workers=1, settings=cfg)
    assert len(res2["skipped"]) == 3
    assert len(res2["created"]) == 2
    assert len(llm_doc_calls) == 2
    # Doc 4's L2 was staged before the KeyboardInterrupt, so only Doc 5 needs L2 LLM summarization
    assert llm_sec_calls == ["Title 5"]

    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert len(store.list_doc_shas()) == 5
        meta = store.get_meta()
        assert meta["embed_dims"] == "16"
        assert meta["summary_sig"]


# ---------------------------------------------------------------------------
# Issue 6: UnicodeDecodeError handling in read_live_doc_sha & Phase 3
# ---------------------------------------------------------------------------


def test_issue6_read_live_doc_sha_returns_none_on_invalid_utf8(temp_vault: Path) -> None:
    bad = temp_vault / "docs" / "bad.md"
    bad.write_bytes(b"\xff\xfe\xfd")
    assert read_live_doc_sha(temp_vault, bad, "bad.md") is None


def test_issue6_phase3_mid_run_invalid_utf8_does_not_crash_commit(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    (temp_vault / "docs" / "good.md").write_text(_long_doc("Good", "Alpha"), encoding="utf-8")
    race = temp_vault / "docs" / "race.md"
    race.write_text(_long_doc("Race", "Beta"), encoding="utf-8")

    orig_doc_sum = pipeline_mod.default_doc_summarizer

    def corrupt_during_compute(tree: Any, sec_map: dict[str, str], *, settings: Any = None) -> str:
        if tree.title == "Race":
            race.write_bytes(b"\xff\xfe\xfd")
        return orig_doc_sum(tree, sec_map, settings=settings)

    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", corrupt_during_compute)

    res = index_vault(temp_vault, workers=1)
    assert res["created"] == ["good.md"]
    assert any("race.md" in w for w in res["warnings"])
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_doc("good.md") is not None
        assert store.get_doc("race.md") is None


# ---------------------------------------------------------------------------
# Issue 3: Staged L2 preservation on L1 failure & cleanup on retry
# ---------------------------------------------------------------------------


def test_issue3_staged_l2_preserved_on_l1_failure_and_reused_on_retry(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    sec_a = "Detailed architecture explanation for section Alpha. " * 9
    sec_b = "Detailed benchmark analysis for section Beta. " * 9
    (temp_vault / "docs" / "doc.md").write_text(
        f"# Staged Doc\n\n## Alpha\n\n{sec_a}\n\n## Beta\n\n{sec_b}\n",
        encoding="utf-8",
    )

    orig_sec_sum = pipeline_mod.default_batch_section_summarizer
    orig_doc_sum = pipeline_mod.default_doc_summarizer
    sec_calls: list[int] = []
    doc_calls: list[int] = []

    def spy_sec_sum(title: str, units: Any, *, settings: Any = None) -> dict[str, str]:
        sec_calls.append(len(units))
        return orig_sec_sum(title, units, settings=settings)

    def failing_doc_sum(tree: Any, sec_map: dict[str, str], *, settings: Any = None) -> str:
        doc_calls.append(1)
        raise RuntimeError("L1 boom")

    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", spy_sec_sum)
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", failing_doc_sum)

    res1 = index_vault(temp_vault, workers=1)
    assert res1["failed"] == [{"path": "doc.md", "error": "L1 boom"}]
    assert sec_calls == [2]
    assert doc_calls == [1]

    sig = get_summary_signature(Settings.load(temp_vault))
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_doc("doc.md") is None
        staged = store.get_staged_sections(["doc.md"], summary_sig=sig)
        assert sorted(staged.get("doc.md", {})) == ["h2:Alpha", "h2:Beta"]

    # Retry with L1 fixed -> 0 L2 LLM calls, L1 regenerated, staged cleared
    sec_calls.clear()
    doc_calls.clear()

    def succeeding_doc_sum(tree: Any, sec_map: dict[str, str], *, settings: Any = None) -> str:
        doc_calls.append(1)
        return orig_doc_sum(tree, sec_map, settings=settings)

    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", succeeding_doc_sum)
    res2 = index_vault(temp_vault, workers=1)
    assert res2["created"] == ["doc.md"]
    assert res2["failed"] == []
    assert sec_calls == []
    assert doc_calls == [1]
    assert res2["stats"]["sections_summarized"] == 0
    assert res2["stats"]["sections_reused_exact"] == 2
    assert res2["stats"]["l1_summaries_generated"] == 1

    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_doc("doc.md") is not None
        assert store.get_staged_sections(["doc.md"], summary_sig=sig) == {}


def test_issue3_staged_l2_invalidated_when_summary_sig_changes(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    monkeypatch.setenv("AIWIKI_LLM_MODEL", "model-v1")
    sec_a = "Detailed architecture explanation for section Alpha. " * 9
    (temp_vault / "docs" / "doc.md").write_text(
        f"# Staged Sig\n\n## Alpha\n\n{sec_a}\n",
        encoding="utf-8",
    )

    orig_sec_sum = pipeline_mod.default_batch_section_summarizer
    orig_doc_sum = pipeline_mod.default_doc_summarizer
    sec_calls: list[int] = []

    def spy_sec_sum(title: str, units: Any, *, settings: Any = None) -> dict[str, str]:
        sec_calls.append(len(units))
        return orig_sec_sum(title, units, settings=settings)

    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", spy_sec_sum)
    monkeypatch.setattr(
        pipeline_mod,
        "default_doc_summarizer",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("L1 fail")),
    )

    res1 = index_vault(temp_vault, workers=1)
    assert len(res1["failed"]) == 1
    assert sec_calls == [1]

    # Change summary_sig via LLM_MODEL -> staged L2 from model-v1 must NOT be reused
    sec_calls.clear()
    monkeypatch.setenv("AIWIKI_LLM_MODEL", "model-v2")
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", orig_doc_sum)
    res2 = index_vault(temp_vault, workers=1)
    assert res2["created"] == ["doc.md"]
    assert sec_calls == [1]


# ---------------------------------------------------------------------------
# Issue 4: Guarded CAS heal commit
# ---------------------------------------------------------------------------


def test_issue4_guarded_cas_heal_skips_concurrently_updated_doc(
    temp_vault: Path,
    offline_providers: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    (temp_vault / "docs" / "doc.md").write_text(_long_doc("Target Doc", "Alpha"), encoding="utf-8")
    (temp_vault / "docs" / "other.md").write_text(_long_doc("Other Doc", "Gamma"), encoding="utf-8")
    res1 = index_vault(temp_vault, workers=1)
    assert sorted(res1["created"]) == ["doc.md", "other.md"]

    # Trigger auto-heal via EMBED_DIMS drift 16 -> 32
    monkeypatch.setenv("EMBED_DIMS", "32")
    orig_embed_text = pipeline_mod.embed_text
    concurrent_vec = [1.0] + [0.0] * 31
    concurrent_sec_vec = [0.0, 1.0] + [0.0] * 30
    raced = False

    def racing_embed_text(text: str, *, settings: Any = None) -> list[float]:
        nonlocal raced
        if not raced and "Target Doc" in text:
            raced = True
            new_text = _long_doc("Target Doc", "AlphaUpdated")
            doc_path = temp_vault / "docs" / "doc.md"
            doc_path.write_text(new_text, encoding="utf-8")
            new_sha = sha256_text(normalize_crlf(new_text))
            with IndexStore(temp_vault, create_if_missing=False) as store:
                cur_doc = store.get_doc("doc.md")
                cur_secs = list(store.get_section_summaries("doc.md").values())
                assert cur_doc is not None and cur_secs
                updated_doc = replace(
                    cur_doc,
                    file_sha256=new_sha,
                    doc_summary="Concurrent fresh summary",
                    embedding_blob=pack_embedding(concurrent_vec),
                    embed_sig="hash:hash:32",
                )
                updated_secs = [
                    replace(
                        s,
                        anchor_norm_sha="concurrent-sec-sha",
                        summary="Concurrent section summary",
                        embedding_blob=pack_embedding(concurrent_sec_vec),
                    )
                    for s in cur_secs
                ]
                store.upsert_doc(updated_doc, updated_secs)
        return orig_embed_text(text, settings=settings)

    monkeypatch.setattr(pipeline_mod, "embed_text", racing_embed_text)

    res2 = index_vault(temp_vault, workers=1)
    assert raced is True
    assert res2["reembedded"] == ["other.md"]
    assert res2["stats"]["l1_embeddings_generated"] == 1

    expected_new_sha = sha256_text((temp_vault / "docs" / "doc.md").read_text(encoding="utf-8"))
    with IndexStore(temp_vault, create_if_missing=False) as store:
        doc_after = store.get_doc("doc.md")
        assert doc_after is not None
        assert doc_after.file_sha256 == expected_new_sha
        assert doc_after.doc_summary == "Concurrent fresh summary"
        assert doc_after.embedding_blob is not None
        assert unpack_embedding(doc_after.embedding_blob) == pytest.approx(concurrent_vec)

        sec_after = store.get_section_summaries("doc.md")["h2:Alpha"]
        assert sec_after.embedding_blob is not None
        assert unpack_embedding(sec_after.embedding_blob) == pytest.approx(concurrent_sec_vec)

        other_after = store.get_doc("other.md")
        assert other_after is not None
        assert other_after.embed_sig == "hash:hash:32"
        assert other_after.embedding_blob is not None and len(other_after.embedding_blob) == 32 * 4
