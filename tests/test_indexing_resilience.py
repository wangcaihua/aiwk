"""Tests for indexing resilience (B2, B3, B6, B8, section raw_text/embeddings, lock-free commit)."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import sqlite3
import threading
import unicodedata

import pytest

from aiwiki.fs_utils import exact_case_doc_exists, file_lock, sha256_text
from aiwiki.indexing import (
    SectionMatcher,
    get_summary_signature,
    index_vault,
    process_single_document,
)
import aiwiki.indexing.pipeline as pipeline_mod
import aiwiki.indexing.summarizers as summarizers_mod
import aiwiki.providers.embeddings as embeddings_mod
from aiwiki.parsing import FoldKind, FoldUnit
from aiwiki.search import search_l1
from aiwiki.settings import IndexingSettings, ProviderSettings, Settings
from aiwiki.storage import IndexStore, SectionRecord
from aiwiki.vault.scaffold import scaffold as _scaffold_vault
from aiwiki.views import build_document_outline


def _long_section_doc(title: str, sec_a: str, sec_b: str | None = None) -> str:
    parts = [f"# {title}", "", "## Alpha", "", sec_a]
    if sec_b is not None:
        parts.extend(["", "## Beta", "", sec_b])
    return "\n".join(parts) + "\n"


def test_b8_truncate_head_tail_in_section_and_doc_summarizers(
    offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert summarizers_mod._truncate_head_tail("short", max_chars=100) == "short"
    assert summarizers_mod._truncate_head_tail("abcdef", max_chars=4) == "abcd"

    long_body = ("HEAD_TOKEN " * 300) + ("MID_NOISE " * 300) + ("TAIL_TOKEN " * 200)
    truncated = summarizers_mod._truncate_head_tail(long_body, max_chars=4000)
    assert len(truncated) <= 4000
    assert "\n...[中间内容已省略]...\n" in truncated
    assert truncated.startswith("HEAD_TOKEN")
    assert truncated.rstrip().endswith("TAIL_TOKEN")

    captured_batch: list[str] = []
    captured_single: list[str] = []
    captured_doc: list[str] = []

    def fake_chat_json(system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None, settings=None):
        if "各部分要点" in user:
            captured_doc.append(user)
            return {"summary": "Doc summary ok"}
        captured_batch.append(user)
        # Return empty summaries to force single-section fallback too
        return {"summaries": {}}

    def fake_chat_text(system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None, settings=None):
        captured_single.append(user)
        return "Single summary ok"

    monkeypatch.setattr(summarizers_mod, "chat_json", fake_chat_json)
    monkeypatch.setattr(summarizers_mod, "chat_text_sync", fake_chat_text)

    unit = FoldUnit(
        section_key="h2:Long",
        heading_path="Long",
        kind=FoldKind.H2_DIRECT,
        level=2,
        title="Long",
        start_line=1,
        end_line=20,
        raw_text=long_body,
        char_count=len(long_body),
        needs_summary=True,
    )
    res = summarizers_mod.default_batch_section_summarizer("Title", [unit])
    assert res["h2:Long"] == "Single summary ok"
    assert len(captured_batch) == 1
    assert "HEAD_TOKEN" in captured_batch[0] and "TAIL_TOKEN" in captured_batch[0]
    assert "...[中间内容已省略]..." in captured_batch[0]
    assert len(captured_single) == 1
    assert "HEAD_TOKEN" in captured_single[0] and "TAIL_TOKEN" in captured_single[0]
    assert "...[中间内容已省略]..." in captured_single[0]

    # Doc summarizer >8000 digest head+tail preservation
    from aiwiki.parsing import parse_document_tree

    big_sections = [
        f"## S{i}\n\n" + ("Detailed paragraph text for section digestion. " * 6)
        for i in range(60)
    ]
    tree = parse_document_tree("big.md", "# Big Doc\n\n" + "\n\n".join(big_sections))
    sec_map = {
        u.section_key: (
            f"FIRST_SEC_{idx} "
            if idx == 0
            else (f"LAST_SEC_{idx} " if idx == len(tree.fold_units) - 1 else "X " * 80)
        )
        for idx, u in enumerate(tree.fold_units)
    }
    doc_sum = summarizers_mod.default_doc_summarizer(tree, sec_map)
    assert doc_sum == "Doc summary ok"
    assert len(captured_doc) == 1
    assert len(captured_doc[0]) <= 8000
    assert "FIRST_SEC_0" in captured_doc[0]
    assert f"LAST_SEC_{len(tree.fold_units) - 1}" in captured_doc[0]
    assert "...[中间内容已省略]..." in captured_doc[0]


def test_b2_auto_heal_partial_failure_and_same_dim_provider_drift(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_dir = temp_vault / "docs"
    (docs_dir / "a.md").write_text("# Doc Alpha\n\nAlpha body summary.\n", encoding="utf-8")
    (docs_dir / "b.md").write_text("# Doc Beta\n\nBeta body summary.\n", encoding="utf-8")

    monkeypatch.setenv("EMBED_DIMS", "32")
    res1 = index_vault(temp_vault)
    assert sorted(res1["created"]) == ["a.md", "b.md"]

    with IndexStore(temp_vault, create_if_missing=False) as store:
        doc_a = store.get_doc("a.md")
        assert doc_a is not None
        assert doc_a.embed_sig == "hash:hash:32"
        assert store.get_meta()["embed_dims"] == "32"

    # Drift to EMBED_DIMS=64, but fail on b.md during auto-heal
    monkeypatch.setenv("EMBED_DIMS", "64")
    orig_embed_text = pipeline_mod.embed_text

    def flaky_embed_text(text: str, *, settings=None):
        if "Doc Beta" in text:
            raise RuntimeError("Transient embed outage on Beta")
        return orig_embed_text(text, settings=settings)

    monkeypatch.setattr(pipeline_mod, "embed_text", flaky_embed_text)
    res_partial = index_vault(temp_vault)
    assert res_partial["reembedded"] == ["a.md"]
    assert len(res_partial["failed"]) == 1
    assert res_partial["failed"][0]["path"] == "b.md"

    # CRITICAL: index_meta MUST still record old dims ("32") because b.md failed!
    with IndexStore(temp_vault, create_if_missing=False) as store:
        meta = store.get_meta()
        assert meta["embed_dims"] == "32"
        assert store.get_doc("a.md").embed_sig == "hash:hash:64"  # type: ignore[union-attr]
        assert store.get_doc("b.md").embed_sig == "hash:hash:32"  # type: ignore[union-attr]

    # Recover: next run heals only b.md and THEN commits index_meta to 64
    monkeypatch.setattr(pipeline_mod, "embed_text", orig_embed_text)
    res_recover = index_vault(temp_vault)
    assert res_recover["failed"] == []
    assert res_recover["reembedded"] == ["b.md"]
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_meta()["embed_dims"] == "64"
        assert store.get_doc("b.md").embed_sig == "hash:hash:64"  # type: ignore[union-attr]

    # Partial paths=["a.md"] on dims=128 must NOT overwrite index_meta while b.md is still at 64
    monkeypatch.setenv("EMBED_DIMS", "128")
    (docs_dir / "a.md").write_text("# Doc Alpha\n\nAlpha updated body.\n", encoding="utf-8")
    res_sub = index_vault(temp_vault, paths=["a.md"])
    assert res_sub["updated"] == ["a.md"]
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_meta()["embed_dims"] == "64"

    # Once b.md is also updated via paths=["b.md"], index_meta advances to 128
    res_sub_b = index_vault(temp_vault, paths=["b.md"])
    assert res_sub_b["reembedded"] == ["b.md"]
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_meta()["embed_dims"] == "128"

    # Same-dim embed_sig change (same 128 dims, different embed_sig on doc) triggers auto-heal
    with IndexStore(temp_vault, create_if_missing=False) as store:
        store.update_embeddings_batch(
            [("a.md", store.get_doc("a.md").embedding_blob)],  # type: ignore[union-attr]
            embed_sig="openai:text-embedding-3-small:128",
        )
    res_sig = index_vault(temp_vault)
    assert res_sig["reembedded"] == ["a.md"]
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_doc("a.md").embed_sig == "hash:hash:128"  # type: ignore[union-attr]


def test_b2_section_auto_heal_failure_prevents_meta_commit(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_dir = temp_vault / "docs"
    (docs_dir / "s.md").write_text("# Sec Doc\n\n## H2\n\nShort body.\n", encoding="utf-8")
    monkeypatch.setenv("EMBED_DIMS", "32")
    index_vault(temp_vault)

    monkeypatch.setenv("EMBED_DIMS", "64")
    monkeypatch.setattr(
        pipeline_mod,
        "embed_texts",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Section batch embed error")),
    )
    res = index_vault(temp_vault)
    assert len(res["failed"]) == 1
    assert res["failed"][0]["path"] == "s.md"
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_meta()["embed_dims"] == "32"


def test_b3_summary_signature_drift_failure_and_v2_upgrade(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    s1 = Settings(providers=ProviderSettings(llm_provider="echo", llm_model="m1", embed_provider="hash", embed_dims=16))
    s2 = Settings(providers=ProviderSettings(llm_provider="echo", llm_model="m2", embed_provider="hash", embed_dims=16))
    sig1 = get_summary_signature(s1)
    sig2 = get_summary_signature(s2)
    assert sig1.startswith("echo:m1:")
    assert sig2.startswith("echo:m2:")
    assert sig1 != sig2

    docs_dir = temp_vault / "docs"
    long_p = "Detailed transformer attention explanation for summary sig tests. " * 8
    (docs_dir / "a.md").write_text(_long_section_doc("Doc A", long_p), encoding="utf-8")
    (docs_dir / "b.md").write_text(_long_section_doc("Doc B", long_p), encoding="utf-8")

    monkeypatch.setenv("LLM_MODEL", "m1")
    res1 = index_vault(temp_vault)
    assert sorted(res1["created"]) == ["a.md", "b.md"]
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_meta()["summary_sig"] == sig1
        assert store.get_doc("a.md").summary_sig == sig1  # type: ignore[union-attr]

    # Switch model to m2, fail on Doc B during re-summarization
    monkeypatch.setenv("LLM_MODEL", "m2")
    orig_chat_json = summarizers_mod.chat_json

    def flaky_chat_json(system: str, user: str, temperature: float = 0.2, *, max_tokens=None, settings=None):
        if "Doc B" in user:
            raise RuntimeError("LLM error on Doc B")
        return orig_chat_json(system, user, temperature=temperature, max_tokens=max_tokens, settings=settings)

    monkeypatch.setattr(summarizers_mod, "chat_json", flaky_chat_json)
    res_drift_fail = index_vault(temp_vault)
    assert res_drift_fail["updated"] == ["a.md"]
    assert len(res_drift_fail["failed"]) == 1
    assert res_drift_fail["failed"][0]["path"] == "b.md"
    with IndexStore(temp_vault, create_if_missing=False) as store:
        # index_meta summary_sig MUST NOT advance while b.md failed!
        assert store.get_meta()["summary_sig"] == sig1
        assert store.get_doc("a.md").summary_sig == sig2  # type: ignore[union-attr]
        assert store.get_doc("b.md").summary_sig == sig1  # type: ignore[union-attr]

    # Recover: only b.md needs re-summarization, a.md is skipped
    monkeypatch.setattr(summarizers_mod, "chat_json", orig_chat_json)
    res_drift_ok = index_vault(temp_vault)
    assert res_drift_ok["skipped"] == ["a.md"]
    assert res_drift_ok["updated"] == ["b.md"]
    assert res_drift_ok["failed"] == []
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_meta()["summary_sig"] == sig2

    # Partial paths=["a.md"] on m3 must NOT commit summary_sig to m3 while b.md is still at m2
    monkeypatch.setenv("LLM_MODEL", "m3")
    sig3 = get_summary_signature(Settings.load(temp_vault))
    res_part = index_vault(temp_vault, paths=["a.md"])
    assert res_part["updated"] == ["a.md"]
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_meta()["summary_sig"] == sig2
    res_part_b = index_vault(temp_vault, paths=["b.md"])
    assert res_part_b["updated"] == ["b.md"]
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_meta()["summary_sig"] == sig3

    # Legacy v2 DB simulation: clear summary_sig from index_meta and doc_index
    with sqlite3.connect(str(temp_vault / ".aiwiki" / "index.db")) as conn:
        conn.execute("DELETE FROM index_meta WHERE key = 'summary_sig'")
        conn.execute("UPDATE doc_index SET summary_sig = ''")
    res_v2 = index_vault(temp_vault)
    assert sorted(res_v2["skipped"]) == ["a.md", "b.md"]
    assert res_v2["stats"]["l1_summaries_generated"] == 0
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_meta()["summary_sig"] == sig3


def test_section_raw_text_and_embedding_reuse(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    docs_dir = temp_vault / "docs"
    long_a = (
        "Distributed tensor parallelism partitions attention heads across GPUs cleanly "
        "and overlaps all-reduce communication with MLP matrix multiplications. " * 4
    )
    long_b = (
        "Pipeline parallelism splits transformer layers across stages and schedules microbatches "
        "in a one-forward-one-backward order to bound memory. " * 4
    )
    doc_path = docs_dir / "sec_test.md"
    doc_path.write_text(_long_section_doc("Sec Test", long_a, long_b) + "\n### Short\n\nInline text.\n", encoding="utf-8")

    res1 = index_vault(temp_vault)
    assert res1["created"] == ["sec_test.md"]
    with IndexStore(temp_vault, create_if_missing=False) as store:
        secs1 = store.get_section_summaries("sec_test.md")
        assert len(secs1) == 3
        for sec in secs1.values():
            assert sec.raw_text != ""
            assert sec.embedding_blob is not None
            assert len(sec.embedding_blob) == 16 * 4
        alpha_blob_1 = secs1["h2:Alpha"].embedding_blob

    # Minor edit on Beta -> Alpha is exact reused and keeps its embedding_blob without calling embed_texts for Alpha
    embed_batch_calls: list[list[str]] = []
    orig_embed_texts = pipeline_mod.embed_texts

    def spy_embed_texts(texts: list[str], *, settings=None):
        embed_batch_calls.append(list(texts))
        return orig_embed_texts(texts, settings=settings)

    monkeypatch.setattr(pipeline_mod, "embed_texts", spy_embed_texts)
    doc_path.write_text(
        _long_section_doc("Sec Test", long_a, "Completely rewritten Beta section about CUDA kernels. " * 5)
        + "\n### Short\n\nInline text.\n",
        encoding="utf-8",
    )
    res2 = index_vault(temp_vault)
    assert res2["updated"] == ["sec_test.md"]
    assert len(embed_batch_calls) == 1
    assert len(embed_batch_calls[0]) == 1  # Only Beta embedded; Alpha & Short reused!
    with IndexStore(temp_vault, create_if_missing=False) as store:
        secs2 = store.get_section_summaries("sec_test.md")
        assert secs2["h2:Alpha"].embedding_blob == alpha_blob_1
        assert "CUDA kernels" in secs2["h2:Beta"].raw_text
        assert secs2["h3:Beta > Short"].raw_text == "Inline text."

    # process_single_document direct call without batch_emb_fn falls back to emb_fn
    emb_calls: list[str] = []
    single_res = process_single_document(
        rel_path="direct.md",
        normalized_raw="# Direct\n\n## Only\n\nShort inline.\n",
        existing_doc=None,
        old_sections={},
        full=False,
        dry_run=False,
        sec_sum_fn=lambda t, u: {},
        doc_sum_fn=lambda tr, m: "Direct summary",
        emb_fn=lambda s: (emb_calls.append(s) or [1.0, 0.0]),
    )
    assert len(emb_calls) == 2  # 1 L1 doc + 1 inline section
    assert single_res.sections[0].raw_text == "Short inline."
    assert single_res.sections[0].embedding_blob is not None


def test_b6_outline_stale_detection(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    doc = temp_vault / "docs" / "note.md"
    doc.write_text("# Note\n\nInitial indexed text.\n", encoding="utf-8")

    # Unindexed -> stale is False
    out_unindexed = build_document_outline(temp_vault, "note.md", auto_index=False)
    assert out_unindexed["indexed"] is False
    assert out_unindexed["stale"] is False
    assert "[索引已过期]" not in out_unindexed["outline_markdown"]

    # Indexed -> stale is False
    index_vault(temp_vault)
    out_fresh = build_document_outline(temp_vault, "note.md", auto_index=False)
    assert out_fresh["indexed"] is True
    assert out_fresh["stale"] is False
    assert "[索引已过期]" not in out_fresh["outline_markdown"]

    # Modify on disk without re-indexing -> stale is True + warning banner
    doc.write_text("# Note\n\nModified on disk without indexing!\n", encoding="utf-8")
    out_stale = build_document_outline(temp_vault, "note.md", auto_index=False)
    assert out_stale["indexed"] is True
    assert out_stale["stale"] is True
    assert "> **[索引已过期]** 原文已变更，以下摘要可能滞后，建议运行 `aiwk index -p note.md`。" in out_stale["outline_markdown"]

    # auto_index=True clears staleness
    out_healed = build_document_outline(temp_vault, "note.md", auto_index=True)
    assert out_healed["stale"] is False
    assert "[索引已过期]" not in out_healed["outline_markdown"]


def test_lock_free_compute_and_midrun_disk_modification_race(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    docs_dir = temp_vault / "docs"
    long_txt = "Lock free compute verification paragraph with sufficient characters. " * 8
    f_ok = docs_dir / "ok.md"
    f_race = docs_dir / "race.md"
    f_gone = docs_dir / "gone.md"
    f_ok.write_text(_long_section_doc("OK", long_txt), encoding="utf-8")
    f_race.write_text(_long_section_doc("Race", long_txt), encoding="utf-8")
    f_gone.write_text(_long_section_doc("Gone", long_txt), encoding="utf-8")

    lock_acquired_in_compute: list[bool] = []
    lock_path = temp_vault / ".aiwiki" / "index.lock"

    def racing_sec_summarizer(title: str, units: list[FoldUnit]) -> dict[str, str]:
        with file_lock(lock_path, blocking=False) as acquired:
            lock_acquired_in_compute.append(acquired)
        if title == "Race":
            # Simulate concurrent writer editing race.md during Phase 2 compute
            f_race.write_text(_long_section_doc("Race", long_txt + "\nNewer concurrent edit!"), encoding="utf-8")
        if title == "Gone":
            f_gone.unlink()
        return {u.section_key: f"Summary {u.section_key}" for u in units}

    res = index_vault(temp_vault, workers=1, section_summarizer=racing_sec_summarizer)
    assert lock_acquired_in_compute == [True, True, True]
    assert res["created"] == ["ok.md"]
    assert len(res["warnings"]) == 2
    assert any("race.md" in w for w in res["warnings"])
    assert any("gone.md" in w for w in res["warnings"])

    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_doc("ok.md") is not None
        assert store.get_doc("race.md") is None
        assert store.get_doc("gone.md") is None
        # Next run cleanly indexes the newer race.md
        assert store.get_meta() == {}

    res_next = index_vault(temp_vault)
    assert res_next["created"] == ["race.md"]
    assert res_next["skipped"] == ["ok.md"]
    with IndexStore(temp_vault, create_if_missing=False) as store:
        race_doc = store.get_doc("race.md")
        assert race_doc is not None
        assert race_doc.file_sha256 == sha256_text(f_race.read_text(encoding="utf-8"))


def test_minor_edit_with_embed_sig_drift_refreshes_l1_embedding(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_dir = temp_vault / "docs"
    base_sec = (
        "Distributed tensor parallelism partitions attention heads across GPUs cleanly "
        "and overlaps all-reduce communication with MLP matrix multiplications. " * 4
    )
    doc_path = docs_dir / "minor_drift.md"
    doc_path.write_text(_long_section_doc("Minor Drift", base_sec), encoding="utf-8")

    monkeypatch.setenv("EMBED_DIMS", "16")
    res1 = index_vault(temp_vault)
    assert res1["created"] == ["minor_drift.md"]

    # Switch EMBED_DIMS=32 AND apply a minor prose edit (l2_updated=False, need_l1=False)
    monkeypatch.setenv("EMBED_DIMS", "32")
    doc_path.write_text(
        _long_section_doc("Minor Drift", base_sec.replace("cleanly", "very cleanly", 1)),
        encoding="utf-8",
    )

    llm_calls = 0

    def forbid_sec(title: str, units: list[FoldUnit]) -> dict[str, str]:
        nonlocal llm_calls
        llm_calls += 1
        raise AssertionError("Section LLM must not be called on minor edit")

    def forbid_doc(tree, sec_map) -> str:
        nonlocal llm_calls
        llm_calls += 1
        raise AssertionError("Doc LLM must not be called on minor edit")

    res2 = index_vault(temp_vault, section_summarizer=forbid_sec, doc_summarizer=forbid_doc)
    assert llm_calls == 0
    assert res2["updated"] == ["minor_drift.md"]
    assert res2["l1_reused"] == ["minor_drift.md"]
    assert res2["stats"]["l1_summaries_generated"] == 0
    assert res2["stats"]["l1_embeddings_generated"] == 1
    with IndexStore(temp_vault, create_if_missing=False) as store:
        doc = store.get_doc("minor_drift.md")
        assert doc is not None
        assert doc.embed_sig == "hash:hash:32"
        assert doc.embedding_blob is not None
        assert len(doc.embedding_blob) == 32 * 4
        secs = store.get_section_summaries("minor_drift.md")
        assert secs["h2:Alpha"].embedding_blob is not None
        assert len(secs["h2:Alpha"].embedding_blob) == 32 * 4
        assert store.get_meta()["embed_dims"] == "32"


def test_batch_section_summarizer_runs_batches_concurrently(
    offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    units = [
        FoldUnit(
            section_key=f"h2:S{i}",
            heading_path=f"S{i}",
            kind=FoldKind.H2_DIRECT,
            level=2,
            title=f"S{i}",
            start_line=1,
            end_line=10,
            raw_text=("Section body text for concurrent batch test. " * 10),
            char_count=450,
            needs_summary=True,
        )
        for i in range(4)
    ]
    cfg = Settings(
        providers=ProviderSettings(llm_provider="echo", llm_model="m", llm_concurrency=4),
        indexing=IndexingSettings(section_batch_max_items=2, section_batch_max_chars=5000),
    )
    barrier = threading.Barrier(2, timeout=2.0)

    def barrier_chat_json(system: str, user: str, temperature: float = 0.2, *, max_tokens=None, settings=None):
        barrier.wait()
        import re

        keys = re.findall(r"\[SECTION\s+([^\]]+)\]", user)
        return {"summaries": {k.strip(): f"Sum {k.strip()}" for k in keys}}

    monkeypatch.setattr(summarizers_mod, "chat_json", barrier_chat_json)
    res = summarizers_mod.default_batch_section_summarizer("Concurrent Doc", units, settings=cfg)
    assert res == {f"h2:S{i}": f"Sum h2:S{i}" for i in range(4)}


def test_process_single_document_overlaps_l1_and_section_embeddings() -> None:
    barrier = threading.Barrier(2, timeout=2.0)

    def fake_doc_sum(tree, sec_map) -> str:
        barrier.wait()
        return "Doc summary"

    def fake_batch_emb(texts: list[str]) -> list[list[float]]:
        barrier.wait()
        return [[float(i + 1), 0.0] for i in range(len(texts))]

    res = process_single_document(
        rel_path="overlap.md",
        normalized_raw="# Overlap\n\n## One\n\nShort inline.\n",
        existing_doc=None,
        old_sections={},
        full=False,
        dry_run=False,
        sec_sum_fn=lambda t, u: {},
        doc_sum_fn=fake_doc_sum,
        emb_fn=lambda s: [0.5, 0.5],
        batch_emb_fn=fake_batch_emb,
    )
    assert res.doc is not None
    assert res.doc.doc_summary == "Doc summary"
    assert len(res.sections) == 1
    assert res.sections[0].embedding_blob is not None


def test_index_vault_invokes_on_progress_for_all_items(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    docs_dir = temp_vault / "docs"
    (docs_dir / "small.md").write_text("# Small\n\nBrief.\n", encoding="utf-8")
    (docs_dir / "large.md").write_text("# Large\n\n" + ("Detailed prose. " * 20), encoding="utf-8")

    events: list[tuple[str, int, int, str]] = []
    res = index_vault(
        temp_vault,
        workers=2,
        on_progress=lambda p, done, total, status: events.append((p, done, total, status)),
    )
    assert sorted(res["created"]) == ["large.md", "small.md"]
    assert len(events) == 2
    assert {e[0] for e in events} == {"small.md", "large.md"}
    assert [e[1] for e in events] == [1, 2]
    assert all(e[2] == 2 and e[3] == "ok" for e in events)


def test_unquoted_yaml_date_in_frontmatter_indexes_cleanly(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    doc = temp_vault / "docs" / "dated.md"
    doc.write_text(
        "---\n"
        "title: Dated Doc\n"
        "updated_at: 2026-12-08\n"
        "history:\n"
        "  - 2026-12-01\n"
        "  - reviewed_on: 2026-12-05\n"
        "---\n\n"
        "# Dated Doc\n\nBody text.\n",
        encoding="utf-8",
    )

    res = index_vault(temp_vault)
    assert res["created"] == ["dated.md"]
    assert res["failed"] == []
    with IndexStore(temp_vault, create_if_missing=False) as store:
        stored = store.get_doc("dated.md")
        assert stored is not None
        assert stored.frontmatter["updated_at"] == "2026-12-08"
        assert stored.frontmatter["history"] == ["2026-12-01", {"reviewed_on": "2026-12-05"}]


def _forbid_llm_and_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        pipeline_mod,
        "default_batch_section_summarizer",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Section LLM must not be called")),
    )
    monkeypatch.setattr(
        pipeline_mod,
        "default_doc_summarizer",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Doc LLM must not be called")),
    )
    monkeypatch.setattr(
        embeddings_mod,
        "embed_text",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("embed_text must not be called")),
    )
    monkeypatch.setattr(
        embeddings_mod,
        "embed_texts",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("embed_texts must not be called")),
    )


def test_move_and_rename_preserve_summaries_and_embeddings_zero_cost(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_move")
    docs_dir = vault / "docs"
    long_a = (
        "Distributed tensor parallelism partitions attention heads across GPUs cleanly "
        "and overlaps all-reduce communication with MLP matrix multiplications. " * 4
    )
    long_b = (
        "Pipeline parallelism splits transformer layers across stages and schedules microbatches "
        "in a one-forward-one-backward order to bound memory. " * 4
    )
    content = (
        "# Parallel Training Guide\n\n"
        f"## Tensor Parallel\n\n{long_a}\n\n"
        "### Short Note\n\nBrief inline note.\n\n"
        f"## Pipeline Parallel\n\n{long_b}\n"
    )
    src = docs_dir / "a" / "doc.md"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text(content, encoding="utf-8")

    res1 = index_vault(vault)
    assert res1["created"] == ["a/doc.md"]

    with IndexStore(vault, create_if_missing=False) as store:
        old_doc = store.get_doc("a/doc.md")
        assert old_doc is not None
        old_secs = store.get_section_summaries("a/doc.md")
        old_doc_summary = old_doc.doc_summary
        old_doc_blob = old_doc.embedding_blob
        old_sec_blobs = {k: v.embedding_blob for k, v in old_secs.items()}
        old_sec_sums = {k: v.summary for k, v in old_secs.items()}

    # 1. Pure move across directories (a/doc.md -> b/doc.md): 0 LLM, 0 Embedding calls
    _forbid_llm_and_embed(monkeypatch)
    dst = docs_dir / "b" / "doc.md"
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dst)

    res_move = index_vault(vault)
    assert res_move["moved"] == [{"from": "a/doc.md", "to": "b/doc.md"}]
    assert res_move["created"] == []
    assert res_move["updated"] == []
    assert res_move["deleted"] == []
    assert res_move["l1_reused"] == ["b/doc.md"]
    assert res_move["stats"]["l1_summaries_generated"] == 0
    assert res_move["stats"]["l1_embeddings_generated"] == 0
    assert res_move["stats"]["sections_summarized"] == 0

    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("a/doc.md") is None
        moved_doc = store.get_doc("b/doc.md")
        assert moved_doc is not None
        assert moved_doc.top_dir == "b"
        assert moved_doc.doc_summary == old_doc_summary
        assert moved_doc.embedding_blob == old_doc_blob
        new_secs = store.get_section_summaries("b/doc.md")
        assert {k: v.summary for k, v in new_secs.items()} == old_sec_sums
        assert {k: v.embedding_blob for k, v in new_secs.items()} == old_sec_blobs
        fts_hits = store.search_sections_fts(["tensor", "parallelism"])
        assert all(h["doc_path"] == "b/doc.md" for h in fts_hits) and fts_hits

    outline = build_document_outline(vault, "b/doc.md")
    assert outline["indexed"] is True
    assert outline["stale"] is False

    # 2. Pure rename in same directory (b/doc.md -> b/new-zephyr-name.md): 0 LLM, 0 Embedding
    renamed = docs_dir / "b" / "new-zephyr-name.md"
    dst.rename(renamed)
    res_rename = index_vault(vault)
    assert res_rename["moved"] == [{"from": "b/doc.md", "to": "b/new-zephyr-name.md"}]
    assert res_rename["created"] == []
    assert res_rename["deleted"] == []
    assert res_rename["l1_reused"] == ["b/new-zephyr-name.md"]

    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("b/doc.md") is None
        ren_doc = store.get_doc("b/new-zephyr-name.md")
        assert ren_doc is not None
        assert "zephyr" in (ren_doc.bm25_profile.get("tf") or {})
        srch = search_l1(store, "zephyr", mode="keyword")
        assert [r["path"] for r in srch["results"]] == ["b/new-zephyr-name.md"]


def test_title_only_and_h2_heading_rename_no_reindexing(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_title_heading")
    docs_dir = vault / "docs"
    long_sec = (
        "FlashAttention tiles query, key, and value blocks into fast on-chip SRAM so intermediate "
        "attention matrices never materialize in slower global high-bandwidth GPU memory. " * 4
    )
    long_h3 = (
        "Warp-level matrix multiply-accumulate instructions stream operand tiles through shared "
        "memory without bank conflicts across warps. " * 4
    )
    doc_path = docs_dir / "notes" / "guide.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(
        "# Old Heading Title\n\n"
        f"## Old Long Section\n\n{long_sec}\n\n"
        "## Old Short Section\n\nShort inline body kept under threshold.\n\n"
        "## Parent Section\n\n"
        f"### Nested Detail\n\n{long_h3}\n",
        encoding="utf-8",
    )
    res1 = index_vault(vault)
    assert res1["created"] == ["notes/guide.md"]

    with IndexStore(vault, create_if_missing=False) as store:
        orig = store.get_doc("notes/guide.md")
        assert orig is not None
        orig_summary = orig.doc_summary
        orig_blob = orig.embedding_blob
        orig_secs = store.get_section_summaries("notes/guide.md")

    _forbid_llm_and_embed(monkeypatch)

    # 1. In-place H1 title-only change -> 0 LLM, 0 Embedding, metadata updated
    doc_path.write_text(
        "# Quantum Title Alpha\n\n"
        f"## Old Long Section\n\n{long_sec}\n\n"
        "## Old Short Section\n\nShort inline body kept under threshold.\n\n"
        "## Parent Section\n\n"
        f"### Nested Detail\n\n{long_h3}\n",
        encoding="utf-8",
    )
    res_h1 = index_vault(vault)
    assert res_h1["updated"] == ["notes/guide.md"]
    assert res_h1["l1_reused"] == ["notes/guide.md"]
    assert res_h1["stats"]["l1_summaries_generated"] == 0
    assert res_h1["stats"]["l1_embeddings_generated"] == 0

    with IndexStore(vault, create_if_missing=False) as store:
        d1 = store.get_doc("notes/guide.md")
        assert d1 is not None
        assert d1.title == "Quantum Title Alpha"
        assert d1.doc_summary == orig_summary
        assert d1.embedding_blob == orig_blob
        assert [r["path"] for r in search_l1(store, "Quantum", mode="keyword")["results"]] == [
            "notes/guide.md"
        ]

    # 2. In-place frontmatter.title change -> 0 LLM, 0 Embedding
    doc_path.write_text(
        "---\ntitle: Frontmatter Nebular Title\n---\n\n"
        "# Quantum Title Alpha\n\n"
        f"## Old Long Section\n\n{long_sec}\n\n"
        "## Old Short Section\n\nShort inline body kept under threshold.\n\n"
        "## Parent Section\n\n"
        f"### Nested Detail\n\n{long_h3}\n",
        encoding="utf-8",
    )
    res_fm = index_vault(vault)
    assert res_fm["updated"] == ["notes/guide.md"]
    assert res_fm["l1_reused"] == ["notes/guide.md"]
    assert res_fm["stats"]["l1_summaries_generated"] == 0
    assert res_fm["stats"]["l1_embeddings_generated"] == 0
    with IndexStore(vault, create_if_missing=False) as store:
        d_fm = store.get_doc("notes/guide.md")
        assert d_fm is not None and d_fm.title == "Frontmatter Nebular Title"

    # 3. In-place H2 heading renames (long H2, short/inline H2, and parent H2 of H3) -> 0 LLM, 0 Embedding
    doc_path.write_text(
        "---\ntitle: Frontmatter Nebular Title\n---\n\n"
        "# Quantum Title Alpha\n\n"
        f"## Renamed Long Section\n\n{long_sec}\n\n"
        "## Renamed Short Section\n\nShort inline body kept under threshold.\n\n"
        "## Renamed Parent Section\n\n"
        f"### Nested Detail\n\n{long_h3}\n",
        encoding="utf-8",
    )
    res_h2 = index_vault(vault)
    assert res_h2["updated"] == ["notes/guide.md"]
    assert res_h2["l1_reused"] == ["notes/guide.md"]
    assert res_h2["stats"]["l1_summaries_generated"] == 0
    assert res_h2["stats"]["l1_embeddings_generated"] == 0

    with IndexStore(vault, create_if_missing=False) as store:
        d_h2 = store.get_doc("notes/guide.md")
        assert d_h2 is not None
        assert d_h2.h2_titles == [
            "Renamed Long Section",
            "Renamed Short Section",
            "Renamed Parent Section",
        ]
        secs_h2 = store.get_section_summaries("notes/guide.md")
        assert set(secs_h2.keys()) == {
            "h2:Renamed Long Section",
            "h2:Renamed Short Section",
            "h3:Renamed Parent Section > Nested Detail",
        }
        assert secs_h2["h2:Renamed Long Section"].summary == orig_secs["h2:Old Long Section"].summary
        assert (
            secs_h2["h2:Renamed Long Section"].embedding_blob
            == orig_secs["h2:Old Long Section"].embedding_blob
        )
        assert (
            secs_h2["h2:Renamed Short Section"].embedding_blob
            == orig_secs["h2:Old Short Section"].embedding_blob
        )
        assert (
            secs_h2["h3:Renamed Parent Section > Nested Detail"].summary
            == orig_secs["h3:Parent Section > Nested Detail"].summary
        )
        fts = store.search_sections_fts(["Renamed", "Parent"])
        assert fts and any("Renamed Parent Section" in h["heading_path"] for h in fts)

    outline = build_document_outline(vault, "notes/guide.md")
    assert outline["indexed"] is True
    assert outline["stale"] is False

    # 4. Combo: move/rename + title edit + H2 heading rename -> Stage 2 match, 0 LLM, 0 Embedding
    moved_doc = docs_dir / "archive" / "relocated.md"
    moved_doc.parent.mkdir(parents=True, exist_ok=True)
    doc_path.unlink()
    moved_doc.write_text(
        "---\ntitle: Archived Nebular Guide\n---\n\n"
        "# Archived Nebular Guide\n\n"
        f"## Archived Long Section\n\n{long_sec}\n\n"
        "## Archived Short Section\n\nShort inline body kept under threshold.\n\n"
        "## Archived Parent Section\n\n"
        f"### Nested Detail\n\n{long_h3}\n",
        encoding="utf-8",
    )
    res_combo = index_vault(vault)
    assert res_combo["moved"] == [{"from": "notes/guide.md", "to": "archive/relocated.md"}]
    assert res_combo["created"] == []
    assert res_combo["deleted"] == []
    assert res_combo["l1_reused"] == ["archive/relocated.md"]
    assert res_combo["stats"]["l1_summaries_generated"] == 0
    assert res_combo["stats"]["l1_embeddings_generated"] == 0
    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("notes/guide.md") is None
        d_combo = store.get_doc("archive/relocated.md")
        assert d_combo is not None
        assert d_combo.top_dir == "archive"
        assert d_combo.title == "Archived Nebular Guide"
        assert d_combo.doc_summary == orig_summary


def test_move_edge_cases_embed_drift_summary_drift_failure_dry_run_tiebreak_empty_body(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_move_edges")
    docs_dir = vault / "docs"
    long_body = (
        "Memory bandwidth optimization relies on coalesced global memory transactions and "
        "persistent L2 cache residency across streaming multiprocessors. " * 5
    )

    # Empty-body doc title-only update -> 0 LLM calls, doc_summary updates to new title
    empty_doc = docs_dir / "empty_title.md"
    empty_doc.write_text("---\ntitle: Initial Empty Title\n---\n", encoding="utf-8")
    assert index_vault(vault)["created"] == ["empty_title.md"]

    orig_sec_fn = pipeline_mod.default_batch_section_summarizer
    orig_doc_fn = pipeline_mod.default_doc_summarizer
    orig_emb_fn = embeddings_mod.embed_text
    orig_emb_batch = embeddings_mod.embed_texts

    _forbid_llm_and_embed(monkeypatch)
    empty_doc.write_text("---\ntitle: Updated Empty Title\n---\n", encoding="utf-8")
    res_empty = index_vault(vault)
    assert res_empty["updated"] == ["empty_title.md"]
    assert res_empty["l1_reused"] == ["empty_title.md"]
    with IndexStore(vault, create_if_missing=False) as store:
        d_empty = store.get_doc("empty_title.md")
        assert d_empty is not None
        assert d_empty.title == "Updated Empty Title"
        assert d_empty.doc_summary == "Updated Empty Title"

    # Restore providers to create main test docs
    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", orig_sec_fn)
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", orig_doc_fn)
    monkeypatch.setattr(embeddings_mod, "embed_text", orig_emb_fn)
    monkeypatch.setattr(embeddings_mod, "embed_texts", orig_emb_batch)

    p1 = docs_dir / "dir1" / "shared.md"
    p2 = docs_dir / "dir2" / "other.md"
    p1.parent.mkdir(parents=True, exist_ok=True)
    p2.parent.mkdir(parents=True, exist_ok=True)
    dup_text = f"# Shared Doc\n\n## Alpha\n\n{long_body}\n"
    p1.write_text(dup_text, encoding="utf-8")
    p2.write_text(dup_text, encoding="utf-8")
    assert sorted(index_vault(vault)["created"]) == ["dir1/shared.md", "dir2/other.md"]

    # Duplicate deleted file_sha256 tie-breaking: move dir1/shared.md -> dest/shared.md and delete dir2/other.md
    # dest/shared.md should prefer dir1/shared.md (same basename)
    _forbid_llm_and_embed(monkeypatch)
    dest = docs_dir / "dest" / "shared.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    p1.rename(dest)
    p2.unlink()

    # Dry run first: reports moved & deleted without mutating DB
    res_dry = index_vault(vault, dry_run=True)
    assert res_dry["moved"] == [{"from": "dir1/shared.md", "to": "dest/shared.md"}]
    assert res_dry["deleted"] == ["dir2/other.md"]
    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("dir1/shared.md") is not None
        assert store.get_doc("dir2/other.md") is not None
        assert store.get_doc("dest/shared.md") is None

    # Explicit paths=[old, new] move support (leaves dir2/other.md untouched in DB for now)
    res_explicit = index_vault(vault, paths=["dir1/shared.md", "dest/shared.md"])
    assert res_explicit["moved"] == [{"from": "dir1/shared.md", "to": "dest/shared.md"}]
    assert res_explicit["deleted"] == []
    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("dir1/shared.md") is None
        assert store.get_doc("dest/shared.md") is not None
        assert store.get_doc("dir2/other.md") is not None

    # Clean up dir2/other.md
    assert index_vault(vault)["deleted"] == ["dir2/other.md"]

    # Move + embed_sig drift -> 0 LLM calls, embeddings healed to 32 dims, doc moved
    monkeypatch.setenv("EMBED_DIMS", "32")
    monkeypatch.setattr(embeddings_mod, "embed_text", orig_emb_fn)
    monkeypatch.setattr(embeddings_mod, "embed_texts", orig_emb_batch)
    dest2 = docs_dir / "dest2" / "shared.md"
    dest2.parent.mkdir(parents=True, exist_ok=True)
    dest.rename(dest2)
    res_emb_drift = index_vault(vault)
    assert res_emb_drift["moved"] == [{"from": "dest/shared.md", "to": "dest2/shared.md"}]
    assert res_emb_drift["l1_reused"] == ["dest2/shared.md"]
    assert res_emb_drift["reembedded"] == ["empty_title.md"]
    assert res_emb_drift["stats"]["l1_summaries_generated"] == 0
    assert res_emb_drift["stats"]["l1_embeddings_generated"] == 2
    with IndexStore(vault, create_if_missing=False) as store:
        d_healed = store.get_doc("dest2/shared.md")
        assert d_healed is not None
        assert d_healed.embed_sig == "hash:hash:32"
        assert d_healed.embedding_blob is not None and len(d_healed.embedding_blob) == 32 * 4
        secs_healed = store.get_section_summaries("dest2/shared.md")
        assert len(secs_healed["h2:Alpha"].embedding_blob or b"") == 32 * 4

    # Move + summary_sig drift and --full -> triggers re-summarization
    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", orig_sec_fn)
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", orig_doc_fn)
    monkeypatch.setenv("LLM_MODEL", "new-model-v2")
    dest3 = docs_dir / "dest3" / "shared.md"
    dest3.parent.mkdir(parents=True, exist_ok=True)
    dest2.rename(dest3)
    res_sum_drift = index_vault(vault)
    assert res_sum_drift["moved"] == [{"from": "dest2/shared.md", "to": "dest3/shared.md"}]
    assert sorted(res_sum_drift["l1_refreshed"]) == ["dest3/shared.md", "empty_title.md"]
    assert res_sum_drift["stats"]["l1_summaries_generated"] == 2

    res_full = index_vault(vault, full=True)
    assert "dest3/shared.md" in res_full["updated"]
    assert res_full["stats"]["l1_summaries_generated"] >= 1

    # Move + new section edit (succeeding) -> Stage 2 reuses Alpha and summarizes Beta
    beta_text = (
        "Tensor core asynchronous copy engines overlap shared memory staging with matrix "
        "multiplication instructions across pipeline stages. " * 3
    )
    dest4 = docs_dir / "dest4" / "shared.md"
    dest4.parent.mkdir(parents=True, exist_ok=True)
    dest3.unlink()
    dest4.write_text(
        f"# Shared Doc\n\n## Alpha\n\n{long_body}\n\n## Beta\n\n{beta_text}\n",
        encoding="utf-8",
    )
    res_stage2_edit = index_vault(vault)
    assert res_stage2_edit["failed"] == []
    assert res_stage2_edit["moved"] == [{"from": "dest3/shared.md", "to": "dest4/shared.md"}]
    assert res_stage2_edit["stats"]["sections_reused_exact"] == 1
    assert res_stage2_edit["stats"]["sections_summarized"] == 1

    # Move + Phase 2 failure -> Fix #3B preserves dest4/shared.md so retry reuses Alpha & Beta
    gamma_text = (
        "Persistent kernel scheduling binds threadblocks across streaming multiprocessors "
        "to amortize prologue latency across waves. " * 3
    )
    dest5 = docs_dir / "dest5" / "shared.md"
    dest5.parent.mkdir(parents=True, exist_ok=True)
    dest4.unlink()
    dest5.write_text(
        f"# Shared Doc\n\n## Alpha\n\n{long_body}\n\n## Beta\n\n{beta_text}\n\n## Gamma\n\n{gamma_text}\n",
        encoding="utf-8",
    )

    def fail_sec_llm(*_a, **_kw):
        raise RuntimeError("Transient LLM outage on Gamma")

    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", fail_sec_llm)
    res_fail = index_vault(vault)
    assert len(res_fail["failed"]) == 1
    assert res_fail["failed"][0]["path"] == "dest5/shared.md"
    assert res_fail["moved"] == []
    assert res_fail["deleted"] == []
    assert res_fail["reconciled"]["deleted"] == []
    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("dest4/shared.md") is not None
        assert store.get_doc("dest5/shared.md") is None
        assert sorted(store.get_section_summaries("dest4/shared.md").keys()) == ["h2:Alpha", "h2:Beta"]

    # Retry with working LLM moves dest4/shared.md -> dest5/shared.md reusing Alpha and Beta
    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", orig_sec_fn)
    res_retry = index_vault(vault)
    assert res_retry["failed"] == []
    assert res_retry["moved"] == [{"from": "dest4/shared.md", "to": "dest5/shared.md"}]
    assert res_retry["created"] == []
    assert res_retry["deleted"] == []
    assert res_retry["stats"]["sections_reused_exact"] == 2
    assert res_retry["stats"]["sections_summarized"] == 1
    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("dest4/shared.md") is None
        assert store.get_doc("dest5/shared.md") is not None
        assert sorted(store.get_section_summaries("dest5/shared.md").keys()) == [
            "h2:Alpha",
            "h2:Beta",
            "h2:Gamma",
        ]


def test_case_only_rename_on_case_insensitive_fs_no_ghost_records(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_case_rename")
    docs_dir = vault / "docs"
    long_sec = (
        "Case-insensitive filesystems such as macOS APFS still report Path.is_file() as True "
        "for old-case paths after a case-only rename. " * 4
    )
    f_upper = docs_dir / "Foo.md"
    f_upper.write_text(f"# Case Study\n\n## Alpha\n\n{long_sec}\n", encoding="utf-8")
    ml_dir = docs_dir / "ML"
    ml_dir.mkdir(parents=True, exist_ok=True)
    d_upper = ml_dir / "Doc.md"
    d_upper.write_text(f"# ML Case Study\n\n## Beta\n\n{long_sec}\n", encoding="utf-8")

    res1 = index_vault(vault)
    assert sorted(res1["created"]) == ["Foo.md", "ML/Doc.md"]

    _forbid_llm_and_embed(monkeypatch)

    # 1. Same-dir case-only rename with explicit paths=["Foo.md", "foo.md"]
    os.rename(f_upper, docs_dir / "foo.md")
    assert exact_case_doc_exists(vault, "Foo.md") is False
    assert exact_case_doc_exists(vault, "foo.md") is True

    res_file = index_vault(vault, paths=["Foo.md", "foo.md"])
    assert res_file["moved"] == [{"from": "Foo.md", "to": "foo.md"}]
    assert res_file["deleted"] == []
    assert res_file["created"] == []

    # 2. Directory + file case-only rename via global index_vault
    os.rename(ml_dir, docs_dir / "ml")
    os.rename(docs_dir / "ml" / "Doc.md", docs_dir / "ml" / "doc.md")
    assert exact_case_doc_exists(vault, "ML/Doc.md") is False
    assert exact_case_doc_exists(vault, "ml/doc.md") is True

    res_dir = index_vault(vault)
    assert res_dir["moved"] == [{"from": "ML/Doc.md", "to": "ml/doc.md"}]
    assert res_dir["deleted"] == []
    assert res_dir["created"] == []

    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("Foo.md") is None
        assert store.get_doc("ML/Doc.md") is None
        assert store.get_doc("foo.md") is not None
        d_ml = store.get_doc("ml/doc.md")
        assert d_ml is not None and d_ml.top_dir == "ml"
        catalog_paths = [item.doc_path for item in store.list_catalog_items()]
        assert catalog_paths == ["foo.md", "ml/doc.md"]

    # Follow-up index run must cleanly skip both with zero ghosts
    res_next = index_vault(vault)
    assert sorted(res_next["skipped"]) == ["foo.md", "ml/doc.md"]
    assert res_next["moved"] == []
    assert res_next["deleted"] == []


def test_short_doc_h1_title_rename_refreshes_extractive_summary_zero_llm(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_short_title")
    doc_path = vault / "docs" / "short.md"
    doc_path.write_text("# Old Short Title\n\nConcise note body.\n", encoding="utf-8")

    res1 = index_vault(vault)
    assert res1["created"] == ["short.md"]
    with IndexStore(vault, create_if_missing=False) as store:
        d1 = store.get_doc("short.md")
        assert d1 is not None
        assert d1.doc_summary == "# Old Short Title Concise note body."

    _forbid_llm_and_embed(monkeypatch)
    doc_path.write_text("# New Short Title\n\nConcise note body.\n", encoding="utf-8")
    res2 = index_vault(vault)
    assert res2["updated"] == ["short.md"]
    assert res2["l1_reused"] == ["short.md"]
    assert res2["stats"]["l1_summaries_generated"] == 0
    assert res2["stats"]["l1_embeddings_generated"] == 0

    with IndexStore(vault, create_if_missing=False) as store:
        d2 = store.get_doc("short.md")
        assert d2 is not None
        assert d2.title == "New Short Title"
        assert d2.doc_summary == "# New Short Title Concise note body."


def test_move_plus_title_edit_after_prior_minor_edit_reuses_cache(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_minor_then_move")
    docs_dir = vault / "docs"
    t1 = (
        "Distributed tensor parallelism partitions attention heads across GPUs cleanly "
        "and overlaps all-reduce communication with MLP matrix multiplications. " * 4
    )
    t2 = t1.replace("cleanly", "very cleanly", 1)

    p_old = docs_dir / "a.md"
    p_old.write_text(f"# Old Title\n\n## Core\n\n{t1}\n", encoding="utf-8")
    assert index_vault(vault)["created"] == ["a.md"]

    # Step 1: minor prose edit (T1 -> T2): anchor_norm_sha stays sha(T1) while raw_text is T2
    p_old.write_text(f"# Old Title\n\n## Core\n\n{t2}\n", encoding="utf-8")
    res_minor = index_vault(vault)
    assert res_minor["updated"] == ["a.md"]
    assert res_minor["stats"]["sections_reused_minor"] == 1

    # Step 2: move a.md -> b.md AND edit title (# Old Title -> # New Title), keeping T2 body
    _forbid_llm_and_embed(monkeypatch)
    p_old.unlink()
    (docs_dir / "b.md").write_text(f"# New Title\n\n## Core\n\n{t2}\n", encoding="utf-8")
    res_move = index_vault(vault)
    assert res_move["moved"] == [{"from": "a.md", "to": "b.md"}]
    assert res_move["deleted"] == []
    assert res_move["l1_reused"] == ["b.md"]
    assert res_move["stats"]["sections_reused_minor"] == 1
    assert res_move["stats"]["sections_summarized"] == 0
    assert res_move["stats"]["l1_summaries_generated"] == 0
    assert res_move["stats"]["l1_embeddings_generated"] == 0

    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("a.md") is None
        d_new = store.get_doc("b.md")
        assert d_new is not None
        assert d_new.title == "New Title"


def test_inline_short_section_heading_swap_and_cascading_rename_zero_churn(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Direct SectionMatcher unit test for swap + cascading rename
    u_a_old = FoldUnit(
        section_key="h2:Alpha", heading_path="Alpha", kind=FoldKind.H2_DIRECT,
        level=2, title="Alpha", start_line=1, end_line=3,
        raw_text="Body of alpha short section.", char_count=28, needs_summary=False,
    )
    u_b_old = FoldUnit(
        section_key="h2:Beta", heading_path="Beta", kind=FoldKind.H2_DIRECT,
        level=2, title="Beta", start_line=4, end_line=6,
        raw_text="Body of beta short section.", char_count=27, needs_summary=False,
    )
    old_secs = {
        "h2:Alpha": SectionRecord(
            section_key="h2:Alpha", heading_path="Alpha", level=2,
            anchor_norm_sha=u_a_old.norm_sha256, anchor_norm_text=u_a_old.norm_text,
            char_count=u_a_old.char_count, is_summarized=False,
            summary=u_a_old.raw_text, raw_text=u_a_old.raw_text, embedding_blob=b"blobA",
        ),
        "h2:Beta": SectionRecord(
            section_key="h2:Beta", heading_path="Beta", level=2,
            anchor_norm_sha=u_b_old.norm_sha256, anchor_norm_text=u_b_old.norm_text,
            char_count=u_b_old.char_count, is_summarized=False,
            summary=u_b_old.raw_text, raw_text=u_b_old.raw_text, embedding_blob=b"blobB",
        ),
    }
    # Cascading rename: Alpha -> Gamma, Beta -> Alpha
    u_a_new = FoldUnit(
        section_key="h2:Gamma", heading_path="Gamma", kind=FoldKind.H2_DIRECT,
        level=2, title="Gamma", start_line=1, end_line=3,
        raw_text="Body of alpha short section.", char_count=28, needs_summary=False,
    )
    u_b_new = FoldUnit(
        section_key="h2:Alpha", heading_path="Alpha", kind=FoldKind.H2_DIRECT,
        level=2, title="Alpha", start_line=4, end_line=6,
        raw_text="Body of beta short section.", char_count=27, needs_summary=False,
    )
    matcher = SectionMatcher(old_secs, has_existing_doc=True, indexing=IndexingSettings())
    dirty = matcher.match([u_b_new, u_a_new])
    assert dirty == []
    assert matcher.inline_substantive_changed is False
    assert matcher.deleted_keys() == set()
    assert matcher.matched["h2:Gamma"].embedding_blob == b"blobA"
    assert matcher.matched["h2:Alpha"].embedding_blob == b"blobB"

    # 2. Full index_vault swap test (Alpha <-> Beta) -> 0 LLM, 0 Embedding
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_inline_swap")
    doc_p = vault / "docs" / "swap.md"
    doc_p.write_text(
        "# Swap Doc\n\n"
        "## Alpha\n\nShort alpha prose kept inline.\n\n"
        "## Beta\n\nShort beta prose kept inline.\n",
        encoding="utf-8",
    )
    assert index_vault(vault)["created"] == ["swap.md"]
    with IndexStore(vault, create_if_missing=False) as store:
        s1 = store.get_section_summaries("swap.md")
        blob_alpha = s1["h2:Alpha"].embedding_blob
        blob_beta = s1["h2:Beta"].embedding_blob

    _forbid_llm_and_embed(monkeypatch)
    doc_p.write_text(
        "# Swap Doc\n\n"
        "## Alpha\n\nShort beta prose kept inline.\n\n"
        "## Beta\n\nShort alpha prose kept inline.\n",
        encoding="utf-8",
    )
    res_swap = index_vault(vault)
    assert res_swap["updated"] == ["swap.md"]
    assert res_swap["l1_reused"] == ["swap.md"]
    assert res_swap["stats"]["l1_summaries_generated"] == 0
    assert res_swap["stats"]["l1_embeddings_generated"] == 0
    with IndexStore(vault, create_if_missing=False) as store:
        s2 = store.get_section_summaries("swap.md")
        assert s2["h2:Alpha"].embedding_blob == blob_beta
        assert s2["h2:Beta"].embedding_blob == blob_alpha


def test_overwrite_move_reuses_moved_doc_cache_zero_cost(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_overwrite_move")
    docs_dir = vault / "docs"
    body_a = (
        "Warp specialization separates producer and consumer warpgroups across shared memory "
        "ring buffers for sustained tensor core throughput. " * 4
    )
    body_b = (
        "Ring attention overlaps key-value block communication across devices using causal "
        "striped scheduling to eliminate pipeline bubbles. " * 4
    )
    p_a = docs_dir / "a.md"
    p_b = docs_dir / "b.md"
    p_a.write_text(f"# Doc A\n\n## Alpha\n\n{body_a}\n", encoding="utf-8")
    p_b.write_text(f"# Doc B\n\n## Beta\n\n{body_b}\n", encoding="utf-8")

    assert sorted(index_vault(vault)["created"]) == ["a.md", "b.md"]
    with IndexStore(vault, create_if_missing=False) as store:
        orig_a = store.get_doc("a.md")
        assert orig_a is not None
        orig_a_summary = orig_a.doc_summary
        orig_a_blob = orig_a.embedding_blob

    _forbid_llm_and_embed(monkeypatch)
    # Overwrite b.md with a.md
    p_a.replace(p_b)

    res = index_vault(vault)
    assert res["moved"] == [{"from": "a.md", "to": "b.md"}]
    assert res["deleted"] == []
    assert res["created"] == []
    assert res["updated"] == []
    assert res["l1_reused"] == ["b.md"]
    assert res["stats"]["l1_summaries_generated"] == 0
    assert res["stats"]["l1_embeddings_generated"] == 0

    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("a.md") is None
        d_b = store.get_doc("b.md")
        assert d_b is not None
        assert d_b.title == "Doc A"
        assert d_b.doc_summary == orig_a_summary
        assert d_b.embedding_blob == orig_a_blob


def test_reconciliation_deletes_extra_db_docs_and_purges_orphan_sections_and_fts(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_reconcile_del")
    docs_dir = vault / "docs"
    long_sec = (
        "Reconciliation safety pass ensures deleted documents and orphan section summaries "
        "are purged from both SQLite tables and FTS5 indices. " * 4
    )
    (docs_dir / "keep.md").write_text(f"# Keep\n\n## Alpha\n\n{long_sec}\n", encoding="utf-8")
    ghost = docs_dir / "ghost.md"
    ghost.write_text(f"# Ghost\n\n## Beta\n\n{long_sec}\n", encoding="utf-8")

    assert sorted(index_vault(vault)["created"]) == ["ghost.md", "keep.md"]

    # Delete ghost.md on disk, and simulate _discover_targets missing it in deleted_paths
    ghost.unlink()
    orig_discover = pipeline_mod._discover_targets

    def buggy_discover(v: Path, s: IndexStore, p: list[str] | None):
        targets, _ = orig_discover(v, s, p)
        return targets, []

    monkeypatch.setattr(pipeline_mod, "_discover_targets", buggy_discover)

    # Inject orphan rows in section_summaries and section_fts for "orphan_only.md"
    with sqlite3.connect(str(vault / ".aiwiki" / "index.db")) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute(
            "INSERT INTO section_summaries (doc_path, section_key, heading_path, level, "
            "anchor_norm_sha, anchor_norm_text, char_count, is_summarized, summary, updated_at, raw_text) "
            "VALUES ('orphan_only.md', 'h2:Orphan', 'Orphan', 2, 'sha', 'text', 10, 1, 'sum', '2026-01-01T00:00:00Z', 'raw')"
        )
        conn.execute(
            "INSERT INTO section_fts (doc_path, section_key, heading_path, tokenized_text) "
            "VALUES ('orphan_only.md', 'h2:Orphan', 'Orphan', 'orphan token')"
        )

    res = index_vault(vault)
    assert res["deleted"] == ["ghost.md"]
    assert res["reconciled"]["deleted"] == ["ghost.md"]
    assert res["reconciled"]["orphan_sections_purged"] == 1
    assert res["reconciled"]["orphan_fts_purged"] == 1

    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("keep.md") is not None
        assert store.get_doc("ghost.md") is None
        assert store.get_section_summaries("ghost.md") == {}
        assert store.get_section_summaries("orphan_only.md") == {}

    with sqlite3.connect(str(vault / ".aiwiki" / "index.db")) as conn:
        for tbl in ("doc_index", "section_summaries", "section_fts"):
            assert conn.execute(f"SELECT count(*) FROM {tbl} WHERE doc_path = 'ghost.md'").fetchone()[0] == 0
            assert conn.execute(f"SELECT count(*) FROM {tbl} WHERE doc_path = 'orphan_only.md'").fetchone()[0] == 0


def test_reconciliation_creates_missing_md_and_rebuilds_sha_mismatch(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_reconcile_add")
    docs_dir = vault / "docs"
    long_sec = (
        "Reconciliation fallback creates missing documents and rebuilds documents whose "
        "stored file_sha256 disagrees with the Markdown file on disk. " * 4
    )
    (docs_dir / "ok.md").write_text(f"# OK\n\n## Alpha\n\n{long_sec}\n", encoding="utf-8")
    drift = docs_dir / "drift.md"
    drift.write_text(f"# Drift\n\n## Alpha\n\n{long_sec}\n", encoding="utf-8")
    assert sorted(index_vault(vault)["created"]) == ["drift.md", "ok.md"]

    # Add missed.md AND modify drift.md, while monkeypatching _prepare_work_items to drop both!
    missed = docs_dir / "missed.md"
    missed.write_text(f"# Missed Doc\n\n## Beta\n\n{long_sec}\n", encoding="utf-8")
    drift.write_text(
        f"# Drift Updated\n\n## Alpha\n\n{long_sec}\n\n## Added Section\n\n{long_sec}\n",
        encoding="utf-8",
    )
    expected_drift_sha = sha256_text(drift.read_text(encoding="utf-8"))
    orig_prepare = pipeline_mod._prepare_work_items

    def buggy_prepare(*args, **kwargs):
        work_items, skipped, failed, phase1_shas = orig_prepare(*args, **kwargs)
        kept = [it for it in work_items if it.rel_path not in ("missed.md", "drift.md")]
        if "drift.md" not in skipped:
            skipped.append("drift.md")
        return kept, skipped, failed, phase1_shas

    monkeypatch.setattr(pipeline_mod, "_prepare_work_items", buggy_prepare)
    res = index_vault(vault)

    assert res["reconciled"]["created"] == ["missed.md"]
    assert res["reconciled"]["rebuilt"] == ["drift.md"]
    assert "missed.md" in res["created"]
    assert "drift.md" in res["updated"]
    assert "drift.md" not in res["skipped"]

    with IndexStore(vault, create_if_missing=False) as store:
        d_missed = store.get_doc("missed.md")
        assert d_missed is not None
        assert d_missed.doc_summary
        assert "h2:Beta" in store.get_section_summaries("missed.md")
        d_drift = store.get_doc("drift.md")
        assert d_drift is not None
        assert d_drift.file_sha256 == expected_drift_sha
        assert "h2:Added Section" in store.get_section_summaries("drift.md")


def test_reconciliation_is_noop_when_already_in_sync(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_reconcile_noop")
    docs_dir = vault / "docs"
    long_sec = (
        "Normal incremental operations keep SQLite and disk aligned so reconciliation "
        "does zero extra work in the steady state. " * 4
    )
    src = docs_dir / "a" / "note.md"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text(f"# Note\n\n## Sec\n\n{long_sec}\n", encoding="utf-8")

    res1 = index_vault(vault)
    assert res1["reconciled"] == {
        "deleted": [],
        "created": [],
        "moved": [],
        "rebuilt": [],
        "orphan_sections_purged": 0,
        "orphan_fts_purged": 0,
    }

    _forbid_llm_and_embed(monkeypatch)
    dst = docs_dir / "b" / "note.md"
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dst)
    res2 = index_vault(vault)
    assert res2["moved"] == [{"from": "a/note.md", "to": "b/note.md"}]
    assert res2["reconciled"] == {
        "deleted": [],
        "created": [],
        "moved": [],
        "rebuilt": [],
        "orphan_sections_purged": 0,
        "orphan_fts_purged": 0,
    }

    dst.write_text(f"# Renamed Title\n\n## Sec\n\n{long_sec}\n", encoding="utf-8")
    res3 = index_vault(vault)
    assert res3["updated"] == ["b/note.md"]
    assert res3["reconciled"] == {
        "deleted": [],
        "created": [],
        "moved": [],
        "rebuilt": [],
        "orphan_sections_purged": 0,
        "orphan_fts_purged": 0,
    }


def test_reconciliation_live_sha_recheck_skips_concurrent_db_update(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix #1: concurrent DB+disk update during Phase 2 on a skipped doc does not trigger Phase 4 rebuild."""
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_fix1_live_sha")
    docs_dir = vault / "docs"
    long_sec = (
        "Concurrent writer updates both markdown on disk and SQLite doc_index during Phase 2 "
        "so Phase 4 re-reads live disk and sees db_sha equals live_sha. " * 4
    )
    keep_p = docs_dir / "keep.md"
    trig_p = docs_dir / "trigger.md"
    keep_p.write_text(f"# Keep\n\n## Alpha\n\n{long_sec}\n", encoding="utf-8")
    trig_p.write_text(f"# Trigger\n\n## Beta\n\n{long_sec}\n", encoding="utf-8")
    assert sorted(index_vault(vault)["created"]) == ["keep.md", "trigger.md"]

    # Modify trigger.md so Phase 2 runs only on trigger.md while keep.md is in skipped_docs.
    trig_p.write_text(
        f"# Trigger\n\n## Beta\n\n{long_sec}\n\n## Gamma\n\n{long_sec}\n",
        encoding="utf-8",
    )

    llm_calls: list[str] = []
    orig_batch_sec = pipeline_mod.default_batch_section_summarizer
    orig_doc_sum = pipeline_mod.default_doc_summarizer
    orig_embed_text = embeddings_mod.embed_text
    orig_embed_texts = embeddings_mod.embed_texts

    new_keep_raw = f"# Keep Updated Concurrently\n\n## Alpha\n\n{long_sec}\n\n## Added\n\n{long_sec}\n"
    new_keep_sha = sha256_text(new_keep_raw)
    concurrent_done = False

    def spy_batch_sec(title: str, units: list[FoldUnit], *, settings=None):
        nonlocal concurrent_done
        llm_calls.append(f"sec:{title}")
        if title == "Keep Updated Concurrently":
            raise AssertionError("Phase 4 must not rebuild keep.md after concurrent DB+disk sync")
        if title == "Trigger" and not concurrent_done:
            concurrent_done = True
            keep_p.write_text(new_keep_raw, encoding="utf-8")
            with IndexStore(vault, create_if_missing=False) as store:
                doc = store.get_doc("keep.md")
                assert doc is not None
                store.upsert_doc(
                    replace(doc, title="Keep Updated Concurrently", file_sha256=new_keep_sha),
                    list(store.get_section_summaries("keep.md").values()),
                )
        return orig_batch_sec(title, units, settings=settings)

    def spy_doc_sum(tree, sec_map, *, settings=None):
        llm_calls.append(f"doc:{tree.title}")
        if tree.title == "Keep Updated Concurrently":
            raise AssertionError("Phase 4 must not call doc summarizer on keep.md")
        return orig_doc_sum(tree, sec_map, settings=settings)

    embed_calls: list[str] = []

    def spy_embed_text(text: str, *, settings=None):
        embed_calls.append(text)
        if "Keep Updated Concurrently" in text:
            raise AssertionError("Phase 4 must not embed keep.md")
        return orig_embed_text(text, settings=settings)

    def spy_embed_texts(texts: list[str], *, settings=None):
        embed_calls.extend(texts)
        if any("Keep Updated Concurrently" in t for t in texts):
            raise AssertionError("Phase 4 must not batch-embed keep.md")
        return orig_embed_texts(texts, settings=settings)

    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", spy_batch_sec)
    monkeypatch.setattr(pipeline_mod, "default_doc_summarizer", spy_doc_sum)
    monkeypatch.setattr(embeddings_mod, "embed_text", spy_embed_text)
    monkeypatch.setattr(embeddings_mod, "embed_texts", spy_embed_texts)

    res = index_vault(vault, workers=1)
    assert concurrent_done is True
    assert res["failed"] == []
    assert res["updated"] == ["trigger.md"]
    assert res["skipped"] == ["keep.md"]
    assert res["reconciled"]["rebuilt"] == []
    assert llm_calls == ["sec:Trigger", "doc:Trigger"]
    assert len(embed_calls) > 0
    assert not any("Keep Updated Concurrently" in t for t in embed_calls)
    with IndexStore(vault, create_if_missing=False) as store:
        d_keep = store.get_doc("keep.md")
        assert d_keep is not None
        assert d_keep.file_sha256 == new_keep_sha


def test_reconciliation_matches_moved_doc_before_deleting_extra_db_docs(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix #2: Phase 4 matches moved docs before deleting extra_db_docs with zero LLM/Embedding calls."""
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_fix2_rec_move")
    docs_dir = vault / "docs"
    long_sec = (
        "Phase 4 reconciliation must match moved documents across missing_paths and extra_db_docs "
        "before deleting extra DB rows so summaries and embeddings survive mid-run moves. " * 4
    )
    src = docs_dir / "old_dir" / "note.md"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text(f"# Moved Note\n\n## Alpha\n\n{long_sec}\n", encoding="utf-8")
    assert index_vault(vault)["created"] == ["old_dir/note.md"]

    with IndexStore(vault, create_if_missing=False) as store:
        orig_doc = store.get_doc("old_dir/note.md")
        assert orig_doc is not None
        orig_summary = orig_doc.doc_summary
        orig_blob = orig_doc.embedding_blob
        orig_secs = store.get_section_summaries("old_dir/note.md")

    # Move file on disk AND simulate _discover_targets missing both old deleted and new file.
    dst = docs_dir / "new_dir" / "note.md"
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dst)
    monkeypatch.setattr(pipeline_mod, "_discover_targets", lambda _v, _s, _p: ([], []))
    _forbid_llm_and_embed(monkeypatch)

    res = index_vault(vault)
    assert res["failed"] == []
    assert res["moved"] == [{"from": "old_dir/note.md", "to": "new_dir/note.md"}]
    assert res["reconciled"]["moved"] == [{"from": "old_dir/note.md", "to": "new_dir/note.md"}]
    assert res["reconciled"]["deleted"] == []
    assert res["reconciled"]["created"] == []
    assert res["created"] == []
    assert res["deleted"] == []
    assert res["l1_reused"] == ["new_dir/note.md"]
    assert res["stats"]["l1_summaries_generated"] == 0
    assert res["stats"]["l1_embeddings_generated"] == 0

    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("old_dir/note.md") is None
        moved_doc = store.get_doc("new_dir/note.md")
        assert moved_doc is not None
        assert moved_doc.top_dir == "new_dir"
        assert moved_doc.doc_summary == orig_summary
        assert moved_doc.embedding_blob == orig_blob
        new_secs = store.get_section_summaries("new_dir/note.md")
        assert new_secs["h2:Alpha"].summary == orig_secs["h2:Alpha"].summary
        assert new_secs["h2:Alpha"].embedding_blob == orig_secs["h2:Alpha"].embedding_blob

    from io import StringIO
    from rich.console import Console

    buf = StringIO()
    has_err = pipeline_mod.render_index_output(
        res, full=False, dry_run=False, console=Console(file=buf, force_terminal=False)
    )
    assert has_err is False
    assert "保底对齐：" in buf.getvalue()
    assert "moved=1" in buf.getvalue()


def test_move_preserves_old_path_on_phase2_failure_and_phase3_stale_race(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix #3B: failed Phase 2 move and staled Phase 3 move both preserve old_path for retry cache reuse."""
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_fix3b")
    docs_dir = vault / "docs"
    sec_a = (
        "Distributed tensor parallelism partitions attention heads across GPUs cleanly "
        "and overlaps all-reduce communication with MLP matrix multiplications. " * 4
    )
    sec_b = (
        "Pipeline parallelism splits transformer layers across stages and schedules microbatches "
        "in a one-forward-one-backward order to bound memory. " * 4
    )
    sec_g = (
        "Persistent kernel scheduling binds threadblocks across streaming multiprocessors "
        "to amortize prologue latency across waves. " * 3
    )
    sec_d = (
        "Asynchronous copy engines overlap shared memory staging with tensor core "
        "matrix multiply-accumulate operations across pipeline stages. " * 3
    )

    p1 = docs_dir / "src1" / "guide.md"
    p1.parent.mkdir(parents=True, exist_ok=True)
    p1.write_text(f"# Guide\n\n## Alpha\n\n{sec_a}\n\n## Beta\n\n{sec_b}\n", encoding="utf-8")
    assert index_vault(vault)["created"] == ["src1/guide.md"]

    # Case A: Move src1/guide.md -> dst1/guide.md with new Gamma section, fail LLM in Phase 2
    p2 = docs_dir / "dst1" / "guide.md"
    p2.parent.mkdir(parents=True, exist_ok=True)
    p1.unlink()
    p2.write_text(
        f"# Guide\n\n## Alpha\n\n{sec_a}\n\n## Beta\n\n{sec_b}\n\n## Gamma\n\n{sec_g}\n",
        encoding="utf-8",
    )

    orig_sec_fn = pipeline_mod.default_batch_section_summarizer

    def failing_sec_fn(*_a, **_kw):
        raise RuntimeError("Phase 2 LLM outage")

    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", failing_sec_fn)
    res_p2_fail = index_vault(vault)
    assert len(res_p2_fail["failed"]) == 1
    assert res_p2_fail["failed"][0]["path"] == "dst1/guide.md"
    assert res_p2_fail["moved"] == []
    assert res_p2_fail["deleted"] == []
    assert res_p2_fail["reconciled"]["deleted"] == []
    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("src1/guide.md") is not None
        assert store.get_doc("dst1/guide.md") is None

    # Retry Case A -> moves src1/guide.md -> dst1/guide.md reusing Alpha & Beta
    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", orig_sec_fn)
    res_p2_retry = index_vault(vault)
    assert res_p2_retry["failed"] == []
    assert res_p2_retry["moved"] == [{"from": "src1/guide.md", "to": "dst1/guide.md"}]
    assert res_p2_retry["stats"]["sections_reused_exact"] == 2
    assert res_p2_retry["stats"]["sections_summarized"] == 1

    # Case B: Move dst1/guide.md -> dst2/guide.md with new Delta section, mutate dst2/guide.md mid-run (Phase 3 stale)
    p3 = docs_dir / "dst2" / "guide.md"
    p3.parent.mkdir(parents=True, exist_ok=True)
    p2.unlink()
    p3.write_text(
        f"# Guide\n\n## Alpha\n\n{sec_a}\n\n## Beta\n\n{sec_b}\n\n## Gamma\n\n{sec_g}\n\n## Delta\n\n{sec_d}\n",
        encoding="utf-8",
    )

    raced = False

    def racing_sec_fn(title: str, units: list[FoldUnit], *, settings=None):
        nonlocal raced
        if not raced:
            raced = True
            p3.write_text(
                f"# Guide\n\n## Alpha\n\n{sec_a}\n\n## Beta\n\n{sec_b}\n\n## Gamma\n\n{sec_g}\n\n"
                f"## Delta\n\n{sec_d}\n\nConcurrent edit during Phase 2.\n",
                encoding="utf-8",
            )
        return orig_sec_fn(title, units, settings=settings)

    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", racing_sec_fn)
    res_stale = index_vault(vault, workers=1)
    assert raced is True
    assert res_stale["moved"] == []
    assert res_stale["deleted"] == []
    assert res_stale["reconciled"]["deleted"] == []
    assert any("dst2/guide.md" in w for w in res_stale["warnings"])
    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("dst1/guide.md") is not None
        assert store.get_doc("dst2/guide.md") is None

    # Retry Case B -> moves dst1/guide.md -> dst2/guide.md reusing Alpha, Beta, Gamma
    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", orig_sec_fn)
    res_stale_retry = index_vault(vault)
    assert res_stale_retry["failed"] == []
    assert res_stale_retry["moved"] == [{"from": "dst1/guide.md", "to": "dst2/guide.md"}]
    assert res_stale_retry["created"] == []
    assert res_stale_retry["deleted"] == []
    assert res_stale_retry["stats"]["sections_reused_exact"] == 3
    assert res_stale_retry["stats"]["sections_summarized"] == 1
    with IndexStore(vault, create_if_missing=False) as store:
        assert store.get_doc("dst1/guide.md") is None
        assert store.get_doc("dst2/guide.md") is not None


def test_exact_case_doc_exists_unicode_nfc_nfd_and_case_sensitivity(temp_vault: Path) -> None:
    """Fix #5: exact_case_doc_exists treats NFC and NFD filenames as equivalent while rejecting case mismatches."""
    docs_dir = temp_vault / "docs"
    nfc_file = unicodedata.normalize("NFC", "caf\u00e9.md")
    nfd_file = unicodedata.normalize("NFD", "caf\u00e9.md")
    (docs_dir / nfc_file).write_text("# Cafe\n\nEspresso.\n", encoding="utf-8")

    nested_dir = docs_dir / unicodedata.normalize("NFD", "r\u00e9sum\u00e9")
    nested_dir.mkdir(parents=True, exist_ok=True)
    (nested_dir / unicodedata.normalize("NFD", "na\u00efve.md")).write_text("# Naive\n\nBody.\n", encoding="utf-8")

    assert exact_case_doc_exists(temp_vault, nfc_file) is True
    assert exact_case_doc_exists(temp_vault, nfd_file) is True
    assert exact_case_doc_exists(temp_vault, "Caf\u00e9.md") is False
    assert exact_case_doc_exists(temp_vault, unicodedata.normalize("NFD", "Caf\u00e9.md")) is False

    nfc_nested = unicodedata.normalize("NFC", "r\u00e9sum\u00e9/na\u00efve.md")
    nfd_nested = unicodedata.normalize("NFD", "r\u00e9sum\u00e9/na\u00efve.md")
    assert exact_case_doc_exists(temp_vault, nfc_nested) is True
    assert exact_case_doc_exists(temp_vault, nfd_nested) is True
    assert exact_case_doc_exists(temp_vault, "R\u00e9sum\u00e9/na\u00efve.md") is False
    assert exact_case_doc_exists(temp_vault, "missing.md") is False


def test_purge_orphan_sections_skips_write_transaction_when_clean(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix #6: purge_orphan_sections avoids DELETE and write transactions when no orphans exist."""
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_fix6_purge")
    (vault / "docs" / "clean.md").write_text("# Clean\n\n## Sec\n\nBody.\n", encoding="utf-8")
    assert index_vault(vault)["created"] == ["clean.md"]

    with IndexStore(vault, create_if_missing=False) as store:
        assert store._conn is not None
        traced_sql: list[str] = []
        store._conn.set_trace_callback(traced_sql.append)

        assert store.purge_orphan_sections() == (0, 0)
        assert store._conn.in_transaction is False
        assert any("SELECT 1 FROM section_summaries" in sql for sql in traced_sql)
        assert any("SELECT 1 FROM section_fts" in sql for sql in traced_sql)
        assert not any(
            kw in sql.upper() for sql in traced_sql for kw in ("DELETE", "BEGIN", "COMMIT", "UPDATE", "INSERT", "REPLACE")
        )

        # Inject orphan in section_summaries only
        store._conn.set_trace_callback(None)
        with store._conn:
            store._conn.execute("PRAGMA foreign_keys = OFF")
            store._conn.execute(
                "INSERT INTO section_summaries (doc_path, section_key, heading_path, level, "
                "anchor_norm_sha, anchor_norm_text, char_count, is_summarized, summary, updated_at, raw_text) "
                "VALUES ('orphan1.md', 'h2:O1', 'O1', 2, 'sha', 'txt', 10, 1, 'sum', '2026-01-01T00:00:00Z', 'raw')"
            )
        traced_sql.clear()
        store._conn.set_trace_callback(traced_sql.append)
        assert store.purge_orphan_sections() == (1, 0)
        assert any("DELETE FROM section_summaries" in sql for sql in traced_sql)
        assert not any("DELETE FROM section_fts" in sql for sql in traced_sql)

        # Inject orphan in section_fts only
        store._conn.set_trace_callback(None)
        with store._conn:
            store._conn.execute(
                "INSERT INTO section_fts (doc_path, section_key, heading_path, tokenized_text) "
                "VALUES ('orphan2.md', 'h2:O2', 'O2', 'orphan fts')"
            )
        traced_sql.clear()
        store._conn.set_trace_callback(traced_sql.append)
        assert store.purge_orphan_sections() == (0, 1)
        assert not any("DELETE FROM section_summaries" in sql for sql in traced_sql)
        assert any("DELETE FROM section_fts" in sql for sql in traced_sql)

        # Clean again -> back to zero-write fast path
        traced_sql.clear()
        assert store.purge_orphan_sections() == (0, 0)
        assert store._conn.in_transaction is False
        assert not any(
            kw in sql.upper() for sql in traced_sql for kw in ("DELETE", "BEGIN", "COMMIT", "UPDATE", "INSERT", "REPLACE")
        )


def test_reconciliation_failed_sha_mismatch_not_in_skipped(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix #7: a sha_mismatch_paths doc failing during Phase 4 rebuild appears in failed and not skipped."""
    monkeypatch.setenv("EMBED_DIMS", "16")
    vault = _scaffold_vault(tmp_path / "vault_fix7_failed_not_skipped")
    docs_dir = vault / "docs"
    long_sec = (
        "Phase 4 rebuild failures on sha-mismatched documents must be removed from skipped "
        "so callers never see the same path in both skipped and failed. " * 4
    )
    (docs_dir / "ok.md").write_text(f"# OK\n\n## Alpha\n\n{long_sec}\n", encoding="utf-8")
    drift = docs_dir / "drift.md"
    drift.write_text(f"# Drift\n\n## Alpha\n\n{long_sec}\n", encoding="utf-8")
    assert sorted(index_vault(vault)["created"]) == ["drift.md", "ok.md"]

    drift.write_text(
        f"# Drift Updated\n\n## Alpha\n\n{long_sec}\n\n## New Section\n\n{long_sec}\n",
        encoding="utf-8",
    )
    orig_prepare = pipeline_mod._prepare_work_items

    def buggy_prepare(*args, **kwargs):
        work_items, skipped, failed, phase1_shas = orig_prepare(*args, **kwargs)
        kept = [it for it in work_items if it.rel_path != "drift.md"]
        if "drift.md" not in skipped:
            skipped.append("drift.md")
        return kept, skipped, failed, phase1_shas

    monkeypatch.setattr(pipeline_mod, "_prepare_work_items", buggy_prepare)
    monkeypatch.setattr(
        pipeline_mod,
        "default_batch_section_summarizer",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Phase 4 rebuild LLM failure")),
    )

    res = index_vault(vault)
    assert len(res["failed"]) == 1
    assert res["failed"][0]["path"] == "drift.md"
    assert "drift.md" not in res["skipped"]
    assert res["skipped"] == ["ok.md"]
    assert res["reconciled"]["rebuilt"] == []
    assert res["updated"] == []

