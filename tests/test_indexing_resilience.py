"""Tests for indexing resilience (B2, B3, B6, B8, section raw_text/embeddings, lock-free commit)."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest

from aiwiki.fs_utils import file_lock, sha256_text
from aiwiki.indexing import (
    get_summary_signature,
    index_vault,
    process_single_document,
)
import aiwiki.indexing.pipeline as pipeline_mod
import aiwiki.indexing.summarizers as summarizers_mod
from aiwiki.parsing import FoldKind, FoldUnit
from aiwiki.settings import ProviderSettings, Settings
from aiwiki.storage import IndexStore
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
    assert "> **[索引已过期]** 原文已变更，以下摘要可能滞后，建议运行 `aiwiki index -p note.md`。" in out_stale["outline_markdown"]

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

