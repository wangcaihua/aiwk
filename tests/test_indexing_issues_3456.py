"""TDD tests for indexing issues 3 (fallback + staged sections), 4 (CAS), 5 (Phase 4 reuse), and 6 (UnicodeDecodeError)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from aiwiki.errors import (
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from aiwiki.fs_utils import sha256_text
from aiwiki.indexing import index_vault
from aiwiki.indexing.antichurn import IndexStats
import aiwiki.indexing.pipeline as pipeline_mod
from aiwiki.indexing.reconcile import _detect_sha_mismatches, reconcile_vault_index
import aiwiki.indexing.summarizers as summarizers_mod
from aiwiki.indexing.summarizers import (
    default_batch_section_summarizer,
    default_doc_summarizer,
    fallback_extractive_summary,
)
from aiwiki.parsing import FoldUnit, parse_document_tree
from aiwiki.search import pack_embedding
from aiwiki.settings import Settings
from aiwiki.storage import INDEX_DB_REL_PATH, SCHEMA_VERSION, DocRecord, IndexStore, SectionRecord


def _make_unit(key: str, text: str, heading_path: str = "Sec") -> FoldUnit:
    return FoldUnit(
        section_key=key,
        heading_path=heading_path,
        kind="section",
        level=2,
        title=heading_path,
        start_line=1,
        end_line=10,
        raw_text=text,
        char_count=len(text),
        needs_summary=True,
        subheadings=[],
    )


def _make_doc(
    doc_path: str = "notes/alpha.md",
    *,
    file_sha256: str = "sha1",
    doc_summary: str = "Alpha summary",
    embedding_blob: bytes | None = None,
    embed_sig: str = "esig1",
    summary_sig: str = "ssig1",
) -> DocRecord:
    return DocRecord(
        doc_path=doc_path,
        top_dir=doc_path.split("/")[0] if "/" in doc_path else "",
        title="Alpha",
        frontmatter={"tags": ["ai"]},
        h2_titles=["Intro"],
        file_sha256=file_sha256,
        structure_sig="struct1",
        char_count=200,
        doc_summary=doc_summary,
        embedding_blob=embedding_blob,
        bm25_profile={"tf": {"alpha": 1.0}, "dl": 1.0},
        updated_at="2026-01-01T00:00:00Z",
        embed_sig=embed_sig,
        summary_sig=summary_sig,
    )


def _make_sec(
    section_key: str = "h2:Intro",
    *,
    heading_path: str = "Intro",
    anchor_norm_sha: str = "asha1",
    anchor_norm_text: str = "normalized intro text",
    summary: str = "Intro summary",
    raw_text: str = "Raw intro text.",
    embedding_blob: bytes | None = None,
) -> SectionRecord:
    return SectionRecord(
        section_key=section_key,
        heading_path=heading_path,
        level=2,
        anchor_norm_sha=anchor_norm_sha,
        anchor_norm_text=anchor_norm_text,
        char_count=len(raw_text),
        is_summarized=True,
        summary=summary,
        updated_at="2026-01-01T00:00:00Z",
        raw_text=raw_text,
        embedding_blob=embedding_blob,
    )


# ---------------------------------------------------------------------------
# Issue 3a: summarizers.py double ProviderResponseError fallback
# ---------------------------------------------------------------------------


def test_summarizers_double_provider_response_error_falls_back_to_extractive(
    offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    units = [
        _make_unit("s1", "First section technical details about attention kernels. " * 4, "H2 > S1"),
        _make_unit("s2", "Second section technical details about KV cache paging. " * 4, "H2 > S2"),
    ]
    long_tree = parse_document_tree(
        "long.md",
        "# Long Doc\n\n## H1\n\n" + ("Detailed architecture notes about memory layout. " * 12),
    )

    def raise_resp(*_a: Any, **_kw: Any) -> Any:
        raise ProviderResponseError("empty or malformed response", operation="LLM")

    monkeypatch.setattr(summarizers_mod, "chat_json", raise_resp)
    monkeypatch.setattr(summarizers_mod, "chat_text_sync", raise_resp)

    sec_res = default_batch_section_summarizer("Long Doc", units)
    assert sec_res == {
        "s1": fallback_extractive_summary(units[0].raw_text),
        "s2": fallback_extractive_summary(units[1].raw_text),
    }

    doc_res = default_doc_summarizer(long_tree, sec_res)
    assert doc_res == fallback_extractive_summary(long_tree.body, 200)

    # Fatal errors raised from chat_text_sync (after chat_json ProviderResponseError) still propagate
    for fatal_err in (
        ProviderTimeoutError("timeout", operation="LLM", attempts=3, retryable=True),
        ProviderRateLimitError("429", operation="LLM", status_code=429, attempts=3, retryable=True),
    ):
        def raise_fatal(*_a: Any, _err: Exception = fatal_err, **_kw: Any) -> Any:
            raise _err

        monkeypatch.setattr(summarizers_mod, "chat_json", raise_resp)
        monkeypatch.setattr(summarizers_mod, "chat_text_sync", raise_fatal)

        with pytest.raises(type(fatal_err)):
            default_batch_section_summarizer("Long Doc", units)
        with pytest.raises(type(fatal_err)):
            default_doc_summarizer(long_tree, sec_res)


# ---------------------------------------------------------------------------
# Issue 3b: sqlite_store.py staged_sections
# ---------------------------------------------------------------------------


def test_staged_sections_crud_signature_scoping_and_auto_cleanup(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 3
    vault = tmp_path / "vault_staged"
    with IndexStore(vault, create_if_missing=True) as store:
        assert store.schema_version() == 3
        s1 = _make_sec("h2:S1", heading_path="S1", summary="Sum S1", raw_text="Body S1")
        s2 = _make_sec("h2:S2", heading_path="S2", summary="Sum S2", raw_text="Body S2")
        s3 = _make_sec("h2:S3", heading_path="S3", summary="Sum S3", raw_text="Body S3")

        store.save_staged_sections("a.md", [s1, s2], summary_sig="sig1")
        store.save_staged_sections("b.md", [s3], summary_sig="sig1")
        store.save_staged_sections("c.md", [s1], summary_sig="sig1")

        got_sig1 = store.get_staged_sections(["a.md", "b.md", "missing.md"], summary_sig="sig1")
        assert set(got_sig1) == {"a.md", "b.md"}
        assert got_sig1["a.md"]["h2:S1"].summary == "Sum S1"
        assert got_sig1["a.md"]["h2:S1"].raw_text == "Body S1"
        assert got_sig1["a.md"]["h2:S1"].embedding_blob is None
        assert set(got_sig1["a.md"]) == {"h2:S1", "h2:S2"}
        assert set(got_sig1["b.md"]) == {"h2:S3"}

        # Different summary_sig does not match
        assert store.get_staged_sections(["a.md"], summary_sig="sig2") == {}

        # Re-saving a.md under sig2 replaces prior sig1 staged rows for a.md
        store.save_staged_sections("a.md", [s1], summary_sig="sig2")
        assert store.get_staged_sections(["a.md"], summary_sig="sig1") == {}
        assert set(store.get_staged_sections(["a.md"], summary_sig="sig2")["a.md"]) == {"h2:S1"}

        # upsert_doc auto-deletes staged rows for that doc_path
        store.upsert_doc(_make_doc("a.md"), [s1])
        assert store.get_staged_sections(["a.md"], summary_sig="sig2") == {}
        assert "b.md" in store.get_staged_sections(["b.md"], summary_sig="sig1")

        # move_doc auto-deletes staged rows for old_doc_path (and new_doc_path)
        store.save_staged_sections("b_new.md", [s2], summary_sig="sig1")
        store.move_doc("b.md", _make_doc("b_new.md"), [s3])
        assert store.get_staged_sections(["b.md", "b_new.md"], summary_sig="sig1") == {}

        # delete_docs auto-deletes staged rows for deleted doc_paths
        store.upsert_doc(_make_doc("c.md"), [s1])
        store.save_staged_sections("c.md", [s1], summary_sig="sig1")
        store.delete_docs(["c.md"])
        assert store.get_staged_sections(["c.md"], summary_sig="sig1") == {}

        # delete_staged_sections explicitly removes rows
        store.save_staged_sections("d.md", [s1], summary_sig="sig1")
        store.delete_staged_sections(["d.md"])
        assert store.get_staged_sections(["d.md"], summary_sig="sig1") == {}


def test_staged_sections_compatible_with_preexisting_v3_db(tmp_path: Path) -> None:
    vault = tmp_path / "legacy_v3"
    db_path = vault / INDEX_DB_REL_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """CREATE TABLE doc_index (
            doc_path TEXT PRIMARY KEY, top_dir TEXT NOT NULL, title TEXT NOT NULL,
            frontmatter_json TEXT NOT NULL, h2_titles_json TEXT NOT NULL,
            file_sha256 TEXT NOT NULL, structure_sig TEXT NOT NULL,
            char_count INTEGER NOT NULL, doc_summary TEXT NOT NULL,
            embedding_blob BLOB, bm25_profile_json TEXT NOT NULL, updated_at TEXT NOT NULL,
            embed_sig TEXT NOT NULL DEFAULT '', summary_sig TEXT NOT NULL DEFAULT '')"""
    )
    conn.execute(
        """CREATE TABLE section_summaries (
            doc_path TEXT NOT NULL REFERENCES doc_index(doc_path) ON DELETE CASCADE,
            section_key TEXT NOT NULL, heading_path TEXT NOT NULL, level INTEGER NOT NULL,
            anchor_norm_sha TEXT NOT NULL, anchor_norm_text TEXT NOT NULL,
            char_count INTEGER NOT NULL, is_summarized INTEGER NOT NULL,
            summary TEXT NOT NULL, updated_at TEXT NOT NULL,
            raw_text TEXT NOT NULL DEFAULT '', embedding_blob BLOB,
            PRIMARY KEY (doc_path, section_key))"""
    )
    conn.execute(
        """CREATE VIRTUAL TABLE section_fts USING fts5(
            doc_path UNINDEXED, section_key UNINDEXED, heading_path, tokenized_text, tokenize='unicode61')"""
    )
    conn.execute("CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("PRAGMA user_version = 3")
    conn.commit()
    conn.close()

    with IndexStore(vault, create_if_missing=False) as store:
        assert store.schema_version() == 3
        assert store.get_staged_sections(["a.md"], summary_sig="sig1") == {}
        store.delete_staged_sections(["a.md"])
        store.upsert_doc(_make_doc("a.md"), [_make_sec()])
        store.move_doc("a.md", _make_doc("b.md"), [_make_sec()])
        store.delete_docs(["b.md"])

        # Lazy table creation on write without bumping SCHEMA_VERSION
        store.save_staged_sections("c.md", [_make_sec()], summary_sig="sig1")
        assert store.schema_version() == 3
        got = store.get_staged_sections(["c.md"], summary_sig="sig1")
        assert "c.md" in got and "h2:Intro" in got["c.md"]


# ---------------------------------------------------------------------------
# Issue 4: sqlite_store.py guarded CAS batch embedding updates
# ---------------------------------------------------------------------------


def test_guarded_embedding_updates_enforce_cas_predicates(tmp_path: Path) -> None:
    vault = tmp_path / "vault_cas"
    old_blob = pack_embedding([1.0, 0.0])
    new_blob = pack_embedding([0.0, 1.0])

    with IndexStore(vault, create_if_missing=True) as store:
        store.upsert_doc(
            _make_doc("a.md", file_sha256="sha_a", doc_summary="Sum A", embedding_blob=old_blob, embed_sig="old_sig"),
            [_make_sec("h2:A1", anchor_norm_sha="asha1", summary="Sec A1", embedding_blob=old_blob)],
        )
        store.upsert_doc(
            _make_doc("b.md", file_sha256="sha_b", doc_summary="Sum B", embedding_blob=old_blob, embed_sig="old_sig"),
            [_make_sec("h2:B1", anchor_norm_sha="bsha1", summary="Sec B1", embedding_blob=old_blob)],
        )
        store.upsert_doc(
            _make_doc("c.md", file_sha256="sha_c", doc_summary="Sum C", embedding_blob=old_blob, embed_sig="old_sig"),
            [],
        )

        updated_docs = store.update_embeddings_batch_guarded(
            [
                ("a.md", new_blob, "sha_a", "Sum A"),
                ("b.md", new_blob, "stale_sha", "Sum B"),
                ("c.md", new_blob, "sha_c", "Stale Sum C"),
                ("missing.md", new_blob, "x", "y"),
            ],
            embed_sig="new_sig",
        )
        assert updated_docs == ["a.md"]
        assert store.get_doc("a.md").embedding_blob == new_blob  # type: ignore[union-attr]
        assert store.get_doc("a.md").embed_sig == "new_sig"  # type: ignore[union-attr]
        assert store.get_doc("b.md").embedding_blob == old_blob  # type: ignore[union-attr]
        assert store.get_doc("b.md").embed_sig == "old_sig"  # type: ignore[union-attr]
        assert store.get_doc("c.md").embedding_blob == old_blob  # type: ignore[union-attr]

        updated_secs = store.update_section_embeddings_batch_guarded(
            [
                ("a.md", "h2:A1", new_blob, "asha1", "Sec A1", "sha_a"),
                ("b.md", "h2:B1", new_blob, "wrong_asha", "Sec B1", "sha_b"),
                ("b.md", "h2:B1", new_blob, "bsha1", "Wrong Sec Summary", "sha_b"),
                ("b.md", "h2:B1", new_blob, "bsha1", "Sec B1", "wrong_doc_sha"),
                ("missing.md", "h2:M", new_blob, "m", "m", "m"),
            ]
        )
        assert updated_secs == 1
        assert store.get_section_summaries("a.md")["h2:A1"].embedding_blob == new_blob
        assert store.get_section_summaries("b.md")["h2:B1"].embedding_blob == old_blob


# ---------------------------------------------------------------------------
# Issue 5: reconcile.py Phase 4 SHA-mismatch cache reuse
# ---------------------------------------------------------------------------


def test_phase4_sha_mismatch_reuses_unchanged_and_minor_edit_sections(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    doc_path = temp_vault / "docs" / "guide.md"
    alpha_body = (
        "Alpha section explains flash attention tiling, SRAM block staging, and online softmax scaling "
        "in deep detail so that it crosses the summarizable threshold cleanly. " * 4
    )
    beta_body = (
        "Beta section explains KV cache paging, block tables, prefix sharing, and memory bandwidth bounds "
        "in deep detail so that it crosses the summarizable threshold cleanly. " * 4
    )
    doc_path.write_text(
        f"# Guide\n\n## Alpha\n\n{alpha_body}\n\n## Beta\n\n{beta_body}\n",
        encoding="utf-8",
    )
    assert index_vault(temp_vault)["created"] == ["guide.md"]

    with IndexStore(temp_vault, create_if_missing=False) as store:
        orig_doc = store.get_doc("guide.md")
        assert orig_doc is not None

    # Case 1: Major edit to Beta while Alpha is unchanged -> Phase 4 reuses Alpha with 0 LLM calls for Alpha
    doc_path.write_text(
        f"# Guide\n\n## Alpha\n\n{alpha_body}\n\n## Beta\n\n"
        + ("Completely rewritten Beta content covering distributed pipeline parallelism and activation checkpointing. " * 5)
        + "\n",
        encoding="utf-8",
    )
    sec_calls: list[list[str]] = []
    doc_calls: list[str] = []
    cfg = Settings.load(temp_vault)
    ctx = pipeline_mod._build_context(
        temp_vault,
        cfg,
        lambda title, units: (sec_calls.append([u.section_key for u in units]) or {u.section_key: f"Sum {u.section_key}" for u in units}),
        lambda tree, _m: (doc_calls.append(tree.title) or "Doc sum"),
        None,
        False,
    )
    buckets: dict[str, list[str]] = {
        "created": [], "updated": [], "moved": [], "deleted": [],
        "skipped": ["guide.md"], "l1_refreshed": [], "l1_reused": [],
    }
    stats = IndexStats()
    summary, rec_failed = reconcile_vault_index(
        ctx,
        work_items=(),
        phase1_shas={},
        already_failed_paths=set(),
        stale_paths=set(),
        stale_warnings=[],
        prior_failed=False,
        max_workers=1,
        buckets=buckets,
        stats=stats,
    )
    assert rec_failed == []
    assert summary.rebuilt == ["guide.md"]
    assert stats.sections_reused_exact == 1
    assert sec_calls == [["h2:Beta"]]
    assert len(doc_calls) == 1

    # Case 2: Minor prose edit (no redline tokens changed) -> 0 L2 & 0 L1 LLM calls!
    current_text = doc_path.read_text(encoding="utf-8")
    doc_path.write_text(current_text.replace("Completely rewritten", "Thoroughly rewritten", 1), encoding="utf-8")

    sec_calls2: list[list[str]] = []
    doc_calls2: list[str] = []
    ctx2 = replace(
        ctx,
        sec_sum_fn=lambda title, units: (sec_calls2.append([u.section_key for u in units]) or {}),
        doc_sum_fn=lambda tree, _m: (doc_calls2.append(tree.title) or "Doc sum"),
    )
    buckets2: dict[str, list[str]] = {
        "created": [], "updated": [], "moved": [], "deleted": [],
        "skipped": ["guide.md"], "l1_refreshed": [], "l1_reused": [],
    }
    stats2 = IndexStats()
    summary2, rec_failed2 = reconcile_vault_index(
        ctx2,
        work_items=(),
        phase1_shas={},
        already_failed_paths=set(),
        stale_paths=set(),
        stale_warnings=[],
        prior_failed=False,
        max_workers=1,
        buckets=buckets2,
        stats=stats2,
    )
    assert rec_failed2 == []
    assert summary2.rebuilt == ["guide.md"]
    assert stats2.sections_reused_exact == 1
    assert stats2.sections_reused_minor == 1
    assert sec_calls2 == []
    assert doc_calls2 == []

    # Case 3: When doc summary signature is stale, force_full=True rebuilds all sections
    doc_path.write_text(
        doc_path.read_text(encoding="utf-8") + "\nAdditional trailing note.\n",
        encoding="utf-8",
    )
    sec_calls3: list[list[str]] = []
    doc_calls3: list[str] = []
    ctx3 = replace(
        ctx,
        use_default_llm=True,
        summary_sig="new-summary-sig",
        prev_meta_summary_sig="old-summary-sig",
        sec_sum_fn=lambda title, units: (sec_calls3.append([u.section_key for u in units]) or {u.section_key: "Fresh" for u in units}),
        doc_sum_fn=lambda tree, _m: (doc_calls3.append(tree.title) or "Fresh Doc sum"),
    )
    buckets3: dict[str, list[str]] = {
        "created": [], "updated": [], "moved": [], "deleted": [],
        "skipped": ["guide.md"], "l1_refreshed": [], "l1_reused": [],
    }
    stats3 = IndexStats()
    summary3, rec_failed3 = reconcile_vault_index(
        ctx3,
        work_items=(),
        phase1_shas={},
        already_failed_paths=set(),
        stale_paths=set(),
        stale_warnings=[],
        prior_failed=False,
        max_workers=1,
        buckets=buckets3,
        stats=stats3,
    )
    assert rec_failed3 == []
    assert summary3.rebuilt == ["guide.md"]
    assert stats3.sections_reused_exact == 0
    assert sorted(sec_calls3[0]) == ["h2:Alpha", "h2:Beta"]
    assert len(doc_calls3) == 1


# ---------------------------------------------------------------------------
# Issue 6: reconcile.py UnicodeDecodeError handling
# ---------------------------------------------------------------------------


def test_detect_sha_mismatches_handles_unicode_decode_error(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    good = temp_vault / "docs" / "good.md"
    bad = temp_vault / "docs" / "bad.md"
    good.write_text("# Good\n\nBody.\n", encoding="utf-8")
    bad.write_text("# Bad\n\nBody.\n", encoding="utf-8")
    assert sorted(index_vault(temp_vault)["created"]) == ["bad.md", "good.md"]

    with IndexStore(temp_vault, create_if_missing=False) as store:
        db_shas = store.list_doc_shas()

    # Overwrite bad.md with invalid UTF-8 bytes after indexing
    bad.write_bytes(b"\xff\xfe\xfd\x80")
    disk_map = {"good.md": good, "bad.md": bad}
    paths = {"good.md", "bad.md"}

    # 6-positional-arg backward compatibility: does not raise
    got = _detect_sha_mismatches(disk_map, paths, db_shas, paths, set(), {"good.md": db_shas["good.md"]})
    assert got == []

    # Optional rec_failed records the decode error
    rec_failed: list[dict[str, str]] = []
    got2 = _detect_sha_mismatches(
        disk_map, paths, db_shas, paths, set(), {"good.md": db_shas["good.md"]},
        rec_failed=rec_failed,
    )
    assert got2 == []
    assert len(rec_failed) == 1
    assert rec_failed[0]["path"] == "bad.md"
    assert rec_failed[0]["error"]

    # End-to-end reconcile_vault_index records the error cleanly without raising
    ctx = pipeline_mod._build_context(temp_vault, Settings.load(temp_vault), None, None, None, False)
    buckets: dict[str, list[str]] = {
        "created": [], "updated": [], "moved": [], "deleted": [],
        "skipped": ["bad.md", "good.md"], "l1_refreshed": [], "l1_reused": [],
    }
    stats = IndexStats()
    _summary, e2e_failed = reconcile_vault_index(
        ctx,
        work_items=(),
        phase1_shas={"good.md": db_shas["good.md"]},
        already_failed_paths=set(),
        stale_paths=set(),
        stale_warnings=[],
        prior_failed=False,
        max_workers=1,
        buckets=buckets,
        stats=stats,
    )
    assert [f["path"] for f in e2e_failed] == ["bad.md"]
    assert "bad.md" not in buckets["skipped"]
