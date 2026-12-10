"""Tests for Schema v3 migration, section FTS5/vector search, and B7 graceful degradation."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import struct

import pytest
from typer.testing import CliRunner

from aiwiki.cli import app
from aiwiki.errors import EmbeddingMismatchError, ProviderTimeoutError
from aiwiki.search import (
    build_bm25_profile,
    pack_embedding,
    score_section_cosine_batch,
    search_l1,
    tokenize_for_bm25,
)
import aiwiki.search.vectors as vectors_mod
from aiwiki.storage import INDEX_DB_REL_PATH, SCHEMA_VERSION, DocRecord, IndexStore, SectionRecord


def _doc(
    doc_path: str,
    *,
    title: str = "Doc",
    top_dir: str = "notes",
    h2_titles: list[str] | None = None,
    doc_summary: str = "Generic summary",
    embedding_blob: bytes | None = None,
    embed_sig: str = "",
    summary_sig: str = "",
) -> DocRecord:
    h2s = h2_titles if h2_titles is not None else ["Overview"]
    return DocRecord(
        doc_path=doc_path,
        top_dir=top_dir,
        title=title,
        frontmatter={"tags": ["test"]},
        h2_titles=h2s,
        file_sha256="sha_" + doc_path,
        structure_sig="sig_" + doc_path,
        char_count=300,
        doc_summary=doc_summary,
        embedding_blob=embedding_blob,
        bm25_profile=build_bm25_profile(
            doc_path=doc_path,
            title=title,
            aliases=[],
            tags=["test"],
            h2_titles=h2s,
            doc_summary=doc_summary,
        ),
        updated_at="2026-01-01T00:00:00Z",
        embed_sig=embed_sig,
        summary_sig=summary_sig,
    )


def _sec(
    section_key: str,
    *,
    heading_path: str = "Overview",
    raw_text: str = "",
    summary: str = "Section summary",
    embedding_blob: bytes | None = None,
) -> SectionRecord:
    return SectionRecord(
        section_key=section_key,
        heading_path=heading_path,
        level=2,
        anchor_norm_sha="asha_" + section_key,
        anchor_norm_text="norm",
        char_count=max(20, len(raw_text)),
        is_summarized=True,
        summary=summary,
        updated_at="2026-01-01T00:00:00Z",
        raw_text=raw_text,
        embedding_blob=embedding_blob,
    )


def test_v2_to_v3_migration_and_fts_lifecycle(tmp_path: Path) -> None:
    vault = tmp_path / "v2_vault"
    db_path = vault / INDEX_DB_REL_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """CREATE TABLE doc_index (
            doc_path TEXT PRIMARY KEY, top_dir TEXT NOT NULL, title TEXT NOT NULL,
            frontmatter_json TEXT NOT NULL, h2_titles_json TEXT NOT NULL,
            file_sha256 TEXT NOT NULL, structure_sig TEXT NOT NULL,
            char_count INTEGER NOT NULL, doc_summary TEXT NOT NULL,
            embedding_blob BLOB, bm25_profile_json TEXT NOT NULL, updated_at TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE TABLE section_summaries (
            doc_path TEXT NOT NULL REFERENCES doc_index(doc_path) ON DELETE CASCADE,
            section_key TEXT NOT NULL, heading_path TEXT NOT NULL, level INTEGER NOT NULL,
            anchor_norm_sha TEXT NOT NULL, anchor_norm_text TEXT NOT NULL,
            char_count INTEGER NOT NULL, is_summarized INTEGER NOT NULL,
            summary TEXT NOT NULL, updated_at TEXT NOT NULL,
            PRIMARY KEY (doc_path, section_key)
        )"""
    )
    conn.execute("CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute(
        """INSERT INTO doc_index VALUES (
            'notes/old.md', 'notes', 'Old Note', '{}', '["LegacySec"]',
            'fsha', 'ssig', 100, 'Old summary', NULL, '{"tf":{"old":1.0},"dl":1.0}',
            '2025-12-01T00:00:00Z'
        )"""
    )
    conn.execute(
        """INSERT INTO section_summaries VALUES (
            'notes/old.md', 'h2:LegacySec', 'LegacySec', 2, 'ssha', 'norm', 50, 1,
            'Contains legacy_fts_backfill_token inside summary', '2025-12-01T00:00:00Z'
        )"""
    )
    conn.execute("PRAGMA user_version = 2")
    conn.commit()
    conn.close()

    with IndexStore(vault, create_if_missing=False) as store:
        assert store.schema_version() == SCHEMA_VERSION == 3
        doc = store.get_doc("notes/old.md")
        assert doc is not None
        assert doc.embed_sig == ""
        assert doc.summary_sig == ""

        secs = store.list_section_records(prefix="notes")
        assert len(secs) == 1
        assert secs[0][1].raw_text == ""
        assert secs[0][1].embedding_blob is None

        # Backfilled FTS5 finds the pre-existing v2 section summary
        fts_hits = store.search_sections_fts(["legacy_fts_backfill_token"], prefix="notes")
        assert len(fts_hits) == 1
        assert fts_hits[0]["doc_path"] == "notes/old.md"
        assert fts_hits[0]["heading_path"] == "LegacySec"

        # update_embeddings_batch with embed_sig & update_section_embeddings_batch
        blob = pack_embedding([1.0, 0.0, 0.0, 0.0])
        store.update_embeddings_batch([("notes/old.md", blob)], embed_sig="hash:none:4")
        store.update_section_embeddings_batch([])
        store.update_section_embeddings_batch([("notes/old.md", "h2:LegacySec", blob)])
        updated_doc = store.get_doc("notes/old.md")
        assert updated_doc is not None
        assert updated_doc.embed_sig == "hash:none:4"
        assert updated_doc.embedding_blob == blob
        updated_sec = store.get_section_summaries("notes/old.md")["h2:LegacySec"]
        assert updated_sec.embedding_blob == blob

        # delete_docs cleans section_fts too
        assert store.delete_docs(["notes/old.md"]) == 1
        assert store.search_sections_fts(["legacy_fts_backfill_token"]) == []


def test_fts_body_only_terms_snippets_and_special_chars(temp_vault: Path) -> None:
    long_prefix = "Background preamble " * 10
    long_body = (
        f"{long_prefix}Use `tl.make_block_ptr` with flag `--if-match` and handle "
        "CUDA_ERROR_OUT_OF_MEMORY cleanly. Also supports foo-bar, a:b, C++, and \"quoted\"."
    )
    with IndexStore(temp_vault, create_if_missing=True) as store:
        store.upsert_doc(
            _doc(
                "guides/triton.md",
                top_dir="guides",
                title="Triton Kernel Guide",
                h2_titles=["Memory Layout", "Diagnostics"],
                doc_summary="General GPU programming guide without low-level symbols.",
                embed_sig="hash:none:4",
                summary_sig="echo:none:abc",
            ),
            [
                _sec(
                    "h2:Memory Layout",
                    heading_path="Memory Layout",
                    raw_text=long_body,
                    summary="Block pointer configuration.",
                ),
                _sec(
                    "h2:Diagnostics",
                    heading_path="Diagnostics",
                    raw_text="Inspect diagnostics with foo-bar and a:b.",
                    summary="Diagnostic tips.",
                ),
            ],
        )
        store.upsert_doc(
            _doc(
                "notes/other.md",
                top_dir="notes",
                title="Other Note",
                h2_titles=["Misc"],
                doc_summary="Unrelated note.",
            ),
            [
                _sec(
                    "h2:Misc",
                    heading_path="Misc",
                    raw_text="Nothing special here, just normal prose for snippet fallback " * 4,
                    summary="Misc summary.",
                )
            ],
        )

        # Body-only terms absent from L1 title/H2/summary are found in keyword mode
        for term in ("tl.make_block_ptr", "--if-match", "CUDA_ERROR_OUT_OF_MEMORY"):
            res = search_l1(store, term, mode="keyword")
            assert res["results"], f"Expected FTS hit for {term}"
            top = res["results"][0]
            assert top["path"] == "guides/triton.md"
            assert top["next_step"] == "aiwk outline guides/triton.md --json"
            assert top["matched_sections"]
            sec0 = top["matched_sections"][0]
            assert sec0["section"] == "Memory Layout"
            assert sec0["read_cmd"] == 'aiwk read guides/triton.md --section "Memory Layout" --json'
            assert sec0["score"] > 0
            assert "…" in sec0["snippet"]

        # FTS5 special-character query safety (must never raise OperationalError)
        for weird in ("foo-bar", "a:b", "C++", '"quoted"', "AND OR NOT NEAR * () ^", "\x00"):
            res_weird = search_l1(store, weird, mode="keyword")
            assert isinstance(res_weird["results"], list)

        assert search_l1(store, "foo-bar", mode="keyword")["results"][0]["path"] == "guides/triton.md"
        assert search_l1(store, "a:b", mode="keyword")["results"][0]["path"] == "guides/triton.md"
        assert search_l1(store, "C++", mode="keyword")["results"][0]["path"] == "guides/triton.md"
        assert search_l1(store, '"quoted"', mode="keyword")["results"][0]["path"] == "guides/triton.md"

        # Direct FTS API edge cases
        assert store.search_sections_fts([]) == []
        assert store.search_sections_fts(["", "\x00"]) == []
        assert store.search_sections_fts(["foo-bar"], prefix="notes") == []


def test_section_embedding_search_and_python_fallback(
    temp_vault: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    q_vec = [1.0, 0.0, 0.0, 0.0]
    ortho_vec = [0.0, 1.0, 0.0, 0.0]
    mismatch_blob = struct.pack("<3f", 1.0, 0.0, 0.0)

    s_match = _sec(
        "h2:Deep",
        heading_path="Deep",
        raw_text="Detailed kernel derivation without matching literal tokens " * 4,
        summary="Kernel derivation.",
        embedding_blob=pack_embedding(q_vec),
    )
    s_other = _sec(
        "h2:Intro",
        heading_path="Intro",
        raw_text="Intro text.",
        summary="Intro.",
        embedding_blob=pack_embedding(ortho_vec),
    )
    s_bad_dim = _sec(
        "h2:Stale",
        heading_path="Stale",
        raw_text="Stale section.",
        summary="Stale.",
        embedding_blob=mismatch_blob,
    )
    s_corrupt = _sec(
        "h2:Corrupt",
        heading_path="Corrupt",
        raw_text="Corrupt bytes.",
        summary="Corrupt.",
        embedding_blob=b"123",
    )

    # Unit checks for score_section_cosine_batch
    assert score_section_cosine_batch([], [("a.md", s_match)]) == {}
    assert score_section_cosine_batch(q_vec, []) == {}
    assert score_section_cosine_batch(q_vec, [("a.md", _sec("h2:Empty", embedding_blob=None))]) == {}
    sec_scores = score_section_cosine_batch(
        q_vec,
        [("a.md", s_match), ("a.md", s_bad_dim), ("a.md", s_corrupt)],
    )
    assert list(sec_scores.keys()) == [("a.md", "h2:Deep")]
    assert sec_scores[("a.md", "h2:Deep")] == pytest.approx(1.0, rel=1e-5)

    # Pure-python fallback path
    monkeypatch.setattr(vectors_mod, "np", None)
    py_sec_scores = score_section_cosine_batch(q_vec, [("a.md", s_match)])
    assert py_sec_scores[("a.md", "h2:Deep")] == pytest.approx(1.0, rel=1e-5)
    monkeypatch.undo()

    with IndexStore(temp_vault, create_if_missing=True) as store:
        # Doc embedding is orthogonal to q_vec, only s_match section embedding matches!
        store.upsert_doc(
            _doc(
                "papers/sec_vec.md",
                top_dir="papers",
                title="Section Vector Doc",
                doc_summary="Broad overview.",
                embedding_blob=pack_embedding(ortho_vec),
            ),
            [s_other, s_match, s_bad_dim],
        )

        # Semantic mode finds doc via section embedding
        res_sem = search_l1(
            store,
            "unrelated query words",
            mode="semantic",
            threshold=0.8,
            embed_fn=lambda _q: q_vec,
        )
        assert len(res_sem["results"]) == 1
        item = res_sem["results"][0]
        assert item["path"] == "papers/sec_vec.md"
        assert item["matched_sections"][0]["section"] == "Deep"
        assert item["matched_sections"][0]["score"] == pytest.approx(1.0, abs=1e-4)
        # Long snippet without literal token match truncates cleanly
        assert item["matched_sections"][0]["snippet"].endswith("…")

        # Hybrid mode also finds doc via section embedding
        res_hyb = search_l1(
            store,
            "unrelated query words",
            mode="hybrid",
            threshold=0.8,
            embed_fn=lambda _q: q_vec,
        )
        assert [r["path"] for r in res_hyb["results"]] == ["papers/sec_vec.md"]
        assert res_hyb["results"][0]["matched_sections"][0]["section"] == "Deep"


def test_hybrid_graceful_degradation_and_semantic_strictness(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    vec4 = pack_embedding([1.0, 0.0, 0.0, 0.0])
    with IndexStore(temp_vault, create_if_missing=True) as store:
        store.upsert_doc(
            _doc(
                "notes/offline.md",
                title="Offline Search",
                doc_summary="Fallback verification note.",
                embedding_blob=vec4,
            ),
            [
                _sec(
                    "h2:Fallback",
                    heading_path="Fallback",
                    raw_text="Body contains unique_offline_symbol for FTS5 fallback.",
                    summary="Fallback section.",
                    embedding_blob=vec4,
                )
            ],
        )

        # 1. ProviderError during embed_fn: hybrid degrades, semantic raises
        def fail_provider(_q: str) -> list[float]:
            raise ProviderTimeoutError("embedding service timed out", operation="embed")

        res_prov = search_l1(store, "unique_offline_symbol", mode="hybrid", embed_fn=fail_provider)
        assert res_prov["degraded_mode"] == "keyword"
        assert res_prov["warnings"] == ["embedding service timed out"]
        assert [r["path"] for r in res_prov["results"]] == ["notes/offline.md"]
        assert res_prov["results"][0]["matched_sections"][0]["section"] == "Fallback"

        with pytest.raises(ProviderTimeoutError, match="timed out"):
            search_l1(store, "unique_offline_symbol", mode="semantic", embed_fn=fail_provider)

        # 2. OSError during embed_fn: hybrid degrades, semantic raises
        def fail_os(_q: str) -> list[float]:
            raise OSError("network unreachable")

        res_os = search_l1(store, "unique_offline_symbol", mode="hybrid", embed_fn=fail_os)
        assert res_os["degraded_mode"] == "keyword"
        assert "network unreachable" in res_os["warnings"][0]
        assert [r["path"] for r in res_os["results"]] == ["notes/offline.md"]

        with pytest.raises(OSError, match="network unreachable"):
            search_l1(store, "unique_offline_symbol", mode="semantic", embed_fn=fail_os)

        # 3. Dimension mismatch: hybrid degrades, semantic raises EmbeddingMismatchError
        wrong_dim_vec = [1.0, 0.0]  # 2 dims vs stored 4 dims
        res_dim = search_l1(
            store, "unique_offline_symbol", mode="hybrid", embed_fn=lambda _q: wrong_dim_vec
        )
        assert res_dim["degraded_mode"] == "keyword"
        assert "dim 4 != query dim 2" in res_dim["warnings"][0]
        assert [r["path"] for r in res_dim["results"]] == ["notes/offline.md"]

        with pytest.raises(EmbeddingMismatchError, match="dim 4 != query dim 2"):
            search_l1(
                store, "unique_offline_symbol", mode="semantic", embed_fn=lambda _q: wrong_dim_vec
            )

    # 4. CLI integration: warning banner + --section hint in Rich table and JSON
    runner = CliRunner()
    monkeypatch.setenv("EMBED_DIMS", "8")  # stored embeddings are 4 dims -> mismatch
    monkeypatch.setenv("COLUMNS", "200")
    r_cli_table = runner.invoke(app, ["search", "-o", str(temp_vault), "unique_offline_symbol", "--explain"])
    assert r_cli_table.exit_code == 0
    flat_out = " ".join(r_cli_table.output.split())
    assert "警告" in flat_out
    assert "语义 / BM25" in flat_out
    assert '--section "Fallback"' in flat_out

    # Search hitting L1 title without section hits (covers empty matched_sections branch in table)
    r_cli_l1 = runner.invoke(app, ["search", "-o", str(temp_vault), "Offline", "--mode", "keyword"])
    assert r_cli_l1.exit_code == 0
    assert "Offline Search" in " ".join(r_cli_l1.output.split())

    # Degraded with zero results still prints warning banner
    r_cli_empty = runner.invoke(app, ["search", "-o", str(temp_vault), "nonexistent_term_xyz"])
    assert r_cli_empty.exit_code == 0
    assert "警告" in r_cli_empty.output
    assert "未检索到匹配文档" in r_cli_empty.output

    # JSON output exposes degraded_mode, warnings, and matched_sections
    r_cli_json = runner.invoke(
        app, ["search", "-o", str(temp_vault), "unique_offline_symbol", "--json"]
    )
    assert r_cli_json.exit_code == 0
    payload = json.loads(r_cli_json.output)
    assert payload["degraded_mode"] == "keyword"
    assert payload["warnings"]
    assert payload["results"][0]["matched_sections"][0]["section"] == "Fallback"

    # Explicit --mode semantic still fails cleanly with exit_code 1
    r_cli_sem = runner.invoke(
        app, ["search", "-o", str(temp_vault), "unique_offline_symbol", "--mode", "semantic", "--json"]
    )
    assert r_cli_sem.exit_code == 1
    assert json.loads(r_cli_sem.output)["ok"] is False
