"""Round-2 TDD tests for IndexStore transactions/queries, fs_utils dir_cache, and move-scoring resilience."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import unicodedata

import pytest

from aiwiki.fs_utils import exact_case_doc_exists, sha256_text
from aiwiki.indexing.models import WorkItem
from aiwiki.indexing.moves import _score_overlap_pairs, match_moved_docs
from aiwiki.parsing import normalize_section_text
from aiwiki.search import pack_embedding
from aiwiki.settings import IndexingSettings
from aiwiki.storage import INDEX_DB_REL_PATH, SCHEMA_VERSION, DocRecord, IndexStore, SectionRecord
import aiwiki.indexing.moves as moves_mod


def _make_doc(
    doc_path: str = "notes/alpha.md",
    *,
    top_dir: str = "notes",
    title: str = "Alpha",
    file_sha256: str = "sha1",
    structure_sig: str = "sig1",
    char_count: int = 120,
    doc_summary: str = "Alpha summary",
    embedding_blob: bytes | None = None,
    embed_sig: str = "esig1",
    summary_sig: str = "ssig1",
) -> DocRecord:
    return DocRecord(
        doc_path=doc_path,
        top_dir=top_dir,
        title=title,
        frontmatter={"tags": ["ai"]},
        h2_titles=["Intro"],
        file_sha256=file_sha256,
        structure_sig=structure_sig,
        char_count=char_count,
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
    char_count: int = 80,
    summary: str = "Intro summary",
    raw_text: str = "Intro body text",
    embedding_blob: bytes | None = None,
) -> SectionRecord:
    return SectionRecord(
        section_key=section_key,
        heading_path=heading_path,
        level=2,
        anchor_norm_sha=anchor_norm_sha,
        anchor_norm_text=anchor_norm_text,
        char_count=char_count,
        is_summarized=True,
        summary=summary,
        updated_at="2026-01-01T00:00:00Z",
        raw_text=raw_text,
        embedding_blob=embedding_blob,
    )


def _create_v3_db_without_staged_table(vault: Path) -> None:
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


# ---------------------------------------------------------------------------
# 1a. Cached _has_staged_table on IndexStore
# ---------------------------------------------------------------------------


def test_staged_table_existence_cached_per_connection(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 3
    vault = tmp_path / "vault_cache"
    _create_v3_db_without_staged_table(vault)

    with IndexStore(vault, create_if_missing=False) as store:
        assert store._has_staged_table is None
        assert store._conn is not None

        traced: list[str] = []
        store._conn.set_trace_callback(traced.append)

        # First check probes sqlite_master once and caches False
        assert store.get_staged_sections(["a.md"], summary_sig="s1") == {}
        assert store._has_staged_table is False
        master_queries = [sql for sql in traced if "sqlite_master" in sql]
        assert len(master_queries) == 1

        # Subsequent checks must NOT re-query sqlite_master
        traced.clear()
        store.delete_staged_sections(["a.md"])
        assert store.purge_orphan_staged_sections({"a.md"}) == 0
        store.upsert_doc(_make_doc("a.md"), [_make_sec()])
        store.move_doc("a.md", _make_doc("b.md"), [_make_sec()])
        store.delete_docs(["b.md"])
        assert [sql for sql in traced if "sqlite_master" in sql] == []
        assert store._has_staged_table is False

        # _ensure_staged_sections_table (via save_staged_sections) sets cache to True
        store.save_staged_sections("c.md", [_make_sec()], summary_sig="s1")
        assert store._has_staged_table is True

        traced.clear()
        got = store.get_staged_sections(["c.md"], summary_sig="s1")
        assert "c.md" in got
        assert store.purge_orphan_staged_sections(set()) == 1
        assert [sql for sql in traced if "sqlite_master" in sql] == []


# ---------------------------------------------------------------------------
# 1b. Reentrant IndexStore.transaction()
# ---------------------------------------------------------------------------


def test_transaction_standalone_autocommits_and_outer_rolls_back_all(tmp_path: Path) -> None:
    vault = tmp_path / "vault_tx"
    blob_a = pack_embedding([1.0, 0.0])
    blob_b = pack_embedding([0.0, 1.0])

    # Missing DB raises RuntimeError on transaction()
    missing_vault = tmp_path / "missing_vault"
    missing_vault.mkdir()
    with IndexStore(missing_vault, create_if_missing=False) as missing_store:
        with pytest.raises(RuntimeError, match="does not exist"):
            with missing_store.transaction():
                pass

    with IndexStore(vault, create_if_missing=True) as store:
        # Standalone calls auto-commit immediately (visible from another connection)
        store.set_meta({"k": "v1"})
        store.upsert_doc(
            _make_doc("a.md", file_sha256="sha_a", doc_summary="sum_a", embedding_blob=blob_a),
            [_make_sec("h2:Intro", anchor_norm_sha="asha_a", summary="sec_a", embedding_blob=blob_a)],
        )
        store.upsert_doc(
            _make_doc("keep.md", file_sha256="sha_k", doc_summary="sum_k", embedding_blob=blob_a),
            [_make_sec("h2:Keep", anchor_norm_sha="asha_k", summary="sec_k", embedding_blob=blob_a)],
        )
        store.save_staged_sections("orphan_staged.md", [_make_sec("h2:Orph")], summary_sig="ssig1")
        store.save_staged_sections("del_staged.md", [_make_sec("h2:Del")], summary_sig="ssig1")

        with IndexStore(vault, create_if_missing=False) as reader:
            assert reader.get_meta()["k"] == "v1"
            assert reader.get_doc("a.md") is not None
            assert reader.get_doc("keep.md") is not None
            assert "orphan_staged.md" in reader.get_staged_sections(["orphan_staged.md"], summary_sig="ssig1")

        # Exception inside outer transaction() MUST roll back ALL preceding operations
        with pytest.raises(RuntimeError, match="abort tx"):
            with store.transaction():
                store.set_meta({"k": "v2"})
                store.upsert_doc(_make_doc("new.md"), [_make_sec()])
                store.move_doc("a.md", _make_doc("a_moved.md"), [_make_sec()])
                store.update_embeddings_batch([("keep.md", blob_b)], embed_sig="esig_new")
                store.update_section_embeddings_batch([("keep.md", "h2:Keep", blob_b)])
                store.update_embeddings_batch_guarded(
                    [("keep.md", blob_b, "sha_k", "sum_k")], embed_sig="esig_new2"
                )
                store.update_section_embeddings_batch_guarded(
                    [("keep.md", "h2:Keep", blob_b, "asha_k", "sec_k", "sha_k")]
                )
                store.save_staged_sections("staged_new.md", [_make_sec()], summary_sig="ssig1")
                store.delete_staged_sections(["del_staged.md"])
                store.purge_orphan_staged_sections({"keep.md", "del_staged.md", "staged_new.md"})
                store.delete_docs(["keep.md"])
                raise RuntimeError("abort tx")

        assert store._in_tx_depth == 0
        assert store._conn is not None
        assert store._conn.in_transaction is False

        # Every prior state must be intact
        assert store.get_meta()["k"] == "v1"
        assert store.get_doc("new.md") is None
        assert store.get_doc("a_moved.md") is None
        assert store.get_doc("a.md") is not None
        keep_doc = store.get_doc("keep.md")
        assert keep_doc is not None
        assert keep_doc.embed_sig == "esig1"
        assert keep_doc.embedding_blob == blob_a
        assert store.get_section_summaries("keep.md")["h2:Keep"].embedding_blob == blob_a
        assert store.get_staged_sections(["staged_new.md"], summary_sig="ssig1") == {}
        assert "del_staged.md" in store.get_staged_sections(["del_staged.md"], summary_sig="ssig1")
        assert "orphan_staged.md" in store.get_staged_sections(["orphan_staged.md"], summary_sig="ssig1")


def test_transaction_reentrant_savepoint_and_visibility(tmp_path: Path) -> None:
    vault = tmp_path / "vault_sp"
    with IndexStore(vault, create_if_missing=True) as store:
        assert store._conn is not None
        traced: list[str] = []
        store._conn.set_trace_callback(traced.append)

        with store.transaction():
            store.upsert_doc(_make_doc("outer.md"), [_make_sec()])
            # Must NOT be committed yet to another reader
            with IndexStore(vault, create_if_missing=False) as reader:
                assert reader.get_doc("outer.md") is None

            # Caught inner transaction failure rolls back only inner savepoint
            with pytest.raises(ValueError, match="inner fail"):
                with store.transaction():
                    store.upsert_doc(_make_doc("inner_bad.md"), [_make_sec()])
                    raise ValueError("inner fail")

            # Clean inner transaction succeeds within outer
            with store.transaction():
                store.upsert_doc(_make_doc("inner_ok.md"), [_make_sec()])

            # Still uncommitted until outer exits
            with IndexStore(vault, create_if_missing=False) as reader:
                assert reader.get_doc("outer.md") is None
                assert reader.get_doc("inner_ok.md") is None

        assert store._in_tx_depth == 0
        assert store.get_doc("outer.md") is not None
        assert store.get_doc("inner_bad.md") is None
        assert store.get_doc("inner_ok.md") is not None

        assert any("SAVEPOINT" in sql.upper() for sql in traced)
        assert any("ROLLBACK TO SAVEPOINT" in sql.upper() for sql in traced)
        assert any("RELEASE SAVEPOINT" in sql.upper() for sql in traced)


# ---------------------------------------------------------------------------
# 1c & 1d. all_embeddings_match & all_summaries_match
# ---------------------------------------------------------------------------


def test_all_embeddings_match_and_all_summaries_match(tmp_path: Path) -> None:
    missing_vault = tmp_path / "missing_match"
    missing_vault.mkdir()
    with IndexStore(missing_vault, create_if_missing=False) as missing_store:
        assert missing_store.all_embeddings_match("esig1", 8) is True
        assert missing_store.all_summaries_match("ssig1") is True

    vault = tmp_path / "vault_match"
    good_blob = pack_embedding([1.0, 2.0])  # 8 bytes
    bad_blob = pack_embedding([1.0, 2.0, 3.0])  # 12 bytes

    with IndexStore(vault, create_if_missing=True) as store:
        # Empty DB matches
        assert store.all_embeddings_match("esig1", 8) is True
        assert store.all_summaries_match("ssig1") is True

        store.upsert_doc(
            _make_doc("a.md", embedding_blob=good_blob, embed_sig="esig1", summary_sig="ssig1"),
            [_make_sec("h2:A", embedding_blob=good_blob)],
        )
        # Doc with NULL embedding_blob is permitted if embed_sig matches and sections have valid blobs
        store.upsert_doc(
            _make_doc("b.md", embedding_blob=None, embed_sig="esig1", summary_sig="ssig1"),
            [_make_sec("h2:B", embedding_blob=good_blob)],
        )

        assert store._conn is not None
        traced: list[str] = []
        store._conn.set_trace_callback(traced.append)
        assert store.all_embeddings_match("esig1", 8) is True
        assert store.all_summaries_match("ssig1") is True
        assert all("SELECT 1 FROM" in sql for sql in traced)
        store._conn.set_trace_callback(None)

        # Wrong expected_bytes or embed_sig -> False
        assert store.all_embeddings_match("esig1", 12) is False
        assert store.all_embeddings_match("esig_other", 8) is False
        assert store.all_summaries_match("ssig_other") is False

        # Section with NULL embedding_blob -> False
        store.upsert_doc(
            _make_doc("c.md", embedding_blob=good_blob, embed_sig="esig1", summary_sig="ssig1"),
            [_make_sec("h2:C", embedding_blob=None)],
        )
        assert store.all_embeddings_match("esig1", 8) is False

        # Fix c.md section to bad_blob length -> still False
        store.update_section_embeddings_batch([("c.md", "h2:C", bad_blob)])
        assert store.all_embeddings_match("esig1", 8) is False

        # Fix c.md section to good_blob, but set b.md doc embedding_blob to wrong length -> False
        store.update_section_embeddings_batch([("c.md", "h2:C", good_blob)])
        assert store.all_embeddings_match("esig1", 8) is True
        store.update_embeddings_batch([("b.md", bad_blob)], embed_sig="esig1")
        assert store.all_embeddings_match("esig1", 8) is False

        # Restore b.md and change one doc's summary_sig -> all_summaries_match False
        store.update_embeddings_batch([("b.md", good_blob)], embed_sig="esig1")
        assert store.all_embeddings_match("esig1", 8) is True
        store.upsert_doc(
            _make_doc("b.md", embedding_blob=good_blob, embed_sig="esig1", summary_sig="ssig_stale"),
            [_make_sec("h2:B", embedding_blob=good_blob)],
        )
        assert store.all_summaries_match("ssig1") is False


# ---------------------------------------------------------------------------
# 1e. purge_orphan_staged_sections
# ---------------------------------------------------------------------------


def test_purge_orphan_staged_sections_zero_write_and_chunked_delete(tmp_path: Path) -> None:
    missing_vault = tmp_path / "missing_purge_staged"
    missing_vault.mkdir()
    with IndexStore(missing_vault, create_if_missing=False) as missing_store:
        assert missing_store.purge_orphan_staged_sections({"a.md"}) == 0

    legacy_vault = tmp_path / "legacy_purge_staged"
    _create_v3_db_without_staged_table(legacy_vault)
    with IndexStore(legacy_vault, create_if_missing=False) as legacy_store:
        assert legacy_store._conn is not None
        traced: list[str] = []
        legacy_store._conn.set_trace_callback(traced.append)
        assert legacy_store.purge_orphan_staged_sections({"a.md"}) == 0
        assert not any(
            kw in sql.upper() for sql in traced for kw in ("DELETE", "BEGIN", "COMMIT", "INSERT", "UPDATE")
        )

    vault = tmp_path / "vault_purge_staged"
    with IndexStore(vault, create_if_missing=True) as store:
        store.save_staged_sections("live.md", [_make_sec("h2:L1")], summary_sig="s1")
        store.save_staged_sections(
            "orphan_two.md",
            [_make_sec("h2:O1"), _make_sec("h2:O2")],
            summary_sig="s1",
        )
        # More than _BATCH_SIZE (500) orphan paths to verify chunked delete
        extra_orphans = [f"extra/doc_{i}.md" for i in range(520)]
        for p in extra_orphans:
            store.save_staged_sections(p, [_make_sec("h2:E1")], summary_sig="s1")

        # When all staged paths are in live_doc_paths -> zero writes
        all_paths = {"live.md", "orphan_two.md", *extra_orphans}
        assert store._conn is not None
        traced_clean: list[str] = []
        store._conn.set_trace_callback(traced_clean.append)
        assert store.purge_orphan_staged_sections(all_paths) == 0
        assert store._conn.in_transaction is False
        assert not any(
            kw in sql.upper() for sql in traced_clean for kw in ("DELETE", "BEGIN", "COMMIT", "INSERT", "UPDATE")
        )

        # Purge everything except live.md -> deletes 2 + 520 = 522 rows
        store._conn.set_trace_callback(None)
        deleted_rows = store.purge_orphan_staged_sections({"live.md"})
        assert deleted_rows == 522
        assert "live.md" in store.get_staged_sections(["live.md"], summary_sig="s1")
        assert store.get_staged_sections(["orphan_two.md", "extra/doc_0.md", "extra/doc_519.md"], summary_sig="s1") == {}

        # Clean again -> zero writes
        traced_clean.clear()
        store._conn.set_trace_callback(traced_clean.append)
        assert store.purge_orphan_staged_sections({"live.md"}) == 0
        assert not any(
            kw in sql.upper() for sql in traced_clean for kw in ("DELETE", "BEGIN", "COMMIT", "INSERT", "UPDATE")
        )


# ---------------------------------------------------------------------------
# 2. exact_case_doc_exists with dir_cache
# ---------------------------------------------------------------------------


def test_exact_case_doc_exists_dir_cache_limits_listdir_calls(
    temp_vault: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sub = temp_vault / "docs" / "sub"
    sub.mkdir(parents=True, exist_ok=True)
    for name in ("a.md", "b.md", "c.md", "Cafe.md", unicodedata.normalize("NFD", "r\u00e9sum\u00e9.md")):
        (sub / name).write_text("# Doc\n\nBody.\n", encoding="utf-8")

    listdir_calls: list[Path] = []
    real_listdir = os.listdir

    def _spy_listdir(path: Path | str) -> list[str]:
        listdir_calls.append(Path(path).resolve())
        return real_listdir(path)

    monkeypatch.setattr(os, "listdir", _spy_listdir)

    cache: dict[Path, dict[str, str]] = {}
    assert exact_case_doc_exists(temp_vault, "sub/a.md", dir_cache=cache) is True
    assert exact_case_doc_exists(temp_vault, "sub/b.md", dir_cache=cache) is True
    assert exact_case_doc_exists(temp_vault, "sub/c.md", dir_cache=cache) is True
    assert exact_case_doc_exists(temp_vault, "sub/Cafe.md", dir_cache=cache) is True
    assert exact_case_doc_exists(temp_vault, "sub/cafe.md", dir_cache=cache) is False
    assert exact_case_doc_exists(temp_vault, unicodedata.normalize("NFC", "sub/r\u00e9sum\u00e9.md"), dir_cache=cache) is True
    assert exact_case_doc_exists(temp_vault, "sub/missing.md", dir_cache=cache) is False

    docs_dir = (temp_vault / "docs").resolve()
    sub_dir = (temp_vault / "docs" / "sub").resolve()
    assert listdir_calls.count(docs_dir) == 1
    assert listdir_calls.count(sub_dir) == 1

    # Behavior without dir_cache remains identical
    listdir_calls.clear()
    assert exact_case_doc_exists(temp_vault, "sub/a.md") is True
    assert exact_case_doc_exists(temp_vault, "sub/cafe.md") is False
    assert listdir_calls.count(sub_dir) == 2


# ---------------------------------------------------------------------------
# 3. _score_overlap_pairs skips malformed documents
# ---------------------------------------------------------------------------


def test_score_overlap_pairs_skips_malformed_file_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = "Shared section body content that is long enough for overlap matching."
    norm_sha = sha256_text(normalize_section_text(body))
    valid_md = f"# Valid\n\n## Shared\n\n{body}\n"

    bad_item = WorkItem(
        rel_path="bad.md",
        abs_path=tmp_path / "bad.md",
        normalized_raw="# Bad\n",
        file_sha="sha_bad",
        existing_doc=None,
        force_full=False,
    )
    good_item = WorkItem(
        rel_path="moved_good.md",
        abs_path=tmp_path / "moved_good.md",
        normalized_raw=valid_md,
        file_sha="sha_good_new",
        existing_doc=None,
        force_full=False,
    )

    real_parse = moves_mod.parse_document_tree

    def _flaky_parse(rel_path: str, raw: str, **kwargs):
        if rel_path == "bad.md":
            raise ValueError("malformed frontmatter or tree")
        return real_parse(rel_path, raw, **kwargs)

    monkeypatch.setattr(moves_mod, "parse_document_tree", _flaky_parse)

    del_profiles = {"old_good.md": ({norm_sha: [0]}, len(normalize_section_text(body)))}
    scored = _score_overlap_pairs([0, 1], [bad_item, good_item], del_profiles, IndexingSettings())
    assert len(scored) == 1
    assert scored[0][3] == 1
    assert scored[0][4] == "old_good.md"

    # End-to-end via match_moved_docs
    vault = tmp_path / "vault_moves"
    with IndexStore(vault, create_if_missing=True) as store:
        store.upsert_doc(
            _make_doc("old_good.md", file_sha256="sha_old"),
            [
                _make_sec(
                    "h2:Shared",
                    heading_path="Shared",
                    anchor_norm_sha=norm_sha,
                    char_count=len(normalize_section_text(body)),
                    raw_text=body,
                )
            ],
        )
        updated, claimed = match_moved_docs(
            [bad_item, good_item],
            ["old_good.md"],
            store,
            idx_cfg=IndexingSettings(),
            full=False,
            use_default_llm=False,
            prev_meta_summary_sig="",
            summary_sig="",
        )
        assert updated[0].moved_from is None
        assert updated[1].moved_from == "old_good.md"
        assert claimed == {"old_good.md"}
