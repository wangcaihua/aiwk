"""Comprehensive unit & integration tests for aiwiki.storage and aiwiki.search."""

from __future__ import annotations

import math
from pathlib import Path
import sqlite3
import struct

import pytest

from aiwiki.errors import EmbeddingMismatchError
from aiwiki.search import (
    build_bm25_profile,
    build_l1_embed_input,
    pack_embedding,
    score_bm25,
    score_cosine_batch,
    search_l1,
    tokenize_for_bm25,
    unpack_embedding,
)
import aiwiki.search.vectors as vectors_mod
from aiwiki.settings import SearchSettings, Settings
from aiwiki.storage import (
    INDEX_DB_REL_PATH,
    SCHEMA_VERSION,
    DocCatalogItem,
    DocRecord,
    IndexStore,
    SectionRecord,
)


def _make_doc(
    doc_path: str = "notes/alpha.md",
    *,
    top_dir: str = "notes",
    title: str = "Alpha",
    frontmatter: dict | None = None,
    h2_titles: list[str] | None = None,
    file_sha256: str = "sha1",
    structure_sig: str = "sig1",
    char_count: int = 120,
    doc_summary: str = "Alpha summary",
    embedding_blob: bytes | None = None,
    bm25_profile: dict | None = None,
    updated_at: str = "",
) -> DocRecord:
    return DocRecord(
        doc_path=doc_path,
        top_dir=top_dir,
        title=title,
        frontmatter=frontmatter if frontmatter is not None else {"tags": ["ai", "ml"]},
        h2_titles=h2_titles if h2_titles is not None else ["Intro", "Details"],
        file_sha256=file_sha256,
        structure_sig=structure_sig,
        char_count=char_count,
        doc_summary=doc_summary,
        embedding_blob=embedding_blob,
        bm25_profile=bm25_profile if bm25_profile is not None else {"tf": {"alpha": 2.5}, "dl": 2.5},
        updated_at=updated_at,
    )


def _make_sec(
    section_key: str = "h2:Intro",
    *,
    heading_path: str = "Intro",
    level: int = 2,
    anchor_norm_sha: str = "asha1",
    anchor_norm_text: str = "normalized intro text",
    char_count: int = 80,
    is_summarized: bool = True,
    summary: str = "Intro summary",
    updated_at: str = "",
) -> SectionRecord:
    return SectionRecord(
        section_key=section_key,
        heading_path=heading_path,
        level=level,
        anchor_norm_sha=anchor_norm_sha,
        anchor_norm_text=anchor_norm_text,
        char_count=char_count,
        is_summarized=is_summarized,
        summary=summary,
        updated_at=updated_at,
    )


# ---------------------------------------------------------------------------
# aiwiki.storage tests
# ---------------------------------------------------------------------------


def test_index_store_missing_db_no_create(tmp_path: Path) -> None:
    vault = tmp_path / "uninitialized"
    vault.mkdir()
    with IndexStore(vault, create_if_missing=False) as store:
        assert store.exists() is False
        assert not (vault / INDEX_DB_REL_PATH).exists()
        assert store.schema_version() == 0
        assert store.get_meta() == {}
        assert store.get_doc("notes/a.md") is None
        assert store.get_docs_map() == {}
        assert store.get_docs_map(["notes/a.md"]) == {}
        assert store.list_catalog_items() == []
        assert store.list_search_records() == []
        assert store.get_section_summaries("notes/a.md") == {}
        assert store.get_sections_for_docs([]) == {}
        assert store.get_sections_for_docs(["notes/a.md"]) == {}
        assert store.list_section_records() == []
        assert store.search_sections_fts(["alpha"]) == []
        assert store.delete_docs([]) == 0
        assert store.delete_docs(["notes/a.md"]) == 0

        with pytest.raises(RuntimeError, match="does not exist"):
            store.set_meta({"k": "v"})
        with pytest.raises(RuntimeError, match="does not exist"):
            store.upsert_doc(_make_doc(), [])
        with pytest.raises(RuntimeError, match="does not exist"):
            store.update_embeddings_batch([("notes/a.md", b"1234")])
        with pytest.raises(RuntimeError, match="does not exist"):
            store.update_section_embeddings_batch([("notes/a.md", "h2:Intro", b"1234")])
    # Calling close() again when _conn is None is a safe no-op
    store.close()


def test_index_store_legacy_v0_and_v1_migration(tmp_path: Path) -> None:
    for legacy_ver in (0, 1):
        vault = tmp_path / f"legacy_v{legacy_ver}"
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
        conn.execute(
            """INSERT INTO doc_index VALUES (
                'legacy/doc.md', 'legacy', 'Legacy Doc', '{"tags":["old"]}', '["H2"]',
                'fsha', 'ssig', 42, 'Legacy summary', NULL, '{"tf":{"legacy":1.0},"dl":1.0}',
                '2025-01-01T00:00:00Z'
            )"""
        )
        conn.execute(
            """INSERT INTO section_summaries VALUES (
                'legacy/doc.md', 'h2:H2', 'H2', 2, 'ssha', 'norm', 20, 1, 'Sec sum',
                '2025-01-01T00:00:00Z'
            )"""
        )
        conn.execute(f"PRAGMA user_version = {legacy_ver}")
        conn.commit()
        conn.close()

        with IndexStore(vault, create_if_missing=False) as store:
            assert store.exists() is True
            assert store.schema_version() == SCHEMA_VERSION == 3
            assert store.get_meta() == {}
            store.set_meta({"embed_provider": "hash", "embed_dims": "16"})
            assert store.get_meta() == {"embed_provider": "hash", "embed_dims": "16"}
            # Empty set_meta is a no-op
            store.set_meta({})
            # Update existing key
            store.set_meta({"embed_dims": "32"})
            assert store.get_meta()["embed_dims"] == "32"

            doc = store.get_doc("legacy/doc.md")
            assert doc is not None
            assert doc.title == "Legacy Doc"
            assert doc.frontmatter == {"tags": ["old"]}
            assert doc.h2_titles == ["H2"]
            assert doc.embedding_blob is None

            secs = store.get_section_summaries("legacy/doc.md")
            assert "h2:H2" in secs
            assert secs["h2:H2"].summary == "Sec sum"


def test_index_store_corrupt_json_recovers_gracefully(tmp_path: Path) -> None:
    vault = tmp_path / "corrupt_json"
    with IndexStore(vault, create_if_missing=True) as store:
        conn = store._require_conn()
        with conn:
            cols = (
                "(doc_path, top_dir, title, frontmatter_json, h2_titles_json, file_sha256, "
                "structure_sig, char_count, doc_summary, embedding_blob, bm25_profile_json, updated_at)"
            )
            conn.execute(
                f"""INSERT INTO doc_index {cols} VALUES (
                    'bad.md', '', 'Bad JSON', '{{not valid json', '["wrong_type"',
                    'sha', 'sig', 10, 'sum', NULL, 'not-json', '2025-01-01T00:00:00Z'
                )"""
            )
            conn.execute(
                f"""INSERT INTO doc_index {cols} VALUES (
                    'wrong_type.md', '', 'Wrong JSON Type', '[1, 2, 3]', '{{"a": 1}}',
                    'sha2', 'sig2', 11, 'sum2', NULL, '{{"tf": "bad", "dl": "bad"}}',
                    '2025-01-01T00:00:00Z'
                )"""
            )
            conn.execute(
                f"""INSERT INTO doc_index {cols} VALUES (
                    'empty_raw.md', '', 'Empty Raw', '', '',
                    'sha3', 'sig3', 12, 'sum3', NULL, '',
                    '2025-01-01T00:00:00Z'
                )"""
            )

        for path in ("bad.md", "wrong_type.md", "empty_raw.md"):
            rec = store.get_doc(path)
            assert rec is not None
            assert rec.frontmatter == {}
            assert rec.h2_titles == []
            assert rec.bm25_profile == {"tf": {}, "dl": 0.0}

        cats = store.list_catalog_items()
        assert len(cats) == 3
        assert all(isinstance(c, DocCatalogItem) and c.frontmatter == {} and c.h2_titles == [] for c in cats)


def test_index_store_crud_batching_prefix_and_cascade(tmp_path: Path) -> None:
    vault = tmp_path / "crud"
    with IndexStore(vault, create_if_missing=True) as store:
        assert store.get_doc("") is None
        assert store.get_section_summaries("") == {}
        assert store.get_sections_for_docs(["", "./"]) == {}
        assert store.delete_docs([""]) == 0

        blob = pack_embedding([1.0, 2.0, 3.0, 4.0])
        d1 = _make_doc("dir_one/sub_a.md", top_dir="dir_one", title="Sub A", embedding_blob=blob)
        d2 = _make_doc("dir_one/sub_b.md", top_dir="dir_one", title="Sub B")
        d3 = _make_doc("dir%two/item.md", top_dir="dir%two", title="Pct Item")
        d_root = _make_doc("root.md", top_dir="", title="Root")

        store.upsert_doc(d1, [_make_sec("h2:S1", is_summarized=True), _make_sec("lead", is_summarized=False)])
        store.upsert_doc(d2, [_make_sec("h2:S2")])
        store.upsert_doc(d3, [])
        store.upsert_doc(d_root, [])

        # Re-upsert d1 with empty sections deletes old sections
        store.upsert_doc(d1, [])
        assert store.get_section_summaries("dir_one/sub_a.md") == {}
        # Put one section back for cascade check
        store.upsert_doc(d1, [_make_sec("h2:S1")])

        # Prefix filtering including '.' / '' / wildcard chars '_' & '%'
        assert len(store.list_catalog_items(prefix=None)) == 4
        assert len(store.list_catalog_items(prefix="./")) == 4
        assert [c.doc_path for c in store.list_catalog_items(prefix="dir_one")] == [
            "dir_one/sub_a.md",
            "dir_one/sub_b.md",
        ]
        assert [c.doc_path for c in store.list_catalog_items(prefix="dir_one/sub_a")] == ["dir_one/sub_a.md"]
        assert [c.doc_path for c in store.list_catalog_items(prefix="dir%two/")] == ["dir%two/item.md"]
        assert [r.doc_path for r in store.list_search_records(prefix="root.md")] == ["root.md"]

        # update_embeddings_batch (empty & non-empty)
        store.update_embeddings_batch([])
        new_blob = pack_embedding([0.0, 1.0, 0.0, 0.0])
        store.update_embeddings_batch([("dir_one/sub_b.md", new_blob), ("dir_one/sub_a.md", None)])
        assert store.get_doc("dir_one/sub_b.md").embedding_blob == new_blob  # type: ignore[union-attr]
        assert store.get_doc("dir_one/sub_a.md").embedding_blob is None  # type: ignore[union-attr]

        # Batch chunking > 500 for get_docs_map, get_sections_for_docs, delete_docs
        bulk_paths = [f"bulk/doc_{i:04d}.md" for i in range(510)]
        for i, bp in enumerate(bulk_paths):
            store.upsert_doc(
                _make_doc(bp, top_dir="bulk", title=f"Bulk {i}"),
                [_make_sec("lead", summary=f"S{i}")] if i % 100 == 0 else [],
            )

        all_docs = store.get_docs_map()
        assert len(all_docs) == 514
        subset_map = store.get_docs_map(bulk_paths)
        assert len(subset_map) == 510

        sec_map = store.get_sections_for_docs(bulk_paths + ["dir_one/sub_a.md"])
        assert len(sec_map) == 511
        assert "h2:S1" in sec_map["dir_one/sub_a.md"]
        assert "lead" in sec_map["bulk/doc_0000.md"]
        assert sec_map["bulk/doc_0001.md"] == {}

        deleted_count = store.delete_docs(bulk_paths + ["dir_one/sub_a.md", "nonexistent.md"])
        assert deleted_count == 511
        assert store.get_doc("dir_one/sub_a.md") is None
        # Cascade delete cleaned section_summaries
        assert store.get_section_summaries("dir_one/sub_a.md") == {}


# ---------------------------------------------------------------------------
# aiwiki.search.bm25 tests
# ---------------------------------------------------------------------------


def test_bm25_tokenization_profile_and_scoring() -> None:
    assert tokenize_for_bm25("") == []
    assert tokenize_for_bm25("the and of is a 的 了 和 在 是") == []

    tech_tokens = tokenize_for_bm25("FlashAttention2 uses kv_cache, ZeRO-3, tl.make_block_ptr, C++ and 深度学习")
    assert "flashattention2" in tech_tokens
    assert "kv_cache" in tech_tokens
    assert "zero-3" in tech_tokens
    assert "tl.make_block_ptr" in tech_tokens
    assert "c++" in tech_tokens
    assert "深度" in tech_tokens or "深度学习" in tech_tokens

    cfg = SearchSettings(title_weight=3.0)
    profile = build_bm25_profile(
        doc_path="ml/flash-attn.md",
        title="FlashAttention2",
        aliases=["FA2"],
        tags=["gpu", "kernel"],
        h2_titles=["Tiling", "Softmax"],
        doc_summary="Efficient attention kernel using SRAM.",
        settings=cfg,
    )
    assert profile["dl"] > 0
    assert profile["tf"]["flashattention2"] >= 3.0
    assert profile["tf"]["fa2"] >= cfg.alias_weight

    # Empty docs / empty query / zero avgdl
    assert score_bm25("flash", []) == {}
    empty_prof_doc = _make_doc("empty.md", bm25_profile={})
    assert score_bm25("", [empty_prof_doc]) == {"empty.md": 0.0}
    assert score_bm25("the and", [empty_prof_doc]) == {"empty.md": 0.0}
    assert score_bm25("flashattention2", [empty_prof_doc]) == {"empty.md": 0.0}

    d_match = _make_doc("match.md", bm25_profile=profile)
    d_other = _make_doc("other.md", bm25_profile={"tf": {"unrelated": 2.0}, "dl": 2.0})
    scores = score_bm25("flashattention2 unknownterm", [d_match, d_other])
    assert scores["match.md"] > 0.0
    assert scores["other.md"] == 0.0


# ---------------------------------------------------------------------------
# aiwiki.search.vectors tests
# ---------------------------------------------------------------------------


def test_vectors_pack_unpack_and_embed_input() -> None:
    txt_full = build_l1_embed_input(
        title="Doc",
        aliases=["A1", "A2"],
        tags=["t1"],
        h2_titles=["Sec1", "Sec2"],
        doc_summary="Concise summary",
    )
    assert "标题: Doc" in txt_full
    assert "别名: A1, A2" in txt_full
    assert "标签: t1" in txt_full
    assert "章节大纲: Sec1 / Sec2" in txt_full
    assert "摘要: Concise summary" in txt_full

    txt_min = build_l1_embed_input(title="Only", aliases=[], tags=[], h2_titles=[], doc_summary="S")
    assert txt_min == "标题: Only\n摘要: S"

    assert pack_embedding(None) is None
    assert pack_embedding([]) is None
    assert unpack_embedding(None) is None
    assert unpack_embedding(b"") is None

    zero_blob = pack_embedding([0.0, 0.0, 0.0])
    assert zero_blob is not None
    assert list(unpack_embedding(zero_blob) or []) == [0.0, 0.0, 0.0]

    blob = pack_embedding([3.0, 4.0])
    arr = unpack_embedding(blob)
    assert arr is not None
    assert math.isclose(arr[0], 0.6, rel_tol=1e-5)
    assert math.isclose(arr[1], 0.8, rel_tol=1e-5)


def test_vectors_score_cosine_numpy_and_python_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    b1 = pack_embedding([1.0, 0.0, 0.0, 0.0])
    b2 = pack_embedding([0.0, 1.0, 0.0, 0.0])
    d1 = _make_doc("d1.md", embedding_blob=b1)
    d2 = _make_doc("d2.md", embedding_blob=b2)
    d_none = _make_doc("d_none.md", embedding_blob=None)

    assert score_cosine_batch([], [d1]) == {"d1.md": 0.0}
    assert score_cosine_batch([1.0, 0.0, 0.0, 0.0], []) == {}
    assert score_cosine_batch([1.0, 0.0, 0.0, 0.0], [d_none]) == {"d_none.md": 0.0}

    # Numpy path (when numpy is available)
    np_scores = score_cosine_batch([1.0, 1.0, 0.0, 0.0], [d1, d2, d_none])
    assert math.isclose(np_scores["d1.md"], math.sqrt(0.5), rel_tol=1e-5)
    assert math.isclose(np_scores["d2.md"], math.sqrt(0.5), rel_tol=1e-5)
    assert np_scores["d_none.md"] == 0.0

    # Pure-Python fallback path
    monkeypatch.setattr(vectors_mod, "np", None)
    py_scores = score_cosine_batch([1.0, 1.0, 0.0, 0.0], [d1, d2, d_none])
    assert math.isclose(py_scores["d1.md"], math.sqrt(0.5), rel_tol=1e-5)
    assert math.isclose(py_scores["d2.md"], math.sqrt(0.5), rel_tol=1e-5)
    assert py_scores["d_none.md"] == 0.0

    # Ensure numpy vectorized path is also exercised even when numpy is not installed
    if np_scores is not None:
        assert math.isclose(py_scores["d1.md"], np_scores["d1.md"], rel_tol=1e-5)
        assert math.isclose(py_scores["d2.md"], np_scores["d2.md"], rel_tol=1e-5)

    class _FakeArr:
        def __init__(self, vals: list[float]) -> None:
            self.vals = vals

        def astype(self, _dtype: object) -> "_FakeArr":
            return self

        def __matmul__(self, other: "_FakeArr") -> "_FakeArr":
            return _FakeArr([sum(a * b for a, b in zip(row, other.vals)) for row in self.vals])

        def tolist(self) -> list[float]:
            return list(self.vals)

    class _FakeNp:
        float32 = "f4"
        float64 = "f8"

        @staticmethod
        def frombuffer(blob: bytes, dtype: object = None) -> _FakeArr:
            n = len(blob) // 4
            return _FakeArr(list(struct.unpack(f"<{n}f", blob)))

        @staticmethod
        def vstack(rows: list[_FakeArr]) -> _FakeArr:
            return _FakeArr([r.vals for r in rows])  # type: ignore[misc]

    monkeypatch.setattr(vectors_mod, "np", _FakeNp())
    fake_np_scores = score_cosine_batch([1.0, 1.0, 0.0, 0.0], [d1, d2, d_none])
    assert math.isclose(fake_np_scores["d1.md"], py_scores["d1.md"], rel_tol=1e-5)
    assert math.isclose(fake_np_scores["d2.md"], py_scores["d2.md"], rel_tol=1e-5)


def test_vectors_embedding_mismatch_errors() -> None:
    d_bad_bytes = _make_doc("bad.md", embedding_blob=b"123")  # not % 4 == 0
    with pytest.raises(EmbeddingMismatchError, match="Stored embedding dim 0"):
        score_cosine_batch([1.0, 0.0], [d_bad_bytes])

    d_wrong_dim = _make_doc("wrong.md", embedding_blob=struct.pack("<3f", 1.0, 0.0, 0.0))
    with pytest.raises(EmbeddingMismatchError, match="Stored embedding dim 3 != query dim 2"):
        score_cosine_batch([1.0, 0.0], [d_wrong_dim])


# ---------------------------------------------------------------------------
# aiwiki.search.hybrid tests
# ---------------------------------------------------------------------------


def test_hybrid_search_modes_prefixes_and_edge_cases(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unindexed vault (db missing)
    empty_vault = temp_vault.parent / "no_db_vault"
    empty_vault.mkdir()
    with IndexStore(empty_vault, create_if_missing=False) as empty_store:
        res_unindexed = search_l1(empty_store, "anything")
        assert res_unindexed == {
            "query": "anything",
            "mode": "hybrid",
            "prefix": None,
            "total_indexed": 0,
            "results": [],
        }

        with pytest.raises(ValueError, match="Invalid search mode"):
            search_l1(empty_store, "q", mode="invalid")

    # Populate temp_vault with 3 docs
    vec_attn = [1.0, 0.0, 0.0, 0.0]
    vec_cache = [0.0, 1.0, 0.0, 0.0]
    vec_other = [0.0, 0.0, 1.0, 0.0]

    def fake_embed(text: str) -> list[float]:
        low = text.lower()
        if "attention" in low:
            return vec_attn
        if "cache" in low:
            return vec_cache
        return vec_other

    with IndexStore(temp_vault, create_if_missing=True) as store:
        # Empty query on indexed store
        assert search_l1(store, "   ")["results"] == []

        store.upsert_doc(
            _make_doc(
                "gpu/attention.md",
                top_dir="gpu",
                title="FlashAttention",
                frontmatter={"tags": ["cuda"]},
                h2_titles=["Tiling"],
                doc_summary="Fast attention kernel",
                embedding_blob=pack_embedding(vec_attn),
                bm25_profile=build_bm25_profile(
                    doc_path="gpu/attention.md",
                    title="FlashAttention",
                    aliases=[],
                    tags=["cuda"],
                    h2_titles=["Tiling"],
                    doc_summary="Fast attention kernel",
                ),
            ),
            [],
        )
        store.upsert_doc(
            _make_doc(
                "gpu/kv_cache.md",
                top_dir="gpu",
                title="KV Cache",
                frontmatter={"tags": ["inference"]},
                h2_titles=["Paging"],
                doc_summary="Paged attention memory pool",
                embedding_blob=pack_embedding(vec_cache),
                bm25_profile=build_bm25_profile(
                    doc_path="gpu/kv_cache.md",
                    title="KV Cache",
                    aliases=[],
                    tags=["inference"],
                    h2_titles=["Paging"],
                    doc_summary="Paged attention memory pool",
                ),
            ),
            [],
        )
        store.upsert_doc(
            _make_doc(
                "misc/cooking.md",
                top_dir="misc",
                title="Pasta",
                frontmatter={},
                h2_titles=["Boil"],
                doc_summary="Boil water and pasta",
                embedding_blob=pack_embedding(vec_other),
                bm25_profile=build_bm25_profile(
                    doc_path="misc/cooking.md",
                    title="Pasta",
                    aliases=[],
                    tags=[],
                    h2_titles=["Boil"],
                    doc_summary="Boil water and pasta",
                ),
            ),
            [],
        )

        # Hybrid mode
        res_hybrid = search_l1(
            store, "attention", mode="hybrid", top_k=5, threshold=0.5, embed_fn=fake_embed
        )
        assert res_hybrid["total_indexed"] == 3
        paths_h = [r["path"] for r in res_hybrid["results"]]
        assert paths_h[0] == "gpu/attention.md"
        assert "misc/cooking.md" not in paths_h  # bm25 == 0 and sem < threshold
        first = res_hybrid["results"][0]
        assert first["next_step"] == "aiwk outline gpu/attention.md --json"
        assert "semantic_score" in first["score_details"]
        assert "bm25_score" in first["score_details"]

        # Semantic mode
        res_sem = search_l1(
            store, "attention", mode="semantic", threshold=0.8, embed_fn=fake_embed
        )
        assert [r["path"] for r in res_sem["results"]] == ["gpu/attention.md"]

        # Keyword mode (does not call embed_fn)
        res_kw = search_l1(store, "paging", mode="keyword", embed_fn=None)
        assert [r["path"] for r in res_kw["results"]] == ["gpu/kv_cache.md"]

        # Prefix filtering: exact .md, without .md, and dir/
        assert [r["path"] for r in search_l1(store, "attention", mode="keyword", prefix="gpu/attention.md")["results"]] == [
            "gpu/attention.md"
        ]
        assert [r["path"] for r in search_l1(store, "attention", mode="keyword", prefix="gpu/attention")["results"]] == [
            "gpu/attention.md"
        ]
        assert len(search_l1(store, "attention", mode="keyword", prefix="gpu/")["results"]) == 2
        assert search_l1(store, "attention", mode="keyword", prefix="nonexistent/")["results"] == []

    # Default embed_fn=None using offline hash provider
    monkeypatch.setenv("EMBED_DIMS", "16")
    cfg = Settings.load(temp_vault)
    from aiwiki.providers.embeddings import embed_text

    hash_vec_attn = pack_embedding(embed_text("FlashAttention Fast attention kernel", settings=cfg))
    with IndexStore(temp_vault, create_if_missing=True) as store:
        store.update_embeddings_batch(
            [
                ("gpu/attention.md", hash_vec_attn),
                ("gpu/kv_cache.md", pack_embedding(embed_text("KV Cache", settings=cfg))),
                ("misc/cooking.md", pack_embedding(embed_text("Pasta", settings=cfg))),
            ]
        )
        res_default = search_l1(
            store, "FlashAttention", mode="hybrid", threshold=0.0, settings=cfg
        )
        assert res_default["results"]
        assert res_default["results"][0]["path"] == "gpu/attention.md"
