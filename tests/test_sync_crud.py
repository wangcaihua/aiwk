"""TDD tests for WikiSearchIndex granular CRUD/scope/boost and SyncEngine CRUD matrix."""

from __future__ import annotations

import hashlib
import math
import subprocess
import uuid
from pathlib import Path

import pytest

from aiwiki.search_index import WIKI_SCOPE_BOOST, WikiSearchIndex
from aiwiki.state_db import StateDB
from aiwiki.sync_engine import SyncEngine


def _make_deterministic_embedder(dim: int = 16):
    """Deterministic zero-API mock embedder that tracks every dense call."""
    calls: list[str] = []

    def _vec(text: str) -> list[float]:
        vec = [0.0] * dim
        tokens = [t for t in text.lower().split() if t]
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_one(text: str) -> list[float]:
        calls.append(text)
        return _vec(text)

    def embed_batch(texts: list[str]) -> list[list[float]]:
        calls.extend(texts)
        return [_vec(t) for t in texts]

    return embed_one, embed_batch, calls


def _make_engine(tmp_path: Path):
    vault = tmp_path / "vault"
    (vault / "docs" / "wiki" / "topics").mkdir(parents=True, exist_ok=True)
    (vault / "docs" / "wiki" / "entities").mkdir(parents=True, exist_ok=True)
    (vault / "docs" / "notes").mkdir(parents=True, exist_ok=True)
    (vault / "docs" / "sources").mkdir(parents=True, exist_ok=True)
    embed_one, embed_batch, calls = _make_deterministic_embedder(dim=16)
    db = StateDB(vault)
    idx = WikiSearchIndex(
        qdrant_path=vault / ".aiwiki" / "qdrant",
        embed_fn=embed_one,
        embed_batch_fn=embed_batch,
    )
    engine = SyncEngine(vault_root=vault, state_db=db, search_index=idx)
    return vault, db, idx, engine, calls


# ---------- WikiSearchIndex unit tests ----------


def test_search_index_scope_filtering_and_wiki_boost(tmp_path: Path):
    """scope filters by zone; scope='all' applies 1.15x boost to zone=='wiki'."""
    const_vec = [1.0, 0.0, 0.0, 0.0]
    embed_calls: list[str] = []

    def embed_one(text: str) -> list[float]:
        embed_calls.append(text)
        return list(const_vec)

    def embed_batch(texts: list[str]) -> list[list[float]]:
        embed_calls.extend(texts)
        return [list(const_vec) for _ in texts]

    index = WikiSearchIndex(
        qdrant_path=tmp_path / ".aiwiki" / "qdrant",
        embed_fn=embed_one,
        embed_batch_fn=embed_batch,
    )
    try:
        chunks = [
            {
                "chunk_id": str(uuid.uuid4()),
                "doc_path": "wiki/topics/attention.md",
                "zone": "wiki",
                "title": "Attention",
                "h2_title": "Overview",
                "text": "FlashAttention kernel optimization",
            },
            {
                "chunk_id": str(uuid.uuid4()),
                "doc_path": "notes/attention-note.md",
                "zone": "notes",
                "title": "Attention Note",
                "h2_title": "Overview",
                "text": "FlashAttention kernel optimization",
            },
            {
                "chunk_id": str(uuid.uuid4()),
                "doc_path": "sources/attention-paper.md",
                "zone": "sources",
                "title": "Attention Paper",
                "h2_title": "Overview",
                "text": "FlashAttention kernel optimization",
            },
        ]
        index.upsert_chunks(chunks)
        assert len(embed_calls) == 3

        wiki_hits = index.search("FlashAttention", mode="semantic", scope="wiki", top_k=5)
        assert len(wiki_hits) == 1
        assert wiki_hits[0]["payload"]["zone"] == "wiki"

        notes_hits = index.search("FlashAttention", mode="semantic", scope="notes", top_k=5)
        assert len(notes_hits) == 1
        assert notes_hits[0]["payload"]["zone"] == "notes"

        sources_hits = index.search("FlashAttention", mode="semantic", scope="sources", top_k=5)
        assert len(sources_hits) == 1
        assert sources_hits[0]["payload"]["zone"] == "sources"

        all_hits = index.search(
            "FlashAttention", mode="semantic", scope="all", top_k=5, explain=True
        )
        assert len(all_hits) == 3
        assert all_hits[0]["payload"]["zone"] == "wiki"
        wiki_score = all_hits[0]["score"]
        other_score = all_hits[1]["score"]
        assert math.isclose(wiki_score, other_score * WIKI_SCOPE_BOOST, rel_tol=1e-4)
        assert all_hits[0]["score_details"]["wiki_boost"] == WIKI_SCOPE_BOOST
    finally:
        index.close()


def test_search_index_bm25_only_and_metadata_only_zero_dense_calls(tmp_path: Path):
    """update_chunks_bm25_only & update_doc_metadata_only trigger 0 dense embeddings and keep dense vector."""
    embed_one, embed_batch, calls = _make_deterministic_embedder(dim=8)
    index = WikiSearchIndex(
        qdrant_path=tmp_path / ".aiwiki" / "qdrant",
        embed_fn=embed_one,
        embed_batch_fn=embed_batch,
    )
    try:
        cid = str(uuid.uuid4())
        original_vec = [0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]
        index.upsert_chunks(
            [
                {
                    "chunk_id": cid,
                    "doc_path": "wiki/topics/kv.md",
                    "zone": "wiki",
                    "title": "KV Cache",
                    "h2_title": "Design",
                    "text": "KV cache stores attention keys",
                }
            ],
            dense_vectors=[original_vec],
        )
        assert len(calls) == 0

        updated = index.update_chunks_bm25_only(
            [
                {
                    "chunk_id": cid,
                    "doc_path": "wiki/topics/kv.md",
                    "zone": "wiki",
                    "title": "KV Cache",
                    "h2_title": "Design",
                    "text": "PagedAttention kvcache stores attention keys",
                }
            ]
        )
        assert updated == 1
        assert len(calls) == 0

        pts = index.client.retrieve(
            collection_name="aiwiki_wiki", ids=[cid], with_vectors=True, with_payload=True
        )
        assert len(pts) == 1
        assert pts[0].vector[""] == pytest.approx(original_vec, abs=1e-5)
        assert "PagedAttention" in pts[0].payload["text"]

        kw_hits = index.search("PagedAttention", mode="keyword", scope="all", top_k=5)
        assert len(kw_hits) == 1
        assert kw_hits[0]["id"] == cid

        index.update_doc_metadata_only(
            "wiki/topics/kv.md",
            {"doc_path": "notes/kv-renamed.md", "zone": "notes", "slug": "kv-renamed"},
        )
        assert len(calls) == 0

        notes_hits = index.search("PagedAttention", mode="keyword", scope="notes", top_k=5)
        assert len(notes_hits) == 1
        assert notes_hits[0]["payload"]["doc_path"] == "notes/kv-renamed.md"

        index.delete_doc("notes/kv-renamed.md")
        after_delete = index.search("PagedAttention", mode="keyword", scope="all", top_k=5)
        assert after_delete == []
    finally:
        index.close()


# ---------- SyncEngine CRUD Matrix tests ----------


def test_sync_t0_m0_t1a_zero_dense_embeddings(tmp_path: Path):
    """T0, M0, and T1a updates trigger 0 dense embedding calls; T1a updates BM25 & keeps anchor_text."""
    vault, db, idx, engine, calls = _make_engine(tmp_path)
    try:
        doc_file = vault / "docs" / "wiki" / "topics" / "attention.md"
        doc_file.write_text(
            "---\n"
            "title: Attention Optimization\n"
            "zone: wiki\n"
            "tags: [llm]\n"
            "---\n\n"
            "# Attention Optimization\n\n"
            "## Overview\n"
            "Attention mechanism computes weighted averages over value vectors in transformer layers efficiently.\n\n"
            "## Implementation\n"
            "- Tiling keeps intermediate activations inside fast on-chip SRAM memory blocks.\n"
            "- Recomputation avoids writing the full quadratic attention matrix to slow HBM.\n",
            encoding="utf-8",
        )

        res1 = engine.sync()
        assert res1["created"] == ["wiki/topics/attention.md"]
        assert len(calls) == 2

        # 1. T0: whitespace, blank lines, bullet marker, punctuation -> 0 dense calls
        calls.clear()
        doc_file.write_text(
            "---\n"
            "title: Attention Optimization\n"
            "zone: wiki\n"
            "tags: [llm]\n"
            "---\n\n"
            "# Attention Optimization\n\n\n"
            "## Overview\n"
            "Attention mechanism computes weighted averages over value vectors in transformer layers efficiently.   \n\n\n"
            "## Implementation\n"
            "* Tiling keeps intermediate activations inside fast on-chip SRAM memory blocks.\n"
            "* Recomputation avoids writing the full quadratic attention matrix to slow HBM.\n",
            encoding="utf-8",
        )
        res_t0 = engine.sync(explain=True)
        assert len(calls) == 0
        assert res_t0["updated"][0]["level"] == "T0"
        assert res_t0["dense_embedded_chunks"] == 0

        # 2. M0: frontmatter aliases & tags update only -> 0 dense calls
        calls.clear()
        doc_file.write_text(
            "---\n"
            "title: Attention Optimization\n"
            "zone: wiki\n"
            "aliases: [AttnOpt, FlashAttn]\n"
            "tags: [llm, kernels]\n"
            "---\n\n"
            "# Attention Optimization\n\n"
            "## Overview\n"
            "Attention mechanism computes weighted averages over value vectors in transformer layers efficiently.\n\n"
            "## Implementation\n"
            "- Tiling keeps intermediate activations inside fast on-chip SRAM memory blocks.\n"
            "- Recomputation avoids writing the full quadratic attention matrix to slow HBM.\n",
            encoding="utf-8",
        )
        res_m0 = engine.sync(explain=True)
        assert len(calls) == 0
        assert res_m0["updated"][0]["level"] == "M0"
        assert res_m0["dense_embedded_chunks"] == 0
        stored_doc = db.get_document("wiki/topics/attention.md")
        assert stored_doc["aliases"] == ["AttnOpt", "FlashAttn"]

        # 3. T1a: tiny 1-char typo fix -> 0 dense calls, BM25 updated, anchor_text preserved
        calls.clear()
        old_chunks = db.get_chunks("wiki/topics/attention.md")
        old_anchor = next(c["anchor_text"] for c in old_chunks if c["h2_title"] == "Overview")

        doc_file.write_text(
            "---\n"
            "title: Attention Optimization\n"
            "zone: wiki\n"
            "aliases: [AttnOpt, FlashAttn]\n"
            "tags: [llm, kernels]\n"
            "---\n\n"
            "# Attention Optimization\n\n"
            "## Overview\n"
            "Attention mechanism computes weighted averages over value vectors in transformer layers eficiently.\n\n"
            "## Implementation\n"
            "- Tiling keeps intermediate activations inside fast on-chip SRAM memory blocks.\n"
            "- Recomputation avoids writing the full quadratic attention matrix to slow HBM.\n",
            encoding="utf-8",
        )
        res_t1a = engine.sync(explain=True)
        assert len(calls) == 0
        assert res_t1a["updated"][0]["level"] == "T1a"
        assert res_t1a["bm25_updated_chunks"] == 1
        assert res_t1a["dense_embedded_chunks"] == 0

        # anchor_text must NOT be overwritten on T1a (prevents boiling-frog drift)
        new_chunks = db.get_chunks("wiki/topics/attention.md")
        new_anchor = next(c["anchor_text"] for c in new_chunks if c["h2_title"] == "Overview")
        assert new_anchor == old_anchor

        # BM25 keyword search finds updated text
        kw_hits = idx.search("eficiently", mode="keyword", scope="wiki", top_k=5)
        assert len(kw_hits) == 1
        assert kw_hits[0]["payload"]["doc_path"] == "wiki/topics/attention.md"
    finally:
        idx.close()
        db.close()


def test_sync_t2_embeds_only_single_changed_chunk(tmp_path: Path):
    """T2 substantive change embeds ONLY the 1 changed chunk, leaving sibling chunks untouched."""
    vault, db, idx, engine, calls = _make_engine(tmp_path)
    try:
        doc_file = vault / "docs" / "notes" / "perf.md"
        doc_file.write_text(
            "# Inference Performance\n\n"
            "## Background\n"
            "Large language model decoding is typically memory bandwidth bound on modern GPUs.\n\n"
            "## Architecture\n"
            "Continuous batching schedules requests at iteration granularity for higher utilization.\n\n"
            "## Benchmarks\n"
            "Quantization reduced memory footprint by 50% with negligible perplexity degradation.\n",
            encoding="utf-8",
        )

        engine.sync()
        assert len(calls) == 3

        # Modify ONLY the Benchmarks section numeric trigger (50% -> 20%)
        calls.clear()
        doc_file.write_text(
            "# Inference Performance\n\n"
            "## Background\n"
            "Large language model decoding is typically memory bandwidth bound on modern GPUs.\n\n"
            "## Architecture\n"
            "Continuous batching schedules requests at iteration granularity for higher utilization.\n\n"
            "## Benchmarks\n"
            "Quantization reduced memory footprint by 20% with negligible perplexity degradation.\n",
            encoding="utf-8",
        )

        res = engine.sync(explain=True)
        assert res["updated"][0]["level"] == "T2"
        assert res["dense_embedded_chunks"] == 1
        assert len(calls) == 1
        assert "20%" in calls[0]

        # Explain details include chunk_decisions
        ev = res["events"][0]
        assert "chunk_decisions" in ev
        reembed_decs = [d for d in ev["chunk_decisions"] if d["action"] == "reembed"]
        assert len(reembed_decs) == 1
        assert reembed_decs[0]["h2_title"] == "Benchmarks"

        # Pending impact queued for notes/ T2 update
        impacts = db.list_pending_impacts(status="pending")
        assert any(i["event_type"] == "update_t2" and i["source_path"] == "notes/perf.md" for i in impacts)
    finally:
        idx.close()
        db.close()


def test_sync_create_heals_broken_links(tmp_path: Path):
    """Creating matching documents automatically heals existing broken wikilinks and md_links."""
    vault, db, idx, engine, calls = _make_engine(tmp_path)
    try:
        note_file = vault / "docs" / "notes" / "reading.md"
        note_file.write_text(
            "# Reading Notes\n\n"
            "## References\n"
            "See [[FlashAttention]] and [KV Cache](../wiki/topics/kv-cache.md) for details.\n",
            encoding="utf-8",
        )

        engine.sync()
        broken = db.list_broken_links()
        assert len(broken) == 2

        # Now create the two target documents
        (vault / "docs" / "wiki" / "entities" / "flash-attention.md").write_text(
            "---\n"
            "title: FlashAttention\n"
            "zone: wiki\n"
            "kind: entity\n"
            "aliases: [FA2]\n"
            "---\n\n"
            "# FlashAttention\n\n"
            "## Summary\n"
            "IO-aware exact attention algorithm.\n",
            encoding="utf-8",
        )
        (vault / "docs" / "wiki" / "topics" / "kv-cache.md").write_text(
            "# KV Cache\n\n"
            "## Summary\n"
            "Caches key and value tensors during autoregressive decoding.\n",
            encoding="utf-8",
        )

        res = engine.sync()
        assert res["healed_links"] == 2
        assert db.list_broken_links() == []

        neighbors = db.get_neighbors("notes/reading.md", hops=1, direction="out")
        dst_paths = {n["path"] for n in neighbors["neighbors"]}
        assert dst_paths == {"wiki/entities/flash-attention.md", "wiki/topics/kv-cache.md"}
    finally:
        idx.close()
        db.close()


def test_sync_delete_purges_qdrant_and_marks_inlinks_broken(tmp_path: Path):
    """Deleting a doc removes all Qdrant points (no ghost hits) and marks incoming links broken."""
    vault, db, idx, engine, calls = _make_engine(tmp_path)
    try:
        target = vault / "docs" / "wiki" / "topics" / "obsolete.md"
        target.write_text(
            "# Obsolete Topic\n\n"
            "## Details\n"
            "UniqueGhostToken999 describes a deprecated scheduling heuristic.\n",
            encoding="utf-8",
        )
        caller = vault / "docs" / "notes" / "caller.md"
        caller.write_text(
            "# Caller Note\n\n"
            "## Link\n"
            "Depends on [Obsolete](../wiki/topics/obsolete.md).\n",
            encoding="utf-8",
        )

        engine.sync()
        assert db.list_broken_links() == []
        assert len(idx.search("UniqueGhostToken999", mode="keyword", scope="all")) == 1

        # Delete target doc
        target.unlink()
        res = engine.sync()
        assert res["deleted"] == ["wiki/topics/obsolete.md"]
        assert res["broken_inlinks"] == 1

        # No ghost hits in Qdrant (neither keyword nor semantic for that doc_path)
        assert idx.search("UniqueGhostToken999", mode="keyword", scope="all") == []
        sem_hits = idx.search("UniqueGhostToken999", mode="semantic", scope="all", top_k=10)
        assert all(h["payload"]["doc_path"] != "wiki/topics/obsolete.md" for h in sem_hits)

        # Incoming link from notes/caller.md is now broken
        broken = db.list_broken_links()
        assert len(broken) == 1
        assert broken[0]["src_path"] == "notes/caller.md"
        assert broken[0]["is_broken"] == 1
        assert broken[0]["dst_path"] is None
    finally:
        idx.close()
        db.close()


def test_sync_rename_zero_embeddings_non_git_and_git(tmp_path: Path):
    """Renaming/moving a file migrates SQLite + Qdrant with 0 embeddings and rewrites inlinks."""
    vault, db, idx, engine, calls = _make_engine(tmp_path)
    try:
        old_file = vault / "docs" / "wiki" / "topics" / "old-topic.md"
        old_file.write_text(
            "# Speculative Decoding\n\n"
            "## Mechanism\n"
            "DraftModelVerifyToken uses a small draft model to propose tokens verified in parallel.\n",
            encoding="utf-8",
        )
        ref_file = vault / "docs" / "notes" / "ref.md"
        ref_file.write_text(
            "# Ref\n\n"
            "## See Also\n"
            "Read [[Speculative Decoding]] for speedup details.\n",
            encoding="utf-8",
        )

        engine.sync()
        assert db.list_broken_links() == []
        old_chunks = db.get_chunks("wiki/topics/old-topic.md")
        old_pid = old_chunks[0]["qdrant_point_id"]
        old_vec = idx.client.retrieve(
            collection_name="aiwiki_wiki", ids=[old_pid], with_vectors=True
        )[0].vector[""]

        # Non-git move across zones: wiki -> notes
        calls.clear()
        new_file = vault / "docs" / "notes" / "speculative-decoding.md"
        old_file.rename(new_file)

        res = engine.sync(explain=True)
        assert len(calls) == 0
        assert res["renamed"] == [
            {"old_path": "wiki/topics/old-topic.md", "new_path": "notes/speculative-decoding.md"}
        ]
        assert res["dense_embedded_chunks"] == 0

        # Original dense vector preserved, zone & doc_path updated in Qdrant
        pts = idx.client.retrieve(
            collection_name="aiwiki_wiki", ids=[old_pid], with_vectors=True, with_payload=True
        )
        assert len(pts) == 1
        assert pts[0].vector[""] == pytest.approx(old_vec, abs=1e-5)
        assert pts[0].payload["doc_path"] == "notes/speculative-decoding.md"
        assert pts[0].payload["zone"] == "notes"

        assert idx.search("DraftModelVerifyToken", mode="keyword", scope="notes") != []
        assert idx.search("DraftModelVerifyToken", mode="keyword", scope="wiki") == []

        # Inlink from notes/ref.md rewritten to new_path
        neighbors = db.get_neighbors("notes/ref.md", hops=1, direction="out")
        assert [n["path"] for n in neighbors["neighbors"]] == ["notes/speculative-decoding.md"]

        # Also test git mv rename detection (0 embeddings)
        subprocess.run(["git", "init"], cwd=str(vault), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@aiwiki.local"], cwd=str(vault), check=True)
        subprocess.run(["git", "config", "user.name", "AIWiki Test"], cwd=str(vault), check=True)
        subprocess.run(["git", "add", "docs"], cwd=str(vault), check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(vault), check=True, capture_output=True)
        engine.sync()  # records last_git_commit cursor

        calls.clear()
        git_dest = vault / "docs" / "sources" / "spec-dec.md"
        subprocess.run(
            ["git", "mv", "docs/notes/speculative-decoding.md", "docs/sources/spec-dec.md"],
            cwd=str(vault),
            check=True,
        )
        subprocess.run(["git", "commit", "-m", "rename"], cwd=str(vault), check=True, capture_output=True)

        res_git = engine.sync()
        assert len(calls) == 0
        assert res_git["renamed"] == [
            {"old_path": "notes/speculative-decoding.md", "new_path": "sources/spec-dec.md"}
        ]
        assert git_dest.exists()
    finally:
        idx.close()
        db.close()


def test_sync_ignores_system_dirs_and_supports_dry_run_and_full(tmp_path: Path):
    """Ignored dirs (.obsidian, attachments, stylesheets) are skipped; dry_run mutates nothing."""
    vault, db, idx, engine, calls = _make_engine(tmp_path)
    try:
        (vault / "docs" / ".obsidian").mkdir(parents=True, exist_ok=True)
        (vault / "docs" / ".obsidian" / "notes.md").write_text("# Ignore me\n", encoding="utf-8")
        (vault / "docs" / "attachments").mkdir(parents=True, exist_ok=True)
        (vault / "docs" / "attachments" / "readme.md").write_text("# Ignore me\n", encoding="utf-8")
        (vault / "docs" / "stylesheets").mkdir(parents=True, exist_ok=True)
        (vault / "docs" / "stylesheets" / "style.md").write_text("# Ignore me\n", encoding="utf-8")
        (vault / "docs" / "wiki" / "topics" / "real.md").write_text(
            "# Real Doc\n\n## Content\nValid knowledge entry.\n",
            encoding="utf-8",
        )

        dry = engine.sync(dry_run=True, explain=True)
        assert dry["scanned"] == 1
        assert dry["created"] == ["wiki/topics/real.md"]
        assert len(calls) == 0
        assert db.list_documents() == []

        real = engine.sync()
        assert real["scanned"] == 1
        assert real["created"] == ["wiki/topics/real.md"]
        assert len(calls) == 1

        # Full rebuild re-embeds all scanned docs cleanly
        calls.clear()
        full_res = engine.sync(full=True)
        assert full_res["created"] == ["wiki/topics/real.md"]
        assert len(calls) == 1
    finally:
        idx.close()
        db.close()


# ---------- Coverage & Concurrency Additions ----------


def test_search_index_init_variants_hybrid_and_edge_cases(tmp_path: Path, monkeypatch):
    """Covers WikiSearchIndex init variants, hybrid search with wiki boost, and edge cases."""
    embed_one, embed_batch, _ = _make_deterministic_embedder(dim=8)
    idx_mem = WikiSearchIndex(qdrant_path=":memory:", embed_fn=embed_one)
    assert idx_mem.search("anything") == []
    assert idx_mem.upsert_chunks([]) == []
    assert idx_mem.update_chunks_bm25_only([]) == 0
    assert idx_mem.update_chunks_bm25_only([{"chunk_id": "x", "text": "y"}]) == 0
    idx_mem.update_doc_metadata_only("a.md", {})
    idx_mem.update_doc_metadata_only("a.md", {"zone": "wiki"})
    idx_mem.delete_chunk_ids([])
    idx_mem.delete_chunk_ids(["nonexistent"])
    idx_mem.delete_doc("a.md")
    with pytest.raises(ValueError):
        idx_mem.search("q", scope="invalid")
    with pytest.raises(ValueError):
        idx_mem.upsert_chunks([{"text": "a"}], dense_vectors=[])
    idx_mem.close()
    idx_mem.close()  # idempotent

    monkeypatch.setenv("AIWIKI_QDRANT_PATH", ":memory:")
    idx_env = WikiSearchIndex(embed_batch_fn=embed_batch, embed_dim=8)
    idx_env.close()
    monkeypatch.delenv("AIWIKI_QDRANT_PATH", raising=False)

    idx_vr = WikiSearchIndex(vault_root=tmp_path / "vr", embed_fn=embed_one, embed_batch_fn=embed_batch)
    assert (tmp_path / "vr" / ".aiwiki" / "qdrant").is_dir()
    idx_vr.close()

    idx_hyb = WikiSearchIndex(qdrant_path=":memory:", embed_fn=embed_one, embed_batch_fn=embed_batch)
    try:
        idx_hyb.upsert_chunks(
            [
                {
                    "chunk_id": str(uuid.uuid4()),
                    "doc_path": "wiki/topics/p1.md",
                    "zone": "wiki",
                    "title": "P1",
                    "h2_title": "Intro",
                    "text": "FlashAttention SRAM kernel.",
                },
                {
                    "chunk_id": str(uuid.uuid4()),
                    "doc_path": "notes/p2.md",
                    "zone": "notes",
                    "title": "P2",
                    "h2_title": "Intro",
                    "text": "PagedAttention KV cache.",
                },
            ]
        )
        hyb = idx_hyb.search(
            "FlashAttention", mode="hybrid", scope="all", top_k=5, threshold=0.0, explain=True
        )
        assert len(hyb) >= 1
        assert hyb[0]["score_details"]["wiki_boost"] == WIKI_SCOPE_BOOST

        idx_hyb._bm25_encoder = False
        with pytest.raises(RuntimeError):
            idx_hyb.search("FlashAttention", mode="keyword")
    finally:
        idx_hyb.close()


def test_sync_engine_t3_draft_transition_concurrency_and_no_wiki_feedback_loop(tmp_path: Path):
    """Covers T3 outline rewrite, M0 draft->active (notes vs wiki), concurrent sync(), and hidden files."""
    import concurrent.futures

    vault, db, idx, engine, calls = _make_engine(tmp_path)
    try:
        # Missing docs dir returns empty
        empty_engine = SyncEngine(tmp_path / "no_docs", db, idx)
        assert empty_engine.sync()["scanned"] == 0

        # Hidden markdown file ignored
        (vault / "docs" / "notes" / ".hidden.md").write_text("# Hidden\n", encoding="utf-8")

        # Draft note -> active note enqueues pending_impact; draft wiki -> active wiki does NOT
        note_draft = vault / "docs" / "notes" / "draft-note.md"
        note_draft.write_text(
            "---\ntitle: Draft Note\nzone: notes\nstatus: draft\n---\n\n# Draft Note\n\n## Sec1\nInitial content.\n",
            encoding="utf-8",
        )
        wiki_draft = vault / "docs" / "wiki" / "topics" / "draft-wiki.md"
        wiki_draft.write_text(
            "---\ntitle: Draft Wiki\nzone: wiki\nstatus: draft\n---\n\n# Draft Wiki\n\n## Sec1\nInitial wiki.\n",
            encoding="utf-8",
        )
        engine.sync()
        assert db.list_pending_impacts("pending") == []

        note_draft.write_text(
            "---\ntitle: Draft Note\nzone: notes\nstatus: active\n---\n\n# Draft Note\n\n## Sec1\nInitial content.\n",
            encoding="utf-8",
        )
        wiki_draft.write_text(
            "---\ntitle: Draft Wiki\nzone: wiki\nstatus: active\n---\n\n# Draft Wiki\n\n## Sec1\nInitial wiki.\n",
            encoding="utf-8",
        )
        res_m0 = engine.sync(explain=True)
        levels = {u["path"]: u["level"] for u in res_m0["updated"]}
        assert levels["notes/draft-note.md"] == "M0"
        assert levels["wiki/topics/draft-wiki.md"] == "M0"
        impacts = db.list_pending_impacts("pending")
        assert [i["source_path"] for i in impacts] == ["notes/draft-note.md"]

        # T3 outline reorganization: add/delete/modify/keep chunks on notes/draft-note.md
        note_draft.write_text(
            "---\ntitle: Draft Note Reorg\nzone: notes\nstatus: active\n---\n\n"
            "# Draft Note Reorg\n\n"
            "## NewAlpha\nCompletely rewritten architecture with 99% efficiency.\n\n"
            "## NewBeta\nBrand new benchmark section measuring latency at 12ms.\n",
            encoding="utf-8",
        )
        res_t3 = engine.sync(explain=True)
        assert res_t3["updated"][0]["level"] == "T3"

        # T0 section reorder updates seq/h2_title with 0 dense embeddings
        calls.clear()
        note_draft.write_text(
            "---\ntitle: Draft Note Reorg\nzone: notes\nstatus: active\n---\n\n"
            "# Draft Note Reorg\n\n"
            "## NewBeta\nBrand new benchmark section measuring latency at 12ms.\n\n"
            "## NewAlpha\nCompletely rewritten architecture with 99% efficiency.\n",
            encoding="utf-8",
        )
        res_reorder = engine.sync()
        assert len(calls) == 0
        assert res_reorder["updated"][0]["level"] == "T0"

        # Concurrent sync() calls from 4 threads serialize safely without errors
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(engine.sync) for _ in range(4)]
            results = [f.result() for f in futs]
        assert all(r["scanned"] == 2 for r in results)

        # Mixed T2 + T1a sibling chunk in same document (covers bm25_only inside T2)
        mixed = vault / "docs" / "wiki" / "topics" / "mixed.md"
        mixed.write_text(
            "# Mixed\n\n"
            "## Keep\nUnchanged paragraph stays intact.\n\n"
            "## TypoSec\nAttention mechanism computes weighted averages over value vectors in transformer layers efficiently.\n\n"
            "## NumSec\nThroughput reaches 50% of peak.\n",
            encoding="utf-8",
        )
        engine.sync()
        calls.clear()
        mixed.write_text(
            "# Mixed\n\n"
            "## Keep\nUnchanged paragraph stays intact.\n\n"
            "## TypoSec\nAttention mechanism computes weighted averages over value vectors in transformer layers eficiently.\n\n"
            "## NumSec\nThroughput reaches 80% of peak.\n",
            encoding="utf-8",
        )
        res_mixed = engine.sync(explain=True)
        assert res_mixed["updated"][0]["level"] == "T2"
        assert res_mixed["dense_embedded_chunks"] == 1
        assert res_mixed["bm25_updated_chunks"] == 1

        # full=True preserves last_ai_sha256 on wiki/ pages
        db.set_last_ai_sha256("wiki/topics/mixed.md", "ai-sha-keep")
        engine.sync(full=True)
        assert db.get_document("wiki/topics/mixed.md")["last_ai_sha256"] == "ai-sha-keep"

        # Partial failure in search_index.upsert_chunks does NOT mark file synced in StateDB
        broken_doc = vault / "docs" / "notes" / "retry-me.md"
        broken_doc.write_text("# Retry\n\n## Body\nShould retry cleanly.\n", encoding="utf-8")
        orig_upsert = idx.upsert_chunks

        def fail_once(*args, **kwargs):
            raise RuntimeError("transient qdrant error")

        idx.upsert_chunks = fail_once  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="transient qdrant error"):
            engine.sync()
        assert db.get_document("notes/retry-me.md") is None

        idx.upsert_chunks = orig_upsert  # type: ignore[method-assign]
        res_retry = engine.sync()
        assert "notes/retry-me.md" in res_retry["created"]

        # dry_run on T0, M0 (with links), T1a (with links + metadata + sibling seq), T2, rename, delete
        doc_dr = vault / "docs" / "notes" / "dr.md"
        doc_dr.write_text(
            "---\ntitle: DR\nzone: notes\n---\n\n# DR\n\n"
            "## S1\nAttention mechanism computes weighted averages over value vectors in transformer layers efficiently.\n\n"
            "## S2\nUnchanged sibling section.\n",
            encoding="utf-8",
        )
        engine.sync()

        # T0 dry_run
        doc_dr.write_text(
            "---\ntitle: DR\nzone: notes\n---\n\n# DR\n\n\n"
            "## S1\nAttention mechanism computes weighted averages over value vectors in transformer layers efficiently.   \n\n"
            "## S2\nUnchanged sibling section.\n",
            encoding="utf-8",
        )
        assert engine.sync(dry_run=True, explain=True)["updated"][0]["level"] == "T0"

        # M0 dry_run + real M0 with link change
        doc_dr.write_text(
            "---\ntitle: DR2\nzone: notes\ntags: [t]\n---\n\n# DR2\n\n"
            "## S1\nAttention mechanism computes weighted averages over value vectors in transformer layers efficiently.\n\n"
            "## S2\nUnchanged sibling section.\n",
            encoding="utf-8",
        )
        assert engine.sync(dry_run=True)["updated"][0]["level"] == "M0"
        engine.sync()

        # T1a dry_run + real T1a with metadata change & sibling reorder
        doc_dr.write_text(
            "---\ntitle: DR3\nzone: notes\ntags: [t2]\n---\n\n# DR3\n\n"
            "## S2\nUnchanged sibling section.\n\n"
            "## S1\nAttention mechanism computes weighted averages over value vectors in transformer layers eficiently.\n",
            encoding="utf-8",
        )
        assert engine.sync(dry_run=True)["updated"][0]["level"] == "T1a"
        engine.sync()

        # T2 dry_run
        doc_dr.write_text(
            "---\ntitle: DR3\nzone: notes\ntags: [t2]\n---\n\n# DR3\n\n"
            "## S2\nUnchanged sibling section.\n\n"
            "## S1\nSpeedup jumped to 99% now.\n",
            encoding="utf-8",
        )
        assert engine.sync(dry_run=True)["updated"][0]["level"] == "T2"

        # Rename dry_run & Delete dry_run
        doc_dr_moved = vault / "docs" / "notes" / "dr-moved.md"
        doc_dr.rename(doc_dr_moved)
        assert engine.sync(dry_run=True, explain=True)["events"]
        doc_dr_moved.unlink()
        assert engine.sync(dry_run=True, explain=True)["deleted"] == ["notes/dr.md"]
    finally:
        idx.close()
        db.close()


def test_sync_delete_qdrant_failure_preserves_sqlite_and_retries_cleanly(tmp_path: Path):
    """If Qdrant delete_doc throws during _apply_delete, SQLite keeps the row & chunks so retry succeeds."""
    vault, db, idx, engine, _ = _make_engine(tmp_path)
    try:
        target = vault / "docs" / "wiki" / "topics" / "fragile-del.md"
        target.write_text(
            "# Fragile Delete\n\n## Details\nGhostGuardToken777 ensures no orphan vectors remain.\n",
            encoding="utf-8",
        )
        caller = vault / "docs" / "notes" / "ref-fragile.md"
        caller.write_text(
            "# Ref\n\n## Links\nPoints to [Fragile](../wiki/topics/fragile-del.md).\n",
            encoding="utf-8",
        )
        engine.sync()
        assert db.get_document("wiki/topics/fragile-del.md") is not None
        assert len(db.get_chunks("wiki/topics/fragile-del.md")) == 1
        assert db.list_broken_links() == []

        # Remove file on disk, then simulate transient Qdrant delete_doc failure
        target.unlink()
        orig_delete_doc = idx.delete_doc

        def fail_delete_doc(doc_path: str) -> None:
            raise RuntimeError("qdrant delete_doc transient failure")

        idx.delete_doc = fail_delete_doc  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="qdrant delete_doc transient failure"):
            engine.sync()

        # SQLite document, chunks, incoming links, and pending_impacts MUST contain no delete event yet!
        assert db.get_document("wiki/topics/fragile-del.md") is not None
        assert len(db.get_chunks("wiki/topics/fragile-del.md")) == 1
        assert db.list_broken_links() == []
        assert all(i["event_type"] != "delete" for i in db.list_pending_impacts("pending"))
        assert db.count_pending_impacts("pending") == 1  # only the initial notes/ref-fragile.md create impact

        # Restore Qdrant and retry sync() -> cleans up Qdrant AND SQLite cleanly
        idx.delete_doc = orig_delete_doc  # type: ignore[method-assign]
        retry_res = engine.sync()
        assert retry_res["deleted"] == ["wiki/topics/fragile-del.md"]
        assert retry_res["broken_inlinks"] == 1
        assert db.get_document("wiki/topics/fragile-del.md") is None
        assert db.get_chunks("wiki/topics/fragile-del.md") == []
        assert idx.search("GhostGuardToken777", mode="keyword", scope="all") == []
        assert len(db.list_broken_links()) == 1
        assert db.count_pending_impacts("pending") == 2
    finally:
        idx.close()
        db.close()


def test_sync_stat_cache_skips_unchanged_reads_and_hoists_known_entities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """_stat_cache avoids redundant Path.read_text on unchanged scans and get_known_entities runs once per sync."""
    vault, db, idx, engine, _ = _make_engine(tmp_path)
    try:
        for i in range(4):
            (vault / "docs" / "wiki" / "entities" / f"ent-{i}.md").write_text(
                f"---\ntitle: EntityAlpha{i}\naliases: [EA{i}]\n---\n\n# EntityAlpha{i}\n\n## Info\nEntity {i} details.\n",
                encoding="utf-8",
            )

        entity_queries = 0
        orig_get_entities = db.get_known_entities

        def spy_get_entities() -> set[str]:
            nonlocal entity_queries
            entity_queries += 1
            return orig_get_entities()

        monkeypatch.setattr(db, "get_known_entities", spy_get_entities)

        read_paths: list[str] = []
        orig_read_text = Path.read_text

        def spy_read_text(self_path: Path, *args, **kwargs) -> str:
            if self_path.suffix == ".md":
                read_paths.append(self_path.name)
            return orig_read_text(self_path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", spy_read_text)

        # 1. First sync reads all 4 files and queries get_known_entities strictly ONCE
        res1 = engine.sync()
        assert len(res1["created"]) == 4
        assert len(read_paths) == 4
        assert entity_queries == 1

        # 2. Second sync with 0 disk edits skips Path.read_text completely (0 reads)
        read_paths.clear()
        entity_queries = 0
        res2 = engine.sync()
        assert res2["unchanged"] == 4
        assert read_paths == []
        assert entity_queries == 1

        # 3. Same-length content edit on ent-2.md is immediately detected and reads ONLY ent-2.md
        read_paths.clear()
        ent2 = vault / "docs" / "wiki" / "entities" / "ent-2.md"
        ent2.write_text(
            "---\ntitle: EntityAlpha2\naliases: [EA2]\n---\n\n# EntityAlpha2\n\n## Info\nEntity 9 details.\n",
            encoding="utf-8",
        )
        res3 = engine.sync()
        assert [u["path"] for u in res3["updated"]] == ["wiki/entities/ent-2.md"]
        assert read_paths == ["ent-2.md"]

        # 4. Unlinking ent-3.md prunes it from _stat_cache
        (vault / "docs" / "wiki" / "entities" / "ent-3.md").unlink()
        engine.sync()
        assert "wiki/entities/ent-3.md" not in engine._stat_cache

        # 5. full=True clears _stat_cache and forces fresh reads of all remaining docs
        read_paths.clear()
        engine.sync(full=True)
        assert sorted(read_paths) == ["ent-0.md", "ent-1.md", "ent-2.md"]
    finally:
        idx.close()
        db.close()

