"""Offline unit tests for WikiSearchIndex hybrid union+RRF recall, context prefixing, status filtering, and batching."""

from __future__ import annotations

import hashlib
import math
import uuid
from pathlib import Path
from typing import Any

import pytest

import aiwiki.search_index as si_mod
from aiwiki.search_index import (
    WIKI_SCOPE_BOOST,
    WikiSearchIndex,
    _build_index_text,
)


def _make_hash_embedder(dim: int = 16):
    """Deterministic offline token-hash embedder tracking all dense calls."""
    calls: list[str] = []

    def _vec(text: str) -> list[float]:
        vec = [0.0] * dim
        tokens = [tok for tok in text.lower().replace("-", " ").split() if tok]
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


def test_hybrid_recalls_exact_bm25_hit_with_zero_dense_similarity_and_outside_dense_top60():
    """Exact BM25 hit is recalled in mode='hybrid' even when sem == 0.0 (< threshold=0.35) or outside Dense Top-60."""

    def controlled_embed(text: str) -> list[float]:
        # Query vector points purely along axis 0: [1, 0, 0, 0]
        if text.strip() == "ERR_4092":
            return [1.0, 0.0, 0.0, 0.0]
        # Exact keyword target has orthogonal vector [0, 1, 0, 0] -> cosine == 0.0!
        if "ERR_4092" in text:
            return [0.0, 1.0, 0.0, 0.0]
        # Noise distractors have low positive cosine ~0.20 (< threshold=0.35), pushing target out of Dense Top-60!
        return [0.20, 0.0, math.sqrt(1.0 - 0.04), 0.0]

    index = WikiSearchIndex(
        qdrant_path=":memory:",
        embed_fn=controlled_embed,
        embed_dim=4,
    )
    try:
        target_id = str(uuid.uuid4())
        chunks: list[dict[str, Any]] = [
            {
                "chunk_id": target_id,
                "doc_path": "notes/nccl-crash.md",
                "zone": "notes",
                "title": "Distributed Training Crash Log",
                "h2_title": "Fault Signature",
                "text": "Rank-3 aborted tensor all-reduce with fatal code ERR_4092 during ring sync.",
            }
        ]
        # Add 65 pure-noise distractors that beat target_id on dense cosine (0.20 > 0.0) so target_id misses Dense Top-60
        for i in range(65):
            chunks.append(
                {
                    "chunk_id": str(uuid.uuid4()),
                    "doc_path": f"notes/noise-{i}.md",
                    "zone": "notes",
                    "title": f"Unrelated Note {i}",
                    "h2_title": "Body",
                    "text": f"Routine cluster heartbeat telemetry sample number {i} without anomalies.",
                }
            )
        index.upsert_chunks(chunks)

        hits = index.search(
            "ERR_4092",
            mode="hybrid",
            scope="notes",
            top_k=5,
            threshold=0.35,
            explain=True,
        )
        # Target must be recalled, and ALL 65 low-cosine noise chunks (0.20 < 0.35, bm25 == 0) must be filtered out
        assert [h["id"] for h in hits] == [target_id]
        details = hits[0]["score_details"]
        assert details is not None
        assert details["semantic_score"] == pytest.approx(0.0, abs=1e-6)
        assert details["bm25_score"] >= 0.35
        assert 0.0 < details["combined_score"] <= 1.0
        assert hits[0]["score"] == pytest.approx(details["combined_score"])
    finally:
        index.close()


def test_hybrid_dual_hit_outranks_single_channel_hits():
    """Candidates matching BOTH dense and BM25 rank above semantic-only and BM25-only hits."""

    def embed_fn(text: str) -> list[float]:
        # Query: "ZXQ_9910 latency"
        if text == "ZXQ_9910 latency":
            return [1.0, 0.0, 0.0, 0.0]
        # Dual hit & semantic-only hit both have high dense cosine 0.80
        if "HIGH_SEM" in text:
            return [0.80, 0.60, 0.0, 0.0]
        # BM25-only hit has zero dense cosine
        return [0.0, 0.0, 1.0, 0.0]

    index = WikiSearchIndex(qdrant_path=":memory:", embed_fn=embed_fn, embed_dim=4)
    try:
        dual_id = str(uuid.uuid4())
        sem_only_id = str(uuid.uuid4())
        bm25_only_id = str(uuid.uuid4())
        noise_id = str(uuid.uuid4())

        index.upsert_chunks(
            [
                {
                    "chunk_id": dual_id,
                    "doc_path": "notes/dual.md",
                    "zone": "notes",
                    "title": "Dual Match",
                    "h2_title": "Analysis",
                    "text": "HIGH_SEM investigation of ZXQ_9910 latency spikes under burst load.",
                },
                {
                    "chunk_id": sem_only_id,
                    "doc_path": "notes/sem-only.md",
                    "zone": "notes",
                    "title": "Semantic Paraphrase",
                    "h2_title": "Analysis",
                    "text": "HIGH_SEM tail response delay degrades under bursty traffic.",
                },
                {
                    "chunk_id": bm25_only_id,
                    "doc_path": "notes/bm25-only.md",
                    "zone": "notes",
                    "title": "Identifier Log",
                    "h2_title": "Dump",
                    "text": "Observed ZXQ_9910 latency counter overflow in hardware register.",
                },
                {
                    "chunk_id": noise_id,
                    "doc_path": "notes/noise.md",
                    "zone": "notes",
                    "title": "Unrelated",
                    "h2_title": "Misc",
                    "text": "Gardening schedule for spring tomatoes and basil.",
                },
            ]
        )

        hits = index.search(
            "ZXQ_9910 latency",
            mode="hybrid",
            scope="notes",
            top_k=5,
            threshold=0.35,
            explain=True,
        )
        hit_ids = [h["id"] for h in hits]
        assert dual_id in hit_ids
        assert sem_only_id in hit_ids
        assert bm25_only_id in hit_ids
        assert noise_id not in hit_ids
        # Dual hit must rank #1
        assert hit_ids[0] == dual_id
        for h in hits:
            assert {"semantic_score", "bm25_score", "combined_score"} <= set(h["score_details"])
    finally:
        index.close()


def test_context_enriched_index_text_recalls_title_and_h2_while_keeping_payload_clean():
    """Title + H2 context prefix enables recall when body lacks title, while payload['text'] stays raw."""
    # Helper avoids duplicate prefixing when text already starts with title
    assert _build_index_text(
        {"title": "PagedAttention", "h2_title": "Benchmarks", "text": "Throughput doubles."}
    ) == "PagedAttention - Benchmarks\nThroughput doubles."
    assert _build_index_text(
        {"title": "PagedAttention", "h2_title": "Benchmarks", "text": "PagedAttention - Benchmarks\nThroughput doubles."}
    ) == "PagedAttention - Benchmarks\nThroughput doubles."

    embed_one, embed_batch, embed_calls = _make_hash_embedder(dim=32)
    index = WikiSearchIndex(
        qdrant_path=":memory:",
        embed_fn=embed_one,
        embed_batch_fn=embed_batch,
        embed_dim=32,
    )
    try:
        cid = str(uuid.uuid4())
        raw_body = "Achieves 740 TFLOPs per second on Hopper GPUs with warp specialization."
        index.upsert_chunks(
            [
                {
                    "chunk_id": cid,
                    "doc_path": "wiki/topics/fa3.md",
                    "zone": "wiki",
                    "title": "FlashAttentionV3Kernel",
                    "h2_title": "HopperBenchmarks",
                    "text": raw_body,
                },
                {
                    "chunk_id": str(uuid.uuid4()),
                    "doc_path": "wiki/topics/other.md",
                    "zone": "wiki",
                    "title": "OtherKernel",
                    "h2_title": "Intro",
                    "text": "General matrix multiplication overview on CPU.",
                },
            ]
        )

        # Dense embedding input received the prefixed text
        assert any(
            "FlashAttentionV3Kernel - HopperBenchmarks\n" in call for call in embed_calls
        )

        # Keyword & hybrid search for the document title / H2 heading recalls the chunk even though raw_body lacks them
        kw_hits = index.search("FlashAttentionV3Kernel", mode="keyword", scope="wiki")
        assert [h["id"] for h in kw_hits] == [cid]
        assert kw_hits[0]["payload"]["text"] == raw_body

        h2_hits = index.search("HopperBenchmarks", mode="hybrid", scope="wiki", threshold=0.35)
        assert [h["id"] for h in h2_hits] == [cid]
        assert h2_hits[0]["payload"]["text"] == raw_body
    finally:
        index.close()


def test_draft_and_archived_chunks_excluded_across_modes_while_active_and_omitted_match():
    """status='draft' and status='archived' are excluded; 'active' and legacy status-omitted chunks are returned."""
    const_vec = [1.0, 0.0, 0.0, 0.0]
    index = WikiSearchIndex(
        qdrant_path=":memory:",
        embed_fn=lambda _: list(const_vec),
        embed_dim=4,
    )
    try:
        active_id = str(uuid.uuid4())
        omitted_id = str(uuid.uuid4())
        draft_id = str(uuid.uuid4())
        archived_id = str(uuid.uuid4())

        index.upsert_chunks(
            [
                {
                    "chunk_id": active_id,
                    "doc_path": "wiki/topics/active.md",
                    "zone": "wiki",
                    "status": "active",
                    "title": "Active Doc",
                    "text": "SharedTokenSpeculative verification pipeline.",
                },
                {
                    "chunk_id": omitted_id,
                    "doc_path": "notes/legacy.md",
                    "zone": "notes",
                    "title": "Legacy Omitted Status",
                    "text": "SharedTokenSpeculative verification pipeline.",
                },
                {
                    "chunk_id": draft_id,
                    "doc_path": "notes/draft.md",
                    "zone": "notes",
                    "status": "draft",
                    "title": "WIP Draft",
                    "text": "SharedTokenSpeculative verification pipeline.",
                },
                {
                    "chunk_id": archived_id,
                    "doc_path": "wiki/topics/archived.md",
                    "zone": "wiki",
                    "status": "archived",
                    "title": "Archived Old Doc",
                    "text": "SharedTokenSpeculative verification pipeline.",
                },
            ]
        )

        for mode in ("hybrid", "semantic", "keyword"):
            all_hits = index.search("SharedTokenSpeculative", mode=mode, scope="all", top_k=10)
            assert {h["id"] for h in all_hits} == {active_id, omitted_id}, f"failed for mode={mode}"

            wiki_hits = index.search("SharedTokenSpeculative", mode=mode, scope="wiki", top_k=10)
            assert [h["id"] for h in wiki_hits] == [active_id]

            notes_hits = index.search("SharedTokenSpeculative", mode=mode, scope="notes", top_k=10)
            assert [h["id"] for h in notes_hits] == [omitted_id]

        # Promoting draft -> active via metadata update makes it searchable; archiving hides it
        index.update_doc_metadata_only("notes/draft.md", {"status": "active"})
        assert {
            h["id"]
            for h in index.search("SharedTokenSpeculative", mode="keyword", scope="notes", top_k=10)
        } == {omitted_id, draft_id}

        index.update_doc_metadata_only("wiki/topics/active.md", {"status": "archived"})
        assert index.search("SharedTokenSpeculative", mode="keyword", scope="wiki", top_k=10) == []
    finally:
        index.close()


def test_batch_update_chunks_bm25_only_single_qdrant_call_and_zero_dense_calls(monkeypatch: pytest.MonkeyPatch):
    """update_chunks_bm25_only runs 0 dense calls, batches fastembed embed() once, and batches update_vectors() once."""
    embed_one, embed_batch, dense_calls = _make_hash_embedder(dim=8)
    index = WikiSearchIndex(
        qdrant_path=":memory:",
        embed_fn=embed_one,
        embed_batch_fn=embed_batch,
        embed_dim=8,
    )
    try:
        c1, c2 = str(uuid.uuid4()), str(uuid.uuid4())
        v1 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        v2 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        index.upsert_chunks(
            [
                {
                    "chunk_id": c1,
                    "doc_path": "notes/batch.md",
                    "zone": "notes",
                    "title": "BatchTitleAlpha",
                    "h2_title": "Sec1",
                    "text": "Initial alpha text before typo edit.",
                },
                {
                    "chunk_id": c2,
                    "doc_path": "notes/batch.md",
                    "zone": "notes",
                    "title": "BatchTitleAlpha",
                    "h2_title": "Sec2",
                    "text": "Initial beta text before typo edit.",
                },
            ],
            dense_vectors=[v1, v2],
        )
        assert dense_calls == []

        # Spy on encoder.embed and client.update_vectors to prove batching (1 call each, not N calls)
        encoder = index._get_bm25_encoder()
        assert encoder is not None
        embed_batch_sizes: list[int] = []
        orig_encoder_embed = encoder.embed

        def spy_encoder_embed(texts, *args, **kwargs):
            text_list = list(texts)
            embed_batch_sizes.append(len(text_list))
            return orig_encoder_embed(text_list, *args, **kwargs)

        monkeypatch.setattr(encoder, "embed", spy_encoder_embed)

        update_vector_batches: list[int] = []
        orig_update_vectors = index.client.update_vectors

        def spy_update_vectors(*args, **kwargs):
            pts = kwargs.get("points") if "points" in kwargs else args[1]
            update_vector_batches.append(len(pts))
            return orig_update_vectors(*args, **kwargs)

        monkeypatch.setattr(index.client, "update_vectors", spy_update_vectors)

        updated = index.update_chunks_bm25_only(
            [
                {
                    "chunk_id": c1,
                    "doc_path": "notes/batch.md",
                    "zone": "notes",
                    "title": "BatchTitleRenamed",
                    "h2_title": "Sec1",
                    "text": "RefreshedTokenOne raw text.",
                },
                {
                    "chunk_id": c2,
                    "doc_path": "notes/batch.md",
                    "zone": "notes",
                    "title": "BatchTitleRenamed",
                    "h2_title": "Sec2",
                    "text": "RefreshedTokenTwo raw text.",
                },
            ]
        )
        assert updated == 2
        assert dense_calls == []
        assert embed_batch_sizes == [2]
        assert update_vector_batches == [2]

        # Original dense vectors remain intact, payload["text"] stays raw, and new BM25 + title prefix are searchable
        pts = {
            str(p.id): p
            for p in index.client.retrieve(
                collection_name="aiwiki_wiki", ids=[c1, c2], with_vectors=True, with_payload=True
            )
        }
        assert pts[c1].vector[""] == pytest.approx(v1, abs=1e-5)
        assert pts[c2].vector[""] == pytest.approx(v2, abs=1e-5)
        assert pts[c1].payload["text"] == "RefreshedTokenOne raw text."
        assert pts[c2].payload["text"] == "RefreshedTokenTwo raw text."

        monkeypatch.undo()
        assert [h["id"] for h in index.search("RefreshedTokenOne", mode="keyword", scope="notes")] == [c1]
        assert [h["id"] for h in index.search("RefreshedTokenTwo", mode="keyword", scope="notes")] == [c2]
        assert {h["id"] for h in index.search("BatchTitleRenamed", mode="keyword", scope="notes")} == {c1, c2}
    finally:
        index.close()


def test_collection_exists_caching_eliminates_repeated_get_collections_on_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """_collection_ready cache prevents repeated client.get_collections() calls during search()."""
    embed_one, embed_batch, _ = _make_hash_embedder(dim=8)
    qdrant_dir = tmp_path / "qdrant"
    index = WikiSearchIndex(
        qdrant_path=qdrant_dir,
        embed_fn=embed_one,
        embed_batch_fn=embed_batch,
        embed_dim=8,
    )
    try:
        assert index._collection_ready is True
        index.upsert_chunks(
            [
                {
                    "chunk_id": str(uuid.uuid4()),
                    "doc_path": "wiki/topics/cache.md",
                    "zone": "wiki",
                    "title": "Collection Cache",
                    "text": "Cached Qdrant collection readiness check.",
                }
            ]
        )

        get_col_calls = 0
        orig_get_collections = index.client.get_collections

        def spy_get_collections(*args, **kwargs):
            nonlocal get_col_calls
            get_col_calls += 1
            return orig_get_collections(*args, **kwargs)

        monkeypatch.setattr(index.client, "get_collections", spy_get_collections)

        for mode in ("hybrid", "semantic", "keyword"):
            hits = index.search("Cached Qdrant", mode=mode, scope="all", threshold=0.0, explain=True)
            assert len(hits) == 1
            if mode != "keyword":
                assert hits[0]["score_details"]["wiki_boost"] == WIKI_SCOPE_BOOST

        # Zero get_collections() calls across all 3 search modes!
        assert get_col_calls == 0

        # recreate_collection resets and re-establishes _collection_ready
        index.recreate_collection(vector_size=8)
        assert index._collection_ready is True
        assert get_col_calls == 1
    finally:
        index.close()
        assert index._collection_ready is False


def test_dead_legacy_phase0_indexer_symbols_removed():
    """Verify dead Phase-0 symbols were removed from aiwiki.search_index."""
    for removed_mod_attr in (
        "chunk_markdown",
        "make_snippet",
        "_manifest_path",
        "MANIFEST_FILENAME",
        "POINT_NAMESPACE",
    ):
        assert not hasattr(si_mod, removed_mod_attr), f"{removed_mod_attr} should be removed"

    for removed_cls_attr in ("build", "_point_id", "_delete_page"):
        assert not hasattr(WikiSearchIndex, removed_cls_attr), f"WikiSearchIndex.{removed_cls_attr} should be removed"


def test_chinese_english_mixed_hybrid_recall_and_bm25_unavailable_fallback():
    """Verify Chinese+English hybrid recall and graceful hybrid fallback when BM25 encoder is unavailable."""
    embed_one, embed_batch, _ = _make_hash_embedder(dim=16)
    index = WikiSearchIndex(
        qdrant_path=":memory:",
        embed_fn=embed_one,
        embed_batch_fn=embed_batch,
        embed_dim=16,
    )
    try:
        target_id = str(uuid.uuid4())
        index.upsert_chunks(
            [
                {
                    "chunk_id": target_id,
                    "doc_path": "wiki/topics/moe.md",
                    "zone": "wiki",
                    "title": "混合专家模型路由",
                    "h2_title": "负载均衡",
                    "text": "DeepSeekMoE 采用无辅助损失负载均衡策略提升 FP8 推理吞吐。",
                },
                {
                    "chunk_id": str(uuid.uuid4()),
                    "doc_path": "notes/other.md",
                    "zone": "notes",
                    "title": "其他记录",
                    "h2_title": "杂项",
                    "text": "与推理架构无关的日常会议安排。",
                },
            ]
        )

        hits = index.search("混合专家 FP8 负载均衡", mode="hybrid", scope="all", threshold=0.35, explain=True)
        assert hits and hits[0]["id"] == target_id
        assert hits[0]["score_details"]["wiki_boost"] == WIKI_SCOPE_BOOST

        # Fallback when BM25 encoder is unavailable: hybrid still works via semantic channel; keyword raises
        index._bm25_encoder = False
        sem_fallback = index.search("DeepSeekMoE FP8", mode="hybrid", scope="wiki", threshold=0.1, explain=True)
        assert [h["id"] for h in sem_fallback] == [target_id]
        assert sem_fallback[0]["score_details"]["bm25_score"] == 0.0

        with pytest.raises(RuntimeError):
            index.search("DeepSeekMoE", mode="keyword")
    finally:
        index.close()

