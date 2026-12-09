"""Tests for L1 document-summary hybrid (Dense + BM25) search and directory prefix filtering."""

from __future__ import annotations

from pathlib import Path

from aiwiki.index_store import IndexStore
from aiwiki.progressive import index_vault


def test_l1_hybrid_keyword_and_semantic_search(
    temp_vault: Path, offline_providers: None
) -> None:
    docs_dir = temp_vault / "docs"
    (docs_dir / "papers").mkdir(parents=True, exist_ok=True)
    (docs_dir / "feishu").mkdir(parents=True, exist_ok=True)

    (docs_dir / "papers" / "flash-attention.md").write_text(
        "---\n"
        "title: FlashAttention IO-Aware Exact Attention\n"
        "tags: [flashattention, sram, hbm]\n"
        "aliases: [FA2]\n"
        "---\n\n"
        "# FlashAttention IO-Aware Exact Attention\n\n"
        "## 分块在线 Softmax\n"
        "通过 SRAM 分块与在线重缩放避免在 HBM 物化 N^2 注意力矩阵。\n",
        encoding="utf-8",
    )
    (docs_dir / "feishu" / "zero-fsdp.md").write_text(
        "---\n"
        "title: ZeRO 与 PyTorch FSDP 显存分片指南\n"
        "tags: [zero3, fsdp, distributed]\n"
        "---\n\n"
        "# ZeRO 与 PyTorch FSDP 显存分片指南\n\n"
        "## 参数与优化器状态切分\n"
        "通过 AllGather 与 ReduceScatter 在数据并行进程间分片参数、梯度与优化器状态。\n",
        encoding="utf-8",
    )

    index_vault(temp_vault)
    store = IndexStore(temp_vault)

    # 1. Hybrid search hits FlashAttention first
    res_fa = store.search_l1("FlashAttention SRAM HBM 分块", mode="hybrid", top_k=5)
    assert len(res_fa["results"]) >= 1
    assert res_fa["results"][0]["path"] == "papers/flash-attention.md"
    assert res_fa["results"][0]["next_step"] == "aiwiki outline papers/flash-attention.md"

    # 2. Keyword (BM25) search hits alias FA2 without needing semantic score
    res_kw = store.search_l1("FA2", mode="keyword", top_k=5)
    assert [r["path"] for r in res_kw["results"]] == ["papers/flash-attention.md"]

    # 3. Directory prefix filtering isolates feishu/ folder
    res_pref = store.search_l1("显存 分片 FSDP", mode="hybrid", prefix="feishu")
    assert len(res_pref["results"]) == 1
    assert res_pref["results"][0]["path"] == "feishu/zero-fsdp.md"

    # 4. Semantic-only search
    res_sem = store.search_l1("ZeRO FSDP AllGather", mode="semantic", threshold=0.05)
    assert res_sem["results"][0]["path"] == "feishu/zero-fsdp.md"
