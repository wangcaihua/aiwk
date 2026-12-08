"""Scenario 1 — vault lifecycle: init → write → sync --explain → search (3 modes × scopes) → read --section → links."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.e2e

WIKI_TOPIC = """---
title: FlashAttention Kernels
zone: wiki
kind: topic
tags: [attention, kernels]
---

# FlashAttention Kernels

## Overview
FlashAttention tiles the attention computation so that intermediate blocks stay in fast on-chip SRAM.
The kernel never materializes the quadratic attention matrix in slow HBM memory.

## Benchmarks
On long sequences FlashAttention delivers roughly 3x speedup over the naive attention kernel.

## Related
- [KV Cache notes](../../notes/kv-cache-notes.md)
"""

NOTE = """---
title: KV Cache Notes
zone: notes
kind: note
---

# KV Cache Notes

## Observations
PagedAttention stores the KV cache in fixed-size pages, borrowing ideas from virtual memory paging.
Fragmentation drops sharply compared with contiguous allocation of the key value cache.

## Links
See [[FlashAttention Kernels]] and the [paper digest](../sources/paged-attention-paper.md).
"""

SOURCE = """---
title: PagedAttention Paper Digest
zone: sources
kind: paper
source_url: https://example.invalid/paged-attention
---

# PagedAttention Paper Digest

## Abstract
The vLLM paper introduces PagedAttention, an attention algorithm inspired by operating system paging.
Throughput of LLM serving improves 2-4x with the same latency budget.
"""


def _paths(results):
    return [r["path"] for r in results]


def test_vault_lifecycle_end_to_end(vault):
    # --- init/scaffold produced the unified topology
    for sub in ("wiki/topics", "wiki/entities", "notes", "sources", "attachments"):
        assert (vault.docs / sub).is_dir(), sub
    assert (vault.docs / ".obsidian" / "graph.json").is_file()

    # --- author content: direct file writes (Obsidian) + agent CLI write
    vault.write("wiki/topics/flash-attention.md", WIKI_TOPIC)
    vault.write("notes/kv-cache-notes.md", NOTE)
    vault.write("sources/paged-attention-paper.md", SOURCE)

    written = vault.cli(
        "write",
        "--zone", "wiki/topics",
        "--slug", "speculative-decoding",
        "--title", "Speculative Decoding",
        "--kind", "topic",
        "--content",
        "# Speculative Decoding\n\n## Mechanism\nA small draft model proposes tokens that the target model verifies in parallel.\n",
        "--no-sync",
    )
    assert written["path"].endswith("wiki/topics/speculative-decoding.md")
    spec_file = vault.docs / "wiki/topics/speculative-decoding.md"
    assert spec_file.is_file()
    assert "zone: wiki" in spec_file.read_text(encoding="utf-8")

    # --- sync --explain --json through the auto-started daemon
    res = vault.sync(explain=True)
    assert res["dry_run"] is False
    assert sorted(res["created"]) == [
        "index.md",
        "notes/kv-cache-notes.md",
        "sources/paged-attention-paper.md",
        "wiki/topics/flash-attention.md",
        "wiki/topics/speculative-decoding.md",
    ]
    assert res["dense_embedded_chunks"] >= 6
    create_events = [e for e in res["events"] if e["op"] == "create"]
    assert len(create_events) == 5
    assert all(e.get("reason") for e in create_events), "--explain must attach a reason to each event"

    status = vault.daemon_status()
    assert status["running"] is True
    assert len(vault.daemon_processes()) == 1

    # second sync is a no-op
    res2 = vault.sync(explain=True)
    assert res2["created"] == [] and res2["updated"] == [] and res2["unchanged"] == 5

    # dry-run explain doesn't change anything either
    dry = vault.cli("sync", "--dry-run", "--explain")
    assert dry["dry_run"] is True and dry["created"] == []

    # --- search: keyword with scope filtering
    kw_notes = vault.search("PagedAttention", mode="keyword", scope="notes")
    assert _paths(kw_notes) == ["notes/kv-cache-notes.md"]
    assert all(r["zone"] == "notes" for r in kw_notes)

    kw_sources = vault.search("PagedAttention", mode="keyword", scope="sources")
    assert _paths(kw_sources) == ["sources/paged-attention-paper.md"]

    kw_all = vault.search("PagedAttention", mode="keyword", scope="all")
    assert set(_paths(kw_all)) >= {"notes/kv-cache-notes.md", "sources/paged-attention-paper.md"}

    kw_wiki = vault.search("PagedAttention", mode="keyword", scope="wiki")
    assert "notes/kv-cache-notes.md" not in _paths(kw_wiki)
    assert all(r["zone"] == "wiki" for r in kw_wiki)

    # semantic (dense, hash provider) honours scope
    sem_wiki = vault.search("FlashAttention tiles attention in on-chip SRAM", mode="semantic", scope="wiki")
    assert sem_wiki and sem_wiki[0]["path"] == "wiki/topics/flash-attention.md"
    assert all(r["zone"] == "wiki" for r in sem_wiki)

    sem_sources = vault.search("vLLM PagedAttention operating system paging", mode="semantic", scope="sources")
    assert _paths(sem_sources) == ["sources/paged-attention-paper.md"]

    # hybrid across all zones ranks the matching wiki page first and returns score details shape
    hyb = vault.search("FlashAttention SRAM HBM kernel speedup", mode="hybrid", scope="all", threshold=0.0)
    assert hyb, "hybrid search returned nothing"
    assert hyb[0]["path"] == "wiki/topics/flash-attention.md"
    assert {"path", "zone", "title", "section", "score", "snippet"} <= set(hyb[0])

    hyb_notes = vault.search("PagedAttention fragmentation pages", mode="hybrid", scope="notes", threshold=0.0)
    assert _paths(hyb_notes) == ["notes/kv-cache-notes.md"]

    # --- read --section returns only that H2 chunk + frontmatter
    sec = vault.cli("read", "wiki/topics/flash-attention.md", "--section", "Benchmarks")
    assert sec["section"] == "Benchmarks"
    assert "3x speedup" in sec["content"]
    assert "on-chip SRAM" not in sec["content"]
    assert sec["frontmatter"]["zone"] == "wiki"
    assert sec["sections"] == ["Overview", "Benchmarks", "Related"]

    whole = vault.cli("read", "docs/notes/kv-cache-notes.md")
    assert whole["path"] == "notes/kv-cache-notes.md"
    assert "PagedAttention" in whole["content"]

    missing = vault.cli_fail("read", "wiki/topics/flash-attention.md", "--section", "No Such Section")
    assert missing.returncode != 0

    # --- links: 1-hop graph from SQLite (wikilink + md links, both directions)
    out_links = vault.cli("links", "notes/kv-cache-notes.md", "--direction", "out")
    out_paths = {n["path"] for n in out_links["neighbors"]}
    assert out_paths == {"wiki/topics/flash-attention.md", "sources/paged-attention-paper.md"}

    in_links = vault.cli("links", "wiki/topics/flash-attention.md", "--direction", "in")
    assert [n["path"] for n in in_links["neighbors"]] == ["notes/kv-cache-notes.md"]
    assert in_links["neighbors"][0]["direction"] == "in"

    both = vault.cli("links", "wiki/topics/flash-attention.md", "--hops", "2")
    both_paths = {n["path"] for n in both["neighbors"]}
    assert {"notes/kv-cache-notes.md", "sources/paged-attention-paper.md"} <= both_paths

    # --- a clean vault passes lint without broken links
    lint = vault.cli("lint")
    assert lint["summary"]["broken_links"] == 0, lint["issues"]

    # --- removed import/export/parse-pdf commands are absent from core CLI
    for removed in ("import", "export", "parse-pdf"):
        assert vault.cli_fail(removed).returncode != 0
