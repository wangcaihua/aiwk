"""Scenario 2 — change gating through the real daemon: T0 / T1a / T2 / T3 + Qdrant point-id stability."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.e2e

DOC = "notes/inference-perf.md"

BACKGROUND = "Large language model decoding is typically memory bandwidth bound on modern accelerator hardware."
ARCH = "Continuous batching schedules requests at iteration granularity for higher device utilization."
BENCH_50 = "Quantization reduced memory footprint by 50% with negligible perplexity degradation on the eval set."


def _doc(background: str, arch: str, bench: str, bullets: str = "-", extra_ws: bool = False) -> str:
    gap = "\n\n\n" if extra_ws else "\n\n"
    trail = "   " if extra_ws else ""
    return (
        "---\n"
        "title: Inference Performance\n"
        "zone: notes\n"
        "kind: note\n"
        "---\n\n"
        f"# Inference Performance{gap}"
        "## Background\n"
        f"{background}{trail}{gap}"
        "## Architecture\n"
        f"{bullets} {arch}\n"
        f"{bullets} Prefill and decode phases are scheduled separately to reduce interference.{gap}"
        "## Benchmarks\n"
        f"{bench}\n"
    )


def _single_update(res: dict, path: str) -> dict:
    ups = [u for u in res["updated"] if u["path"] == path]
    assert len(ups) == 1, res
    return ups[0]


def _event(res: dict, path: str) -> dict:
    evs = [e for e in res["events"] if e.get("path") == path and e.get("op") == "update"]
    assert len(evs) == 1, res["events"]
    return evs[0]


def test_change_gating_t0_t1a_t2_t3_and_point_id_stability(vault):
    vault.write(DOC, _doc(BACKGROUND, ARCH, BENCH_50))
    created = vault.sync()
    assert sorted(created["created"]) == ["index.md", DOC]
    base_points = vault.chunk_points(DOC)
    assert set(base_points) == {"Background", "Architecture", "Benchmarks"}
    assert len(set(base_points.values())) == 3

    # ---------------------------------------------------------------- T0
    vault.write(DOC, _doc(BACKGROUND, ARCH, BENCH_50, bullets="*", extra_ws=True))
    dry = vault.cli("sync", "--dry-run", "--explain")
    assert _single_update(dry, DOC)["level"] == "T0"
    assert vault.chunk_points(DOC) == base_points, "dry-run must not touch state"

    t0 = vault.sync()
    assert _single_update(t0, DOC)["level"] == "T0"
    assert t0["dense_embedded_chunks"] == 0
    assert t0["bm25_updated_chunks"] == 0
    assert vault.chunk_points(DOC) == base_points

    # ---------------------------------------------------------------- T1a (one-char typo)
    typo_bg = BACKGROUND.replace("typically", "typicaly")
    vault.write(DOC, _doc(typo_bg, ARCH, BENCH_50))
    t1 = vault.sync()
    up = _single_update(t1, DOC)
    assert up["level"] == "T1a", up
    assert t1["dense_embedded_chunks"] == 0
    assert t1["bm25_updated_chunks"] == 1
    assert vault.chunk_points(DOC) == base_points, "T1a must keep every Qdrant point id"
    ev = _event(t1, DOC)
    bg_dec = [d for d in ev["chunk_decisions"] if d["h2_title"] == "Background"]
    assert bg_dec and bg_dec[0]["level"] == "T1a" and bg_dec[0]["action"] == "bm25_only"
    # the BM25 slot was refreshed: the typo is now keyword-searchable
    hits = vault.search("typicaly", mode="keyword", scope="notes")
    assert [h["path"] for h in hits] == [DOC]

    # ---------------------------------------------------------------- T2 (number flip 50% -> 20%)
    bench_20 = BENCH_50.replace("50%", "20%")
    vault.write(DOC, _doc(typo_bg, ARCH, bench_20))
    t2 = vault.sync()
    up = _single_update(t2, DOC)
    assert up["level"] == "T2", up
    assert t2["dense_embedded_chunks"] == 1
    ev = _event(t2, DOC)
    reembed = [d for d in ev["chunk_decisions"] if d["action"] == "reembed"]
    assert [d["h2_title"] for d in reembed] == ["Benchmarks"]
    assert "reason" in reembed[0] and reembed[0]["reason"]
    after_t2 = vault.chunk_points(DOC)
    assert after_t2["Background"] == base_points["Background"]
    assert after_t2["Architecture"] == base_points["Architecture"]
    assert after_t2["Benchmarks"] != base_points["Benchmarks"], "changed chunk must get a fresh point"
    # notes/ T2 enqueues slow-track work
    pending = vault.query_db(
        "SELECT event_type FROM pending_impacts WHERE source_path = ? AND status = 'pending'", (DOC,)
    )
    assert any(p["event_type"] == "update_t2" for p in pending)
    hits = vault.search("20%", mode="keyword", scope="notes")
    assert hits and "20%" in hits[0]["snippet"]

    # ---------------------------------------------------------------- T3 (outline rewrite)
    t3_text = (
        "---\n"
        "title: Inference Performance\n"
        "zone: notes\n"
        "kind: note\n"
        "---\n\n"
        "# Inference Performance\n\n"
        "## Background\n"
        f"{typo_bg}\n\n"
        "## Speculative Decoding\n"
        "A draft model proposes several tokens which the target model verifies in a single forward pass.\n\n"
        "## Tensor Parallelism\n"
        "Weights are sharded across GPUs and partial results are combined with all-reduce collectives.\n\n"
        "## Open Questions\n"
        "How does speculative decoding interact with continuous batching under heavy multi-tenant load?\n"
    )
    vault.write(DOC, t3_text)
    t3 = vault.sync()
    up = _single_update(t3, DOC)
    assert up["level"] == "T3", up
    after_t3 = vault.chunk_points(DOC)
    assert set(after_t3) == {"Background", "Speculative Decoding", "Tensor Parallelism", "Open Questions"}
    assert after_t3["Background"] == base_points["Background"], "unchanged chunk keeps its vector on T3"
    assert t3["dense_embedded_chunks"] == 3
    old_ids = set(after_t2.values()) - {after_t2["Background"]}
    assert not (old_ids & set(after_t3.values())), "removed chunks' points must be gone"
    pending = vault.query_db(
        "SELECT event_type FROM pending_impacts WHERE source_path = ? AND status = 'pending'", (DOC,)
    )
    assert any(p["event_type"] == "update_t3" for p in pending)

    # removed sections are no longer searchable (no ghost chunks); new ones are
    assert vault.search("Quantization", mode="keyword", scope="notes") == []
    assert [h["path"] for h in vault.search("all-reduce collectives", mode="keyword", scope="notes")] == [DOC]
