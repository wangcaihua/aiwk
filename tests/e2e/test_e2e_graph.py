"""Scenario 3 — graph consistency: rename (links follow, 0 re-embed), delete (no ghosts, inlinks broken),
re-create (links heal), plus `lint --json` and `lint --fix-links`."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.e2e

TARGET = "wiki/topics/kv-cache.md"
RENAMED = "wiki/topics/kv-cache-management.md"

TARGET_TEXT = """---
title: KV Cache
zone: wiki
kind: topic
aliases: [Key Value Cache]
---

# KV Cache

## Summary
GhostTokenKVZeta caches key and value tensors during autoregressive decoding to avoid recomputation.

## Eviction
Sliding window eviction drops the oldest blocks once the cache budget is exhausted.
"""

NOTE_TEXT = """---
title: Serving Notes
zone: notes
kind: note
---

# Serving Notes

## Reading
Deep dive in [KV Cache](../wiki/topics/kv-cache.md) and also [[KV Cache]].
"""

HUB_TEXT = """---
title: Serving Hub
zone: wiki
kind: topic
---

# Serving Hub

## See Also
- [KV Cache](./kv-cache.md)
"""


def _out_paths(vault, path):
    return {n["path"] for n in vault.cli("links", path, "--direction", "out")["neighbors"]}


def _broken_issues(lint, path=None):
    return [
        i for i in lint["issues"] if i["code"] == "broken_link" and (path is None or i["path"] == path)
    ]


def test_graph_rename_delete_recreate_and_lint(vault):
    vault.write(TARGET, TARGET_TEXT)
    vault.write("notes/serving.md", NOTE_TEXT)
    vault.write("wiki/topics/hub.md", HUB_TEXT)
    vault.sync()

    assert _out_paths(vault, "notes/serving.md") == {TARGET}
    assert _out_paths(vault, "wiki/topics/hub.md") == {TARGET}
    in_paths = {n["path"] for n in vault.cli("links", TARGET, "--direction", "in")["neighbors"]}
    assert in_paths == {"notes/serving.md", "wiki/topics/hub.md"}
    points_before = vault.chunk_points(TARGET)
    assert len(points_before) == 2

    # ------------------------------------------------------------ rename (plain mv on disk)
    (vault.docs / TARGET).rename(vault.docs / RENAMED)
    ren = vault.sync()
    assert ren["renamed"] == [{"old_path": TARGET, "new_path": RENAMED}]
    assert ren["created"] == [] and ren["deleted"] == []
    assert ren["dense_embedded_chunks"] == 0, "rename must be a 0-embedding migration"
    assert vault.chunk_points(RENAMED) == points_before, "Qdrant point ids migrate unchanged"
    assert vault.chunk_points(TARGET) == {}

    # graph edges follow the rename in SQLite (no broken edges)
    assert _out_paths(vault, "notes/serving.md") == {RENAMED}
    assert _out_paths(vault, "wiki/topics/hub.md") == {RENAMED}
    assert not [r for r in vault.link_rows() if r["is_broken"]]

    # search payloads point at the new path
    kw = vault.search("GhostTokenKVZeta", mode="keyword", scope="wiki")
    assert [h["path"] for h in kw] == [RENAMED]

    # slow track: wiki/ relative links pointing at the old path are rewritten (DESIGN §5.4),
    # notes/ are never touched by AI.
    note_snapshot = vault.read("notes/serving.md")
    vault.cli("fuse")
    assert "](./kv-cache-management.md)" in vault.read("wiki/topics/hub.md"), vault.read("wiki/topics/hub.md")
    assert vault.read("notes/serving.md") == note_snapshot
    hub_page = vault.cli("read", "wiki/topics/hub.md")
    assert "Reading" not in hub_page["sections"], "merge must not inject source H2 sections"
    vault.sync()
    hub_lint = [i for i in vault.cli("lint")["issues"] if i["code"] == "broken_link" and i["path"] == "wiki/topics/hub.md"]
    assert hub_lint == [], "AI-maintained wiki/ must not gain broken links"

    # the Markdown text in notes/ still has the stale relative link -> lint reports it with a suggestion
    lint = vault.cli("lint")
    stale = _broken_issues(lint, "notes/serving.md")
    assert stale, lint["issues"]
    md_stale = [i for i in stale if i["target"] == "../wiki/topics/kv-cache.md"]
    assert md_stale
    # --fix-links rewrites only uniquely-resolvable links
    note_before = vault.read("notes/serving.md")
    fixed = vault.cli("lint", "--fix-links")
    fixed_targets = {(f["path"], f["old_target"], f["new_target"]) for f in fixed["fixed"]}
    assert ("notes/serving.md", "../wiki/topics/kv-cache.md", "../wiki/topics/kv-cache-management.md") in fixed_targets
    note_after = vault.read("notes/serving.md")
    assert note_after != note_before
    assert "](../wiki/topics/kv-cache-management.md)" in note_after
    assert "[[KV Cache]]" in note_after, "wikilinks are left alone"
    for f in fixed["fixed"]:
        assert f["path"] != "notes/serving.md" or f["resolved_to"] == RENAMED
    relint = vault.cli("lint")
    assert not [i for i in _broken_issues(relint) if "kv-cache.md" in i["target"]], relint["issues"]
    # the edited note re-syncs as a link-only change (no dense re-embed)
    resync = vault.sync()
    assert resync["dense_embedded_chunks"] == 0
    assert _out_paths(vault, "notes/serving.md") == {RENAMED}

    # ------------------------------------------------------------ delete
    (vault.docs / RENAMED).unlink()
    dele = vault.sync()
    assert dele["deleted"] == [RENAMED]
    assert dele["broken_inlinks"] >= 2
    assert vault.chunk_points(RENAMED) == {}
    # no ghost hits in any mode
    assert vault.search("GhostTokenKVZeta", mode="keyword", scope="all") == []
    sem = vault.search("GhostTokenKVZeta caches key and value tensors", mode="semantic", scope="all", top_k=10)
    assert RENAMED not in [h["path"] for h in sem]
    hyb = vault.search("GhostTokenKVZeta eviction", mode="hybrid", scope="all", threshold=0.0, top_k=10)
    assert RENAMED not in [h["path"] for h in hyb]
    # every inlink is now marked broken in the SQLite graph, and links no longer resolve
    broken = [r for r in vault.link_rows() if r["is_broken"]]
    assert {r["src_path"] for r in broken} == {"notes/serving.md", "wiki/topics/hub.md"}
    assert all(r["dst_path"] is None for r in broken)
    assert _out_paths(vault, "notes/serving.md") == set()
    lint_del = vault.cli("lint")
    assert lint_del["ok"] is False
    assert {i["path"] for i in _broken_issues(lint_del)} >= {"notes/serving.md", "wiki/topics/hub.md"}

    # ------------------------------------------------------------ re-create -> links heal
    vault.write(RENAMED, TARGET_TEXT.replace("GhostTokenKVZeta", "ReturnTokenKVOmega"))
    rec = vault.sync()
    assert rec["created"] == [RENAMED]
    assert rec["healed_links"] >= 2
    assert not [r for r in vault.link_rows() if r["is_broken"]]
    assert _out_paths(vault, "notes/serving.md") == {RENAMED}
    # hub.md also links its fused source (notes/serving.md) since the slow-track merge
    assert RENAMED in _out_paths(vault, "wiki/topics/hub.md")
    assert [h["path"] for h in vault.search("ReturnTokenKVOmega", mode="keyword")] == [RENAMED]
    assert vault.search("GhostTokenKVZeta", mode="keyword") == []
