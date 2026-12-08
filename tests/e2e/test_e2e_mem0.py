"""Scenario 6 — mem0 as an input source: `sync-memory` with a JSON fixture creates entity pages,
a second run is a no-op, and a changed memory appends to `## 演进记录`."""

from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.e2e

MEMORIES = [
    {"id": "mem-001", "memory": "decision: we adopt Qdrant local mode for the wiki index", "updated_at": "2026-12-01T10:00:00Z"},
    {"id": "mem-002", "memory": "project: AIWiki engine indexes Obsidian vaults", "updated_at": "2026-12-01T10:01:00Z"},
    {"id": "mem-003", "memory": "Alice leads the retrieval team", "updated_at": "2026-12-01T10:02:00Z"},
    {"id": "mem-004", "memory": "BM25 sparse vectors complement dense retrieval", "updated_at": "2026-12-01T10:03:00Z"},
]


def _write_fixture(vault, memories, wrap: bool = False):
    payload = {"results": memories} if wrap else memories
    vault.mem0_fixture.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _section(text: str, heading: str) -> str:
    marker = f"## {heading}"
    assert marker in text, text
    rest = text.split(marker, 1)[1]
    return rest.split("\n## ", 1)[0]


def test_mem0_sync_memory_bootstrap_noop_and_evolution(vault):
    # a related wiki topic so entities can cross-link into the knowledge web
    vault.write(
        "wiki/topics/hybrid-retrieval.md",
        "---\ntitle: Hybrid Retrieval\nzone: wiki\nkind: topic\n---\n\n# Hybrid Retrieval\n\n"
        "## Overview\nBM25 sparse vectors complement dense retrieval in the Qdrant local index.\n",
    )
    vault.sync()
    _write_fixture(vault, MEMORIES, wrap=True)
    head_before = vault.git("rev-parse", "HEAD").strip()

    dry = vault.cli("sync-memory", "--dry-run")
    assert dry["dry_run"] is True and dry["new_memories"] == 4 and len(dry["created_entities"]) == 4
    assert not list((vault.docs / "wiki/entities").glob("*.md"))

    first = vault.cli("sync-memory")
    assert first["total_memories"] == 4 and first["new_memories"] == 4
    created = first["created_entities"]
    assert len(created) == 4 and first["updated_entities"] == []
    types = {}
    for rel in created:
        assert rel.startswith("wiki/entities/")
        page = vault.cli("read", rel)
        fm = page["frontmatter"]
        assert fm["zone"] == "wiki" and fm["kind"] == "entity" and fm["status"] == "active"
        assert len(fm["memory_ids"]) == 1
        types[fm["memory_ids"][0]] = fm["entity_type"]
        assert "演进记录" in page["sections"]
    assert types == {"mem-001": "decision", "mem-002": "project", "mem-003": "person", "mem-004": "concept"}

    # entity pages are committed (scoped) and indexed (searchable) right away
    assert first["commits"]
    for sha in first["commits"]:
        assert all(f.startswith("docs/wiki/entities/") for f in vault.commit_files(sha))
    assert vault.git("rev-parse", "HEAD").strip() != head_before
    decision_rel = next(r for r in created if "mem-001" in vault.read(r))
    hits = vault.search("Qdrant local mode", mode="keyword", scope="wiki")
    assert decision_rel in [h["path"] for h in hits]
    concept_rel = next(r for r in created if "mem-004" in vault.read(r))
    assert "hybrid-retrieval.md" in vault.read(concept_rel), "entity links related wiki topic"
    assert vault.daemon_status()["last_mem0_sync_at"] is not None

    # ------------------------------------------------------------ second run: idempotent no-op
    head_after_first = vault.git("rev-parse", "HEAD").strip()
    snapshot = {r: vault.read(r) for r in created}
    second = vault.cli("sync-memory")
    assert second["new_memories"] == 0
    assert second["created_entities"] == [] and second["updated_entities"] == []
    assert second["commits"] == []
    assert {r: vault.read(r) for r in created} == snapshot
    assert vault.git("rev-parse", "HEAD").strip() == head_after_first

    # ------------------------------------------------------------ changed memory -> evolution log
    changed = [dict(m) for m in MEMORIES]
    changed[0]["memory"] = "decision: we adopt Qdrant server mode for the wiki index"
    changed[0]["updated_at"] = "2026-12-05T09:00:00Z"
    _write_fixture(vault, changed)  # plain list shape is accepted too
    evo_before = _section(vault.read(decision_rel), "演进记录")
    third = vault.cli("sync-memory")
    assert third["new_memories"] == 1
    assert third["updated_entities"] == [decision_rel], third
    assert third["created_entities"] == []
    assert third["evolution_entries"] == 1
    text = vault.read(decision_rel)
    evo_after = _section(text, "演进记录")
    entries_before = [ln for ln in evo_before.splitlines() if ln.startswith("- ")]
    entries_after = [ln for ln in evo_after.splitlines() if ln.startswith("- ")]
    assert len(entries_after) == len(entries_before) + 1, evo_after
    assert entries_after[: len(entries_before)] == entries_before, "prior evolution entries are preserved"
    assert "server mode" in _section(text, "概述"), "body carries the latest conclusion"
    assert "mem-001" in entries_after[-1]
    for sha in third["commits"]:
        assert vault.commit_files(sha) == [f"docs/{decision_rel}"]
    # the index follows: new conclusion searchable
    assert decision_rel in [h["path"] for h in vault.search("server mode", mode="keyword", scope="wiki")]

    # and once more: nothing new
    fourth = vault.cli("sync-memory")
    assert fourth["new_memories"] == 0 and fourth["updated_entities"] == []
