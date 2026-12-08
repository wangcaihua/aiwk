"""Scenario 5 — slow track: notes/ change → `fuse` → wiki updated / new topic, strictly scoped git commits,
uncommitted notes/ drafts untouched, and a pre-AI snapshot commit for human-edited wiki pages."""

from __future__ import annotations

import hashlib

import pytest

pytestmark = pytest.mark.e2e

KV_TOPIC = """---
title: KV Cache Paging
zone: wiki
kind: topic
---

# KV Cache Paging

## Overview
Paged KV cache allocation stores attention keys and values in fixed-size blocks managed like virtual memory pages.
Block tables map logical token positions to physical cache blocks, eliminating fragmentation.
"""

KV_NOTE = """---
title: KV Cache Paging Experiments
zone: notes
kind: note
---

# KV Cache Paging Experiments

## Findings
Paged KV cache allocation with fixed-size blocks managed like virtual memory pages removed fragmentation.
Block tables map logical token positions to physical cache blocks; block size 16 worked best in our runs.
"""

ROPE_NOTE = """---
title: Rotary Embedding Scaling
zone: notes
kind: note
---

# Rotary Embedding Scaling

## Findings
NTK-aware interpolation rescales the rotary base frequency so long context extrapolation stays stable.
YaRN combines temperature tuning with ramped interpolation across frequency bands.
"""

UNTRACKED_DRAFT = """---
title: Untracked Draft Thoughts
zone: notes
status: draft
---

# Untracked Draft Thoughts

## Idea
Half-baked idea about speculative decoding acceptance rates that must never be auto-committed.
"""

STAGED_DRAFT = """---
title: Staged Draft Thoughts
zone: notes
status: draft
---

# Staged Draft Thoughts

## Idea
A staged but uncommitted draft about MoE routing that the slow track must not commit.
"""

ALLOWED_PREFIXES = ("docs/wiki/",)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _assert_scoped(vault, commits):
    for sha in commits:
        files = vault.commit_files(sha)
        assert files, f"empty commit {sha}"
        for f in files:
            assert f.startswith(ALLOWED_PREFIXES) or f == "docs/index.md", (sha, files)


def _porcelain(vault) -> dict[str, str]:
    out = vault.git("status", "--porcelain", "--untracked-files=all", "--", "docs/notes")
    return {line[3:].strip(): line[:2] for line in out.splitlines() if line.strip()}


def test_slow_track_fuse_scoped_commits_and_human_edit_snapshot(vault):
    vault.write("wiki/topics/kv-cache-paging.md", KV_TOPIC)
    vault.write("index.md", "# AIWiki Index\n\n## Topics\n\n- [KV Cache Paging](wiki/topics/kv-cache-paging.md)\n")
    vault.write("notes/kv-paging-experiments.md", KV_NOTE)
    vault.write("notes/rope-scaling.md", ROPE_NOTE)
    vault.git("add", "docs")
    vault.git("commit", "-q", "-m", "human: seed wiki + notes")

    # uncommitted human drafts in notes/: one untracked, one staged
    vault.write("notes/untracked-draft.md", UNTRACKED_DRAFT)
    vault.write("notes/staged-draft.md", STAGED_DRAFT)
    vault.git("add", "docs/notes/staged-draft.md")
    notes_before = {
        p.relative_to(vault.docs).as_posix(): _sha(p.read_text(encoding="utf-8"))
        for p in (vault.docs / "notes").glob("*.md")
    }
    porcelain_before = _porcelain(vault)
    assert porcelain_before == {
        "docs/notes/untracked-draft.md": "??",
        "docs/notes/staged-draft.md": "A ",
    }
    head_before = vault.git("rev-parse", "HEAD").strip()

    sync = vault.sync()
    assert "notes/kv-paging-experiments.md" in sync["created"]
    pending = vault.query_db("SELECT source_path FROM pending_impacts WHERE status = 'pending'")
    pending_paths = {p["source_path"] for p in pending}
    assert {"notes/kv-paging-experiments.md", "notes/rope-scaling.md"} <= pending_paths
    assert vault.daemon_status()["pending_impacts"] >= 2

    dry = vault.cli("fuse", "--dry-run", "--explain")
    assert dry["dry_run"] is True and dry["commits"] == []
    assert vault.git("rev-parse", "HEAD").strip() == head_before

    fused = vault.cli("fuse", "--explain")
    assert fused["processed_impacts"] >= 2
    touched = set(fused["updated_wiki"]) | set(fused["created_topics"])
    assert touched, fused
    by_source = {}
    for ev in fused["events"]:
        by_source.setdefault(ev.get("source_path"), []).append(ev)
    for src in ("notes/kv-paging-experiments.md", "notes/rope-scaling.md"):
        ops = {e["op"] for e in by_source.get(src, [])}
        assert ops & {"merge", "create_topic", "patch"}, (src, fused["events"])
    # an unrelated note becomes a brand-new topic linked from index.md
    rope_events = [e for e in by_source["notes/rope-scaling.md"] if e["op"] == "create_topic"]
    assert rope_events, by_source["notes/rope-scaling.md"]
    rope_topic = rope_events[0]["target_path"]
    assert rope_topic.startswith("wiki/topics/")
    rope_text = vault.read(rope_topic)
    assert "zone: wiki" in rope_text and "kind: topic" in rope_text
    assert "../../notes/rope-scaling.md" in rope_text, "new topic links back to its source"
    assert rope_topic in vault.read("index.md")
    # AI output must not paste raw source structure (stray H1 / source H2 sections) into the wiki page
    rope_page = vault.cli("read", rope_topic)
    assert "Findings" not in rope_page["sections"], rope_page["sections"]
    assert sum(1 for ln in rope_text.splitlines() if ln.startswith("# ")) == 1, rope_text

    # --- scoped commits only contain docs/wiki/* and docs/index.md
    assert fused["commits"], "AI writes must be committed"
    _assert_scoped(vault, fused["commits"])
    log = vault.git("log", "--pretty=%H", f"{head_before}..HEAD").split()
    assert set(log) == set(fused["commits"])
    for sha in log:
        assert not [f for f in vault.commit_files(sha) if f.startswith("docs/notes/")]

    # --- notes/ drafts untouched: same bytes, same git state (untracked stays untracked, staged stays staged)
    notes_after = {
        p.relative_to(vault.docs).as_posix(): _sha(p.read_text(encoding="utf-8"))
        for p in (vault.docs / "notes").glob("*.md")
    }
    assert notes_after == notes_before
    assert _porcelain(vault) == porcelain_before
    assert "docs/notes/staged-draft.md" in vault.git("diff", "--cached", "--name-only")

    # --- fast-track already indexed AI output; AI writes do not feed back into pending_impacts
    assert [h["path"] for h in vault.search("YaRN temperature interpolation", mode="keyword", scope="wiki")] == [
        rope_topic
    ]
    still_pending = vault.query_db("SELECT * FROM pending_impacts WHERE status = 'pending'")
    assert still_pending == [], still_pending
    again = vault.cli("fuse")
    assert again["pending_count"] == 0 and again["commits"] == []
    for rel in touched:
        row = vault.query_db("SELECT last_ai_sha256, file_sha256 FROM documents WHERE path = ?", (rel,))
        assert row and row[0]["last_ai_sha256"] == _sha(vault.read(rel)), rel

    # ------------------------------------------------------------ human edits an AI-maintained page
    kv_targets = [
        e["target_path"] for e in by_source["notes/kv-paging-experiments.md"] if e.get("target_path")
    ]
    assert kv_targets
    target = kv_targets[0]
    human_line = "Human insight: on H100 we keep block size 16 because 32 hurt tail latency."
    vault.write(target, vault.read(target).rstrip() + f"\n\n{human_line}\n")
    head_mid = vault.git("rev-parse", "HEAD").strip()

    # upstream note changes substantively (number flip → T2) and is fused again
    vault.write("notes/kv-paging-experiments.md", KV_NOTE.replace("block size 16", "block size 32"))
    s2 = vault.sync()
    kv_up = [u for u in s2["updated"] if u["path"] == "notes/kv-paging-experiments.md"]
    assert kv_up and kv_up[0]["level"] in ("T2", "T3"), s2["updated"]
    fused2 = vault.cli("fuse", "--explain")
    assert target in fused2["updated_wiki"], fused2
    patch_events = [e for e in fused2["events"] if e.get("target_path") == target]
    assert patch_events and patch_events[0]["op"] == "patch" and patch_events[0]["human_edited"] is True

    _assert_scoped(vault, fused2["commits"])
    snapshot = [c for c in fused2["commits"] if "snapshot human edit" in vault.commit_message(c)]
    assert len(snapshot) == 1, [vault.commit_message(c) for c in fused2["commits"]]
    assert vault.commit_files(snapshot[0]) == [f"docs/{target}"]
    assert human_line in vault.git("show", f"{snapshot[0]}:docs/{target}")
    # snapshot happens before the AI write
    order = vault.git("log", "--reverse", "--pretty=%H", f"{head_mid}..HEAD").split()
    assert order[0] == snapshot[0]
    final = vault.read(target)
    assert human_line in final, "human text must never be overwritten"
    assert "待合并冲突" in final or "演进记录" in final
    # the human's own (uncommitted) note edit stays uncommitted as well
    assert _porcelain(vault) == {**porcelain_before, "docs/notes/kv-paging-experiments.md": " M"}
