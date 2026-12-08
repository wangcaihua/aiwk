"""TDD tests for Phase 2 SlowTrackEngine (coalescing, impact mapping, new topic, human-edit protection, delete repair, scoped git commits)."""

from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path
from typing import Any

import pytest

from aiwiki.search_index import WikiSearchIndex
from aiwiki.slow_track import SlowTrackEngine
from aiwiki.state_db import StateDB
from aiwiki.sync_engine import SyncEngine


def _git(vault: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(vault),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _make_topic_embedder():
    """Deterministic embedder with high cosine similarity for shared keywords."""
    vocab = [
        "attention",
        "flashattention",
        "sram",
        "hbm",
        "kvcache",
        "pagedattention",
        "quantization",
        "fp8",
        "speculative",
        "decoding",
        "router",
        "moe",
    ]

    def _vec(text: str) -> list[float]:
        low = text.lower()
        vec = [1.0 if word in low else 0.0 for word in vocab]
        if not any(vec):
            # Fallback hash bucket on last dims
            h = int(hashlib.sha256(low.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % len(vocab)] = 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    return _vec, lambda texts: [_vec(t) for t in texts]


def _setup_git_vault(tmp_path: Path, llm_fn=None, relevance_threshold: float = 0.35):
    vault = tmp_path / "vault"
    for rel in (
        "docs/wiki/topics",
        "docs/wiki/entities",
        "docs/notes",
        "docs/sources",
        "docs/attachments",
    ):
        (vault / rel).mkdir(parents=True, exist_ok=True)

    (vault / ".gitignore").write_text(
        ".aiwiki/state.db*\n.aiwiki/qdrant/\n.aiwiki/daemon.*\nsite/\n",
        encoding="utf-8",
    )
    (vault / "docs" / "index.md").write_text("# AIWiki Index\n\n## Topics\n", encoding="utf-8")

    _git(vault, "init")
    _git(vault, "config", "user.email", "test@aiwiki.local")
    _git(vault, "config", "user.name", "AIWiki Test")
    _git(vault, "add", ".gitignore", "docs/index.md")
    _git(vault, "commit", "-m", "chore: initial vault")

    embed_one, embed_batch = _make_topic_embedder()
    db = StateDB(vault)
    idx = WikiSearchIndex(
        qdrant_path=vault / ".aiwiki" / "qdrant",
        embed_fn=embed_one,
        embed_batch_fn=embed_batch,
    )
    sync_engine = SyncEngine(vault_root=vault, state_db=db, search_index=idx)
    slow = SlowTrackEngine(
        vault_root=vault,
        state_db=db,
        search_index=idx,
        sync_engine=sync_engine,
        llm_fn=llm_fn,
        relevance_threshold=relevance_threshold,
    )
    return vault, db, idx, sync_engine, slow


def test_slow_track_coalesces_pending_and_merges_relevant_wiki(tmp_path: Path):
    """Multiple pending events for same notes/ file coalesce into 1 net merge into matching wiki/ page."""
    llm_calls: list[dict[str, Any]] = []

    def mock_llm(task: dict[str, Any]) -> str:
        llm_calls.append(task)
        return (
            task["existing_content"].rstrip()
            + "\n\n## Slow-Track Update\n"
            + f"Integrated from {task['source_path']}: FlashAttention V3 reaches 85% utilization.\n"
        )

    vault, db, idx, sync_engine, slow = _setup_git_vault(tmp_path, llm_fn=mock_llm)
    try:
        wiki_file = vault / "docs" / "wiki" / "topics" / "attention.md"
        wiki_file.write_text(
            "---\n"
            "title: FlashAttention\n"
            "zone: wiki\n"
            "kind: topic\n"
            "status: active\n"
            "---\n\n"
            "# FlashAttention\n\n"
            "## Overview\n"
            "FlashAttention tiles attention in SRAM to avoid HBM bottlenecks.\n",
            encoding="utf-8",
        )
        _git(vault, "add", "docs/wiki/topics/attention.md")
        _git(vault, "commit", "-m", "add attention wiki")
        sync_engine.sync()

        # Create + update_t2 twice on the same notes/ file -> 2 pending_impacts rows
        note_file = vault / "docs" / "notes" / "fa3-bench.md"
        note_file.write_text(
            "# FlashAttention Benchmark\n\n"
            "## Results\n"
            "FlashAttention in SRAM achieves 70% utilization on HBM-bound kernels.\n",
            encoding="utf-8",
        )
        sync_engine.sync()

        note_file.write_text(
            "# FlashAttention Benchmark\n\n"
            "## Results\n"
            "FlashAttention in SRAM achieves 85% utilization on HBM-bound kernels.\n",
            encoding="utf-8",
        )
        sync_engine.sync()

        pending = db.list_pending_impacts(status="pending")
        assert len(pending) >= 2

        # Dry run mutates nothing
        dry = slow.process_pending(dry_run=True, explain=True)
        assert dry["dry_run"] is True
        assert len(llm_calls) == 0
        assert len(db.list_pending_impacts(status="pending")) >= 2

        # Real run coalesces both events into 1 LLM merge call
        res = slow.process_pending(explain=True)
        assert len(llm_calls) == 1
        assert llm_calls[0]["mode"] == "merge"
        assert "wiki/topics/attention.md" in res["updated_wiki"]
        assert "85% utilization" in wiki_file.read_text(encoding="utf-8")
        assert db.list_pending_impacts(status="pending") == []

        # last_ai_sha256 is recorded on the wiki doc
        doc_row = db.get_document("wiki/topics/attention.md")
        assert doc_row["last_ai_sha256"] == doc_row["file_sha256"]

        # Uncommitted notes/ file must NEVER be staged or committed by slow track
        status_out = _git(vault, "status", "--porcelain", "-uall")
        assert "docs/notes/fa3-bench.md" in status_out
        last_commit_files = _git(vault, "show", "--name-only", "--pretty=format:", "HEAD")
        assert "docs/wiki/topics/attention.md" in last_commit_files
        assert "docs/notes/fa3-bench.md" not in last_commit_files
    finally:
        idx.close()
        db.close()


def test_slow_track_creates_new_topic_and_updates_index_when_no_match(tmp_path: Path):
    """When no existing wiki/ page meets relevance_threshold, create docs/wiki/topics/<slug>.md and link in docs/index.md."""
    vault, db, idx, sync_engine, slow = _setup_git_vault(tmp_path, relevance_threshold=0.5)
    try:
        # Existing unrelated wiki page (quantization/fp8)
        (vault / "docs" / "wiki" / "topics" / "quantization.md").write_text(
            "---\ntitle: Quantization\nzone: wiki\nkind: topic\n---\n\n"
            "# Quantization\n\n## Overview\nFP8 quantization reduces memory footprint.\n",
            encoding="utf-8",
        )
        sync_engine.sync()

        # New source about MoE Router (orthogonal topic)
        src_file = vault / "docs" / "sources" / "moe-routing.md"
        src_file.write_text(
            "---\ntitle: MoE Router\nzone: sources\nkind: paper\n---\n\n"
            "# MoE Router\n\n## Algorithm\nMoE router balances expert load across devices.\n",
            encoding="utf-8",
        )
        sync_engine.sync()

        res = slow.process_pending(explain=True)
        assert len(res["created_topics"]) == 1
        new_topic_rel = res["created_topics"][0]
        assert new_topic_rel.startswith("wiki/topics/")
        new_topic_file = vault / "docs" / new_topic_rel
        assert new_topic_file.exists()
        content = new_topic_file.read_text(encoding="utf-8")
        assert "zone: wiki" in content
        assert "kind: topic" in content

        # docs/index.md updated with link to new topic
        index_text = (vault / "docs" / "index.md").read_text(encoding="utf-8")
        assert new_topic_rel in index_text

        # Scoped commit touched ONLY new topic + docs/index.md, NOT docs/sources/moe-routing.md
        last_commit_files = _git(vault, "show", "--name-only", "--pretty=format:", "HEAD")
        assert f"docs/{new_topic_rel}" in last_commit_files
        assert "docs/index.md" in last_commit_files
        assert "docs/sources/moe-routing.md" not in last_commit_files
    finally:
        idx.close()
        db.close()


def test_slow_track_human_edit_protection_snapshot_conflict_and_git_revert(tmp_path: Path):
    """Human-edited wiki/ triggers pre-AI snapshot commit, patch mode, conflict callout fallback, and clean git revert."""
    llm_modes: list[str] = []

    def conflict_llm(task: dict[str, Any]) -> dict[str, Any]:
        llm_modes.append(task["mode"])
        if task["mode"] == "patch":
            return {
                "conflict": True,
                "conflict_note": "New benchmark contradicts human-curated latency claim.",
            }
        return (
            task["existing_content"].rstrip()
            + "\n\n## AI Merge\nInitial AI synthesis about KV cache.\n"
        )

    vault, db, idx, sync_engine, slow = _setup_git_vault(tmp_path, llm_fn=conflict_llm)
    try:
        # 1. Create wiki page & run first AI merge so last_ai_sha256 is established
        wiki_file = vault / "docs" / "wiki" / "topics" / "kvcache.md"
        wiki_file.write_text(
            "---\ntitle: KV Cache\nzone: wiki\nkind: topic\n---\n\n"
            "# KV Cache\n\n## Overview\nPagedAttention manages kvcache blocks.\n",
            encoding="utf-8",
        )
        _git(vault, "add", "docs/wiki/topics/kvcache.md")
        _git(vault, "commit", "-m", "add kvcache")
        sync_engine.sync()

        note1 = vault / "docs" / "notes" / "kv-note-1.md"
        note1.write_text("# KV Note 1\n\n## Details\nPagedAttention kvcache paging.\n", encoding="utf-8")
        sync_engine.sync()
        slow.process_pending()
        assert llm_modes == ["merge"]

        # 2. Human manually edits wiki/topics/kvcache.md (uncommitted!) + leaves draft in notes/
        human_line = "HUMAN CURATED NOTE: Never drop this manual insight."
        wiki_file.write_text(
            wiki_file.read_text(encoding="utf-8") + f"\n{human_line}\n",
            encoding="utf-8",
        )
        # Also stage an unrelated draft in notes/ to verify scoped commit ignores it
        draft_note = vault / "docs" / "notes" / "wip-draft.md"
        draft_note.write_text(
            "---\ntitle: WIP Draft\nzone: notes\nstatus: draft\n---\n\n"
            "# WIP Draft\n\n## Scratch\nDo not commit me.\n",
            encoding="utf-8",
        )
        _git(vault, "add", "docs/notes/wip-draft.md")

        # Trigger another notes/ T2 update matching kvcache
        note2 = vault / "docs" / "notes" / "kv-note-2.md"
        note2.write_text(
            "# KV Note 2\n\n## Conflict\nPagedAttention kvcache latency increased by 40%.\n",
            encoding="utf-8",
        )
        sync_engine.sync()

        res = slow.process_pending(explain=True)
        assert llm_modes[-1] == "patch"
        assert "wiki/topics/kvcache.md" in res["conflicts"]

        # Human paragraph MUST be preserved AND conflict callout appended
        final_text = wiki_file.read_text(encoding="utf-8")
        assert human_line in final_text
        assert "> [!WARNING] 待合并冲突" in final_text

        # Git history has pre-AI human snapshot followed by AI merge commit
        log_subjects = _git(vault, "log", "-n", "2", "--pretty=format:%s").splitlines()
        assert "chore(wiki): slow-track" in log_subjects[0]
        assert "snapshot human edit" in log_subjects[1]

        # Even though notes/wip-draft.md was staged in git index, it was NOT committed!
        recent_files = _git(vault, "log", "-n", "2", "--name-only", "--pretty=format:")
        assert "docs/notes/wip-draft.md" not in recent_files
        assert "docs/notes/kv-note-2.md" not in recent_files
        assert "A  docs/notes/wip-draft.md" in _git(vault, "status", "--porcelain", "-uall")

        # Unstage the unrelated draft so git revert can run cleanly
        _git(vault, "reset", "HEAD", "docs/notes/wip-draft.md")

        # git revert HEAD cleanly undoes ONLY the AI conflict callout, keeping human edit intact!
        _git(vault, "revert", "--no-edit", "HEAD")
        reverted_text = wiki_file.read_text(encoding="utf-8")
        assert human_line in reverted_text
        assert "> [!WARNING] 待合并冲突" not in reverted_text
    finally:
        idx.close()
        db.close()


def test_slow_track_delete_repairs_wiki_links_and_never_touches_notes(tmp_path: Path):
    """Deleting a node cleans up dead links in wiki/ (list removal + inline downgrade) and NEVER edits notes/."""
    vault, db, idx, sync_engine, slow = _setup_git_vault(tmp_path)
    try:
        target = vault / "docs" / "wiki" / "entities" / "legacy-engine.md"
        target.write_text(
            "---\ntitle: LegacyEngine\nzone: wiki\nkind: entity\n---\n\n"
            "# LegacyEngine\n\n## Summary\nDeprecated inference engine.\n",
            encoding="utf-8",
        )
        wiki_page = vault / "docs" / "wiki" / "topics" / "serving.md"
        wiki_page.write_text(
            "---\ntitle: Serving\nzone: wiki\nkind: topic\n---\n\n"
            "# Serving\n\n"
            "## History\n"
            "Earlier deployments relied on [LegacyEngine](../entities/legacy-engine.md) for batching.\n\n"
            "## Related\n"
            "- [LegacyEngine](../entities/legacy-engine.md)\n"
            "- Keep this unrelated bullet.\n",
            encoding="utf-8",
        )
        note_page = vault / "docs" / "notes" / "my-note.md"
        original_note = (
            "# My Hand Note\n\n"
            "## Links\n"
            "I still remember [[LegacyEngine]] and [LegacyEngine](../wiki/entities/legacy-engine.md).\n"
        )
        note_page.write_text(original_note, encoding="utf-8")

        _git(vault, "add", "docs/wiki")
        _git(vault, "commit", "-m", "add wiki pages")
        sync_engine.sync()
        assert db.list_broken_links() == []

        # Delete the target entity
        target.unlink()
        sync_engine.sync()

        # Verify delete pending_impact captured inlinks before marking broken
        del_impacts = [i for i in db.list_pending_impacts("pending") if i["event_type"] == "delete"]
        assert len(del_impacts) == 1
        inlink_srcs = {item["src_path"] for item in del_impacts[0]["detail"]["inlinks"]}
        assert "wiki/topics/serving.md" in inlink_srcs
        assert "notes/my-note.md" in inlink_srcs

        # Run slow track
        res = slow.process_pending(explain=True)
        assert "wiki/topics/serving.md" in res["repaired_wiki"]

        # wiki/ page had bullet removed & inline link downgraded
        repaired_text = wiki_page.read_text(encoding="utf-8")
        assert "../entities/legacy-engine.md" not in repaired_text
        assert "LegacyEngine（已删除）" in repaired_text
        assert "- Keep this unrelated bullet." in repaired_text

        # notes/ page MUST NOT be modified, only reported in notes_warnings
        assert note_page.read_text(encoding="utf-8") == original_note
        assert any(w["src_path"] == "notes/my-note.md" for w in res["notes_warnings"])
    finally:
        idx.close()
        db.close()


def test_slow_track_no_feedback_loop_default_fallbacks_and_edge_cases(tmp_path: Path):
    """Covers no-LLM default merge/patch/conflict, llm exceptions, slug collisions, wikilink delete repair, skip events, and zero feedback loop."""
    from aiwiki.slow_track import _ensure_topic_frontmatter, _repair_broken_link_in_markdown

    # _ensure_topic_frontmatter prepends frontmatter when missing
    assert _ensure_topic_frontmatter("# Raw\nbody", "Raw").startswith("---\n")
    assert _ensure_topic_frontmatter("---\ntitle: HasFM\n---\nbody", "HasFM").startswith("---\ntitle: HasFM")

    # _repair_broken_link_in_markdown handles wikilinks, aliased wikilinks, and list items
    md = "- 参见 [[DeadEntity]]\nInline [[DeadEntity|Alias]] and [[DeadTitle]] here.\nKeep me.\n"
    repaired, changed = _repair_broken_link_in_markdown(md, "DeadEntity", deleted_title="DeadTitle")
    assert changed is True
    assert "参见" not in repaired
    assert "Alias（已删除）" in repaired
    assert "DeadTitle（已删除）" in repaired

    # No-LLM SlowTrackEngine: default merge, second merge appending to ## 演进记录, human-edit default conflict, no feedback loop
    vault, db, idx, sync_engine, slow = _setup_git_vault(tmp_path, llm_fn=None)
    try:
        # Remove docs/index.md to test fresh creation branch
        (vault / "docs" / "index.md").unlink()
        # Pre-create slug collision file
        (vault / "docs" / "wiki" / "topics" / "orphan-note.md").write_text(
            "---\ntitle: Existing\nzone: wiki\n---\n# Existing\n\n## Sec\nUnrelated quantization fp8.\n",
            encoding="utf-8",
        )
        sync_engine.sync()

        # New orthogonal note -> allocates wiki/topics/orphan-note-2.md & creates docs/index.md
        (vault / "docs" / "notes" / "orphan-note.md").write_text(
            "# Speculative Decoding\n\n## Core\nSpeculative decoding drafts tokens.\n",
            encoding="utf-8",
        )
        sync_engine.sync()
        res_create = slow.process_pending(explain=True)
        assert res_create["created_topics"] == ["wiki/topics/orphan-note-2.md"]
        assert (vault / "docs" / "index.md").exists()
        # Simulate watcher fast-track sync after AI write -> ZERO new pending_impacts (no feedback loop!)
        sync_engine.sync()
        assert db.list_pending_impacts("pending") == []

        # Default merge (llm_fn=None) into existing wiki/topics/orphan-note-2.md twice (create & append ## 演进记录)
        (vault / "docs" / "notes" / "spec-2.md").write_text(
            "# Speculative Update\n\n## Core\nSpeculative decoding draft verification speedup.\n",
            encoding="utf-8",
        )
        sync_engine.sync()
        res_m1 = slow.process_pending(explain=True)
        assert "wiki/topics/orphan-note-2.md" in res_m1["updated_wiki"]
        assert "## 演进记录" in (vault / "docs" / "wiki" / "topics" / "orphan-note-2.md").read_text(encoding="utf-8")

        (vault / "docs" / "notes" / "spec-3.md").write_text(
            "# Speculative Update 2\n\n## Core\nSpeculative decoding tree attention.\n",
            encoding="utf-8",
        )
        sync_engine.sync()
        res_m2 = slow.process_pending(explain=True)
        assert "wiki/topics/orphan-note-2.md" in res_m2["updated_wiki"]

        # Human edit with llm_fn=None -> safe conflict callout
        target_f = vault / "docs" / "wiki" / "topics" / "orphan-note-2.md"
        target_f.write_text(target_f.read_text(encoding="utf-8") + "\nManual human paragraph.\n", encoding="utf-8")
        (vault / "docs" / "notes" / "spec-4.md").write_text(
            "# Speculative Update 3\n\n## Core\nSpeculative decoding draft conflict.\n",
            encoding="utf-8",
        )
        sync_engine.sync()
        res_conf = slow.process_pending(explain=True)
        assert "wiki/topics/orphan-note-2.md" in res_conf["conflicts"]
        assert "> [!WARNING] 待合并冲突" in target_f.read_text(encoding="utf-8")

        # Non-fuse pending impact (e.g. wiki/ event) + missing source file are safely skipped
        db.add_pending_impact("update_t2", "wiki/topics/orphan-note.md", {"reason": "noop"})
        db.add_pending_impact("create", "notes/vanished.md", {"zone": "notes"})
        res_skip = slow.process_pending(explain=True)
        assert res_skip["skipped_impacts"] == 2

        # llm_fn raising exception / returning None safely falls back
        def bad_llm(task):
            raise RuntimeError("boom")

        slow_err = SlowTrackEngine(vault, db, idx, sync_engine=sync_engine, llm_fn=bad_llm)
        assert slow_err._invoke_llm({"mode": "patch"})[1] is True
        slow_none = SlowTrackEngine(vault, db, idx, sync_engine=sync_engine, llm_fn=lambda t: None)
        assert slow_none._invoke_llm({"mode": "patch"})[1] is True

        # Long summary truncation in _default_create_topic & duplicate link no-op in _update_index_md
        from aiwiki.slow_track import _default_create_topic

        long_topic = _default_create_topic(
            {
                "source_title": "Long",
                "source_path": "notes/long.md",
                "target_path": "wiki/topics/long.md",
                "changes_summary": "x" * 1500,
            }
        )
        assert "…" in long_topic
        assert slow._update_index_md("wiki/topics/orphan-note-2.md", "Speculative Decoding") is False

        # Delete repair uses exact resolved md_link path (unrelated same-basename md_link untouched)
        # Also test dry_run on delete_repair & create_topic + broken md_link & wikilink lookup from StateDB
        wiki_ref = vault / "docs" / "wiki" / "topics" / "ref-del.md"
        wiki_ref.write_text(
            "---\ntitle: RefDel\nzone: wiki\n---\n# RefDel\n\n## Refs\n"
            "See [Gone](../../notes/gone-target.md) and [[GoneTarget]] and [Keep](./gone-target.md).\n",
            encoding="utf-8",
        )
        sync_engine.sync()
        db.add_pending_impact(
            "delete",
            "notes/gone-target.md",
            {"source_path": "notes/gone-target.md", "deleted_title": "GoneTarget", "inlinks": []},
        )
        dry_del = slow.process_pending(dry_run=True, explain=True)
        assert "wiki/topics/ref-del.md" in dry_del["repaired_wiki"]
        res_del = slow.process_pending(explain=True)
        assert "wiki/topics/ref-del.md" in res_del["repaired_wiki"]
        ref_txt = wiki_ref.read_text(encoding="utf-8")
        assert "Gone（已删除）" in ref_txt
        assert "GoneTarget（已删除）" in ref_txt
        # Unrelated same-basename md_link ./gone-target.md (wiki/topics/gone-target.md) MUST NOT be rewritten!
        assert "[Keep](./gone-target.md)" in ref_txt

        # create_topic dry_run & llm_fn returning None fallback to _default_create_topic
        (vault / "docs" / "notes" / "brand-new-topic.md").write_text(
            "# Brand New MoE Router\n\n## Core\nMoE router balances expert traffic.\n",
            encoding="utf-8",
        )
        sync_engine.sync()
        assert slow_none.process_pending(dry_run=True, explain=True)["created_topics"]
        res_none_create = slow_none.process_pending(explain=True)
        assert len(res_none_create["created_topics"]) == 1
    finally:
        idx.close()
        db.close()


def test_slow_track_rename_rewrites_wiki_links_and_flattens_summaries(tmp_path: Path):
    """Regression for E2E #64: rename rewrites wiki/ relative links (not notes/), and default summaries flatten headings/links."""
    vault, db, idx, sync_engine, slow = _setup_git_vault(tmp_path, llm_fn=None)
    try:
        kv_old = vault / "docs" / "wiki" / "topics" / "kv-cache.md"
        kv_old.write_text(
            "---\ntitle: KV Cache\nzone: wiki\nkind: topic\n---\n\n"
            "# KV Cache\n\n## Overview\nPagedAttention manages kvcache blocks.\n",
            encoding="utf-8",
        )
        hub = vault / "docs" / "wiki" / "topics" / "hub.md"
        hub.write_text(
            "---\ntitle: Serving Hub\nzone: wiki\nkind: topic\n---\n\n"
            "# Serving Hub\n\n## Links\n"
            "- [KV Cache](./kv-cache.md)\n"
            "- [KV Section](kv-cache.md#overview)\n"
            "- [[KV Cache]]\n"
            "- [Keep](./other.md)\n",
            encoding="utf-8",
        )
        note = vault / "docs" / "notes" / "serving.md"
        original_note = (
            "# Serving Notes\n\n## Reading\n"
            "Deep dive in [KV Cache](../wiki/topics/kv-cache.md) and [[KV Cache]] for kvcache.\n"
        )
        note.write_text(original_note, encoding="utf-8")
        _git(vault, "add", "docs/wiki")
        _git(vault, "commit", "-m", "add hub and kv-cache")
        sync_engine.sync()

        # First fuse merges notes/serving.md into kv-cache.md/hub.md with flattened plain-text summary (no stray H1/H2 or broken links)
        slow.process_pending(explain=True)
        kv_text = kv_old.read_text(encoding="utf-8")
        assert "\n## Reading" not in kv_text
        assert "../wiki/topics/kv-cache.md" not in kv_text

        # Establish last_ai_sha256 on hub.md and simulate a human edit before rename
        db.set_last_ai_sha256("wiki/topics/hub.md", "older-ai-sha")
        hub.write_text(hub.read_text(encoding="utf-8") + "\nHuman note in hub.\n", encoding="utf-8")

        # Rename wiki/topics/kv-cache.md -> wiki/topics/kv-cache-management.md
        kv_new = vault / "docs" / "wiki" / "topics" / "kv-cache-management.md"
        kv_old.rename(kv_new)
        sync_engine.sync()

        # Also add a duplicate/non-existent-src rename impact to exercise coalescing & missing-file guard
        db.add_pending_impact(
            "rename",
            "wiki/topics/kv-cache-management.md",
            {
                "old_path": "wiki/topics/kv-cache.md",
                "new_path": "wiki/topics/kv-cache-management.md",
                "inlinks": [
                    {"src_path": "wiki/topics/hub.md", "raw_target": "./kv-cache.md", "link_type": "md_link"},
                    {"src_path": "wiki/topics/missing.md", "raw_target": "./kv-cache.md", "link_type": "md_link"},
                    {"src_path": "wiki/topics/hub.md", "raw_target": "KV Cache", "link_type": "wikilink"},
                ],
            },
        )

        # Fuse rewrites wiki/topics/hub.md links (both ./ and #fragment), snapshots human edit, leaves notes/ untouched
        dry_ren = slow.process_pending(dry_run=True, explain=True)
        assert "wiki/topics/hub.md" in dry_ren["repaired_wiki"]
        res = slow.process_pending(explain=True)
        assert "wiki/topics/hub.md" in res["repaired_wiki"]
        hub_text = hub.read_text(encoding="utf-8")
        assert "- [KV Cache](./kv-cache-management.md)" in hub_text
        assert "- [KV Section](kv-cache-management.md#overview)" in hub_text
        assert "- [Keep](./other.md)" in hub_text
        assert "Human note in hub." in hub_text
        assert note.read_text(encoding="utf-8") == original_note

        # Second rename impact on already-rewritten hub (changed=False branch) + explain=False
        db.add_pending_impact(
            "rename",
            "wiki/topics/kv-cache-management.md",
            {
                "old_path": "wiki/topics/kv-cache.md",
                "new_path": "wiki/topics/kv-cache-management.md",
                "inlinks": [
                    {"src_path": "wiki/topics/hub.md", "raw_target": "./kv-cache.md", "link_type": "md_link"},
                ],
            },
        )
        res_noop = slow.process_pending(explain=False)
        assert res_noop["repaired_wiki"] == []
    finally:
        idx.close()
        db.close()
