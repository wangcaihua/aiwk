"""TDD tests for Phase 3 Mem0SourceSyncer (bootstrap, incremental idempotency, conflict evolution log, human-edit protection, scoped git commit, dry_run)."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import yaml

from aiwiki.mem0_source import Mem0SourceSyncer
from aiwiki.search_index import WikiSearchIndex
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


def _make_embedder():
    vocab = ["attention", "flashattention", "kvcache", "vllm", "fp8", "alice", "decision", "serving"]

    def _vec(text: str) -> list[float]:
        low = text.lower()
        vec = [1.0 if w in low else 0.0 for w in vocab]
        if not any(vec):
            h = int(hashlib.sha256(low.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % len(vocab)] = 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    return _vec, lambda texts: [_vec(t) for t in texts]


def _setup_vault(tmp_path: Path):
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
    (vault / "docs" / "wiki" / "topics" / "serving.md").write_text(
        "---\ntitle: LLM Serving\nzone: wiki\nkind: topic\n---\n\n"
        "# LLM Serving\n\n## Overview\nvLLM serving architecture with kvcache and fp8 quantization.\n",
        encoding="utf-8",
    )

    _git(vault, "init")
    _git(vault, "config", "user.email", "test@aiwiki.local")
    _git(vault, "config", "user.name", "AIWiki Test")
    _git(vault, "add", ".gitignore", "docs/wiki/topics/serving.md")
    _git(vault, "commit", "-m", "chore: init vault")

    embed_one, embed_batch = _make_embedder()
    db = StateDB(vault)
    idx = WikiSearchIndex(
        qdrant_path=vault / ".aiwiki" / "qdrant",
        embed_fn=embed_one,
        embed_batch_fn=embed_batch,
    )
    sync_engine = SyncEngine(vault_root=vault, state_db=db, search_index=idx)
    sync_engine.sync()
    return vault, db, idx, sync_engine


def _parse_frontmatter(text: str) -> dict[str, Any]:
    parts = text.split("---", 2)
    assert len(parts) >= 3
    return yaml.safe_load(parts[1]) or {}


def test_mem0_bootstrap_all_four_entity_types_and_incremental_noop(tmp_path: Path):
    """First run bootstraps project/concept/person/decision entities with memory_ids & topic links; second run is idempotent no-op."""
    vault, db, idx, sync_engine = _setup_vault(tmp_path)
    try:
        memories = [
            {"id": "mem_1", "memory": "vLLM is our main LLM serving project.", "updated_at": "2026-12-01"},
            {"id": "mem_2", "memory": "FP8 quantization cuts kvcache memory by half.", "updated_at": "2026-12-01"},
            {"id": "mem_3", "memory": "Alice leads the inference kernel team.", "updated_at": "2026-12-02"},
            {"id": "mem_4", "memory": "Decision: adopt FP8 KV cache in serving.", "updated_at": "2026-12-03"},
        ]
        llm_calls: list[dict[str, Any]] = []

        def mock_llm(task: dict[str, Any]) -> str:
            llm_calls.append(task)
            return json.dumps(
                {
                    "entities": [
                        {
                            "slug": "vllm",
                            "title": "vLLM",
                            "entity_type": "project",
                            "aliases": ["vLLM Engine"],
                            "memory_ids": ["mem_1"],
                            "summary": "Main LLM serving project using kvcache.",
                        },
                        {
                            "slug": "fp8-quantization",
                            "title": "FP8 Quantization",
                            "entity_type": "concept",
                            "aliases": ["FP8"],
                            "memory_ids": ["mem_2"],
                            "summary": "FP8 quantization cuts kvcache memory by 50%.",
                        },
                        {
                            "slug": "alice",
                            "title": "Alice",
                            "entity_type": "person",
                            "aliases": [],
                            "memory_ids": ["mem_3"],
                            "summary": "Leads the inference kernel team.",
                        },
                        {
                            "slug": "adopt-fp8-kvcache",
                            "title": "Adopt FP8 KV Cache",
                            "entity_type": "decision",
                            "aliases": [],
                            "memory_ids": ["mem_4"],
                            "summary": "Adopt FP8 KV cache in production serving.",
                        },
                    ]
                }
            )

        # Uncommitted note draft must NEVER be committed
        draft = vault / "docs" / "notes" / "scratch.md"
        draft.write_text("# Scratch\n\n## WIP\nDo not commit.\n", encoding="utf-8")

        syncer = Mem0SourceSyncer(
            vault_root=vault,
            state_db=db,
            search_index=idx,
            sync_engine=sync_engine,
            memory_provider=lambda: list(memories),
            llm_fn=mock_llm,
        )

        # Dry run mutates nothing
        dry = syncer.sync_memories(dry_run=True)
        assert dry["dry_run"] is True
        assert dry["new_memories"] == 4
        assert len(dry["created_entities"]) == 4
        assert not (vault / "docs" / "wiki" / "entities" / "vllm.md").exists()
        assert db.get_cursor("last_mem0_sync_at") is None

        # Real first run: bootstraps all 4 entity types
        res1 = syncer.sync_memories()
        assert res1["total_memories"] == 4
        assert res1["new_memories"] == 4
        assert len(res1["created_entities"]) == 4
        assert res1["updated_entities"] == []
        assert len(res1["commits"]) == 1
        assert db.get_cursor("last_mem0_sync_at") is not None

        # Verify frontmatter schema & topic cross-link
        vllm_text = (vault / "docs" / "wiki" / "entities" / "vllm.md").read_text(encoding="utf-8")
        fm = _parse_frontmatter(vllm_text)
        assert fm["zone"] == "wiki"
        assert fm["kind"] == "entity"
        assert fm["entity_type"] == "project"
        assert fm["memory_ids"] == ["mem_1"]
        assert "../topics/serving.md" in vllm_text

        # Verify all 4 entity types exist
        types_found = set()
        for rel in res1["created_entities"]:
            efm = _parse_frontmatter((vault / "docs" / rel).read_text(encoding="utf-8"))
            types_found.add(efm["entity_type"])
        assert types_found == {"project", "concept", "person", "decision"}

        # Scoped git commit never touched notes/scratch.md
        committed_files = _git(vault, "show", "--name-only", "--pretty=format:", "HEAD")
        assert "docs/wiki/entities/vllm.md" in committed_files
        assert "docs/notes/scratch.md" not in committed_files
        assert "docs/notes/scratch.md" in _git(vault, "status", "--porcelain", "-uall")

        # Second run with same memories -> idempotent no-op (0 LLM calls)
        llm_calls.clear()
        res2 = syncer.sync_memories()
        assert res2["total_memories"] == 4
        assert res2["new_memories"] == 0
        assert res2["created_entities"] == []
        assert res2["updated_entities"] == []
        assert len(llm_calls) == 0
    finally:
        idx.close()
        db.close()


def test_mem0_conflict_updates_body_and_appends_evolution_log(tmp_path: Path):
    """Conflicting new memory updates entity main body and appends dated entry to ## 演进记录 preserving prior entries."""
    vault, db, idx, sync_engine = _setup_vault(tmp_path)
    try:
        memories = [
            {"id": "mem_10", "memory": "Decision: use INT8 KV cache for serving.", "updated_at": "2026-12-01"},
        ]

        def llm_round(task: dict[str, Any]) -> dict[str, Any]:
            mems = task["memories"]
            if any(m["id"] == "mem_11" for m in mems):
                return {
                    "entities": [
                        {
                            "slug": "kv-cache-precision",
                            "title": "KV Cache Precision",
                            "entity_type": "decision",
                            "aliases": ["KV Precision"],
                            "memory_ids": ["mem_11"],
                            "summary": "Switched from INT8 to FP8 KV cache due to better accuracy on serving workloads.",
                            "is_update_or_conflict": True,
                            "evolution_note": "推翻旧结论（INT8），改用 FP8 KV Cache 以降低精度损失。",
                        }
                    ]
                }
            return {
                "entities": [
                    {
                        "slug": "kv-cache-precision",
                        "title": "KV Cache Precision",
                        "entity_type": "decision",
                        "aliases": [],
                        "memory_ids": ["mem_10"],
                        "summary": "Use INT8 KV cache for serving.",
                    }
                ]
            }

        syncer = Mem0SourceSyncer(
            vault_root=vault,
            state_db=db,
            search_index=idx,
            sync_engine=sync_engine,
            memory_provider=lambda: list(memories),
            llm_fn=llm_round,
        )

        res1 = syncer.sync_memories()
        assert res1["created_entities"] == ["wiki/entities/kv-cache-precision.md"]
        ent_file = vault / "docs" / "wiki" / "entities" / "kv-cache-precision.md"
        text1 = ent_file.read_text(encoding="utf-8")
        assert "Use INT8 KV cache" in text1
        assert "## 演进记录" in text1

        # Add conflicting new memory
        memories.append(
            {"id": "mem_11", "memory": "Decision: switch from INT8 to FP8 KV cache.", "updated_at": "2026-12-07"}
        )
        res2 = syncer.sync_memories()
        assert res2["new_memories"] == 1
        assert res2["updated_entities"] == ["wiki/entities/kv-cache-precision.md"]
        assert res2["evolution_entries"] == 1

        text2 = ent_file.read_text(encoding="utf-8")
        fm2 = _parse_frontmatter(text2)
        assert set(fm2["memory_ids"]) == {"mem_10", "mem_11"}
        # Main body updated to latest conclusion
        assert "Switched from INT8 to FP8 KV cache" in text2
        # Evolution log preserves initial entry AND appends new dated entry
        assert "mem_10" in text2
        assert "推翻旧结论（INT8），改用 FP8 KV Cache" in text2
    finally:
        idx.close()
        db.close()


def test_mem0_human_edit_protection_and_pre_ai_snapshot(tmp_path: Path):
    """Human-edited entity page gets pre-AI git snapshot and preserves human text with conflict callout."""
    vault, db, idx, sync_engine = _setup_vault(tmp_path)
    try:
        memories = [
            {"id": "mem_20", "memory": "vLLM uses PagedAttention.", "updated_at": "2026-12-01"},
        ]

        def llm_fn(task: dict[str, Any]) -> dict[str, Any]:
            mems = task["memories"]
            if any(m["id"] == "mem_21" for m in mems):
                return {
                    "entities": [
                        {
                            "slug": "vllm-arch",
                            "title": "vLLM Architecture",
                            "entity_type": "project",
                            "aliases": [],
                            "memory_ids": ["mem_21"],
                            "summary": "vLLM V1 engine rewrites scheduler for zero-overhead serving.",
                            "is_update_or_conflict": True,
                            "evolution_note": "升级至 V1 调度器架构。",
                        }
                    ]
                }
            return {
                "entities": [
                    {
                        "slug": "vllm-arch",
                        "title": "vLLM Architecture",
                        "entity_type": "project",
                        "aliases": [],
                        "memory_ids": ["mem_20"],
                        "summary": "vLLM uses PagedAttention.",
                    }
                ]
            }

        syncer = Mem0SourceSyncer(
            vault_root=vault,
            state_db=db,
            search_index=idx,
            sync_engine=sync_engine,
            memory_provider=lambda: list(memories),
            llm_fn=llm_fn,
        )

        syncer.sync_memories()
        ent_file = vault / "docs" / "wiki" / "entities" / "vllm-arch.md"
        human_note = "HUMAN MANUAL NOTE: Keep this custom benchmark paragraph."
        ent_file.write_text(
            ent_file.read_text(encoding="utf-8") + f"\n## Manual Notes\n{human_note}\n",
            encoding="utf-8",
        )

        # Stage an unrelated note draft to ensure scoped commit ignores it
        draft = vault / "docs" / "notes" / "unstaged-or-staged.md"
        draft.write_text("---\nstatus: draft\n---\n# Draft\n", encoding="utf-8")
        _git(vault, "add", "docs/notes/unstaged-or-staged.md")

        # Trigger conflicting memory update
        memories.append(
            {"id": "mem_21", "memory": "vLLM V1 rewrites scheduler.", "updated_at": "2026-12-07"}
        )
        res = syncer.sync_memories()
        assert res["updated_entities"] == ["wiki/entities/vllm-arch.md"]

        final_text = ent_file.read_text(encoding="utf-8")
        # Human paragraph MUST be preserved & conflict callout + evolution entry appended
        assert human_note in final_text
        assert "> [!WARNING] 待合并冲突" in final_text
        assert "升级至 V1 调度器架构" in final_text

        # Git log has pre-AI human snapshot commit before mem0 merge commit
        subjects = _git(vault, "log", "-n", "2", "--pretty=format:%s").splitlines()
        assert "mem0" in subjects[0].lower()
        assert "snapshot human edit" in subjects[1].lower()

        # Staged notes/ draft was NEVER committed
        recent_files = _git(vault, "log", "-n", "2", "--name-only", "--pretty=format:")
        assert "docs/notes/unstaged-or-staged.md" not in recent_files
    finally:
        idx.close()
        db.close()


def test_mem0_fixture_env_default_clustering_and_category_change_dedup(tmp_path: Path, monkeypatch):
    """Covers AIWIKI_MEM0_FIXTURE hook, llm_fn=None fallback clustering, category-change entity dedup, and cursor edge cases."""
    from aiwiki.mem0_source import _default_memory_provider, _normalize_memory_items

    # _normalize_memory_items handles list, {"results": ...}, {"memories": ...}, and invalid types
    assert _normalize_memory_items("invalid") == []
    assert len(_normalize_memory_items({"memories": [{"id": "1", "text": "hello"}, "skip", {"id": "", "text": "x"}]})) == 1

    # AIWIKI_MEM0_FIXTURE hook
    fixture = tmp_path / "mem0_fixture.json"
    fixture.write_text(
        json.dumps(
            {
                "results": [
                    {"id": "f1", "memory": "Decision: adopt FP8 quantization.", "updated_at": "2026-12-01"},
                    {"id": "f2", "memory": "Project vLLM engine handles serving.", "updated_at": "2026-12-01"},
                    {"id": "f3", "memory": "Bob leads the kernel team.", "updated_at": "2026-12-01"},
                    {"id": "f4", "memory": "FlashAttention tiles SRAM blocks.", "updated_at": "2026-12-01"},
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AIWIKI_MEM0_FIXTURE", str(fixture))
    loaded = _default_memory_provider()
    assert len(loaded) == 4

    vault, db, idx, sync_engine = _setup_vault(tmp_path)
    try:
        # Legacy list cursor & corrupt cursor handling
        db.set_cursor("processed_mem0_ids", '["legacy_id"]')
        syncer = Mem0SourceSyncer(
            vault_root=vault,
            state_db=db,
            search_index=idx,
            sync_engine=sync_engine,
            llm_fn=None,  # exercise _default_cluster_memories
        )
        res1 = syncer.sync_memories()
        assert res1["new_memories"] == 4
        assert len(res1["created_entities"]) == 4

        # Simulate watcher fast-track sync after mem0 writes -> 0 pending_impacts (no feedback loop!)
        sync_engine.sync()
        assert db.list_pending_impacts("pending") == []

        # Mutate f4 text from "concept" to "decision" -> MUST update existing entity via memory_ids match, NOT create duplicate!
        fixture.write_text(
            json.dumps(
                [
                    {"id": "f1", "memory": "Decision: adopt FP8 quantization.", "updated_at": "2026-12-01"},
                    {"id": "f2", "memory": "Project vLLM engine handles serving.", "updated_at": "2026-12-01"},
                    {"id": "f3", "memory": "Bob leads the kernel team.", "updated_at": "2026-12-01"},
                    {"id": "f4", "memory": "Decision: switch FlashAttention to V3.", "updated_at": "2026-12-07"},
                ]
            ),
            encoding="utf-8",
        )
        res2 = syncer.sync_memories()
        assert res2["new_memories"] == 1
        assert res2["created_entities"] == []
        assert len(res2["updated_entities"]) == 1
        assert res2["evolution_entries"] == 1

        # Alias/title resolution & invalid entity_type fallback & non-dict/empty spec skipped
        def weird_llm(task):
            return {
                "entities": [
                    "not-a-dict",
                    {"title": "", "slug": ""},
                    {
                        "slug": "different-slug",
                        "title": "Bob leads the kernel team",
                        "entity_type": "invalid_type",
                        "memory_ids": ["f5"],
                        "summary": "Updated bio for Bob.",
                    },
                ]
            }

        db.set_cursor("processed_mem0_ids", "not-valid-json")
        syncer2 = Mem0SourceSyncer(
            vault_root=vault,
            state_db=db,
            search_index=idx,
            sync_engine=sync_engine,
            memory_provider=lambda: [{"id": "f5", "memory": "Bob now leads infra.", "updated_at": "2026-12-08"}],
            llm_fn=weird_llm,
        )
        res3 = syncer2.sync_memories()
        assert len(res3["updated_entities"]) == 1

        # Test section helpers & default memory_client fallback via monkeypatch
        import sys
        import types
        from aiwiki.mem0_source import (
            _append_evolution_entry,
            _extract_section,
            _replace_or_append_section,
        )

        assert _extract_section("# T\n\n## A\nhi", "Missing") == ""
        assert "## NewSec" in _replace_or_append_section("# T\n\n## A\nhi", "NewSec", "val")
        evo_body = _append_evolution_entry("# T\n\n## A\nhi", "- 2026-12-07：entry1")
        assert "## 演进记录" in evo_body
        assert _append_evolution_entry(evo_body, "- 2026-12-07：entry1") == evo_body

        monkeypatch.delenv("AIWIKI_MEM0_FIXTURE", raising=False)

        class _FakeMem:
            def get_all(self, top_k=500, filters=None):
                return {"results": [{"id": "mc1", "memory": "From fake memory_client"}]}

        fake_mod = types.ModuleType("memory_client")
        fake_mod.build_memory = lambda: _FakeMem()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "memory_client", fake_mod)
        assert _default_memory_provider()[0]["id"] == "mc1"
    finally:
        idx.close()
        db.close()
