"""Phase 3 integration tests: semantic lint, daily mem0 scheduler, /sync-memory, /export/feishu, CLI & MCP."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from aiwiki.builder import scaffold
from aiwiki.cli import app
from aiwiki.daemon import DaemonServer, DaemonService, daemon_request
from aiwiki.ingest_tools import run_lint
from aiwiki.mcp_server import wiki_export_feishu, wiki_lint, wiki_sync_memory
from aiwiki.mem0_source import Mem0SourceSyncer
from aiwiki.search_index import WikiSearchIndex
from aiwiki.state_db import StateDB
from aiwiki.sync_engine import SyncEngine
from fakes import MockDaemonService

runner = CliRunner()


def _wait_until(predicate, timeout: float = 4.0, step: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def _fake_embed(text: str) -> list[float]:
    vec = [0.0] * 16
    for idx, ch in enumerate(text.lower()):
        vec[(ord(ch) + idx) % 16] += 1.0
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


# ---------------------------------------------------------------------------
# 1. Semantic lint (stale pages + cross-page contradictions)
# ---------------------------------------------------------------------------


def test_run_lint_semantic_detects_stale_pages_and_contradictions(tmp_path: Path) -> None:
    vault = tmp_path / "vault_sem"
    (vault / "docs" / "wiki" / "topics").mkdir(parents=True)
    (vault / "docs" / "sources").mkdir(parents=True)

    # Upstream source updated more recently than wiki page
    (vault / "docs" / "sources" / "paper-a.md").write_text(
        "---\ntitle: Paper A\nzone: sources\nkind: paper\nstatus: active\nupdated_at: 2026-12-05\n---\n\n"
        "# Paper A\n\nLatest benchmark achieves 90% MFU.\n",
        encoding="utf-8",
    )
    (vault / "docs" / "wiki" / "topics" / "topic-a.md").write_text(
        "---\ntitle: Topic A\nzone: wiki\nkind: topic\ntags: [attention]\nstatus: active\nupdated_at: 2026-11-01\n---\n\n"
        "# Topic A\n\nSee [Paper A](../../sources/paper-a.md) and [Topic B](topic-b.md).\n\n"
        "Pre-Norm always diverges on deep transformers.\n",
        encoding="utf-8",
    )
    (vault / "docs" / "wiki" / "topics" / "topic-b.md").write_text(
        "---\ntitle: Topic B\nzone: wiki\nkind: topic\ntags: [attention]\nstatus: active\nupdated_at: 2026-12-06\n---\n\n"
        "# Topic B\n\nPre-Norm stabilizes training on deep transformers.\n",
        encoding="utf-8",
    )

    # Deterministic lint alone should not include semantic key
    det = run_lint(vault, semantic=False)
    assert "semantic" not in det
    assert det["ok"] is True

    # Semantic lint with injectable llm_fn
    def fake_contradiction_llm(ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "contradiction": True,
            "claim_a": "Pre-Norm always diverges",
            "claim_b": "Pre-Norm stabilizes training",
            "reason": "Direct factual contradiction on Pre-Norm stability",
        }

    sem = run_lint(vault, semantic=True, llm_fn=fake_contradiction_llm)
    assert "semantic" in sem
    stale = sem["semantic"]["stale_pages"]
    assert len(stale) == 1
    assert stale[0]["wiki_path"] == "wiki/topics/topic-a.md"
    assert stale[0]["upstream_path"] == "sources/paper-a.md"
    assert stale[0]["wiki_updated_at"] == "2026-11-01"
    assert stale[0]["upstream_updated_at"] == "2026-12-05"

    contras = sem["semantic"]["contradictions"]
    assert len(contras) == 1
    assert contras[0]["page_a"] == "wiki/topics/topic-a.md"
    assert contras[0]["page_b"] == "wiki/topics/topic-b.md"
    assert "Pre-Norm" in contras[0]["reason"]
    assert sem["summary"]["stale_pages"] == 1
    assert sem["summary"]["contradictions"] == 1


# ---------------------------------------------------------------------------
# 2. Daily mem0 sync scheduler in VaultWatcher & /health last_mem0_sync_at
# ---------------------------------------------------------------------------


def test_daily_mem0_scheduler_fires_and_updates_health(tmp_path: Path) -> None:
    vault = tmp_path / "vault_mem0_sched"
    (vault / "docs" / "notes").mkdir(parents=True)
    (vault / ".aiwiki").mkdir(parents=True)
    (vault / ".aiwiki" / "config.yaml").write_text(
        "fast_debounce_seconds: 60.0\nslow_interval_seconds: 0\nmem0_sync_interval_seconds: 0.2\n",
        encoding="utf-8",
    )

    class Mem0TrackingService(MockDaemonService):
        def __init__(self, vr: Path) -> None:
            super().__init__(vr)
            self.mem0_calls = 0

        def sync_memory(self, dry_run: bool = False) -> dict[str, Any]:
            self.mem0_calls += 1
            return super().sync_memory(dry_run=dry_run)

    holder: dict[str, Mem0TrackingService] = {}

    def factory(vr: Path) -> Mem0TrackingService:
        svc = Mem0TrackingService(vr)
        holder["svc"] = svc
        return svc

    srv = DaemonServer(vault, service_factory=factory)
    srv.start()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        assert _wait_until(lambda: holder["svc"].mem0_calls >= 1, timeout=3.0)
        health = daemon_request(vault, "GET", "/health", auto_start=False)
        assert health["last_mem0_sync_at"] is not None
    finally:
        srv.shutdown()
        t.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 3. End-to-end Phase 3 Daemon + CLI + MCP (sync-memory, export feishu, lint --semantic)
# ---------------------------------------------------------------------------


def test_phase3_cli_and_mcp_end_to_end(tmp_path: Path) -> None:
    """Full Phase 3 wiring: Mem0SourceSyncer + FeishuExporter + lint --semantic via CLI & MCP."""
    from aiwiki.feishu_export import FeishuExporter

    vault = tmp_path / "e2e_phase3"
    scaffold(vault)

    # Seed a wiki page + newer upstream source so lint --semantic detects staleness
    (vault / "docs" / "sources" / "upstream.md").write_text(
        "---\ntitle: Upstream Spec\nzone: sources\nkind: web\nstatus: active\nupdated_at: 2026-12-07\n---\n\n"
        "# Upstream Spec\n\nUpdated architecture spec.\n",
        encoding="utf-8",
    )
    (vault / "docs" / "wiki" / "topics" / "vllm.md").write_text(
        "---\ntitle: vLLM Serving\nzone: wiki\nkind: topic\nstatus: active\nupdated_at: 2026-11-01\n---\n\n"
        "# vLLM Serving\n\nSee [Upstream Spec](../../sources/upstream.md).\n\nPagedAttention engine.\n",
        encoding="utf-8",
    )

    memories = [
        {"id": "mem_1", "memory": "Project AIWiki uses Obsidian Markdown as single source of truth.", "updated_at": "2026-12-07"},
    ]

    def fake_mem0_llm(ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "entities": [
                {
                    "slug": "aiwiki-project",
                    "title": "AIWiki Project",
                    "entity_type": "project",
                    "aliases": ["AIWiki"],
                    "summary": "Local-first Agent-Native knowledge base using Obsidian Markdown as SOT.",
                    "memory_ids": ["mem_1"],
                }
            ]
        }

    lark_calls: list[list[str]] = []

    def fake_lark_runner(args: list[str]) -> dict[str, Any]:
        lark_calls.append(list(args))
        if "+create" in args:
            return {"doc_token": "doxcn_p3_test", "url": "https://feishu.cn/docx/doxcn_p3_test"}
        if "+update" in args:
            return {"doc_token": "doxcn_p3_test", "url": "https://feishu.cn/docx/doxcn_p3_test"}
        return {"ok": True}

    def factory(vr: Path) -> DaemonService:
        svc = DaemonService(vr)
        svc._state_db = StateDB(vr / ".aiwiki" / "state.db")
        svc._search_index = WikiSearchIndex(
            qdrant_path=vr / ".aiwiki" / "qdrant",
            embed_fn=_fake_embed,
            embed_batch_fn=lambda texts: [_fake_embed(t) for t in texts],
        )
        svc._sync_engine = SyncEngine(
            vault_root=vr,
            state_db=svc._state_db,
            search_index=svc._search_index,
        )
        svc._mem0_syncer = Mem0SourceSyncer(
            vault_root=vr,
            state_db=svc._state_db,
            search_index=svc._search_index,
            sync_engine=svc._sync_engine,
            memory_provider=lambda: list(memories),
            llm_fn=fake_mem0_llm,
        )
        svc._feishu_exporter = FeishuExporter(
            vault_root=vr,
            state_db=svc._state_db,
            search_index=svc._search_index,
            lark_runner=fake_lark_runner,
            llm_fn=lambda ctx: f"# {ctx.get('topic', 'Topic')}\n\nSynthesized export.\n",
        )
        return svc

    srv = DaemonServer(
        vault,
        service_factory=factory,
        fast_debounce_seconds=60.0,
        slow_interval_seconds=0.0,
        mem0_sync_interval_seconds=0.0,
    )
    srv.start()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Initial fast-track sync
        daemon_request(vault, "POST", "/sync", {"full": True}, auto_start=False)

        # 1. CLI `aiwiki sync-memory --dry-run --json` then real apply via CLI & MCP
        r_m_dry = runner.invoke(app, ["sync-memory", "--dry-run", "--json", "-o", str(vault)])
        assert r_m_dry.exit_code == 0, r_m_dry.output
        assert json.loads(r_m_dry.output)["dry_run"] is True

        r_m = runner.invoke(app, ["sync-memory", "--json", "-o", str(vault)])
        assert r_m.exit_code == 0, r_m.output
        m_data = json.loads(r_m.output)
        assert m_data["new_memories"] == 1
        assert len(m_data["created_entities"]) == 1

        # Second call via MCP should be idempotent (0 new memories)
        mcp_m = wiki_sync_memory(dry_run=False, vault_root=str(vault))
        assert mcp_m["new_memories"] == 0

        health = daemon_request(vault, "GET", "/health", auto_start=False)
        assert health["last_mem0_sync_at"] is not None

        # 2. CLI `aiwiki export feishu --file ... --dry-run --json`, then real create, then MCP update
        r_ef_dry = runner.invoke(
            app,
            ["export", "feishu", "--file", "docs/wiki/topics/vllm.md", "--dry-run", "--json", "-o", str(vault)],
        )
        assert r_ef_dry.exit_code == 0, r_ef_dry.output
        assert json.loads(r_ef_dry.output)["dry_run"] is True
        assert len(lark_calls) == 0

        r_ef = runner.invoke(
            app,
            ["export", "feishu", "--file", "docs/wiki/topics/vllm.md", "--json", "-o", str(vault)],
        )
        assert r_ef.exit_code == 0, r_ef.output
        ef_data = json.loads(r_ef.output)
        assert ef_data["action"] == "create"
        assert ef_data["doc_token"] == "doxcn_p3_test"

        # Second export via MCP updates in-place (feishu_doc_token bound in frontmatter)
        mcp_ef = wiki_export_feishu(file_path="docs/wiki/topics/vllm.md", vault_root=str(vault))
        assert mcp_ef["action"] == "update"
        assert mcp_ef["doc_token"] == "doxcn_p3_test"

        # Topic export via CLI --json
        r_et = runner.invoke(
            app,
            ["export", "feishu", "--topic", "vLLM Serving", "--top-k", "3", "--json", "-o", str(vault)],
        )
        assert r_et.exit_code == 0, r_et.output
        et_data = json.loads(r_et.output)
        assert et_data["mode"] == "topic"
        assert et_data["action"] == "create"

        # 3. `aiwiki lint --semantic --json` and non-JSON + `wiki_lint(semantic=True)`
        r_lint_json = runner.invoke(app, ["lint", "--semantic", "--json", "-o", str(vault)])
        assert r_lint_json.exit_code == 0, r_lint_json.output
        lint_data = json.loads(r_lint_json.output)
        assert "semantic" in lint_data
        assert len(lint_data["semantic"]["stale_pages"]) >= 1

        r_lint_human = runner.invoke(app, ["lint", "--semantic", "-o", str(vault)])
        assert r_lint_human.exit_code == 0, r_lint_human.output
        assert "stale_pages=" in r_lint_human.output

        mcp_lint = wiki_lint(semantic=True, vault_root=str(vault))
        assert "semantic" in mcp_lint
    finally:
        srv.shutdown()
        t.join(timeout=5.0)
