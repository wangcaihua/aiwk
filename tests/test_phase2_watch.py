"""Tests for Phase 2: VaultWatcher debounce, slow-track scheduler, /fuse, CLI & MCP."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from aiwiki.cli import app
from aiwiki.daemon import DaemonServer, VaultWatcher, daemon_request, daemon_status
from aiwiki.mcp_server import wiki_fuse
from fakes import MockDaemonService

runner = CliRunner()


def _wait_until(predicate, timeout: float = 4.0, step: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def test_watchdog_burst_of_five_edits_coalesces_to_single_sync(tmp_path: Path) -> None:
    """A rapid burst of 5 .md edits must coalesce into a single debounced fast-track sync."""
    vault = tmp_path / "vault"
    notes_dir = vault / "docs" / "notes"
    obs_dir = vault / "docs" / ".obsidian"
    att_dir = vault / "docs" / "attachments"
    notes_dir.mkdir(parents=True)
    obs_dir.mkdir(parents=True)
    att_dir.mkdir(parents=True)

    sync_calls: list[float] = []
    lock = threading.Lock()

    def on_sync() -> None:
        with lock:
            sync_calls.append(time.monotonic())

    watcher = VaultWatcher(
        vault_root=vault,
        on_fast_sync=on_sync,
        on_slow_fuse=lambda: None,
        fast_debounce_seconds=0.35,
        slow_interval_seconds=0.0,
        use_watchdog=True,
    )
    watcher.start()
    try:
        assert watcher.active is True
        assert watcher.backend == "watchdog"

        # Give FSEvents observer a brief moment to attach
        time.sleep(0.15)

        # Ignored paths must NOT trigger sync
        (obs_dir / "workspace.md").write_text("ignored", encoding="utf-8")
        (att_dir / "fig.md").write_text("ignored", encoding="utf-8")
        (notes_dir / "binary.png").write_bytes(b"not-markdown")
        time.sleep(0.5)
        assert len(sync_calls) == 0

        # Rapid burst of 5 edits within debounce window -> exactly 1 coalesced sync
        target = notes_dir / "burst.md"
        for i in range(5):
            target.write_text(f"# Burst {i}\n\nEdit number {i}.\n", encoding="utf-8")
            time.sleep(0.03)

        assert _wait_until(lambda: len(sync_calls) >= 1, timeout=3.0)
        # Wait another debounce window to verify no extra duplicate firings
        time.sleep(0.5)
        assert len(sync_calls) == 1, f"Expected 1 coalesced sync call, got {len(sync_calls)}"
    finally:
        watcher.stop()
        assert watcher.active is False


def test_polling_fallback_watcher_coalesces_edits(tmp_path: Path) -> None:
    """When watchdog is disabled/unavailable, polling fallback still detects & debounces edits."""
    vault = tmp_path / "vault_poll"
    notes_dir = vault / "docs" / "notes"
    notes_dir.mkdir(parents=True)

    sync_calls: list[int] = []
    watcher = VaultWatcher(
        vault_root=vault,
        on_fast_sync=lambda: sync_calls.append(1),
        on_slow_fuse=lambda: None,
        fast_debounce_seconds=0.2,
        slow_interval_seconds=0.0,
        use_watchdog=False,
        poll_interval=0.1,
    )
    watcher.start()
    try:
        assert watcher.active is True
        assert watcher.backend == "polling"

        (notes_dir / "note1.md").write_text("# Note 1\n", encoding="utf-8")
        assert _wait_until(lambda: len(sync_calls) >= 1, timeout=3.0)
        assert len(sync_calls) == 1
    finally:
        watcher.stop()


def test_slow_track_scheduler_and_health_reporting(tmp_path: Path) -> None:
    """Slow-track scheduler fires when pending_impacts > 0 and /health reports full watcher state."""
    vault = tmp_path / "vault_sched"
    (vault / "docs" / "notes").mkdir(parents=True)

    # Write .aiwiki/config.yaml to verify config loading as well
    (vault / ".aiwiki").mkdir(parents=True)
    (vault / ".aiwiki" / "config.yaml").write_text(
        "fast_debounce_seconds: 0.2\nslow_interval_seconds: 0.25\n",
        encoding="utf-8",
    )

    class TrackingService(MockDaemonService):
        def __init__(self, vr: Path) -> None:
            super().__init__(vr)
            self.pending = 2
            self.fuse_calls: list[tuple[bool, bool]] = []

        def pending_impacts_count(self) -> int:
            return self.pending

        def fuse(self, dry_run: bool = False, explain: bool = False) -> dict[str, Any]:
            self.fuse_calls.append((dry_run, explain))
            processed = self.pending
            if not dry_run:
                self.pending = 0
            return {
                "dry_run": dry_run,
                "explain": explain,
                "processed": processed,
                "updated_pages": ["wiki/topics/example.md"] if processed else [],
                "created_pages": [],
                "notes_warnings": [],
                "actions": [
                    {
                        "source_path": "notes/test.md",
                        "action": "update",
                        "target_path": "wiki/topics/example.md",
                        "reason": "matched topic",
                    }
                ]
                if explain
                else [],
            }

    holder: dict[str, TrackingService] = {}

    def factory(vr: Path) -> TrackingService:
        svc = TrackingService(vr)
        holder["svc"] = svc
        return svc

    srv = DaemonServer(vault, service_factory=factory)
    srv.start()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Scheduler should pick up pending=2 and run fuse() automatically
        assert _wait_until(lambda: len(holder["svc"].fuse_calls) >= 1, timeout=3.0)
        assert holder["svc"].pending == 0

        # Check enriched /health & daemon_status
        health = daemon_request(vault, "GET", "/health", auto_start=False)
        assert health["status"] == "ok"
        assert health["watcher_active"] is True
        assert health["watcher_backend"] in ("watchdog", "polling")
        assert health["pending_impacts"] == 0
        assert health["last_slow_fuse_at"] is not None

        status = daemon_status(vault)
        assert status["running"] is True
        assert status["watcher_active"] is True
        assert status["watcher_backend"] == health["watcher_backend"]
        assert status["pending_impacts"] == 0

        # CLI daemon status shows watcher and pending_impacts
        r_status = runner.invoke(app, ["daemon", "status", "-o", str(vault)])
        assert r_status.exit_code == 0, r_status.output
        assert "watcher=" in r_status.output
        assert "pending_impacts=0" in r_status.output

        # CLI `aiwiki fuse --dry-run --json` and non-JSON `--explain`
        holder["svc"].pending = 1
        r_fuse_json = runner.invoke(app, ["fuse", "--dry-run", "--explain", "--json", "-o", str(vault)])
        assert r_fuse_json.exit_code == 0, r_fuse_json.output
        fuse_data = json.loads(r_fuse_json.output)
        assert fuse_data["dry_run"] is True
        assert fuse_data["processed"] == 1

        r_fuse_human = runner.invoke(app, ["fuse", "--dry-run", "--explain", "-o", str(vault)])
        assert r_fuse_human.exit_code == 0, r_fuse_human.output
        assert "DRY-RUN" in r_fuse_human.output
        assert "processed=1" in r_fuse_human.output

        # Thin MCP `wiki_fuse` tool
        mcp_res = wiki_fuse(dry_run=True, explain=True, vault_root=str(vault))
        assert mcp_res["dry_run"] is True
        assert mcp_res["processed"] == 1
    finally:
        srv.shutdown()
        t.join(timeout=3.0)


def test_real_slow_track_end_to_end_via_daemon_cli_and_mcp(tmp_path: Path) -> None:
    """End-to-end Phase 2 flow: note -> sync -> pending_impacts in /health -> fuse CLI/MCP -> wiki topic."""
    from aiwiki.builder import scaffold
    from aiwiki.daemon import DaemonService
    from aiwiki.search_index import WikiSearchIndex
    from aiwiki.slow_track import SlowTrackEngine
    from aiwiki.state_db import StateDB
    from aiwiki.sync_engine import SyncEngine

    vault = tmp_path / "e2e_phase2"
    scaffold(vault)

    def fake_embed(text: str) -> list[float]:
        vec = [0.0] * 16
        for idx, ch in enumerate(text.lower()):
            vec[(ord(ch) + idx) % 16] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def fake_llm(ctx: dict[str, Any]) -> str:
        title = ctx.get("title") or "Ring Attention"
        return f"# {title}\n\n## Overview\n\nSynthesized from notes about {title}.\n"

    def factory(vr: Path) -> DaemonService:
        svc = DaemonService(vr)
        svc._state_db = StateDB(vr / ".aiwiki" / "state.db")
        svc._search_index = WikiSearchIndex(
            qdrant_path=vr / ".aiwiki" / "qdrant",
            embed_fn=fake_embed,
            embed_batch_fn=lambda texts: [fake_embed(t) for t in texts],
        )
        svc._sync_engine = SyncEngine(
            vault_root=vr,
            state_db=svc._state_db,
            search_index=svc._search_index,
        )
        svc._slow_track = SlowTrackEngine(
            vault_root=vr,
            state_db=svc._state_db,
            search_index=svc._search_index,
            sync_engine=svc._sync_engine,
            llm_fn=fake_llm,
            relevance_threshold=0.95,  # Force new topic creation
        )
        return svc

    srv = DaemonServer(
        vault,
        service_factory=factory,
        fast_debounce_seconds=60.0,
        slow_interval_seconds=0.0,
    )
    srv.start()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Write a new note and run fast-track sync
        (vault / "docs" / "notes" / "ring-attention.md").write_text(
            "---\ntitle: Ring Attention\nzone: notes\nstatus: active\n---\n\n"
            "# Ring Attention\n\n## Idea\n\nBlockwise attention distributed across devices in a ring.\n",
            encoding="utf-8",
        )
        sync_res = daemon_request(vault, "POST", "/sync", {"full": False, "dry_run": False}, auto_start=False)
        assert len(sync_res["created"]) >= 1

        health_before = daemon_request(vault, "GET", "/health", auto_start=False)
        assert health_before["pending_impacts"] >= 1

        # CLI `aiwiki fuse --dry-run --explain --json` and human output
        r_dry_json = runner.invoke(app, ["fuse", "--dry-run", "--explain", "--json", "-o", str(vault)])
        assert r_dry_json.exit_code == 0, r_dry_json.output
        dry_data = json.loads(r_dry_json.output)
        assert dry_data["dry_run"] is True
        assert dry_data["pending_count"] >= 1

        r_dry_human = runner.invoke(app, ["fuse", "--dry-run", "--explain", "-o", str(vault)])
        assert r_dry_human.exit_code == 0, r_dry_human.output
        assert "DRY-RUN" in r_dry_human.output

        # Real apply via thin MCP `wiki_fuse`
        apply_res = wiki_fuse(dry_run=False, explain=True, vault_root=str(vault))
        assert apply_res["dry_run"] is False
        assert len(apply_res["created_topics"]) == 1

        health_after = daemon_request(vault, "GET", "/health", auto_start=False)
        assert health_after["pending_impacts"] == 0
        assert health_after["last_slow_fuse_at"] is not None
    finally:
        srv.shutdown()
        t.join(timeout=5.0)


def test_watcher_edge_cases_and_watchdog_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover load_daemon_intervals bad config, ignored/exports paths, watchdog failure fallback, callback errors."""
    from aiwiki.daemon.watcher import is_watched_markdown_path, load_daemon_intervals

    vault = tmp_path / "watcher_edges"
    docs = vault / "docs"
    docs.mkdir(parents=True)
    (vault / ".aiwiki").mkdir(parents=True)
    (vault / ".aiwiki" / "config.yaml").write_text(
        "fast_debounce_seconds: not-a-number\nslow_interval_seconds: 120\n",
        encoding="utf-8",
    )
    intervals = load_daemon_intervals(vault)
    assert intervals["fast_debounce_seconds"] == 20.0
    assert intervals["slow_interval_seconds"] == 120.0

    # Path filter edge cases including exports/ and hidden files
    assert is_watched_markdown_path(docs, "") is False
    assert is_watched_markdown_path(docs, str(tmp_path / "outside.md")) is False
    assert is_watched_markdown_path(docs, str(docs / "exports" / "demo.md")) is False
    assert is_watched_markdown_path(docs, str(docs / ".hidden.md")) is False
    assert is_watched_markdown_path(docs, str(docs / "notes" / "ok.md")) is True

    # Force watchdog Observer.start() to raise -> falls back cleanly to polling
    import watchdog.observers

    class BrokenObserver:
        daemon = True

        def schedule(self, *a, **kw):
            pass

        def start(self):
            raise RuntimeError("fsevents unavailable")

    monkeypatch.setattr(watchdog.observers, "Observer", BrokenObserver)

    errors_seen: list[str] = []

    def bad_fast():
        errors_seen.append("fast")
        raise RuntimeError("fast fail")

    def bad_slow():
        errors_seen.append("slow")
        raise RuntimeError("slow fail")

    def bad_mem0():
        errors_seen.append("mem0")
        raise RuntimeError("mem0 fail")

    w = VaultWatcher(
        vault_root=vault,
        on_fast_sync=bad_fast,
        on_slow_fuse=bad_slow,
        fast_debounce_seconds=0.05,
        slow_interval_seconds=0.1,
        on_mem0_sync=bad_mem0,
        mem0_sync_interval_seconds=0.1,
        use_watchdog=True,
        poll_interval=0.1,
    )
    w.start()
    w.start()  # idempotent
    try:
        assert w.backend == "polling"
        (docs / "a.md").write_text("# A\n", encoding="utf-8")
        assert _wait_until(lambda: {"fast", "slow", "mem0"}.issubset(set(errors_seen)), timeout=3.0)
        # Stale generation check does not fire
        w._fire_fast_sync(expected_gen=-1)
    finally:
        w.stop()
        assert w.active is False
