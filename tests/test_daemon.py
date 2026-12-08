"""Tests for aiwiki.daemon: idempotency, SIGKILL stale socket recovery, concurrent IPC."""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from aiwiki.daemon import (
    DaemonError,
    DaemonServer,
    daemon_logs,
    daemon_request,
    daemon_restart,
    daemon_status,
    daemon_stop,
    ensure_daemon,
)
from fakes import MockDaemonService

_MOCK_FACTORY_SPEC = f"{Path(__file__).resolve().parent / 'fakes.py'}:MockDaemonService"


def _worker_ensure(vault_str: str) -> int:
    os.environ["AIWIKI_DAEMON_SERVICE_FACTORY"] = _MOCK_FACTORY_SPEC
    health = ensure_daemon(Path(vault_str), timeout=10.0)
    return int(health["pid"])


def _wait_pid_dead(pid: int, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)


@pytest.fixture
def mock_vault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    vault = tmp_path / "vault"
    (vault / "docs").mkdir(parents=True)
    monkeypatch.setenv("AIWIKI_DAEMON_SERVICE_FACTORY", _MOCK_FACTORY_SPEC)
    yield vault
    # Always stop daemon after test
    try:
        daemon_stop(vault, timeout=3.0)
    except Exception:
        pass


def test_five_process_concurrent_ensure_daemon_starts_exactly_one_pid(mock_vault: Path) -> None:
    """5 processes concurrently calling ensure_daemon must spawn exactly 1 daemon PID."""
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=5) as pool:
        pids = pool.map(_worker_ensure, [str(mock_vault)] * 5)

    assert len(pids) == 5
    unique_pids = set(pids)
    assert len(unique_pids) == 1, f"Expected exactly 1 daemon PID, got {pids}"

    status = daemon_status(mock_vault)
    assert status["running"] is True
    assert status["pid"] == pids[0]
    assert (mock_vault / ".aiwiki" / "daemon.pid").exists()
    assert (mock_vault / ".aiwiki" / "daemon.lock").exists()
    assert (mock_vault / ".aiwiki" / "daemon.log").exists()


def test_sigkill_stale_socket_recovery(mock_vault: Path) -> None:
    """After SIGKILL leaves a stale socket behind, ensure_daemon cleans up and recovers."""
    health1 = ensure_daemon(mock_vault, timeout=10.0)
    pid1 = int(health1["pid"])

    # Simulate abrupt crash (SIGKILL cannot be caught, leaving stale sock & pid)
    os.kill(pid1, signal.SIGKILL)
    _wait_pid_dead(pid1)

    status_dead = daemon_status(mock_vault)
    assert status_dead["running"] is False
    assert status_dead["stale_pid"] == pid1

    # Recovery must be seamless and yield a new PID
    health2 = ensure_daemon(mock_vault, timeout=10.0)
    pid2 = int(health2["pid"])
    assert pid2 != pid1
    assert health2["status"] == "ok"

    status_recovered = daemon_status(mock_vault)
    assert status_recovered["running"] is True
    assert status_recovered["pid"] == pid2


def test_concurrent_unix_socket_requests(mock_vault: Path) -> None:
    """Concurrent write/search/sync requests over Unix socket succeed cleanly."""
    ensure_daemon(mock_vault, timeout=10.0)

    def do_write(i: int) -> dict[str, Any]:
        return daemon_request(
            mock_vault,
            "POST",
            "/write",
            {
                "zone": "wiki",
                "slug": f"doc-{i}",
                "content": f"# Doc {i}\n\nFlashAttention kernel notes #{i}.",
                "frontmatter": {"title": f"Doc {i}"},
            },
        )

    def do_search(i: int) -> dict[str, Any]:
        return daemon_request(
            mock_vault,
            "POST",
            "/search",
            {"query": "FlashAttention", "mode": "hybrid", "scope": "all", "top_k": 5},
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        write_futs = [ex.submit(do_write, i) for i in range(10)]
        search_futs = [ex.submit(do_search, i) for i in range(10)]
        write_results = [f.result() for f in write_futs]
        search_results = [f.result() for f in search_futs]

    assert all(r["written"] is True for r in write_results)
    assert all("hits" in r for r in search_results)

    # Final search should find written documents
    final_search = daemon_request(
        mock_vault,
        "POST",
        "/search",
        {"query": "FlashAttention", "scope": "wiki", "top_k": 5},
    )
    assert len(final_search["hits"]) == 5


def test_daemon_stop_restart_logs_and_no_auto_start(mock_vault: Path) -> None:
    """Lifecycle helpers (stop, restart, logs) and auto_start=False work as expected."""
    # When stopped, auto_start=False must raise DaemonError
    with pytest.raises(DaemonError):
        daemon_request(mock_vault, "POST", "/sync", {}, auto_start=False)

    h1 = ensure_daemon(mock_vault, timeout=10.0)
    pid1 = h1["pid"]

    logs = daemon_logs(mock_vault, lines=20)
    assert "Daemon started" in logs

    restart_res = daemon_restart(mock_vault, timeout=10.0)
    pid2 = restart_res["current"]["pid"]
    assert pid2 != pid1

    stop_res = daemon_stop(mock_vault, timeout=5.0)
    assert stop_res["stopped"] is True
    assert daemon_status(mock_vault)["running"] is False


def test_injectable_service_factory_in_process(tmp_path: Path) -> None:
    """DaemonServer accepts an injectable service_factory for isolated unit testing."""
    vault = tmp_path / "inproc"
    (vault / "docs").mkdir(parents=True)

    calls: list[str] = []

    class CustomService(MockDaemonService):
        def sync(self, full: bool = False, dry_run: bool = False, explain: bool = False) -> dict[str, Any]:
            calls.append(f"sync:{full}:{dry_run}:{explain}")
            return {"status": "custom_ok", "full": full, "dry_run": dry_run, "explain": explain}

    srv = DaemonServer(vault, service_factory=CustomService)
    srv.start()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        res = daemon_request(
            vault,
            "POST",
            "/sync",
            {"full": True, "dry_run": True, "explain": True},
            auto_start=False,
        )
        assert res["status"] == "custom_ok"
        assert calls == ["sync:True:True:True"]
    finally:
        srv.shutdown()
        t.join(timeout=3.0)


def test_health_does_not_block_during_long_write_lock(tmp_path: Path) -> None:
    """Auditor #1 regression: GET /health must respond fast even while _write_lock is held."""
    from aiwiki.daemon.service import DaemonService

    vault = tmp_path / "vault_nonblock"
    (vault / "docs").mkdir(parents=True)

    started_sync = threading.Event()

    class SlowSyncService(DaemonService):
        def sync(self, full: bool = False, dry_run: bool = False, explain: bool = False) -> dict[str, Any]:
            with self._write_lock:
                started_sync.set()
                time.sleep(0.5)
                return {"status": "ok"}

    srv = DaemonServer(vault, service_factory=SlowSyncService, enable_watcher=False)
    srv.start()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        sync_thread = threading.Thread(
            target=lambda: daemon_request(vault, "POST", "/sync", {}, auto_start=False),
            daemon=True,
        )
        sync_thread.start()
        assert started_sync.wait(timeout=2.0)

        t0 = time.monotonic()
        health = daemon_request(vault, "GET", "/health", auto_start=False, timeout=0.3)
        elapsed = time.monotonic() - t0
        assert health["status"] == "ok"
        assert elapsed < 0.25, f"/health blocked for {elapsed:.3f}s while _write_lock was held"
        sync_thread.join(timeout=3.0)
    finally:
        srv.shutdown()
        t.join(timeout=3.0)


def test_search_does_not_block_while_write_lock_is_held(tmp_path: Path) -> None:
    """DaemonService.search() must complete immediately while another thread holds _write_lock."""
    from aiwiki.daemon.service import DaemonService

    vault = tmp_path / "vault_search_nonblock"
    (vault / "docs").mkdir(parents=True)

    class StubSearchIndex:
        def search(
            self,
            query: str,
            *,
            mode: str = "hybrid",
            scope: str = "all",
            top_k: int = 5,
            threshold: float = 0.35,
            explain: bool = False,
        ) -> list[dict[str, Any]]:
            return [{"score": 0.99, "payload": {"doc_path": "wiki/topics/fast.md", "title": query}}]

        def close(self) -> None:
            pass

    svc = DaemonService(vault)
    svc._search_index = StubSearchIndex()

    lock_acquired = threading.Event()
    release_lock = threading.Event()

    def hold_write_lock() -> None:
        with svc._write_lock:
            lock_acquired.set()
            release_lock.wait(timeout=5.0)

    holder = threading.Thread(target=hold_write_lock, daemon=True)
    holder.start()
    assert lock_acquired.wait(timeout=2.0)
    try:
        t0 = time.monotonic()
        res = svc.search("FlashAttention", mode="hybrid", scope="wiki", top_k=3)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.2, f"service.search() blocked for {elapsed:.3f}s while _write_lock was held"
        assert res["hits"][0]["payload"]["doc_path"] == "wiki/topics/fast.md"
    finally:
        release_lock.set()
        holder.join(timeout=2.0)
        svc.close()


def test_daemon_http_error_paths_and_logger_isolation(tmp_path: Path) -> None:
    """Cover 404/400/500 HTTP paths, logger basename isolation, and idempotent cleanup/close."""
    vault_a = tmp_path / "a" / "vault"
    vault_b = tmp_path / "b" / "vault"
    (vault_a / "docs").mkdir(parents=True)
    (vault_b / "docs").mkdir(parents=True)

    class ErrorService(MockDaemonService):
        def sync(self, full: bool = False, dry_run: bool = False, explain: bool = False) -> dict[str, Any]:
            if full:
                raise RuntimeError("boom-500")
            raise ValueError("bad-400")

    srv_a = DaemonServer(vault_a, service_factory=ErrorService, enable_watcher=False)
    srv_b = DaemonServer(vault_b, service_factory=MockDaemonService, enable_watcher=False)
    assert srv_a.logger.name != srv_b.logger.name

    srv_a.start()
    t = threading.Thread(target=srv_a.serve_forever, daemon=True)
    t.start()
    try:
        # GET 404
        with pytest.raises(DaemonError) as e_get:
            daemon_request(vault_a, "GET", "/unknown", auto_start=False)
        assert e_get.value.status == 404

        # POST 404
        with pytest.raises(DaemonError) as e_post:
            daemon_request(vault_a, "POST", "/unknown", {}, auto_start=False)
        assert e_post.value.status == 404

        # Client error -> 400
        with pytest.raises(DaemonError) as e_400:
            daemon_request(vault_a, "POST", "/sync", {"full": False}, auto_start=False)
        assert e_400.value.status == 400

        # Internal error -> 500
        with pytest.raises(DaemonError) as e_500:
            daemon_request(vault_a, "POST", "/sync", {"full": True}, auto_start=False)
        assert e_500.value.status == 500

        # Non-dict JSON body -> 400
        from aiwiki.daemon.client import _raw_unix_request

        st_arr, data_arr = _raw_unix_request(vault_a, "POST", "/sync", payload=[1, 2])  # type: ignore[arg-type]
        assert st_arr == 400
        assert "object" in data_arr["error"]
    finally:
        srv_a.shutdown()
        t.join(timeout=3.0)
        srv_a.cleanup()  # Idempotent second cleanup
        srv_b.cleanup()
        assert srv_a.logger.handlers == []
        assert srv_a.service.closed is True


def test_daemon_client_and_server_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover spawn failure log tail, timeout child termination, version mismatch, service factory & __main__."""
    from aiwiki.daemon import client as dclient
    from aiwiki.daemon import server as dserver
    from aiwiki.daemon.service import DaemonService, normalize_doc_rel_path

    vault = tmp_path / "edge_vault"
    (vault / "docs").mkdir(parents=True)

    # daemon_logs when missing & lines=0
    assert daemon_logs(vault) == ""
    (vault / ".aiwiki").mkdir(parents=True, exist_ok=True)
    (vault / ".aiwiki" / "daemon.log").write_text("line1\nline2\n", encoding="utf-8")
    assert daemon_logs(vault, lines=0) == ""
    assert daemon_logs(vault, lines=1) == "line2"

    # daemon_stop when not running
    stop_idle = daemon_stop(vault)
    assert stop_idle["stopped"] is False
    assert stop_idle["reason"] == "not_running"

    # effective_sock_path short path branch
    short_vault = Path("/tmp/av")
    bp, lp = dclient.effective_sock_path(short_vault)
    assert lp is None
    assert str(bp).endswith(".aiwiki/daemon.sock")

    # _load_service_factory valid/invalid cases
    with pytest.raises(ValueError, match="Invalid service factory"):
        dserver._load_service_factory("no_colon")
    with pytest.raises(ValueError, match="not callable"):
        dserver._load_service_factory("aiwiki:__version__")
    fn = dserver._load_service_factory("aiwiki.daemon.service:DaemonService")
    assert fn is DaemonService

    # Premature exit surfaces daemon.log tail
    monkeypatch.setenv("AIWIKI_DAEMON_SERVICE_FACTORY", "bad_spec_no_colon")
    with pytest.raises(DaemonError) as e_prem:
        ensure_daemon(vault, timeout=5.0)
    assert e_prem.value.status == 500
    assert "daemon.log tail" in str(e_prem.value)

    # Startup timeout terminates spawned child (Auditor #2)
    class FakeProc:
        def __init__(self) -> None:
            self.terminated = False
            self.returncode = None

        def poll(self):
            return None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float = 1.0) -> int:
            return 0

    fake_proc = FakeProc()
    monkeypatch.setattr(dclient.subprocess, "Popen", lambda *a, **kw: fake_proc)
    monkeypatch.setattr(dclient, "_probe_health", lambda *a, **kw: None)
    monkeypatch.setattr(dclient, "_probe_raw_health", lambda *a, **kw: None)
    with pytest.raises(DaemonError) as e_to:
        ensure_daemon(vault, timeout=0.1)
    assert e_to.value.status == 504
    assert fake_proc.terminated is True

    # normalize_doc_rel_path variants
    assert normalize_doc_rel_path(vault, "./docs/wiki/a.md") == "wiki/a.md"
    assert normalize_doc_rel_path(vault, str((vault / "docs" / "notes" / "b.md").resolve())) == "notes/b.md"

    # DaemonService pending_impacts_count & idempotent close
    svc = DaemonService(vault)
    assert svc.pending_impacts_count() == 0
    svc.close()
    svc.close()  # idempotent

    # __main__ & _main wiring
    called: list[Path] = []
    monkeypatch.setattr(dserver, "run_daemon", lambda v, service_factory=None: called.append(v))
    monkeypatch.delenv("AIWIKI_DAEMON_SERVICE_FACTORY", raising=False)
    dserver._main(["--vault", str(vault)])
    assert called == [vault]

    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["aiwiki.daemon", "--vault", str(vault)])
    runpy.run_module("aiwiki.daemon", run_name="__main__")
    assert len(called) == 2


def test_daemon_service_lazy_getters_and_server_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover DaemonService lazy getters, error branches, client version mismatch, and run_daemon."""
    from aiwiki.daemon import client as dclient
    from aiwiki.daemon import server as dserver
    from aiwiki.daemon.service import DaemonService

    vault = tmp_path / "lazy_vault"
    (vault / "docs" / "notes").mkdir(parents=True)
    monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "hash")
    monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "echo")

    svc = DaemonService(vault)
    try:
        # Exercise all lazy getters with isolated Qdrant
        assert svc._get_state_db() is not None
        assert svc._get_search_index() is not None
        assert svc._get_sync_engine() is not None
        assert svc._get_slow_track() is not None
        assert svc.pending_impacts_count() == 0

        # pending_impacts_count supports both count_pending_impacts and list_pending_impacts fallback
        class ListOnlyDB:
            def list_pending_impacts(self, status: str = "pending") -> list[int]:
                return [1, 2, 3]

        class CountDB:
            def count_pending_impacts(self, status: str = "pending") -> int:
                return 7

        orig_db = svc._state_db
        svc._state_db = ListOnlyDB()
        assert svc.pending_impacts_count() == 3
        svc._state_db = CountDB()
        assert svc.pending_impacts_count() == 7
        svc._state_db = orig_db

        # links list fallback
        monkeypatch.setattr(svc._state_db, "get_neighbors", lambda *a, **kw: [{"path": "x.md"}])
        l_res = svc.links("notes/a.md")
        assert l_res["neighbors"] == [{"path": "x.md"}]

        # write sync_error capture
        monkeypatch.setattr(svc._sync_engine, "sync", lambda **kw: (_ for _ in ()).throw(RuntimeError("sync boom")))
        w_res = svc.write(zone="notes", slug="err-sync", content="# Err\n", sync=True)
        assert w_res["sync_error"] == "sync boom"
    finally:
        svc.close()

    # _probe_health version mismatch + _stop_mismatched_daemon
    monkeypatch.setattr(
        dclient,
        "_probe_raw_health",
        lambda vr, timeout=0.2: {"status": "ok", "vault_root": str(vr), "version": "0.0.0-old"},
    )
    assert dclient._probe_health(vault) is None

    shutdown_calls: list[str] = []
    monkeypatch.setattr(dclient, "_raw_unix_request", lambda vr, m, p, **kw: (shutdown_calls.append(p), (200, {}))[1])
    raw_seq = iter([{"status": "ok"}, None])
    monkeypatch.setattr(dclient, "_probe_raw_health", lambda vr, timeout=0.2: next(raw_seq, None))
    dclient._stop_mismatched_daemon(vault)
    assert shutdown_calls == ["/shutdown"]

    # run_daemon registers signals and calls serve_forever
    ran = {"started": False, "served": False}

    class FakeServer:
        def __init__(self, vr, service_factory=None):
            self.logger = dserver.logging.getLogger("test.fake")

        def start(self):
            ran["started"] = True

        def serve_forever(self):
            ran["served"] = True

        def shutdown(self):
            pass

    monkeypatch.setattr(dserver, "DaemonServer", FakeServer)
    monkeypatch.setattr(dserver.signal, "signal", lambda *a, **kw: None)
    dserver.run_daemon(vault)
    assert ran == {"started": True, "served": True}

    # DaemonServer watcher callbacks directly
    vault2 = tmp_path / "cb_vault"
    (vault2 / "docs").mkdir(parents=True)
    srv = DaemonServer(vault2, service_factory=MockDaemonService, enable_watcher=False)
    srv._on_watcher_fast_sync()
    assert srv.last_fast_sync_at is not None
    srv.cleanup()


def test_daemon_coverage_remaining_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover remaining error/edge branches in daemon client, server, and service."""
    from aiwiki.daemon import client as dclient
    from aiwiki.daemon import server as dserver
    from aiwiki.daemon.service import DaemonService, normalize_doc_rel_path

    vault = tmp_path / "cov_vault"
    (vault / "docs").mkdir(parents=True)

    # 1. _load_service_factory .py path branch (valid & missing file)
    fakes_py = Path(__file__).resolve().parent / "fakes.py"
    loaded_cls = dserver._load_service_factory(f"{fakes_py}:MockDaemonService")
    assert loaded_cls.__name__ == "MockDaemonService"

    # 2. Server start() failure triggers cleanup() and re-raises
    srv_fail = DaemonServer(vault, service_factory=MockDaemonService, enable_watcher=False)
    monkeypatch.setattr(dserver, "_UnixThreadingHTTPServer", lambda *a, **kw: (_ for _ in ()).throw(OSError("bind fail")))
    with pytest.raises(OSError, match="bind fail"):
        srv_fail.start()
    assert srv_fail._cleaned_up is True
    monkeypatch.undo()

    # 3. Server invalid JSON body, empty body, health_payload pending_impacts exception, serve_forever auto-start
    class BrokenPendingService(MockDaemonService):
        def pending_impacts_count(self) -> int:
            raise RuntimeError("db err")

    srv = DaemonServer(vault, service_factory=BrokenPendingService, enable_watcher=False)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Wait until healthy
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if dclient._probe_health(vault) is not None:
                break
            time.sleep(0.05)

        h = daemon_request(vault, "GET", "/health", auto_start=False)
        assert h["pending_impacts"] == 0

        # Empty body on POST /sync
        res_empty = daemon_request(vault, "POST", "/sync", payload=None, auto_start=False)
        assert res_empty["status"] == "ok"

        # Invalid JSON raw request -> 400
        bind_p, link_p = dclient.effective_sock_path(vault)
        target = Path(os.readlink(link_p)) if (link_p is not None and link_p.is_symlink()) else bind_p
        conn = dclient._UnixHTTPConnection(str(target), timeout=5.0)
        try:
            conn.request("POST", "/sync", body=b"{not-json", headers={"Content-Length": "9"})
            resp = conn.getresponse()
            assert resp.status == 400
            resp.read()
        finally:
            conn.close()
    finally:
        srv.shutdown()
        t.join(timeout=3.0)

    # 4. client.py edge branches: _tail_log_snippet missing, _probe_raw_health non-200,
    #    _probe_health vault mismatch, daemon_stop SIGTERM fallback, stale pid JSON corrupt
    assert dclient._tail_log_snippet(vault / "nope.log") == ""
    (vault / ".aiwiki" / "daemon.pid").write_text("{corrupt", encoding="utf-8")
    st_corrupt = daemon_status(vault)
    assert st_corrupt["running"] is False
    assert st_corrupt["stale_pid"] is None

    # _probe_health vault mismatch
    monkeypatch.setattr(
        dclient,
        "_probe_raw_health",
        lambda vr, timeout=0.2: {"status": "ok", "vault_root": str(tmp_path / "other"), "version": dclient.DAEMON_VERSION},
    )
    assert dclient._probe_health(vault) is None

    # daemon_stop SIGTERM fallback branch
    kills: list[tuple[int, int]] = []
    monkeypatch.setattr(dclient, "_probe_raw_health", lambda vr, timeout=0.2: {"status": "ok", "pid": 999999})
    monkeypatch.setattr(dclient, "_raw_unix_request", lambda *a, **kw: (_ for _ in ()).throw(OSError("closed")))
    monkeypatch.setattr(dclient.os, "kill", lambda pid, sig: kills.append((pid, sig)))
    res_stop = daemon_stop(vault, timeout=0.15)
    assert res_stop["stopped"] is True
    assert any(sig == signal.SIGTERM for _, sig in kills)
    monkeypatch.undo()

    # 5. service.py edge branches: normalize_doc_rel_path outside docs, pending_impacts_count with db on disk & error
    assert normalize_doc_rel_path(vault, "/tmp/unrelated/x.md") == "/tmp/unrelated/x.md"
    svc = DaemonService(vault)
    (vault / ".aiwiki" / "state.db").touch()
    monkeypatch.setattr(svc, "_get_state_db", lambda: (_ for _ in ()).throw(RuntimeError("open fail")))
    assert svc.pending_impacts_count() == 0
    monkeypatch.undo()

    # service.close() swallows close errors from search_index/state_db
    class BadCloser:
        def close(self) -> None:
            raise RuntimeError("close fail")

    svc._search_index = BadCloser()
    svc._state_db = BadCloser()
    svc.close()
    assert svc._closed is True

    # 6. Additional client.py + server.py branches for ≥95% coverage:
    # - _probe_raw_health non-200 status returns None
    monkeypatch.setattr(dclient, "_raw_unix_request", lambda *a, **kw: (500, {"status": "err"}))
    (vault / ".aiwiki" / "daemon.sock").touch()
    assert dclient._probe_raw_health(vault) is None
    monkeypatch.undo()

    # - ensure_daemon double-check inside flock returns immediately when second probe succeeds
    probe_seq = iter([None, {"status": "ok", "pid": 77, "vault_root": str(vault), "version": dclient.DAEMON_VERSION}])
    monkeypatch.setattr(dclient, "_probe_health", lambda *a, **kw: next(probe_seq))
    assert ensure_daemon(vault)["pid"] == 77
    monkeypatch.undo()

    # - ensure_daemon timeout where proc.terminate() raises -> falls back to proc.kill()
    class StubbornProc:
        def __init__(self) -> None:
            self.killed = False

        def poll(self):
            return None

        def terminate(self):
            raise OSError("cannot terminate")

        def kill(self):
            self.killed = True

        def wait(self, timeout=1.0):
            return 0

    sp_proc = StubbornProc()
    monkeypatch.setattr(dclient.subprocess, "Popen", lambda *a, **kw: sp_proc)
    monkeypatch.setattr(dclient, "_probe_health", lambda *a, **kw: None)
    monkeypatch.setattr(dclient, "_probe_raw_health", lambda *a, **kw: None)
    with pytest.raises(DaemonError) as e_kill:
        ensure_daemon(vault, timeout=0.05)
    assert e_kill.value.status == 504
    assert sp_proc.killed is True
    monkeypatch.undo()

    # - daemon_stop with pid=None breaks immediately once health disappears
    raw_stop_seq = iter([{"status": "ok", "pid": None}, None])
    monkeypatch.setattr(dclient, "_probe_raw_health", lambda *a, **kw: next(raw_stop_seq, None))
    monkeypatch.setattr(dclient, "_raw_unix_request", lambda *a, **kw: (200, {}))
    assert daemon_stop(vault, timeout=1.0)["stopped"] is True
    monkeypatch.undo()

    # - server.py: default DaemonService instantiation, whitespace body, POST /shutdown over socket,
    #   and _handle_signal inside run_daemon
    srv_def = DaemonServer(vault, enable_watcher=False)
    assert isinstance(srv_def.service, DaemonService)
    srv_def.cleanup()

    srv_sh = DaemonServer(vault, service_factory=MockDaemonService, enable_watcher=False)
    srv_sh.start()
    t_sh = threading.Thread(target=srv_sh.serve_forever, daemon=True)
    t_sh.start()
    try:
        # Whitespace-only body with Content-Length > 0
        bind_p, link_p = dclient.effective_sock_path(vault)
        target = Path(os.readlink(link_p)) if (link_p is not None and link_p.is_symlink()) else bind_p
        conn = dclient._UnixHTTPConnection(str(target), timeout=5.0)
        try:
            conn.request("POST", "/sync", body=b"   ", headers={"Content-Length": "3"})
            resp = conn.getresponse()
            assert resp.status == 200
            resp.read()
        finally:
            conn.close()

        # POST /shutdown triggers clean server shutdown
        res_sh = daemon_request(vault, "POST", "/shutdown", {}, auto_start=False)
        assert res_sh["status"] == "shutting_down"
    finally:
        t_sh.join(timeout=3.0)

    # - _handle_signal in run_daemon
    captured_handlers: dict[int, Any] = {}

    class SignalFakeServer:
        def __init__(self, vr, service_factory=None):
            self.logger = dserver.logging.getLogger("test.sig")
            self.shut_called = False

        def start(self):
            pass

        def serve_forever(self):
            # Fire registered SIGTERM handler
            captured_handlers[signal.SIGTERM](signal.SIGTERM, None)

        def shutdown(self):
            self.shut_called = True

    monkeypatch.setattr(dserver, "DaemonServer", SignalFakeServer)
    monkeypatch.setattr(dserver.signal, "signal", lambda s, h: captured_handlers.__setitem__(s, h))
    dserver.run_daemon(vault)
    assert signal.SIGTERM in captured_handlers


def test_daemon_request_per_endpoint_and_configurable_timeouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """daemon_request uses 300s for long endpoints, 30s for fast ones, and honors env & explicit overrides."""
    from aiwiki.daemon import client as dclient

    vault = tmp_path / "timeout_vault"
    (vault / "docs").mkdir(parents=True)
    monkeypatch.delenv("AIWIKI_DAEMON_TIMEOUT", raising=False)

    recorded: list[tuple[str, float]] = []

    def fake_raw_unix_request(
        vault_root: Path,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, dict[str, Any]]:
        recorded.append((path, timeout))
        return 200, {"ok": True}

    monkeypatch.setattr(dclient, "_raw_unix_request", fake_raw_unix_request)

    long_endpoints = ("/write", "/sync", "/fuse", "/weave", "/lint", "/media/put")
    assert "/parse-pdf" not in dclient.LONG_RUNNING_ENDPOINTS
    for ep in long_endpoints:
        daemon_request(vault, "POST", ep, {}, auto_start=False)
    assert [(ep, to) for ep, to in recorded] == [(ep, 300.0) for ep in long_endpoints]

    recorded.clear()
    fast_endpoints = ("/search", "/read", "/links")
    for ep in fast_endpoints:
        daemon_request(vault, "POST", ep, {}, auto_start=False)
    assert [(ep, to) for ep, to in recorded] == [(ep, 30.0) for ep in fast_endpoints]

    # Env var overrides per-endpoint default
    recorded.clear()
    monkeypatch.setenv("AIWIKI_DAEMON_TIMEOUT", "420.5")
    daemon_request(vault, "POST", "/search", {}, auto_start=False)
    daemon_request(vault, "POST", "/media/put", {}, auto_start=False)
    assert recorded == [("/search", 420.5), ("/media/put", 420.5)]

    # Explicit timeout arg takes precedence over AIWIKI_DAEMON_TIMEOUT
    recorded.clear()
    daemon_request(vault, "POST", "/media/put", {}, auto_start=False, timeout=12.5)
    assert recorded == [("/media/put", 12.5)]

    # Invalid env var falls back cleanly to endpoint default
    recorded.clear()
    monkeypatch.setenv("AIWIKI_DAEMON_TIMEOUT", "not-a-float")
    daemon_request(vault, "POST", "/write", {}, auto_start=False)
    daemon_request(vault, "POST", "/search", {}, auto_start=False)
    assert recorded == [("/write", 300.0), ("/search", 30.0)]


def test_media_put_does_not_block_while_write_lock_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DaemonService.media_put() must not block while _write_lock is held (and parse_pdf is removed)."""
    import aiwiki.ingest_tools as ingest_tools
    from aiwiki.daemon.service import DaemonService

    vault = tmp_path / "vault_media_nonblock"
    (vault / "docs").mkdir(parents=True)

    monkeypatch.setattr(
        ingest_tools,
        "put_media",
        lambda vr, src_path_or_url, bucket: {"stored": True, "bucket": bucket, "source": src_path_or_url},
    )

    svc = DaemonService(vault)
    assert not hasattr(svc, "parse_pdf")
    lock_acquired = threading.Event()
    release_lock = threading.Event()

    def hold_write_lock() -> None:
        with svc._write_lock:
            lock_acquired.set()
            release_lock.wait(timeout=5.0)

    holder = threading.Thread(target=hold_write_lock, daemon=True)
    holder.start()
    assert lock_acquired.wait(timeout=2.0)
    try:
        t0 = time.monotonic()
        media_res = svc.media_put("https://example.com/fig1.png", bucket="papers")
        elapsed = time.monotonic() - t0
        assert elapsed < 0.2, f"media_put blocked for {elapsed:.3f}s while _write_lock was held"
        assert media_res["stored"] is True
    finally:
        release_lock.set()
        holder.join(timeout=2.0)
        svc.close()


def test_broken_pipe_during_response_send_does_not_retry_500(tmp_path: Path) -> None:
    """BrokenPipeError/ConnectionResetError during response send logs a warning and does not send 500."""
    from aiwiki.daemon.server import _make_handler_class

    vault = tmp_path / "vault_broken_pipe"
    (vault / "docs").mkdir(parents=True)

    srv = DaemonServer(vault, service_factory=MockDaemonService, enable_watcher=False)
    try:
        handler_cls = _make_handler_class(srv)

        for exc_cls in (BrokenPipeError, ConnectionResetError):
            handler = handler_cls.__new__(handler_cls)
            handler.path = "/sync"
            handler.headers = {"Content-Length": "2"}
            handler._read_json_body = lambda: {}  # type: ignore[method-assign]

            sent_statuses: list[int] = []

            def failing_send_json(status: int, body: dict[str, Any], _exc_cls=exc_cls) -> None:
                sent_statuses.append(status)
                raise _exc_cls("client gone")

            handler._send_json = failing_send_json  # type: ignore[method-assign]

            # Must not raise and must not re-attempt _send_json(500)
            handler.do_POST()
            assert sent_statuses == [200]

        # Also verify do_GET handles BrokenPipeError cleanly
        get_handler = handler_cls.__new__(handler_cls)
        get_handler.path = "/health"
        get_statuses: list[int] = []

        def failing_get_send(status: int, body: dict[str, Any]) -> None:
            get_statuses.append(status)
            raise BrokenPipeError("client gone on GET")

        get_handler._send_json = failing_get_send  # type: ignore[method-assign]
        get_handler.do_GET()
        assert get_statuses == [200]

        log_text = daemon_logs(vault, lines=50)
        assert "Client disconnected before response on /sync" in log_text
        assert "Client disconnected before response on /health" in log_text
        assert "Internal error on /sync" not in log_text
    finally:
        srv.cleanup()
