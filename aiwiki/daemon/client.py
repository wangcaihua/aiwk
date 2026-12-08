"""Unix-socket IPC client and idempotent lifecycle helpers for aiwiki-daemon."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from aiwiki import __version__ as DAEMON_VERSION

DAEMON_DIR_NAME = ".aiwiki"
LOCK_FILE = "daemon.lock"
SOCK_FILE = "daemon.sock"
PID_FILE = "daemon.pid"
LOG_FILE = "daemon.log"

# macOS AF_UNIX sun_path limit is 104 bytes; keep a safe margin.
_MAX_UNIX_SOCK_BYTES = 95

DEFAULT_FAST_TIMEOUT = 30.0
DEFAULT_LONG_TIMEOUT = 300.0
LONG_RUNNING_ENDPOINTS: frozenset[str] = frozenset(
    {
        "/write",
        "/sync",
        "/fuse",
        "/weave",
        "/lint",
        "/media/put",
    }
)


def _resolve_request_timeout(path: str, timeout: float | None) -> float:
    """Resolve IPC timeout: explicit arg > AIWIKI_DAEMON_TIMEOUT env > per-endpoint default."""
    if timeout is not None:
        return float(timeout)
    env_raw = os.environ.get("AIWIKI_DAEMON_TIMEOUT", "").strip()
    if env_raw:
        try:
            env_val = float(env_raw)
            if env_val > 0:
                return env_val
        except ValueError:
            pass
    if path in LONG_RUNNING_ENDPOINTS:
        return DEFAULT_LONG_TIMEOUT
    return DEFAULT_FAST_TIMEOUT


class DaemonError(RuntimeError):
    """Error returned by aiwiki-daemon or IPC transport."""

    def __init__(self, status: int, message: str, error_type: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.error_type = error_type


def aiwiki_dir(vault_root: Path) -> Path:
    return Path(vault_root).resolve() / DAEMON_DIR_NAME


def lock_path(vault_root: Path) -> Path:
    return aiwiki_dir(vault_root) / LOCK_FILE


def sock_path(vault_root: Path) -> Path:
    return aiwiki_dir(vault_root) / SOCK_FILE


def pid_path(vault_root: Path) -> Path:
    return aiwiki_dir(vault_root) / PID_FILE


def log_path(vault_root: Path) -> Path:
    return aiwiki_dir(vault_root) / LOG_FILE


def effective_sock_path(vault_root: Path) -> tuple[Path, Path | None]:
    """Return (bind_or_connect_path, symlink_path_or_None).

    When <vault_root>/.aiwiki/daemon.sock exceeds macOS's 104-byte AF_UNIX limit,
    bind a short path in /tmp and symlink .aiwiki/daemon.sock -> /tmp/...
    """
    canonical = sock_path(vault_root)
    if len(str(canonical).encode("utf-8")) <= _MAX_UNIX_SOCK_BYTES:
        return canonical, None
    digest = hashlib.sha256(str(canonical).encode("utf-8")).hexdigest()[:16]
    short_target = Path("/tmp") / f"aiwiki-{digest}.sock"
    return short_target, canonical


def cleanup_socket(vault_root: Path) -> None:
    bind_path, link_path = effective_sock_path(vault_root)
    for p in (link_path, bind_path):
        if p is not None and (p.exists() or p.is_symlink()):
            with contextlib.suppress(OSError):
                p.unlink()


def cleanup_pid(vault_root: Path) -> None:
    p = pid_path(vault_root)
    if p.exists():
        with contextlib.suppress(OSError):
            p.unlink()


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection subclass that connects over an AF_UNIX socket."""

    def __init__(self, unix_socket_path: str, timeout: float = 30.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._unix_socket_path = unix_socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._unix_socket_path)
        self.sock = sock


def _raw_unix_request(
    vault_root: Path,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    bind_path, link_path = effective_sock_path(vault_root)
    target = bind_path
    if link_path is not None and link_path.is_symlink():
        target = Path(os.readlink(link_path))
    conn = _UnixHTTPConnection(str(target), timeout=timeout)
    try:
        headers: dict[str, str] = {"Accept": "application/json"}
        body: bytes | None = None
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
            headers["Content-Length"] = str(len(body))
        conn.request(method.upper(), path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else {}
        return resp.status, data
    finally:
        conn.close()


def _probe_raw_health(vault_root: Path, timeout: float = 0.2) -> dict[str, Any] | None:
    """Return raw /health JSON if a daemon responds HTTP 200 ok, else None."""
    vault_resolved = Path(vault_root).resolve()
    bind_path, link_path = effective_sock_path(vault_resolved)
    check_path = link_path if link_path is not None else bind_path
    if not (check_path.exists() or check_path.is_symlink()):
        return None
    try:
        status, data = _raw_unix_request(vault_resolved, "GET", "/health", timeout=timeout)
    except (OSError, http.client.HTTPException, json.JSONDecodeError, ValueError):
        return None
    if status != 200 or data.get("status") != "ok":
        return None
    return data


def _is_matching_health(data: dict[str, Any], vault_resolved: Path) -> bool:
    resp_vault = data.get("vault_root")
    if not resp_vault or Path(resp_vault).resolve() != vault_resolved:
        return False
    return data.get("version") == DAEMON_VERSION


def _probe_health(vault_root: Path, timeout: float = 0.5) -> dict[str, Any] | None:
    """Fast-path probe of GET /health verifying vault_root and daemon version match."""
    vault_resolved = Path(vault_root).resolve()
    data = _probe_raw_health(vault_resolved, timeout=timeout)
    if data is None or not _is_matching_health(data, vault_resolved):
        return None
    return data


def _tail_log_snippet(log_file: Path, lines: int = 20) -> str:
    if not log_file.is_file():
        return ""
    with contextlib.suppress(OSError):
        tail = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
        return "\n".join(tail).strip()
    return ""


def _stop_mismatched_daemon(vault_resolved: Path) -> dict[str, Any] | None:
    """If an older/mismatched daemon is responding on this vault's socket, shut it down.

    If the responding daemon actually matches this vault and version (e.g. an earlier
    short probe timed out during initial module imports), leave it running and return
    its health payload.
    """
    raw = _probe_raw_health(vault_resolved, timeout=0.5)
    if raw is None:
        return None
    if _is_matching_health(raw, vault_resolved):
        return raw
    with contextlib.suppress(Exception):
        _raw_unix_request(vault_resolved, "POST", "/shutdown", payload={}, timeout=1.0)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if _probe_raw_health(vault_resolved, timeout=0.1) is None:
            return None
        time.sleep(0.05)
    return None


def ensure_daemon(vault_root: Path, timeout: float = 5.0) -> dict[str, Any]:
    """Idempotently ensure a single aiwiki-daemon is running for vault_root.

    Fast path: GET /health over Unix socket (200ms timeout) -> return immediately.
    Slow path: acquire flock on daemon.lock -> double-check /health -> shutdown any
    version-mismatched instance -> clean stale socket -> spawn detached
    `python -m aiwiki.daemon --vault <vault_root>` -> poll /health until ready.
    """
    vault_resolved = Path(vault_root).resolve()

    health = _probe_health(vault_resolved, timeout=0.5)
    if health is not None:
        return health

    d_dir = aiwiki_dir(vault_resolved)
    d_dir.mkdir(parents=True, exist_ok=True)
    lf_path = lock_path(vault_resolved)

    with open(lf_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            health = _probe_health(vault_resolved, timeout=1.5)
            if health is not None:
                return health

            matched = _stop_mismatched_daemon(vault_resolved)
            if matched is not None:
                return matched
            cleanup_socket(vault_resolved)
            cleanup_pid(vault_resolved)

            cmd = [sys.executable, "-m", "aiwiki.daemon", "--vault", str(vault_resolved)]
            factory_spec = os.environ.get("AIWIKI_DAEMON_SERVICE_FACTORY", "").strip()
            if factory_spec:
                cmd.extend(["--service-factory", factory_spec])

            lf_log = log_path(vault_resolved)
            with open(lf_log, "a", encoding="utf-8") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=log_fh,
                    start_new_session=True,
                    close_fds=True,
                    cwd=str(Path(__file__).resolve().parent.parent.parent),
                )

            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                health = _probe_health(vault_resolved, timeout=0.2)
                if health is not None:
                    return health
                if proc.poll() is not None:
                    tail = _tail_log_snippet(lf_log)
                    detail = f"\n--- daemon.log tail ---\n{tail}" if tail else ""
                    raise DaemonError(
                        500,
                        f"aiwiki-daemon exited prematurely with code {proc.returncode}; "
                        f"see {lf_log}{detail}",
                    )
                time.sleep(0.05)

            # Startup timed out: terminate the spawned child so we never leak orphan processes.
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass

            tail = _tail_log_snippet(lf_log)
            detail = f"\n--- daemon.log tail ---\n{tail}" if tail else ""
            raise DaemonError(
                504,
                f"Timed out waiting {timeout:.1f}s for aiwiki-daemon to become healthy; "
                f"see {lf_log}{detail}",
            )
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def daemon_request(
    vault_root: Path,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    auto_start: bool = True,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Send an HTTP+JSON request to aiwiki-daemon over Unix socket."""
    vault_resolved = Path(vault_root).resolve()
    if auto_start:
        ensure_daemon(vault_resolved)
    effective_timeout = _resolve_request_timeout(path, timeout)
    try:
        status, data = _raw_unix_request(
            vault_resolved,
            method,
            path,
            payload=payload,
            timeout=effective_timeout,
        )
    except (OSError, http.client.HTTPException) as exc:
        raise DaemonError(503, f"Failed to communicate with aiwiki-daemon: {exc}") from exc
    if status >= 400:
        raise DaemonError(status, data.get("error", f"HTTP {status}"), data.get("error_type"))
    return data


def daemon_status(vault_root: Path) -> dict[str, Any]:
    """Return status metadata for the vault's daemon without auto-starting it."""
    vault_resolved = Path(vault_root).resolve()
    health = _probe_health(vault_resolved, timeout=0.2)
    sock = sock_path(vault_resolved)
    log = log_path(vault_resolved)
    if health is not None:
        return {
            "running": True,
            "pid": health.get("pid"),
            "version": health.get("version"),
            "vault_root": health.get("vault_root"),
            "started_at": health.get("started_at"),
            "watcher_active": health.get("watcher_active", False),
            "watcher_backend": health.get("watcher_backend", "disabled"),
            "pending_impacts": health.get("pending_impacts", 0),
            "last_fast_sync_at": health.get("last_fast_sync_at"),
            "last_slow_fuse_at": health.get("last_slow_fuse_at"),
            "socket": str(sock),
            "log": str(log),
        }

    stale_pid = None
    p_file = pid_path(vault_resolved)
    if p_file.exists():
        try:
            stale_pid = json.loads(p_file.read_text(encoding="utf-8")).get("pid")
        except Exception:
            pass
    return {
        "running": False,
        "pid": None,
        "stale_pid": stale_pid,
        "vault_root": str(vault_resolved),
        "socket": str(sock),
        "log": str(log),
    }


def daemon_stop(vault_root: Path, timeout: float = 5.0) -> dict[str, Any]:
    """Stop the running daemon cleanly via POST /shutdown (fallback SIGTERM)."""
    vault_resolved = Path(vault_root).resolve()
    health = _probe_raw_health(vault_resolved, timeout=0.2)
    if health is None:
        cleanup_socket(vault_resolved)
        cleanup_pid(vault_resolved)
        return {"stopped": False, "reason": "not_running", "vault_root": str(vault_resolved)}

    pid = health.get("pid")
    try:
        _raw_unix_request(vault_resolved, "POST", "/shutdown", payload={}, timeout=2.0)
    except Exception:
        pass

    deadline = time.monotonic() + timeout
    sigterm_sent = False
    while time.monotonic() < deadline:
        if _probe_raw_health(vault_resolved, timeout=0.1) is None:
            if pid is None:
                break
            try:
                os.kill(int(pid), 0)
            except (ProcessLookupError, PermissionError):
                break
        if not sigterm_sent and pid is not None and time.monotonic() > deadline - timeout / 2:
            with contextlib.suppress(OSError):
                os.kill(int(pid), signal.SIGTERM)
            sigterm_sent = True
        time.sleep(0.05)

    cleanup_socket(vault_resolved)
    cleanup_pid(vault_resolved)
    return {"stopped": True, "pid": pid, "vault_root": str(vault_resolved)}


def daemon_restart(vault_root: Path, timeout: float = 5.0) -> dict[str, Any]:
    """Restart the daemon and return previous stop result + new health dict."""
    stop_res = daemon_stop(vault_root, timeout=timeout)
    health = ensure_daemon(vault_root, timeout=timeout)
    return {"previous": stop_res, "current": health}


def daemon_logs(vault_root: Path, lines: int = 50) -> str:
    """Return the last `lines` lines from .aiwiki/daemon.log."""
    lf_log = log_path(Path(vault_root).resolve())
    if not lf_log.exists():
        return ""
    all_lines = lf_log.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(all_lines[-lines:]) if lines > 0 else ""
