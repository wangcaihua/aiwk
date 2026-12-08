"""Unix-socket ThreadingHTTPServer, DaemonServer lifecycle, and CLI entrypoint."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.server
import importlib
import importlib.util
import json
import logging
import os
import signal
import socket
import socketserver
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from aiwiki import __version__ as DAEMON_VERSION
from aiwiki.daemon.client import (
    aiwiki_dir,
    cleanup_pid,
    cleanup_socket,
    effective_sock_path,
    log_path,
    pid_path,
)
from aiwiki.daemon.service import DaemonService
from aiwiki.daemon.watcher import VaultWatcher, load_daemon_intervals


class _UnixThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    address_family = socket.AF_UNIX
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self) -> None:
        self.socket.bind(self.server_address)
        self.server_name = "aiwiki-daemon"
        self.server_port = 0


def _make_handler_class(daemon_server: "DaemonServer") -> type[http.server.BaseHTTPRequestHandler]:
    class _DaemonRequestHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def address_string(self) -> str:
            return "unix"

        def log_message(self, format: str, *args: Any) -> None:
            daemon_server.logger.info(format, *args)

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            if not raw.strip():
                return {}
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Request JSON body must be an object")
            return data

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, daemon_server.health_payload())
                return
            self._send_json(404, {"error": f"Unknown endpoint: GET {self.path}"})

        def do_POST(self) -> None:
            try:
                payload = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"error": str(exc), "error_type": type(exc).__name__})
                return

            if self.path == "/shutdown":
                self._send_json(200, {"status": "shutting_down", "pid": os.getpid()})
                threading.Thread(target=daemon_server.shutdown, daemon=True).start()
                return

            route_attrs: dict[str, str] = {
                "/sync": "sync",
                "/fuse": "fuse",
                "/sync-memory": "sync_memory",
                "/export/feishu": "export_feishu",
                "/search": "search",
                "/read": "read",
                "/links": "links",
                "/write": "write",
                "/lint": "lint",
                "/media/put": "media_put",
                "/parse-pdf": "parse_pdf",
                "/weave": "weave",
            }
            attr = route_attrs.get(self.path)
            fn = getattr(daemon_server.service, attr, None) if attr else None
            if fn is None:
                self._send_json(404, {"error": f"Unknown endpoint: POST {self.path}"})
                return

            try:
                result = fn(**payload)
                if self.path == "/sync" and not payload.get("dry_run"):
                    daemon_server.record_fast_sync()
                elif self.path == "/fuse" and not payload.get("dry_run"):
                    daemon_server.record_slow_fuse()
                elif self.path == "/sync-memory" and not payload.get("dry_run"):
                    daemon_server.record_mem0_sync()
                self._send_json(200, result)
            except (ValueError, FileNotFoundError, KeyError, TypeError) as exc:
                daemon_server.logger.warning("Client error on %s: %s", self.path, exc)
                self._send_json(400, {"error": str(exc), "error_type": type(exc).__name__})
            except Exception as exc:
                daemon_server.logger.exception("Internal error on %s", self.path)
                self._send_json(500, {"error": str(exc), "error_type": type(exc).__name__})

    return _DaemonRequestHandler


class DaemonServer:
    """Encapsulates the Unix-socket HTTP server and its single VaultWatcher for a vault."""

    def __init__(
        self,
        vault_root: Path,
        service_factory: Callable[[Path], Any] | None = None,
        fast_debounce_seconds: float | None = None,
        slow_interval_seconds: float | None = None,
        mem0_sync_interval_seconds: float | None = None,
        enable_watcher: bool = True,
        use_watchdog: bool = True,
    ) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.aiwiki_dir = aiwiki_dir(self.vault_root)
        self.aiwiki_dir.mkdir(parents=True, exist_ok=True)
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.enable_watcher = enable_watcher
        self.use_watchdog = use_watchdog

        cfg = load_daemon_intervals(self.vault_root)
        self.fast_debounce_seconds = (
            float(fast_debounce_seconds)
            if fast_debounce_seconds is not None
            else float(cfg["fast_debounce_seconds"])
        )
        self.slow_interval_seconds = (
            float(slow_interval_seconds)
            if slow_interval_seconds is not None
            else float(cfg["slow_interval_seconds"])
        )
        self.mem0_sync_interval_seconds = (
            float(mem0_sync_interval_seconds)
            if mem0_sync_interval_seconds is not None
            else float(cfg["mem0_sync_interval_seconds"])
        )

        self._cleanup_lock = threading.Lock()
        self._cleaned_up = False
        self._httpd: _UnixThreadingHTTPServer | None = None
        self._watcher: VaultWatcher | None = None
        self.last_fast_sync_at: str | None = None
        self.last_slow_fuse_at: str | None = None
        self.last_mem0_sync_at: str | None = None

        vault_key = hashlib.sha256(str(self.vault_root).encode("utf-8")).hexdigest()[:12]
        self.logger = logging.getLogger(f"aiwiki.daemon.{vault_key}.{os.getpid()}.{id(self)}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        fh = logging.FileHandler(log_path(self.vault_root), encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        self.logger.addHandler(fh)

        if service_factory is not None:
            self.service = service_factory(self.vault_root)
        else:
            self.service = DaemonService(self.vault_root)

    def record_fast_sync(self) -> None:
        self.last_fast_sync_at = datetime.now(timezone.utc).isoformat()

    def record_slow_fuse(self) -> None:
        self.last_slow_fuse_at = datetime.now(timezone.utc).isoformat()

    def record_mem0_sync(self) -> None:
        self.last_mem0_sync_at = datetime.now(timezone.utc).isoformat()

    def health_payload(self) -> dict[str, Any]:
        pending = 0
        if hasattr(self.service, "pending_impacts_count"):
            try:
                pending = int(self.service.pending_impacts_count())
            except Exception:
                pending = 0
        return {
            "status": "ok",
            "pid": os.getpid(),
            "vault_root": str(self.vault_root),
            "version": DAEMON_VERSION,
            "started_at": self.started_at,
            "watcher_active": bool(self._watcher and self._watcher.active),
            "watcher_backend": self._watcher.backend if self._watcher else "disabled",
            "pending_impacts": pending,
            "last_fast_sync_at": self.last_fast_sync_at,
            "last_slow_fuse_at": self.last_slow_fuse_at,
            "last_mem0_sync_at": self.last_mem0_sync_at,
        }

    def _on_watcher_fast_sync(self) -> None:
        self.service.sync(full=False, dry_run=False, explain=False)
        self.record_fast_sync()

    def _on_watcher_slow_fuse(self) -> None:
        pending = 0
        if hasattr(self.service, "pending_impacts_count"):
            pending = int(self.service.pending_impacts_count())
        if pending > 0:
            self.service.fuse(dry_run=False, explain=False)
            self.record_slow_fuse()

    def _on_watcher_mem0_sync(self) -> None:
        if hasattr(self.service, "sync_memory"):
            self.service.sync_memory(dry_run=False)
            self.record_mem0_sync()

    def _write_pid_file(self) -> None:
        meta = {
            "pid": os.getpid(),
            "version": DAEMON_VERSION,
            "vault_root": str(self.vault_root),
            "started_at": self.started_at,
        }
        pid_path(self.vault_root).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def start(self) -> None:
        """Bind Unix socket, write PID metadata, start single VaultWatcher, and prepare to serve."""
        cleanup_socket(self.vault_root)
        bind_path, link_path = effective_sock_path(self.vault_root)
        handler_cls = _make_handler_class(self)
        try:
            self._httpd = _UnixThreadingHTTPServer(str(bind_path), handler_cls)
            with contextlib.suppress(OSError):
                os.chmod(bind_path, 0o600)
            if link_path is not None:
                link_path.unlink(missing_ok=True)
                os.symlink(str(bind_path), str(link_path))
            self._write_pid_file()
            self.logger.info("Daemon started (pid=%d, vault=%s, sock=%s)", os.getpid(), self.vault_root, bind_path)
            if self.enable_watcher and (self.vault_root / "docs").is_dir():
                self._watcher = VaultWatcher(
                    vault_root=self.vault_root,
                    on_fast_sync=self._on_watcher_fast_sync,
                    on_slow_fuse=self._on_watcher_slow_fuse,
                    fast_debounce_seconds=self.fast_debounce_seconds,
                    slow_interval_seconds=self.slow_interval_seconds,
                    on_mem0_sync=self._on_watcher_mem0_sync,
                    mem0_sync_interval_seconds=self.mem0_sync_interval_seconds,
                    use_watchdog=self.use_watchdog,
                    logger=self.logger,
                )
                self._watcher.start()
        except Exception:
            self.cleanup()
            raise

    def serve_forever(self) -> None:
        if self._httpd is None:
            self.start()
        assert self._httpd is not None
        try:
            self._httpd.serve_forever(poll_interval=0.2)
        finally:
            self.cleanup()

    def shutdown(self) -> None:
        if self._watcher is not None:
            self._watcher.stop()
        if self._httpd is not None:
            self._httpd.shutdown()

    def cleanup(self) -> None:
        """Idempotently stop watcher, close HTTP server & service handles once, remove sock/pid."""
        with self._cleanup_lock:
            if self._cleaned_up:
                return
            self._cleaned_up = True
            if self._watcher is not None:
                self._watcher.stop()
                self._watcher = None
            if self._httpd is not None:
                with contextlib.suppress(Exception):
                    self._httpd.server_close()
                self._httpd = None
            with contextlib.suppress(Exception):
                self.service.close()
            cleanup_socket(self.vault_root)
            cleanup_pid(self.vault_root)
            self.logger.info("Daemon stopped (pid=%d)", os.getpid())
            for handler in list(self.logger.handlers):
                self.logger.removeHandler(handler)
                with contextlib.suppress(Exception):
                    handler.close()


def run_daemon(
    vault_root: Path,
    service_factory: Callable[[Path], Any] | None = None,
) -> None:
    """Run the daemon in the current process until SIGTERM/SIGINT or /shutdown."""
    server = DaemonServer(vault_root, service_factory=service_factory)
    server.start()

    def _handle_signal(signum: int, _frame: Any) -> None:
        server.logger.info("Received signal %d, shutting down...", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    server.serve_forever()


def _load_service_factory(spec: str) -> Callable[[Path], Any]:
    module_or_path, sep, attr_name = spec.rpartition(":")
    if not sep or not module_or_path or not attr_name:
        raise ValueError(f"Invalid service factory spec {spec!r}; expected 'module.path:callable' or 'file.py:callable'")
    if module_or_path.endswith(".py"):
        file_path = Path(module_or_path).expanduser().resolve()
        mod_spec = importlib.util.spec_from_file_location("_aiwiki_custom_factory", file_path)
        if mod_spec is None or mod_spec.loader is None:
            raise ValueError(f"Cannot load service factory module from {file_path}")
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(module_or_path)
    obj = getattr(mod, attr_name)
    if not callable(obj):
        raise ValueError(f"Service factory {spec!r} is not callable")
    return obj


def _main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run aiwiki-daemon for a vault.")
    parser.add_argument("--vault", required=True, type=Path, help="Vault root directory")
    parser.add_argument(
        "--service-factory",
        default=None,
        help="Optional 'module:callable' factory for custom DaemonService",
    )
    args = parser.parse_args(argv)
    factory_spec = args.service_factory or os.environ.get("AIWIKI_DAEMON_SERVICE_FACTORY")
    factory = _load_service_factory(factory_spec) if factory_spec else None
    run_daemon(args.vault, service_factory=factory)
