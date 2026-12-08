"""Filesystem watcher (watchdog + polling fallback) with debounced fast-track & periodic schedulers."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable

from aiwiki.vault_ops import load_vault_config

_WATCH_IGNORED_DIRS = {".obsidian", "attachments", "stylesheets", "exports"}
DEFAULT_FAST_DEBOUNCE_SECONDS = 20.0
DEFAULT_SLOW_INTERVAL_SECONDS = 900.0
DEFAULT_MEM0_SYNC_INTERVAL_SECONDS = 86400.0


def load_daemon_intervals(vault_root: Path) -> dict[str, float]:
    """Load watcher/scheduler intervals from .aiwiki/config.yaml with safe defaults."""
    cfg = load_vault_config(vault_root)
    result = {
        "fast_debounce_seconds": DEFAULT_FAST_DEBOUNCE_SECONDS,
        "slow_interval_seconds": DEFAULT_SLOW_INTERVAL_SECONDS,
        "mem0_sync_interval_seconds": DEFAULT_MEM0_SYNC_INTERVAL_SECONDS,
    }
    for key in list(result):
        if key in cfg and cfg[key] is not None:
            try:
                result[key] = float(cfg[key])
            except (TypeError, ValueError):
                pass
    return result


def is_watched_markdown_path(docs_dir: Path, raw_path: str) -> bool:
    """Return True if raw_path is a .md file inside docs_dir outside ignored/hidden dirs."""
    if not raw_path or not raw_path.endswith(".md"):
        return False
    try:
        rel = Path(raw_path).resolve().relative_to(docs_dir.resolve())
    except (ValueError, OSError):
        return False
    for part in rel.parts[:-1]:
        if part in _WATCH_IGNORED_DIRS or part.startswith("."):
            return False
    return not rel.name.startswith(".")


class VaultWatcher:
    """Watches <vault_root>/docs with race-free debounced fast-track and periodic schedulers."""

    def __init__(
        self,
        vault_root: Path,
        on_fast_sync: Callable[[], Any],
        on_slow_fuse: Callable[[], Any],
        fast_debounce_seconds: float = DEFAULT_FAST_DEBOUNCE_SECONDS,
        slow_interval_seconds: float = DEFAULT_SLOW_INTERVAL_SECONDS,
        on_mem0_sync: Callable[[], Any] | None = None,
        mem0_sync_interval_seconds: float = DEFAULT_MEM0_SYNC_INTERVAL_SECONDS,
        use_watchdog: bool = True,
        poll_interval: float = 0.5,
        logger: logging.Logger | None = None,
    ) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.docs_dir = self.vault_root / "docs"
        self.on_fast_sync = on_fast_sync
        self.on_slow_fuse = on_slow_fuse
        self.on_mem0_sync = on_mem0_sync
        self.fast_debounce_seconds = max(0.05, float(fast_debounce_seconds))
        self.slow_interval_seconds = float(slow_interval_seconds)
        self.mem0_sync_interval_seconds = float(mem0_sync_interval_seconds)
        self.use_watchdog = use_watchdog
        self.poll_interval = max(0.1, float(poll_interval))
        self.logger = logger or logging.getLogger("aiwiki.watcher")

        self.active = False
        self.backend = "disabled"
        self._stop_event = threading.Event()
        self._timer_lock = threading.Lock()
        self._debounce_timer: threading.Timer | None = None
        self._debounce_gen = 0
        self._observer: Any = None
        self._poll_thread: threading.Thread | None = None
        self._slow_thread: threading.Thread | None = None
        self._mem0_thread: threading.Thread | None = None

    def _schedule_fast_sync(self) -> None:
        with self._timer_lock:
            if self._stop_event.is_set():
                return
            if self._debounce_timer is not None:
                self._debounce_timer.cancel()
            self._debounce_gen += 1
            gen = self._debounce_gen
            timer = threading.Timer(self.fast_debounce_seconds, self._fire_fast_sync, args=(gen,))
            timer.daemon = True
            self._debounce_timer = timer
            timer.start()

    def _fire_fast_sync(self, expected_gen: int) -> None:
        with self._timer_lock:
            if self._stop_event.is_set() or expected_gen != self._debounce_gen:
                return
            self._debounce_timer = None
        try:
            self.on_fast_sync()
        except Exception as exc:
            self.logger.warning("Debounced fast-track sync failed: %s", exc)

    def _snapshot_docs(self) -> dict[str, tuple[int, int]]:
        snap: dict[str, tuple[int, int]] = {}
        if not self.docs_dir.is_dir():
            return snap
        for root, dirs, files in os.walk(self.docs_dir):
            dirs[:] = [d for d in dirs if d not in _WATCH_IGNORED_DIRS and not d.startswith(".")]
            for fname in files:
                if fname.endswith(".md") and not fname.startswith("."):
                    p = Path(root) / fname
                    try:
                        st = p.stat()
                        snap[str(p)] = (st.st_mtime_ns, st.st_size)
                    except OSError:
                        pass
        return snap

    def _polling_loop(self, initial_snapshot: dict[str, tuple[int, int]]) -> None:
        prev = initial_snapshot
        while not self._stop_event.wait(self.poll_interval):
            curr = self._snapshot_docs()
            if curr != prev:
                prev = curr
                self._schedule_fast_sync()

    def _slow_loop(self) -> None:
        while not self._stop_event.wait(self.slow_interval_seconds):
            try:
                self.on_slow_fuse()
            except Exception as exc:
                self.logger.warning("Scheduled slow-track fuse failed: %s", exc)

    def _mem0_loop(self) -> None:
        while not self._stop_event.wait(self.mem0_sync_interval_seconds):
            if self.on_mem0_sync is None:
                return
            try:
                self.on_mem0_sync()
            except Exception as exc:
                self.logger.warning("Scheduled mem0 sync failed: %s", exc)

    def start(self) -> None:
        if self.active:
            return
        self._stop_event.clear()

        started_watchdog = False
        if self.use_watchdog and self.docs_dir.is_dir():
            try:
                from watchdog.events import FileSystemEventHandler
                from watchdog.observers import Observer

                watcher = self

                class _MdHandler(FileSystemEventHandler):
                    def on_any_event(self, event: Any) -> None:
                        if getattr(event, "is_directory", False):
                            return
                        src = getattr(event, "src_path", "")
                        dst = getattr(event, "dest_path", "")
                        if is_watched_markdown_path(watcher.docs_dir, src) or is_watched_markdown_path(
                            watcher.docs_dir, dst
                        ):
                            watcher._schedule_fast_sync()

                obs = Observer()
                obs.schedule(_MdHandler(), str(self.docs_dir), recursive=True)
                obs.daemon = True
                obs.start()
                self._observer = obs
                self.backend = "watchdog"
                started_watchdog = True
            except Exception as exc:
                self.logger.warning("Watchdog unavailable (%s); falling back to polling watcher", exc)

        if not started_watchdog:
            self.backend = "polling"
            initial_snap = self._snapshot_docs()
            self._poll_thread = threading.Thread(
                target=self._polling_loop, args=(initial_snap,), daemon=True
            )
            self._poll_thread.start()

        if self.slow_interval_seconds > 0:
            self._slow_thread = threading.Thread(target=self._slow_loop, daemon=True)
            self._slow_thread.start()

        if self.on_mem0_sync is not None and self.mem0_sync_interval_seconds > 0:
            self._mem0_thread = threading.Thread(target=self._mem0_loop, daemon=True)
            self._mem0_thread.start()

        self.active = True

    def stop(self) -> None:
        self._stop_event.set()
        with self._timer_lock:
            self._debounce_gen += 1
            if self._debounce_timer is not None:
                self._debounce_timer.cancel()
                self._debounce_timer = None
        if self._observer is not None:
            try:
                self._observer.stop()
                self._observer.join(timeout=2.0)
            except Exception:
                pass
            self._observer = None
        for attr in ("_poll_thread", "_slow_thread", "_mem0_thread"):
            thread = getattr(self, attr)
            if thread is not None and thread.is_alive():
                thread.join(timeout=1.5)
            setattr(self, attr, None)
        self.active = False
