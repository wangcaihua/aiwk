"""Idempotent local background daemon (aiwiki-daemon) package.

Public API re-exported for backward compatibility across CLI, MCP, and tests.
"""

from aiwiki.daemon.client import (
    DAEMON_DIR_NAME,
    DAEMON_VERSION,
    LOCK_FILE,
    LOG_FILE,
    PID_FILE,
    SOCK_FILE,
    DaemonError,
    daemon_logs,
    daemon_request,
    daemon_restart,
    daemon_status,
    daemon_stop,
    ensure_daemon,
)
from aiwiki.daemon.server import DaemonServer, run_daemon
from aiwiki.daemon.service import DaemonService
from aiwiki.daemon.watcher import (
    DEFAULT_FAST_DEBOUNCE_SECONDS,
    DEFAULT_MEM0_SYNC_INTERVAL_SECONDS,
    DEFAULT_SLOW_INTERVAL_SECONDS,
    VaultWatcher,
)

__all__ = [
    "DAEMON_DIR_NAME",
    "DAEMON_VERSION",
    "DEFAULT_FAST_DEBOUNCE_SECONDS",
    "DEFAULT_MEM0_SYNC_INTERVAL_SECONDS",
    "DEFAULT_SLOW_INTERVAL_SECONDS",
    "DaemonError",
    "DaemonServer",
    "DaemonService",
    "LOCK_FILE",
    "LOG_FILE",
    "PID_FILE",
    "SOCK_FILE",
    "VaultWatcher",
    "daemon_logs",
    "daemon_request",
    "daemon_restart",
    "daemon_status",
    "daemon_stop",
    "ensure_daemon",
    "run_daemon",
]
