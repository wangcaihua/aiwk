"""Shared harness for the AIWiki end-to-end suite.

Every test gets a brand-new, git-initialized vault in its own temp directory and
drives the product exactly like a user/agent would:

- ``python -m aiwiki.cli ... --json`` subprocesses (never in-process imports),
- a real auto-started ``aiwiki.daemon`` subprocess (Unix socket + flock),
- real local Qdrant (``AIWIKI_QDRANT_PATH``) and SQLite (``.aiwiki/state.db``).

Zero network is enforced via environment: deterministic offline providers
(``AIWIKI_EMBED_PROVIDER=hash`` / ``AIWIKI_LLM_PROVIDER=echo``), a dead
``BASE_URL`` and dead HTTP(S) proxies, ``HF_HUB_OFFLINE=1``, a mem0 JSON fixture
(``AIWIKI_MEM0_FIXTURE``) and a fake ``lark-cli`` (``AIWIKI_LARK_CLI``).

The daemon is always stopped (and SIGKILLed as a last resort) in teardown.
"""

from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_DIR = Path(__file__).resolve().parent
FAKE_LARK_SCRIPT = E2E_DIR / "fake_lark_cli.py"
PYTHON = sys.executable

DEFAULT_CONFIG: dict[str, Any] = {
    # Long debounce + disabled schedulers keep non-watcher scenarios deterministic:
    # only explicit CLI calls mutate derived state.
    "fast_debounce_seconds": 3600,
    "slow_interval_seconds": 0,
    "mem0_sync_interval_seconds": 0,
}

_DEAD_ENDPOINT = "http://127.0.0.1:9"
# Env vars from the developer shell that must never leak into the product under test.
_SCRUB_ENV = (
    "AIWIKI_DAEMON_SERVICE_FACTORY",
    "AIWIKI_VAULT_ROOT",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "MEM0_API_KEY",
    "PYTEST_ADDOPTS",
    "COV_CORE_SOURCE",
    "COV_CORE_CONFIG",
    "COV_CORE_DATAFILE",
)


class CliError(AssertionError):
    pass


class E2EVault:
    """A temp vault plus helpers to drive the real CLI/daemon against it."""

    def __init__(self, base: Path) -> None:
        self.base = base.resolve()
        self.root = self.base / "vault"
        self.docs = self.root / "docs"
        self.qdrant_path = self.base / "qdrant"
        self.lark_log = self.base / "lark_calls.jsonl"
        self.lark_state = self.base / "lark_state.json"
        self.mem0_fixture = self.base / "mem0_fixture.json"
        self.lark_wrapper = self.base / "bin" / "lark-cli"
        self._make_lark_wrapper()
        self.env = self._build_env()

    # ------------------------------------------------------------------ setup
    def _make_lark_wrapper(self) -> None:
        self.lark_wrapper.parent.mkdir(parents=True, exist_ok=True)
        self.lark_wrapper.write_text(
            f'#!/bin/sh\nexec "{PYTHON}" "{FAKE_LARK_SCRIPT}" "$@"\n', encoding="utf-8"
        )
        self.lark_wrapper.chmod(0o755)

    def _build_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in _SCRUB_ENV}
        env.update(
            {
                "PYTHONPATH": str(REPO_ROOT),
                "PYTHONUNBUFFERED": "1",
                "AIWIKI_EMBED_PROVIDER": "hash",
                "AIWIKI_LLM_PROVIDER": "echo",
                "EMBED_DIMS": "256",
                "AIWIKI_QDRANT_PATH": str(self.qdrant_path),
                "AIWIKI_LARK_CLI": str(self.lark_wrapper),
                "AIWIKI_FAKE_LARK_LOG": str(self.lark_log),
                "AIWIKI_FAKE_LARK_STATE": str(self.lark_state),
                "AIWIKI_MEM0_FIXTURE": str(self.mem0_fixture),
                # Zero network: any accidental remote call fails fast.
                "BASE_URL": f"{_DEAD_ENDPOINT}/v1",
                "API_KEY": "e2e-offline-key",
                "HTTP_PROXY": _DEAD_ENDPOINT,
                "HTTPS_PROXY": _DEAD_ENDPOINT,
                "ALL_PROXY": _DEAD_ENDPOINT,
                "http_proxy": _DEAD_ENDPOINT,
                "https_proxy": _DEAD_ENDPOINT,
                "all_proxy": _DEAD_ENDPOINT,
                "NO_PROXY": "",
                "no_proxy": "",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                # Deterministic git identity for scoped AI commits.
                "GIT_AUTHOR_NAME": "AIWiki E2E",
                "GIT_AUTHOR_EMAIL": "e2e@aiwiki.local",
                "GIT_COMMITTER_NAME": "AIWiki E2E",
                "GIT_COMMITTER_EMAIL": "e2e@aiwiki.local",
                "GIT_CONFIG_NOSYSTEM": "1",
                "MEM0_USER_ID": "e2e",
            }
        )
        return env

    def init(self, config: dict[str, Any] | None = None, commit: bool = True) -> None:
        """`aiwiki init` (real CLI), then config.yaml and an initial git commit."""
        proc = self.run("init", "-o", str(self.root), "--no-daemon")
        if proc.returncode != 0:
            raise CliError(f"aiwiki init failed:\n{proc.stdout}\n{proc.stderr}")
        assert (self.root / ".git").exists(), "init must git-initialize the vault"
        self.git("config", "user.email", "e2e@aiwiki.local")
        self.git("config", "user.name", "AIWiki E2E")
        self.git("config", "commit.gpgsign", "false")
        self.write_config(config)
        if commit:
            self.git("add", "-A")
            self.git("commit", "-q", "-m", "e2e: initial scaffold", "--allow-empty")

    def write_config(self, config: dict[str, Any] | None = None) -> None:
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(config or {})
        path = self.root / ".aiwiki" / "config.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")

    # ---------------------------------------------------------------- process
    def run(
        self,
        *args: str,
        timeout: float = 180.0,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [PYTHON, "-m", "aiwiki.cli", *args]
        return subprocess.run(
            cmd,
            cwd=str(self.base),
            env=self.env,
            capture_output=True,
            text=True,
            timeout=timeout,
            input=input_text,
        )

    def popen(self, *args: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [PYTHON, "-m", "aiwiki.cli", *args],
            cwd=str(self.base),
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def cli_args(self, *args: str, json_out: bool = True) -> list[str]:
        out = [*args, "-o", str(self.root)]
        if json_out:
            out.append("--json")
        return out

    def cli(self, *args: str, timeout: float = 180.0) -> Any:
        """Run `python -m aiwiki.cli <args> -o <vault> --json` and return parsed JSON."""
        proc = self.run(*self.cli_args(*args), timeout=timeout)
        if proc.returncode != 0:
            raise CliError(
                f"aiwiki {' '.join(args)} exited {proc.returncode}\n"
                f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n"
                f"--- daemon.log tail ---\n{self.daemon_log_tail()}"
            )
        return parse_json_output(proc.stdout)

    def cli_fail(self, *args: str, timeout: float = 180.0) -> subprocess.CompletedProcess[str]:
        proc = self.run(*self.cli_args(*args), timeout=timeout)
        assert proc.returncode != 0, f"expected failure for {args}, got:\n{proc.stdout}"
        return proc

    # ---------------------------------------------------------------- helpers
    def sync(self, explain: bool = True) -> dict[str, Any]:
        args = ["sync", "--explain"] if explain else ["sync"]
        return self.cli(*args)

    def search(
        self, query: str, mode: str = "hybrid", scope: str = "all", top_k: int = 5, threshold: float | None = None
    ) -> list[dict[str, Any]]:
        args = ["search", query, "-m", mode, "--scope", scope, "-k", str(top_k)]
        if threshold is not None:
            args += ["--threshold", str(threshold)]
        return self.cli(*args)["results"]

    def write(self, rel: str, text: str) -> Path:
        path = self.docs / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def read(self, rel: str) -> str:
        return (self.docs / rel).read_text(encoding="utf-8")

    def git(self, *args: str, check: bool = True) -> str:
        proc = subprocess.run(
            ["git", *args], cwd=str(self.root), env=self.env, capture_output=True, text=True
        )
        if check and proc.returncode != 0:
            raise CliError(f"git {' '.join(args)} failed: {proc.stderr}")
        return proc.stdout

    def commit_files(self, sha: str) -> list[str]:
        out = self.git("show", "--name-only", "--pretty=format:", sha)
        return [ln.strip() for ln in out.splitlines() if ln.strip()]

    def commit_message(self, sha: str) -> str:
        return self.git("log", "-1", "--pretty=%s", sha).strip()

    # ------------------------------------------------------------- derived db
    @property
    def state_db_path(self) -> Path:
        return self.root / ".aiwiki" / "state.db"

    def query_db(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        uri = f"file:{self.state_db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def chunk_points(self, doc_path: str) -> dict[str, str]:
        """Map h2_title -> qdrant_point_id for a document (from SQLite state)."""
        rows = self.query_db(
            "SELECT h2_title, qdrant_point_id FROM chunks WHERE doc_path = ? ORDER BY seq", (doc_path,)
        )
        return {r["h2_title"]: r["qdrant_point_id"] for r in rows}

    def link_rows(self, src_path: str | None = None) -> list[dict[str, Any]]:
        if src_path is None:
            return self.query_db("SELECT * FROM links ORDER BY src_path, raw_target")
        return self.query_db("SELECT * FROM links WHERE src_path = ? ORDER BY raw_target", (src_path,))

    def lark_calls(self) -> list[list[str]]:
        if not self.lark_log.exists():
            return []
        return [json.loads(ln)["argv"] for ln in self.lark_log.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # ----------------------------------------------------------------- daemon
    def daemon_status(self) -> dict[str, Any]:
        return self.cli("daemon", "status")

    def daemon_processes(self) -> list[int]:
        """PIDs of live `aiwiki.daemon --vault <this vault>` processes (via ps)."""
        out = subprocess.run(
            ["ps", "-axww", "-o", "pid=,stat=,command="], capture_output=True, text=True
        ).stdout
        vault = str(self.root.resolve())
        pids = []
        for line in out.splitlines():
            parts = line.strip().split(None, 2)
            if len(parts) < 3:
                continue
            pid, stat, cmd = parts
            if "Z" in stat:
                continue
            if "aiwiki.daemon" in cmd and f"--vault {vault}" in cmd:
                pids.append(int(pid))
        return pids

    def daemon_log_tail(self, lines: int = 40) -> str:
        log = self.root / ".aiwiki" / "daemon.log"
        if not log.exists():
            return ""
        return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])

    def stop_daemon(self) -> list[str]:
        """Stop via `aiwiki daemon stop`; SIGKILL leftovers. Returns a list of teardown problems."""
        problems: list[str] = []
        if (self.root / ".aiwiki").is_dir():
            try:
                proc = self.run(*self.cli_args("daemon", "stop"), timeout=30)
                if proc.returncode != 0:
                    problems.append(f"`daemon stop` exited {proc.returncode}: {proc.stderr[-500:]}")
            except subprocess.TimeoutExpired:
                problems.append("`daemon stop` timed out")
        deadline = time.monotonic() + 5
        while self.daemon_processes() and time.monotonic() < deadline:
            time.sleep(0.1)
        leftover = self.daemon_processes()
        if leftover:
            problems.append(f"daemon processes survived graceful stop: {leftover}")
        for pid in leftover:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        aiwiki = self.root / ".aiwiki"
        for name in ("daemon.sock", "daemon.pid"):
            p = aiwiki / name
            if p.exists() or p.is_symlink():
                problems.append(f"{name} left behind after stop")
        return problems


def parse_json_output(stdout: str) -> Any:
    text = stdout.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
        if start == -1:
            raise
        return json.loads(text[start:])


def wait_until(predicate: Callable[[], Any], timeout: float = 30.0, interval: float = 0.25, desc: str = "") -> Any:
    deadline = time.monotonic() + timeout
    last_exc: Exception | None = None
    while time.monotonic() < deadline:
        try:
            value = predicate()
            if value:
                return value
        except Exception as exc:  # noqa: BLE001 - keep polling, report last error
            last_exc = exc
        time.sleep(interval)
    raise AssertionError(f"timed out after {timeout}s waiting for {desc or predicate}; last error: {last_exc}")


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.fixture
def vault_factory(tmp_path: Path) -> Iterator[Callable[..., E2EVault]]:
    created: list[E2EVault] = []

    def _make(config: dict[str, Any] | None = None, init: bool = True, name: str = "v") -> E2EVault:
        v = E2EVault(tmp_path / name)
        created.append(v)
        if init:
            v.init(config)
        return v

    yield _make
    problems: list[str] = []
    for v in created:
        problems.extend(v.stop_daemon())
    if problems:
        pytest.fail("unclean daemon teardown: " + "; ".join(problems))


@pytest.fixture
def vault(vault_factory: Callable[..., E2EVault]) -> E2EVault:
    """A fresh, initialized, git-committed vault with deterministic daemon config."""
    return vault_factory()


@pytest.fixture
def helpers() -> Any:
    class _H:
        wait_until = staticmethod(wait_until)
        pid_alive = staticmethod(pid_alive)
        parse_json_output = staticmethod(parse_json_output)

    return _H
