"""Scenario 8 — robustness: SIGKILL self-heal, 5 concurrent CLI calls start exactly one daemon,
and an MCP stdio round-trip (`python -m aiwiki.mcp_server`) for `wiki_search` and `wiki_write`."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

PYTHON = sys.executable
REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.e2e

DOC = """---
title: Robust Retrieval
zone: wiki
kind: topic
---

# Robust Retrieval

## Overview
DurableTokenAlpha survives daemon crashes because Markdown is the single source of truth.
"""


def _daemon_starts(vault) -> int:
    log = vault.root / ".aiwiki" / "daemon.log"
    if not log.exists():
        return 0
    return log.read_text(encoding="utf-8", errors="replace").count("Daemon started")


def test_sigkill_daemon_self_heals_on_next_cli_call(vault, helpers):
    vault.write("wiki/topics/robust.md", DOC)
    vault.sync()
    pid1 = vault.daemon_status()["pid"]
    assert vault.daemon_processes() == [pid1]

    os.kill(pid1, signal.SIGKILL)
    helpers.wait_until(lambda: not helpers.pid_alive(pid1), timeout=10, desc="daemon to die")
    # stale artifacts are left behind, exactly like a power loss
    assert (vault.root / ".aiwiki" / "daemon.pid").exists()
    assert vault.daemon_status()["running"] is False

    # the very next agent call transparently respawns the daemon, with data intact (Qdrant lock released)
    hits = vault.search("DurableTokenAlpha", mode="keyword")
    assert [h["path"] for h in hits] == ["wiki/topics/robust.md"]
    status = vault.daemon_status()
    assert status["running"] is True and status["pid"] != pid1
    assert vault.daemon_processes() == [status["pid"]]
    # state survived: no re-create on sync, and writes work again
    again = vault.sync()
    assert again["created"] == [] and again["unchanged"] == 2
    w = vault.cli("write", "--zone", "notes", "--slug", "after-crash", "--content", "# After Crash\n\n## Body\nRecoveredTokenBeta.\n")
    assert w["sync"]["created"] == ["notes/after-crash.md"]
    assert [h["path"] for h in vault.search("RecoveredTokenBeta", mode="keyword")] == ["notes/after-crash.md"]

    # SIGTERM path: clean shutdown removes socket/pid, then restart works
    pid2 = vault.daemon_status()["pid"]
    os.kill(pid2, signal.SIGTERM)
    helpers.wait_until(lambda: not helpers.pid_alive(pid2), timeout=15, desc="daemon SIGTERM shutdown")
    assert not (vault.root / ".aiwiki" / "daemon.pid").exists()
    assert vault.cli("daemon", "start")["status"] == "ok"
    stopped = vault.cli("daemon", "stop")
    assert stopped["stopped"] is True
    assert vault.daemon_processes() == []


def test_five_concurrent_cli_calls_start_exactly_one_daemon(vault, helpers):
    parse_json_output = helpers.parse_json_output
    vault.write("wiki/topics/robust.md", DOC)
    assert vault.daemon_processes() == []
    assert _daemon_starts(vault) == 0

    commands = [
        vault.cli_args("search", "DurableTokenAlpha", "-m", "keyword"),
        vault.cli_args("links", "wiki/topics/robust.md"),
        vault.cli_args("read", "wiki/topics/robust.md"),
        vault.cli_args("lint"),
        vault.cli_args("sync"),
    ]
    procs = [vault.popen(*args) for args in commands]
    results = []
    for p in procs:
        out, err = p.communicate(timeout=120)
        results.append((p.returncode, out, err))
    for rc, out, err in results:
        assert rc == 0, f"stdout={out}\nstderr={err}\nlog={vault.daemon_log_tail()}"
        parse_json_output(out)

    assert len(vault.daemon_processes()) == 1, vault.daemon_processes()
    assert _daemon_starts(vault) == 1, vault.daemon_log_tail()
    status = vault.daemon_status()
    assert vault.daemon_processes() == [status["pid"]]
    log = vault.daemon_log_tail(200)
    assert "already" not in log.lower() or "lock" not in log.lower()
    # the concurrent sync landed; data is consistent
    assert [h["path"] for h in vault.search("DurableTokenAlpha", mode="keyword")] == ["wiki/topics/robust.md"]

    # a second burst reuses the running daemon
    procs = [vault.popen(*vault.cli_args("daemon", "start")) for _ in range(5)]
    pids = set()
    for p in procs:
        out, err = p.communicate(timeout=60)
        assert p.returncode == 0, err
        pids.add(parse_json_output(out)["pid"])
    assert pids == {status["pid"]}
    assert _daemon_starts(vault) == 1


async def _mcp_roundtrip(vault):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = dict(vault.env)
    env["AIWIKI_VAULT_ROOT"] = str(vault.root)
    params = StdioServerParameters(
        command=PYTHON, args=["-m", "aiwiki.mcp_server"], env=env, cwd=str(REPO_ROOT)
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), timeout=60)
            tools = {t.name for t in (await session.list_tools()).tools}
            assert tools == {
                "wiki_search",
                "wiki_read",
                "wiki_links",
                "wiki_write",
                "wiki_media_put",
                "wiki_lint",
                "wiki_sync",
                "wiki_fuse",
                "wiki_weave",
            }
            assert "wiki_parse_pdf" not in tools
            assert "wiki_sync_memory" not in tools and "wiki_export_feishu" not in tools

            write_res = await asyncio.wait_for(
                session.call_tool(
                    "wiki_write",
                    {
                        "zone": "notes",
                        "slug": "mcp-note",
                        "content": "# MCP Note\n\n## Body\nMcpRoundTripToken written through the MCP stdio server.\n",
                        "frontmatter": {"title": "MCP Note", "tags": ["mcp"]},
                    },
                ),
                timeout=120,
            )
            assert not write_res.isError, write_res
            written = _tool_json(write_res)

            search_res = await asyncio.wait_for(
                session.call_tool(
                    "wiki_search",
                    {"query": "McpRoundTripToken", "mode": "keyword", "scope": "notes", "vault_root": str(vault.root)},
                ),
                timeout=60,
            )
            assert not search_res.isError, search_res
            found = _tool_json(search_res)
    return written, found


def _tool_json(res):
    if getattr(res, "structuredContent", None):
        data = res.structuredContent
        return data.get("result", data) if isinstance(data, dict) and set(data) == {"result"} else data
    return json.loads(res.content[0].text)


def test_mcp_stdio_roundtrip_write_then_search(vault):
    written, found = asyncio.run(_mcp_roundtrip(vault))
    assert written["path"].endswith("notes/mcp-note.md")
    assert sorted(written["sync"]["created"]) == ["index.md", "notes/mcp-note.md"]
    text = (vault.docs / "notes" / "mcp-note.md").read_text(encoding="utf-8")
    assert "title: MCP Note" in text and "McpRoundTripToken" in text
    paths = [h["payload"]["doc_path"] for h in found["hits"]]
    assert paths and set(paths) == {"notes/mcp-note.md"}
    # the MCP server delegated to the same single daemon the CLI sees
    status = vault.daemon_status()
    assert status["running"] is True
    assert vault.daemon_processes() == [status["pid"]]
    assert [h["path"] for h in vault.search("McpRoundTripToken", mode="keyword")] == ["notes/mcp-note.md"]
    # nothing lingers from the MCP subprocess besides the daemon
    time.sleep(0.2)
