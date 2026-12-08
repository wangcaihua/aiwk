"""Thin FastMCP stdio server for AIWiki.

Exposes agent-native wiki tools (search, read, links, write, media_put,
parse_pdf, lint, sync) and delegates all execution to aiwiki-daemon via
ensure_daemon() + daemon_request().
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from aiwiki.daemon.client import daemon_request, ensure_daemon

server = FastMCP("aiwiki")


def _resolve_vault(vault_root: str | None) -> Path:
    if vault_root:
        return Path(vault_root).expanduser().resolve()
    for env_key in ("AIWIKI_VAULT", "AIWIKI_VAULT_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return Path(val).expanduser().resolve()
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if (parent / ".aiwiki").is_dir():
            return parent
    return Path("wiki_out").resolve()


def _call_daemon(vault_root: str | None, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    vault = _resolve_vault(vault_root)
    ensure_daemon(vault)
    return daemon_request(vault, "POST", endpoint, payload, auto_start=False)


@server.tool()
def wiki_search(
    query: str,
    mode: str = "hybrid",
    scope: str = "all",
    top_k: int = 5,
    threshold: float = 0.35,
    explain: bool = False,
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Hybrid/semantic/keyword search across the AIWiki vault (wiki/notes/sources/all)."""
    return _call_daemon(
        vault_root,
        "/search",
        {
            "query": query,
            "mode": mode,
            "scope": scope,
            "top_k": top_k,
            "threshold": threshold,
            "explain": explain,
        },
    )


@server.tool()
def wiki_read(
    path: str,
    section: str | None = None,
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Read a full Markdown document or a specific H2 section from the vault."""
    payload: dict[str, Any] = {"path": path}
    if section is not None:
        payload["section"] = section
    return _call_daemon(vault_root, "/read", payload)


@server.tool()
def wiki_links(
    path: str,
    hops: int = 1,
    direction: str = "both",
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Query 1-hop or multi-hop graph neighbors of a document from SQLite links."""
    return _call_daemon(
        vault_root,
        "/links",
        {"path": path, "hops": hops, "direction": direction},
    )


@server.tool()
def wiki_write(
    zone: str,
    slug: str,
    content: str,
    frontmatter: dict[str, Any] | None = None,
    patch: bool = False,
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Write or patch a Markdown document following AIWiki conventions and trigger fast-track sync."""
    payload: dict[str, Any] = {
        "zone": zone,
        "slug": slug,
        "content": content,
        "patch": patch,
    }
    if frontmatter is not None:
        payload["frontmatter"] = frontmatter
    return _call_daemon(vault_root, "/write", payload)


@server.tool()
def wiki_media_put(
    src_path_or_url: str,
    bucket: str,
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Download/archive a local file or URL into docs/attachments/<bucket>/ with SHA-256 dedup."""
    return _call_daemon(
        vault_root,
        "/media/put",
        {"src_path_or_url": src_path_or_url, "bucket": bucket},
    )


@server.tool()
def wiki_parse_pdf(
    path_or_url: str,
    bucket: str | None = None,
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Archive a local PDF or PDF URL and extract Markdown text + embedded images."""
    payload: dict[str, Any] = {"path_or_url": path_or_url}
    if bucket is not None:
        payload["bucket"] = bucket
    return _call_daemon(vault_root, "/parse-pdf", payload)


@server.tool()
def wiki_lint(
    fix_links: bool = False,
    semantic: bool = False,
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Run deterministic vault health checks (broken links, orphans, missing attachments, schema)."""
    return _call_daemon(
        vault_root,
        "/lint",
        {"fix_links": fix_links, "semantic": semantic},
    )


@server.tool()
def wiki_sync(
    full: bool = False,
    dry_run: bool = False,
    explain: bool = False,
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Trigger an incremental or full fast-track sync via aiwiki-daemon."""
    return _call_daemon(
        vault_root,
        "/sync",
        {"full": full, "dry_run": dry_run, "explain": explain},
    )


@server.tool()
def wiki_fuse(
    dry_run: bool = False,
    explain: bool = False,
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Trigger slow-track knowledge fusion (consume pending_impacts, merge wiki/, repair links)."""
    return _call_daemon(
        vault_root,
        "/fuse",
        {"dry_run": dry_run, "explain": explain},
    )


@server.tool()
def wiki_sync_memory(
    dry_run: bool = False,
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Sync mem0 long-term memories into docs/wiki/entities/ with evolution logs."""
    return _call_daemon(
        vault_root,
        "/sync-memory",
        {"dry_run": dry_run},
    )


@server.tool()
def wiki_export_feishu(
    file_path: str | None = None,
    topic: str | None = None,
    top_k: int = 5,
    folder_token: str | None = None,
    dry_run: bool = False,
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Export a Markdown file or synthesized topic to Feishu Doc with in-place token binding."""
    return _call_daemon(
        vault_root,
        "/export/feishu",
        {
            "file_path": file_path,
            "topic": topic,
            "top_k": top_k,
            "folder_token": folder_token,
            "dry_run": dry_run,
        },
    )


@server.tool()
def wiki_weave(
    source_paths: list[str] | None = None,
    extract: bool = True,
    autolink: bool = True,
    dry_run: bool = False,
    vault_root: str | None = None,
) -> dict[str, Any]:
    """Extract fine-grained wiki entity entries and deterministically auto-link wiki pages."""
    return _call_daemon(
        vault_root,
        "/weave",
        {
            "source_paths": source_paths,
            "extract": extract,
            "autolink": autolink,
            "dry_run": dry_run,
        },
    )


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
