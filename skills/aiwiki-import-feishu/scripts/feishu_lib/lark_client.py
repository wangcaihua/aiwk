"""Lark CLI subprocess wrapper, token extraction, and media archival helpers."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable

from aiwiki.fs_utils import archive_bytes_dedup, sanitize_segment
from feishu_lib.whiteboard import trim_whiteboard_whitespace

_TOKEN_URL_RE = re.compile(r"/(?:docx|wiki)/([A-Za-z0-9]+)")
_FOLDER_URL_RE = re.compile(r"/drive/folder/([A-Za-z0-9]+)")
_WIKI_URL_RE = re.compile(r"/wiki/([A-Za-z0-9]+)")
_TRANSIENT_LARK_MARKERS = (
    "429",
    "99991400",
    "rate limit",
    "frequency limit",
    "too many requests",
    "timeout",
    "timed out",
    "502",
    "503",
    "504",
    "econnreset",
    "etimedout",
    "temporarily unavailable",
    "connection reset",
    "service unavailable",
)


def _is_transient_lark_error(text: str) -> bool:
    """Return True if an error message matches a known transient Lark CLI failure."""
    lowered = (text or "").lower()
    return any(marker in lowered for marker in _TRANSIENT_LARK_MARKERS)


def _backoff_delay(attempt: int, base_delay: float, max_delay: float) -> float:
    return min(max_delay, base_delay * (2**attempt) * random.uniform(0.75, 1.25))


def _parse_lark_stdout(raw_stdout: str) -> dict[str, Any]:
    stdout = (raw_stdout or "").strip()
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start == -1 or end <= start:
        raise RuntimeError(f"lark-cli returned non-JSON output: {stdout[:300]}")
    try:
        data = json.loads(stdout[start : end + 1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"lark-cli returned malformed JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"lark-cli returned non-object JSON: {type(data).__name__}")
    return data


def _lark_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("LARK_CLI_NO_PROXY", "1")
    env.setdefault("LARKSUITE_CLI_NO_UPDATE_NOTIFIER", "1")
    env.setdefault("LARKSUITE_CLI_NO_SKILLS_NOTIFIER", "1")
    return env


def run_lark_json(
    args: list[str],
    timeout: float = 60.0,
    *,
    max_retries: int = 2,
    base_delay: float = 0.25,
    max_delay: float = 5.0,
) -> dict[str, Any]:
    """Run `lark-cli` with transient-failure retries, JSON parsing, and error checks."""
    lark_bin = os.environ.get("AIWIKI_LARK_CLI", "lark-cli").strip() or "lark-cli"
    retries = max(0, max_retries)
    for attempt in range(retries + 1):
        try:
            proc = subprocess.run(
                [lark_bin, *args],
                capture_output=True,
                text=True,
                env=_lark_env(),
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"lark-cli executable not found: {lark_bin!r}") from exc
        except subprocess.TimeoutExpired as exc:
            if attempt < retries:
                time.sleep(_backoff_delay(attempt, base_delay, max_delay))
                continue
            raise RuntimeError(
                f"lark-cli timed out after {timeout}s ({retries + 1} attempts)"
            ) from exc
        except OSError as exc:
            if attempt < retries:
                time.sleep(_backoff_delay(attempt, base_delay, max_delay))
                continue
            raise RuntimeError(f"lark-cli OS error: {exc}") from exc

        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "").strip()
            if _is_transient_lark_error(msg) and attempt < retries:
                time.sleep(_backoff_delay(attempt, base_delay, max_delay))
                continue
            raise RuntimeError(f"lark-cli failed (exit {proc.returncode}): {msg}")

        data = _parse_lark_stdout(proc.stdout or "")
        if data.get("ok") is False:
            err_msg = str(data.get("error") or data)
            if _is_transient_lark_error(err_msg) and attempt < retries:
                time.sleep(_backoff_delay(attempt, base_delay, max_delay))
                continue
            raise RuntimeError(f"lark-cli error: {data.get('error') or data}")
        return data

    raise RuntimeError("lark-cli failed after retries")


def extract_doc_token(doc_or_url: str) -> str:
    """Extract Feishu docx/wiki token from a URL or raw token string."""
    raw = doc_or_url.strip()
    m = _TOKEN_URL_RE.search(raw)
    if m:
        return m.group(1)
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme in ("http", "https") and parsed.path:
        seg = parsed.path.rstrip("/").rsplit("/", 1)[-1]
        if seg:
            return seg
    return raw


def extract_folder_token(url_or_token: str) -> str | None:
    """Extract Feishu Drive folder token from a `/drive/folder/<token>` URL if present."""
    m = _FOLDER_URL_RE.search(url_or_token.strip())
    return m.group(1) if m else None


def is_feishu_folder_url(url_or_token: str) -> bool:
    """Return True if `url_or_token` is a Feishu Drive folder URL."""
    return extract_folder_token(url_or_token) is not None


def is_feishu_wiki_url(url_or_token: str) -> bool:
    """Return True if `url_or_token` is a Feishu Wiki node URL."""
    return _WIKI_URL_RE.search(url_or_token.strip()) is not None


def compute_attachments_rel_prefix(target_dir: str | None) -> str:
    """Compute relative path prefix from `<vault>/docs/<target_dir>/<doc>.md` to `docs/attachments`."""
    if target_dir is None:
        return "../attachments"
    cleaned = target_dir.replace("\\", "/").strip("/")
    if not cleaned or cleaned == ".":
        return "attachments"
    depth = len([seg for seg in cleaned.split("/") if seg and seg != "."])
    return ("../" * depth) + "attachments" if depth > 0 else "attachments"


def archive_file_dedup(
    src_file: Path,
    bucket_dir: Path,
    bucket: str,
    *,
    attachments_rel_prefix: str = "../attachments",
) -> str:
    """Archive a local media file into bucket_dir with SHA-256 deduplication."""
    dest_path, _, _ = archive_bytes_dedup(
        src_file.read_bytes(),
        src_file.name,
        bucket_dir,
        default_stem="asset",
        default_ext=".png",
    )
    return f"{attachments_rel_prefix}/{bucket}/{dest_path.name}"


def fetch_feishu_doc(
    doc_or_url: str,
    *,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> tuple[str, str, str]:
    """Fetch Feishu document XML via lark-cli and return `(doc_token, xml_content, source_url)`."""
    doc_token = extract_doc_token(doc_or_url)
    source_url = (
        doc_or_url.strip()
        if doc_or_url.strip().startswith(("http://", "https://"))
        else f"https://feishu.cn/docx/{doc_token}"
    )
    runner = run_lark_fn or run_lark_json
    fetched = runner(
        ["docs", "+fetch", "--as", "user", "--doc", doc_or_url, "--format", "json"],
        timeout=60.0,
    )
    if not isinstance(fetched, dict):
        raise RuntimeError(
            f"Unexpected lark-cli response type: {type(fetched).__name__}"
        )
    raw_data = fetched.get("data")
    doc_data = raw_data.get("document") if isinstance(raw_data, dict) else {}
    if not isinstance(doc_data, dict):
        doc_data = {}
    xml_content = str(doc_data.get("content") or "")
    resolved_token = str(doc_data.get("document_id") or doc_token)
    return resolved_token, xml_content, source_url


def download_media_item(
    token: str,
    media_type: str,
    idx: int,
    tmp_dir: Path,
    bucket_dir: Path,
    bucket: str,
    *,
    attachments_rel_prefix: str = "../attachments",
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Download and archive a Feishu image or whiteboard, using bucket_dir cache when present."""
    if token and bucket_dir.is_dir():
        tok_prefix = token[:8]
        cached = sorted(p for p in bucket_dir.glob(f"*-{tok_prefix}-*") if p.is_file())
        if not cached:
            sanitized_prefix = sanitize_segment(tok_prefix, default="asset")
            if sanitized_prefix != tok_prefix:
                cached = sorted(
                    p for p in bucket_dir.glob(f"*-{sanitized_prefix}-*") if p.is_file()
                )
        if cached:
            return token, f"{attachments_rel_prefix}/{bucket}/{cached[0].name}"

    out_prefix = tmp_dir / f"{media_type}-{idx}-{token[:8]}"
    args = ["docs", "+media-download", "--as", "user", "--token", token, "--output", str(out_prefix)]
    if media_type == "whiteboard":
        args.extend(["--type", "whiteboard"])
    runner = run_lark_fn or run_lark_json
    res = runner(args, timeout=60.0)
    raw_data = res.get("data") if isinstance(res, dict) else None
    saved_raw = raw_data.get("saved_path") if isinstance(raw_data, dict) else None
    if saved_raw and Path(saved_raw).is_file():
        saved = Path(saved_raw)
    else:
        candidates = sorted(tmp_dir.glob(f"{out_prefix.name}*"))
        if not candidates:
            raise RuntimeError(f"Downloaded file not found for token {token}")
        saved = candidates[0]
    if media_type == "whiteboard":
        trim_whiteboard_whitespace(saved)
    return token, archive_file_dedup(
        saved, bucket_dir, bucket, attachments_rel_prefix=attachments_rel_prefix
    )


def inspect_feishu_resource(
    url_or_token: str,
    *,
    resource_type: str | None = None,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inspect a Feishu Drive/Wiki URL or token via `lark-cli drive +inspect`."""
    runner = run_lark_fn or run_lark_json
    args = ["drive", "+inspect", "--as", "user", "--url", url_or_token, "--format", "json"]
    if resource_type:
        args.extend(["--type", resource_type])
    res = runner(args, timeout=60.0)
    data = res.get("data") if isinstance(res, dict) else None
    return data if isinstance(data, dict) else {}


def list_drive_folder_items(
    folder_token: str,
    *,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """List all items inside a Feishu Drive folder across pages."""
    runner = run_lark_fn or run_lark_json
    items: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        args = [
            "drive", "files", "list", "--as", "user",
            "--folder-token", folder_token, "--page-size", "200", "--format", "json",
        ]
        if page_token:
            args.extend(["--page-token", page_token])
        res = runner(args, timeout=60.0)
        data = res.get("data") if isinstance(res, dict) and isinstance(res.get("data"), dict) else res
        if not isinstance(data, dict):
            break
        files = data.get("files")
        if isinstance(files, list):
            items.extend(it for it in files if isinstance(it, dict))
        if not data.get("has_more"):
            break
        nxt = str(data.get("next_page_token") or "").strip()
        if not nxt or nxt == page_token:
            break
        page_token = nxt
    return items


def get_wiki_node(
    node_or_url: str,
    *,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch Feishu Wiki node metadata via `lark-cli wiki +node-get`."""
    runner = run_lark_fn or run_lark_json
    res = runner(
        ["wiki", "+node-get", "--as", "user", "--node-token", node_or_url, "--format", "json"],
        timeout=60.0,
    )
    data = res.get("data") if isinstance(res, dict) else None
    if isinstance(data, dict):
        node = data.get("node")
        if isinstance(node, dict):
            return node
        return data
    return {}


def list_wiki_child_nodes(
    space_id: str,
    parent_node_token: str,
    *,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """List child nodes under a Wiki parent node via `lark-cli wiki +node-list --page-all`."""
    runner = run_lark_fn or run_lark_json
    res = runner(
        [
            "wiki", "+node-list", "--as", "user",
            "--space-id", space_id,
            "--parent-node-token", parent_node_token,
            "--page-all", "--format", "json",
        ],
        timeout=60.0,
    )
    data = res.get("data") if isinstance(res, dict) and isinstance(res.get("data"), dict) else res
    if not isinstance(data, dict):
        return []
    raw_items = data.get("items") or data.get("nodes") or []
    return [it for it in raw_items if isinstance(it, dict)] if isinstance(raw_items, list) else []
