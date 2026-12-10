"""Lark CLI subprocess wrapper, token extraction, and media archival helpers."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable

from aiwiki.fs_utils import archive_bytes_dedup, sanitize_segment
from feishu_lib.whiteboard import trim_whiteboard_whitespace

_TOKEN_URL_RE = re.compile(r"/(?:docx|wiki)/([A-Za-z0-9]+)")
_FOLDER_URL_RE = re.compile(r"/drive/folder/([A-Za-z0-9]+)")
_WIKI_URL_RE = re.compile(r"/wiki/([A-Za-z0-9]+)")
_FEISHU_TYPED_URL_RE = re.compile(
    r"/(docx|doc|sheets|base|slides|mindnotes|file|drive/folder)/([A-Za-z0-9]+)"
)
_EXT_RE = re.compile(r"^\.[a-zA-Z0-9]{1,16}$")
_SUPPORTED_MEDIA_TYPES = frozenset({"image", "media", "whiteboard", "file"})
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
    orig_name: str | None = None,
    default_ext: str = ".png",
) -> str:
    """Archive a local media file into bucket_dir with SHA-256 deduplication."""
    dest_path, _, _ = archive_bytes_dedup(
        src_file.read_bytes(),
        orig_name or src_file.name,
        bucket_dir,
        default_stem="asset",
        default_ext=default_ext,
    )
    return f"{attachments_rel_prefix}/{bucket}/{dest_path.name}"


def _clean_opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _extract_xml_title(xml_content: str) -> str | None:
    if not xml_content or "<title" not in xml_content:
        return None
    try:
        root = ET.fromstring(f"<doc>{xml_content}</doc>")
    except ET.ParseError:
        match = re.search(r"<title[^>]*>(.*?)</title>", xml_content, flags=re.DOTALL)
        if match:
            stripped = re.sub(r"<[^>]+>", "", match.group(1)).strip()
            return stripped or None
        return None
    title_el = root.find("title")
    if title_el is None:
        return None
    text = "".join(title_el.itertext()).strip()
    return text or None


def _first_present_str(mapping: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        val = _clean_opt_str(mapping.get(key))
        if val is not None:
            return val
    return None


def fetch_feishu_doc_with_meta(
    doc_ref: str,
    *,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch Feishu document XML and normalized metadata via `lark-cli docs +fetch`."""
    raw_ref = str(doc_ref or "").strip()
    doc_token = extract_doc_token(raw_ref)
    runner = run_lark_fn or run_lark_json
    fetched = runner(
        ["docs", "+fetch", "--as", "user", "--doc", doc_ref, "--format", "json"],
        timeout=60.0,
    )
    if not isinstance(fetched, dict):
        raise RuntimeError(
            f"Unexpected lark-cli response type: {type(fetched).__name__}"
        )
    raw_data = fetched.get("data")
    raw_data_dict = raw_data if isinstance(raw_data, dict) else {}
    doc_data = raw_data_dict.get("document")
    if not isinstance(doc_data, dict):
        doc_data = {}

    xml_content = str(doc_data.get("content") or raw_data_dict.get("content") or "")
    resolved_token = (
        _first_present_str(doc_data, ("document_id", "doc_token", "token"))
        or _first_present_str(raw_data_dict, ("document_id", "doc_token"))
        or doc_token
    )
    title = (
        _first_present_str(doc_data, ("title", "name"))
        or _first_present_str(raw_data_dict, ("title", "name"))
        or _extract_xml_title(xml_content)
    )
    revision_id = _first_present_str(
        doc_data, ("revision_id", "revision")
    ) or _first_present_str(raw_data_dict, ("revision_id", "revision"))
    modified_keys = (
        "modified_time",
        "modify_time",
        "latest_modify_time",
        "edit_time",
        "obj_edit_time",
        "updated_at",
        "update_time",
    )
    modified_time = _first_present_str(doc_data, modified_keys) or _first_present_str(
        raw_data_dict, modified_keys
    )
    resp_url = _first_present_str(doc_data, ("url",)) or _first_present_str(
        raw_data_dict, ("url",)
    )
    if resp_url is not None:
        url: str | None = resp_url
    elif raw_ref.startswith(("http://", "https://")):
        url = raw_ref
    elif resolved_token:
        url = f"https://feishu.cn/docx/{resolved_token}"
    else:
        url = None

    return {
        "title": title,
        "xml_content": xml_content,
        "doc_token": resolved_token,
        "revision_id": revision_id,
        "modified_time": modified_time,
        "url": url,
        "raw": fetched,
    }


def fetch_feishu_doc(
    doc_or_url: str,
    *,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> tuple[str, str, str]:
    """Fetch Feishu document XML via lark-cli and return `(doc_token, xml_content, source_url)`."""
    meta = fetch_feishu_doc_with_meta(doc_or_url, run_lark_fn=run_lark_fn)
    stripped = doc_or_url.strip()
    if stripped.startswith(("http://", "https://")):
        source_url = stripped
    else:
        source_url = meta["url"] or f"https://feishu.cn/docx/{meta['doc_token']}"
    return meta["doc_token"], meta["xml_content"], source_url


def _extract_safe_basename_parts(raw_name: str | None) -> tuple[str, str]:
    """Return `(sanitized_stem, sanitized_ext)` from a raw attachment filename."""
    cleaned = str(raw_name or "").strip().replace("\\", "/")
    if not cleaned:
        return "", ""
    leaf = Path(cleaned).name
    if not leaf or leaf in (".", ".."):
        return "", ""
    path_obj = Path(leaf)
    raw_ext = path_obj.suffix.split("?", 1)[0].split("#", 1)[0].strip().lower()
    ext = raw_ext if _EXT_RE.fullmatch(raw_ext) else ""
    raw_stem = path_obj.stem if ext else leaf
    stem = sanitize_segment(raw_stem, default="")
    return stem, ext


def _build_file_archive_name(
    idx: int,
    safe_tok: str,
    saved: Path,
    filename: str | None,
    raw_data: dict[str, Any] | None,
) -> str:
    """Build a sanitized archive filename preserving extension and cache token prefix."""
    resp_name = (
        _first_present_str(raw_data, ("file_name", "filename", "name"))
        if isinstance(raw_data, dict)
        else None
    )
    hint_stem, hint_ext = _extract_safe_basename_parts(filename)
    resp_stem, resp_ext = _extract_safe_basename_parts(resp_name)
    saved_stem, saved_ext = _extract_safe_basename_parts(saved.name)

    ext = ""
    if saved_ext and saved_ext not in (".bin", ".tmp"):
        ext = saved_ext
    elif hint_ext:
        ext = hint_ext
    elif resp_ext:
        ext = resp_ext
    elif saved_ext:
        ext = saved_ext

    prefix = f"file-{idx}-{safe_tok}" if safe_tok else f"file-{idx}"
    chosen_stem = hint_stem or resp_stem
    if not chosen_stem and saved_stem and not saved_stem.startswith(prefix):
        chosen_stem = saved_stem
    stem = f"{prefix}-{chosen_stem}" if chosen_stem else prefix
    return f"{stem}{ext}"


def download_media_item(
    token: str,
    media_type: str,
    idx: int,
    tmp_dir: Path,
    bucket_dir: Path,
    bucket: str,
    *,
    filename: str | None = None,
    attachments_rel_prefix: str = "../attachments",
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Download and archive a Feishu image, whiteboard, or file attachment."""
    clean_token = str(token or "").strip()
    if not clean_token:
        raise ValueError("Media token must not be empty")
    if media_type not in _SUPPORTED_MEDIA_TYPES:
        raise ValueError(f"Unsupported media_type: {media_type!r}")

    if bucket_dir.is_dir():
        tok_prefix = clean_token[:8]
        cached = sorted(p for p in bucket_dir.glob(f"*-{tok_prefix}-*") if p.is_file())
        if not cached:
            sanitized_prefix = sanitize_segment(tok_prefix, default="asset")
            if sanitized_prefix != tok_prefix:
                cached = sorted(
                    p for p in bucket_dir.glob(f"*-{sanitized_prefix}-*") if p.is_file()
                )
        if cached:
            return token, f"{attachments_rel_prefix}/{bucket}/{cached[0].name}"

    safe_tok = clean_token[:8].replace("/", "_").replace("\\", "_")
    out_prefix = tmp_dir / f"{media_type}-{idx}-{safe_tok}"
    args = ["docs", "+media-download", "--as", "user", "--token", clean_token, "--output", str(out_prefix)]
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
    if media_type == "file":
        safe_archive_tok = sanitize_segment(safe_tok, default="asset")
        orig_name = _build_file_archive_name(
            idx, safe_archive_tok, saved, filename, raw_data if isinstance(raw_data, dict) else None
        )
        return token, archive_file_dedup(
            saved,
            bucket_dir,
            bucket,
            attachments_rel_prefix=attachments_rel_prefix,
            orig_name=orig_name,
            default_ext="",
        )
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
    if not isinstance(res, dict):
        return {}
    data = res.get("data")
    if isinstance(data, dict):
        node = data.get("node")
        if isinstance(node, dict):
            return node
        return data
    if isinstance(res.get("node"), dict):
        return res["node"]
    if any(k in res for k in ("node_token", "obj_token", "space_id")):
        return res
    return {}


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _non_wiki_target(raw: str) -> dict[str, Any]:
    obj_type: str | None = None
    obj_token: str | None = None
    match = _FEISHU_TYPED_URL_RE.search(raw)
    if match:
        raw_kind, obj_token = match.group(1), match.group(2)
        obj_type = {
            "drive/folder": "folder",
            "sheets": "sheet",
            "base": "bitable",
            "mindnotes": "mindnote",
        }.get(raw_kind, raw_kind)
    return {
        "is_wiki": False,
        "node_token": "",
        "obj_token": obj_token,
        "obj_type": obj_type,
        "title": None,
        "has_child": False,
        "should_recurse": False,
    }


def detect_feishu_wiki_target(
    url_or_token: str,
    *,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inspect a Feishu Wiki URL or node token and return structured recursion metadata."""
    raw = str(url_or_token or "").strip()
    if not raw:
        return _non_wiki_target("")

    is_http = raw.startswith(("http://", "https://"))
    wiki_match = _WIKI_URL_RE.search(raw)
    if is_http and wiki_match is None:
        return _non_wiki_target(raw)

    try:
        node = get_wiki_node(raw, run_lark_fn=run_lark_fn)
    except RuntimeError:
        return _non_wiki_target(raw)

    if not isinstance(node, dict) or not node:
        return _non_wiki_target(raw)

    node_token = _first_present_str(node, ("node_token", "wiki_token", "token")) or (
        wiki_match.group(1) if wiki_match and any(k in node for k in ("obj_token", "space_id", "title", "has_child", "has_children")) else ""
    )
    if not node_token:
        return _non_wiki_target(raw)

    obj_token = _first_present_str(node, ("obj_token", "document_id", "doc_token"))
    raw_obj_type = _first_present_str(node, ("obj_type", "type"))
    obj_type = raw_obj_type.lower() if raw_obj_type else None
    title = _first_present_str(node, ("title", "name"))
    raw_has_child = node.get("has_child")
    if raw_has_child is None:
        raw_has_child = node.get("has_children")
    has_child = _coerce_bool(raw_has_child)
    return {
        "is_wiki": True,
        "node_token": node_token,
        "obj_token": obj_token,
        "obj_type": obj_type,
        "title": title,
        "has_child": has_child,
        "should_recurse": has_child,
    }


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
