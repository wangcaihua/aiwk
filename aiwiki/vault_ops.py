"""Shared vault utilities: slugging, relative links, scoped git ops, human-edit guard, config loading, and LLM JSON parsing."""

from __future__ import annotations

import json
import os
import posixpath
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import yaml

from aiwiki.parser import normalize_rel_path, sha256_text
from aiwiki.state_db import StateDB

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")
_CODE_FENCE_JSON_RE = re.compile(
    r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?[ \t]*```", re.DOTALL | re.IGNORECASE
)


def atomic_write_text(path: Path | str, content: str, encoding: str = "utf-8") -> None:
    """Atomically write `content` to `path` via sibling temporary file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_name = tmp_file.name
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def resolve_vault_doc_path(vault_root: Path | str, raw_path: str) -> tuple[Path, str]:
    """Resolve a user-supplied doc path to `(abs_target_under_docs, normalized_rel_path_from_docs)`.

    Validates that the resolved path stays strictly inside `<vault_root>/docs/`.
    """
    raw_str = str(raw_path or "").strip()
    if not raw_str:
        raise ValueError(f"Invalid document path: {raw_path!r}")

    vault = Path(vault_root).resolve()
    docs_root = (vault / "docs").resolve()

    cand = Path(raw_str)
    if cand.is_absolute():
        abs_target = cand.resolve()
    else:
        norm_p = raw_str.replace("\\", "/")
        while norm_p.startswith("./"):
            norm_p = norm_p[2:]
        if norm_p == "docs":
            norm_p = ""
        elif norm_p.startswith("docs/"):
            norm_p = norm_p[5:]
        abs_target = (docs_root / norm_p).resolve()

    try:
        rel_posix = abs_target.relative_to(docs_root).as_posix()
    except ValueError as exc:
        raise ValueError(f"Document path escapes docs/: {raw_path!r}") from exc

    if not rel_posix or rel_posix == ".":
        raise ValueError(f"Document path must point to a file inside docs/: {raw_path!r}")

    return abs_target, normalize_rel_path(rel_posix)


def make_slug(text: str, default: str = "topic") -> str:
    """Convert arbitrary text (ASCII or CJK) into a safe lowercase slug."""
    slug = _SLUG_CLEAN_RE.sub("-", str(text or "").strip().lower()).strip("-")
    return slug or default


def relative_md_link(from_doc_rel: str, to_doc_rel: str) -> str:
    """Compute a POSIX relative Markdown link from `from_doc_rel` to `to_doc_rel` inside docs/."""
    from_dir = posixpath.dirname(normalize_rel_path(from_doc_rel)) or "."
    return posixpath.relpath(normalize_rel_path(to_doc_rel), from_dir)


def git_run(
    vault_root: Path | str,
    args: list[str],
    timeout: int = 10,
) -> subprocess.CompletedProcess[str] | None:
    """Run a git command inside `vault_root`, returning CompletedProcess or None on OS/timeout error."""
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(Path(vault_root)),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def is_git_repo(vault_root: Path | str) -> bool:
    """Return True iff `vault_root` is inside a git work tree."""
    proc = git_run(vault_root, ["rev-parse", "--is-inside-work-tree"])
    return proc is not None and proc.returncode == 0 and proc.stdout.strip() == "true"


def git_file_is_dirty(vault_root: Path | str, rel_from_vault: str) -> bool:
    """Return True iff `rel_from_vault` has uncommitted changes or is untracked."""
    proc = git_run(vault_root, ["status", "--porcelain", "--", rel_from_vault])
    return proc is not None and proc.returncode == 0 and bool(proc.stdout.strip())


def git_commit_scoped(
    vault_root: Path | str,
    rel_paths: list[str],
    message: str,
) -> str | None:
    """Stage and commit ONLY the explicitly listed `docs/wiki/*` or `docs/index.md` paths.

    Uses pathspecs on both `git add -- <files>` and `git commit -m ... -- <files>` so
    any uncommitted or even staged drafts in `notes/` or `sources/` are NEVER committed.
    """
    if not rel_paths or not is_git_repo(vault_root):
        return None

    allowed: list[str] = []
    seen: set[str] = set()
    for p in rel_paths:
        norm = str(p).replace("\\", "/").lstrip("/")
        if not (norm.startswith("docs/wiki/") or norm == "docs/index.md"):
            continue
        if norm not in seen:
            seen.add(norm)
            allowed.append(norm)
    if not allowed:
        return None

    dirty = [p for p in allowed if git_file_is_dirty(vault_root, p)]
    if not dirty:
        return None

    add_proc = git_run(vault_root, ["add", "--", *dirty])
    if add_proc is None or add_proc.returncode != 0:
        return None

    commit_proc = git_run(vault_root, ["commit", "-m", message, "--", *dirty])
    if commit_proc is None or commit_proc.returncode != 0:
        return None

    head_proc = git_run(vault_root, ["rev-parse", "HEAD"])
    return head_proc.stdout.strip() if head_proc and head_proc.returncode == 0 else None


def is_human_edited(
    state_db: StateDB,
    rel_path: str,
    current_content: str,
) -> bool:
    """Return True if `rel_path` has a recorded `last_ai_sha256` that differs from `current_content`."""
    doc_row = state_db.get_document(rel_path)
    if doc_row is None:
        return False
    last_ai_sha = doc_row.get("last_ai_sha256")
    if not last_ai_sha:
        return False
    return sha256_text(current_content) != last_ai_sha


def set_last_ai_sha(state_db: StateDB, rel_path: str, sha: str) -> None:
    """Persist `last_ai_sha256` for `rel_path` in `StateDB`."""
    state_db.set_last_ai_sha256(rel_path, sha)


def snapshot_if_human_edited(
    vault_root: Path | str,
    state_db: StateDB,
    target_path: str,
    current_content: str,
    commits: list[str] | None = None,
    reason_prefix: str = "AI merge",
) -> bool:
    """If `target_path` was edited by a human, create a scoped pre-AI git snapshot of ONLY that file."""
    human_edited = is_human_edited(state_db, target_path, current_content)
    if human_edited:
        norm_target = normalize_rel_path(target_path)
        snap = git_commit_scoped(
            vault_root,
            [f"docs/{norm_target}"],
            f"chore(wiki): snapshot human edit before {reason_prefix} ({norm_target})",
        )
        if snap and commits is not None:
            commits.append(snap)
    return human_edited


class HumanEditGuard:
    """Stateful helper wrapping human-edit detection, pre-AI git snapshots, and `last_ai_sha256` updates."""

    def __init__(self, vault_root: Path | str, state_db: StateDB) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.state_db = state_db

    def is_human_edited(self, rel_path: str, current_content: str) -> bool:
        return is_human_edited(self.state_db, rel_path, current_content)

    def snapshot_if_human_edited(
        self,
        target_path: str,
        current_content: str,
        commits: list[str] | None = None,
        reason_prefix: str = "AI merge",
    ) -> bool:
        return snapshot_if_human_edited(
            self.vault_root,
            self.state_db,
            target_path,
            current_content,
            commits=commits,
            reason_prefix=reason_prefix,
        )

    def record_ai_write(self, rel_path: str, content_or_sha: str, is_sha: bool = False) -> str:
        sha = content_or_sha if is_sha else sha256_text(content_or_sha)
        set_last_ai_sha(self.state_db, rel_path, sha)
        return sha


def load_vault_config(vault_root: Path | str) -> dict[str, Any]:
    """Load `<vault_root>/.aiwiki/config.yaml` as a dict, returning `{}` if missing or invalid."""
    cfg_path = Path(vault_root) / ".aiwiki" / "config.yaml"
    if not cfg_path.is_file():
        return {}
    try:
        parsed = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, yaml.YAMLError):
        return {}


def parse_llm_json(
    raw: dict[str, Any] | list[Any] | str | None,
    default: dict[str, Any] | None = None,
    list_key: str = "items",
) -> dict[str, Any]:
    """Parse an LLM response (dict, list, or JSON/fenced-JSON string) into a dict safely."""
    fallback = dict(default) if default is not None else {}
    if raw is None:
        return fallback
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        return {list_key: raw}
    text = str(raw).strip()
    if not text:
        return fallback
    m = _CODE_FENCE_JSON_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return fallback
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        return {list_key: parsed}
    return fallback
