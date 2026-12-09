"""Stateless vault path, atomic file write, slugging, git, and config utilities."""

from __future__ import annotations

import os
import posixpath
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

import yaml

from aiwiki.parser import normalize_rel_path

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")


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


def make_slug(text: str, default: str = "doc") -> str:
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


def load_vault_config(vault_root: Path | str) -> dict[str, Any]:
    """Load `<vault_root>/.aiwiki/config.yaml` as a dict, returning `{}` if missing or invalid."""
    cfg_path = Path(vault_root) / ".aiwiki" / "config.yaml"
    if not cfg_path.is_file():
        return {}
    try:
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except yaml.YAMLError:
        return {}
