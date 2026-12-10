"""Stateless filesystem, path validation, hashing, atomic I/O, locking, and git helpers."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl, hashlib, json, os, posixpath, re, subprocess, tempfile, time, unicodedata
from pathlib import Path
from typing import Any, Callable, Iterator
import urllib.parse

from aiwiki.errors import InvalidDocPathError

IGNORED_DIRS = frozenset({".obsidian", "attachments", "stylesheets", ".git"})
ATTACHMENT_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".ico",
    ".pdf", ".mp4", ".mp3", ".wav", ".mov", ".zip", ".tar", ".gz",
})
EXTERNAL_SCHEMES = ("http://", "https://", "mailto:", "tel:", "data:", "javascript:")

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")
_SEGMENT_CLEAN_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def normalize_rel_path(rel_path: str) -> str:
    """Normalize a docs-relative path to POSIX forward slashes without leading './'."""
    p = rel_path.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    p = p.lstrip("/")
    return posixpath.normpath(p) if p else ""


def extract_top_dir(rel_path: str) -> str:
    """Return top-level directory inside docs/ ('' for root-level files)."""
    norm = normalize_rel_path(rel_path)
    return norm.split("/", 1)[0] if "/" in norm else ""


def is_indexable_doc_rel_path(rel_path: str) -> bool:
    """Return True if a docs-relative path is a user Markdown document."""
    norm = normalize_rel_path(rel_path)
    if not norm or not norm.endswith(".md"):
        return False
    parts = norm.split("/")
    return not any(p in IGNORED_DIRS or p.startswith(".") for p in parts[:-1]) and not parts[-1].startswith(".")


def iter_indexable_docs(vault_root: Path | str) -> list[tuple[Path, str]]:
    """Return sorted `(abs_path, rel_path_from_docs)` for user Markdown files in `docs/`."""
    docs_root = (Path(vault_root).resolve() / "docs").resolve()
    if not docs_root.is_dir():
        return []
    found: list[tuple[Path, str]] = []
    for root, dirs, files in os.walk(docs_root):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not d.startswith("."))
        for fname in sorted(files):
            if not fname.endswith(".md") or fname.startswith("."):
                continue
            abs_p = Path(root) / fname
            rel_p = normalize_rel_path(abs_p.relative_to(docs_root).as_posix())
            if is_indexable_doc_rel_path(rel_p):
                found.append((abs_p, rel_p))
    found.sort(key=lambda item: item[1])
    return found


def resolve_vault_doc_path(vault_root: Path | str, raw_path: str) -> tuple[Path, str]:
    """Resolve a doc path to `(abs_target_under_docs, normalized_rel_path)`."""
    raw_str = str(raw_path or "").strip()
    if not raw_str:
        raise InvalidDocPathError(f"Invalid document path: {raw_path!r}")
    docs_root = (Path(vault_root).resolve() / "docs").resolve()
    cand = Path(raw_str)
    if cand.is_absolute():
        abs_target = cand.resolve()
    else:
        norm_p = raw_str.replace("\\", "/")
        while norm_p.startswith("./"):
            norm_p = norm_p[2:]
        norm_p = "" if norm_p == "docs" else (norm_p[5:] if norm_p.startswith("docs/") else norm_p)
        abs_target = (docs_root / norm_p).resolve()
    try:
        rel_posix = abs_target.relative_to(docs_root).as_posix()
    except ValueError as exc:
        raise InvalidDocPathError(f"Document path escapes docs/: {raw_path!r}") from exc
    if not rel_posix or rel_posix == ".":
        raise InvalidDocPathError(f"Document path must point to a file inside docs/: {raw_path!r}")
    return abs_target, normalize_rel_path(rel_posix)


def exact_case_doc_exists(
    vault_root: Path | str,
    raw_path: str,
    *,
    dir_cache: dict[Path, dict[str, str]] | None = None,
) -> bool:
    """Return True iff `raw_path` exists inside `docs/` with exact case on every path segment."""
    vault = Path(vault_root).resolve()
    abs_p, norm_rel = resolve_vault_doc_path(vault, raw_path)
    if not abs_p.is_file():
        return False
    cur = (vault / "docs").resolve()
    for part in Path(norm_rel).parts:
        norm_part = unicodedata.normalize("NFC", part)
        names: list[str] | None = None
        if dir_cache is not None and cur in dir_cache:
            norm_map = dir_cache[cur]
        else:
            try:
                names = os.listdir(cur)
            except OSError:
                return False
            norm_map = {unicodedata.normalize("NFC", name): name for name in names}
            if dir_cache is not None:
                dir_cache[cur] = norm_map
        if norm_part not in norm_map:
            return False
        matched = part if (names is not None and part in names) else norm_map[norm_part]
        cur = cur / matched
    return cur.is_file()


def resolve_relative_path(src_path: str, raw_target: str) -> str | None:
    """Resolve a relative Markdown link target against `src_path` inside `docs/`."""
    target = urllib.parse.unquote(raw_target.strip())
    if not target or target.startswith("#") or target.lower().startswith(EXTERNAL_SCHEMES):
        return None
    target = target.split("#", 1)[0].split("?", 1)[0].strip()
    if not target:
        return None
    src_dir = posixpath.dirname(normalize_rel_path(src_path))
    joined = target.lstrip("/") if target.startswith("/") else (posixpath.join(src_dir, target) if src_dir else target)
    resolved = posixpath.normpath(joined)
    return None if (resolved.startswith("..") or resolved == ".") else resolved


def relative_md_link(from_doc_rel: str, to_doc_rel: str) -> str:
    """Compute a POSIX relative Markdown link from `from_doc_rel` to `to_doc_rel`."""
    from_dir = posixpath.dirname(normalize_rel_path(from_doc_rel)) or "."
    return posixpath.relpath(normalize_rel_path(to_doc_rel), from_dir)


def make_slug(text: str, default: str = "doc") -> str:
    """Convert arbitrary text (ASCII or CJK) into a safe lowercase slug."""
    return _SLUG_CLEAN_RE.sub("-", str(text or "").strip().lower()).strip("-") or default


def sanitize_segment(name: str, default: str | None = None) -> str:
    """Sanitize a single path segment; raise InvalidDocPathError if empty and default is None."""
    cleaned = _SEGMENT_CLEAN_RE.sub("-", str(name or "").strip()).strip("-.")
    if not cleaned or cleaned in (".", ".."):
        if default is None:
            raise InvalidDocPathError(f"Invalid path segment: {name!r}")
        return default
    return cleaned


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _unlink_quiet(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _write_temp_atomic(
    directory: Path, prefix: str, write_fn: Callable[[Any], None], *, mode: str, encoding: str | None = None
) -> str:
    kwargs: dict[str, Any] = {"mode": mode, "dir": str(directory), "prefix": prefix, "suffix": ".tmp", "delete": False}
    if encoding is not None:
        kwargs["encoding"] = encoding
    with tempfile.NamedTemporaryFile(**kwargs) as tmp_file:
        tmp_name = tmp_file.name
        try:
            write_fn(tmp_file)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        except BaseException:
            _unlink_quiet(tmp_name)
            raise
    return tmp_name


def _replace_atomic(tmp_name: str, target: Path) -> None:
    try:
        os.replace(tmp_name, target)
    except BaseException:
        _unlink_quiet(tmp_name)
        raise


def atomic_write_text(path: Path | str, content: str, encoding: str = "utf-8") -> None:
    """Atomically write `content` to `path` via sibling temporary file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = _write_temp_atomic(
        target.parent, f".{target.name}.", lambda fh: fh.write(content), mode="w", encoding=encoding
    )
    _replace_atomic(tmp_name, target)


def _find_dedup_match(bucket_dir: Path, digest: str, size: int) -> Path | None:
    for cand in (*sorted(bucket_dir.glob(f"*-{digest[:8]}*")), *sorted(bucket_dir.iterdir())):
        if not cand.name.startswith(".") and cand.is_file() and cand.stat().st_size == size:
            if sha256_bytes(cand.read_bytes()) == digest:
                return cand.resolve()
    return None


def archive_bytes_dedup(
    data: bytes, orig_name: str, bucket_dir: Path, *, default_stem: str = "asset", default_ext: str = ""
) -> tuple[Path, str, bool]:
    """Archive bytes into `bucket_dir` with SHA-256 deduplication and atomic write."""
    bucket_dir.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(data)
    existing = _find_dedup_match(bucket_dir, digest, len(data))
    if existing is not None:
        return existing, digest, True

    orig_path = Path(orig_name or default_stem)
    stem = sanitize_segment(orig_path.stem or default_stem, default=default_stem)
    ext = orig_path.suffix.lower() if orig_path.suffix else default_ext
    if ext and not ext.startswith("."):
        ext = f".{ext}"

    dest = bucket_dir / f"{stem}-{digest[:8]}{ext}"
    tmp_name = _write_temp_atomic(bucket_dir, f".{stem}.", lambda fh: fh.write(data), mode="wb")
    if dest.exists():
        if dest.is_file() and sha256_bytes(dest.read_bytes()) == digest:
            _unlink_quiet(tmp_name)
            return dest.resolve(), digest, True
        dest = bucket_dir / f"{stem}-{digest[:12]}{ext}"
    _replace_atomic(tmp_name, dest)
    return dest.resolve(), digest, False


def load_json_dict(path: Path, *, strict: bool = False) -> dict[str, Any]:
    """Load a JSON object from `path`, returning `{}` if missing (or invalid when not strict)."""
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        if strict:
            raise ValueError(f"Failed to load JSON object from {path}: {exc}") from exc
        return {}
    if not isinstance(loaded, dict):
        if strict:
            raise ValueError(f"Expected JSON object in {path}, got {type(loaded).__name__}")
        return {}
    return loaded


@contextmanager
def file_lock(lock_path: Path, *, blocking: bool = True, timeout: float = 60.0) -> Iterator[bool]:
    """Acquire an exclusive advisory fcntl lock on `lock_path`."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fd = fh.fileno()
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not blocking:
                    yield False
                    return
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for lock: {lock_path}")
                time.sleep(0.02)
        try:
            yield True
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)


def run_git(cwd: Path | str, args: list[str], *, timeout: int = 10) -> subprocess.CompletedProcess[str] | None:
    """Run a git command inside `cwd`, returning CompletedProcess or None on OS/timeout error."""
    try:
        return subprocess.run(
            ["git", *args], cwd=str(Path(cwd)), capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None


def git_stdout(cwd: Path | str, args: list[str], *, timeout: int = 10) -> str | None:
    """Run git and return stripped stdout if exit code is 0, else None."""
    proc = run_git(cwd, args, timeout=timeout)
    return proc.stdout.strip() if (proc is not None and proc.returncode == 0) else None


def is_git_worktree(cwd: Path | str) -> bool:
    """Return True iff `cwd` is inside a git work tree."""
    return git_stdout(cwd, ["rev-parse", "--is-inside-work-tree"]) == "true"


def default_vault() -> Path:
    """Resolve default vault root: $AIWIKI_VAULT / $AIWIKI_VAULT_ROOT > upward .aiwiki/ > ./wiki_out."""
    for env_key in ("AIWIKI_VAULT", "AIWIKI_VAULT_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return Path(val).expanduser()
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if (parent / ".aiwiki").is_dir():
            return parent
    return Path("wiki_out")


def __getattr__(name: str) -> Any:
    if name in ("download_url_bytes", "is_http_url"):
        from aiwiki import http_utils

        return getattr(http_utils, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
