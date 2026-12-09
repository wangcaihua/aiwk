"""Stateless Markdown write, media archival, section read, and deterministic link/attachment linter."""

from __future__ import annotations

from datetime import date
import hashlib
from pathlib import Path
import re
from typing import Any
import urllib.parse
import urllib.request

from aiwiki.markdown import normalize_math
from aiwiki.parser import (
    ATTACHMENT_EXTS,
    EXTERNAL_SCHEMES,
    normalize_rel_path,
    render_frontmatter,
    resolve_relative_path,
    sha256_text,
    split_frontmatter,
)
from aiwiki.progressive import index_vault, iter_indexable_docs, read_document
from aiwiki.vault_ops import atomic_write_text, relative_md_link, resolve_vault_doc_path

_MD_LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
_TABLE_PIPE_WIDTH_RE = re.compile(r"!\[[^\]]*\|\s*\d+[^\]]*\]\([^)]+\)")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n.*?^[ \t]{0,3}\1[ \t]*(?=\n|$)",
    re.MULTILINE | re.DOTALL,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_url(value: str) -> bool:
    parsed = urllib.parse.urlparse(value)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _sanitize_segment(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-.")
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Invalid path segment: {name!r}")
    return cleaned


def _strip_code_fences(text: str) -> str:
    return _CODE_FENCE_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def _find_illegal_table_images(markdown: str) -> list[tuple[int, str]]:
    """Return list of `(1-based line_no, reason)` for illegal image syntax inside Markdown tables."""
    issues: list[tuple[int, str]] = []
    in_fence = False
    fence_marker = ""
    for lineno, line in enumerate(markdown.splitlines(), start=1):
        stripped = line.strip()
        fence_match = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_match:
            marker = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
            continue
        if in_fence:
            continue
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            if _TABLE_PIPE_WIDTH_RE.search(line):
                issues.append((lineno, "Illegal Obsidian |width image syntax inside Markdown table"))
            if _HTML_IMG_RE.search(line):
                issues.append((lineno, "Illegal inline <img> tag inside Markdown table"))
    return issues


def _download_bytes(url: str, timeout: float = 30.0) -> tuple[bytes, str]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "aiwiki/0.2 (+https://github.com/aiwiki)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
        content_type = resp.headers.get("Content-Type", "")
    parsed = urllib.parse.urlparse(url)
    filename = Path(urllib.parse.unquote(parsed.path)).name or "download"
    if "." not in filename:
        ct_lower = content_type.lower()
        if "pdf" in ct_lower:
            filename += ".pdf"
        elif "png" in ct_lower:
            filename += ".png"
        elif "jpeg" in ct_lower or "jpg" in ct_lower:
            filename += ".jpg"
        elif "webp" in ct_lower:
            filename += ".webp"
    return data, filename


# ---------------------------------------------------------------------------
# 1. put_media
# ---------------------------------------------------------------------------


def put_media(vault_root: Path | str, src_path_or_url: str, bucket: str) -> dict[str, Any]:
    """Archive a local file or HTTP(S) URL into `docs/attachments/<bucket>/` with SHA-256 dedup."""
    vault = Path(vault_root).resolve()
    safe_bucket = _sanitize_segment(bucket)
    bucket_dir = vault / "docs" / "attachments" / safe_bucket
    bucket_dir.mkdir(parents=True, exist_ok=True)

    if _is_url(src_path_or_url):
        data, orig_name = _download_bytes(src_path_or_url)
    else:
        src = Path(src_path_or_url).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Media source not found: {src_path_or_url}")
        data = src.read_bytes()
        orig_name = src.name

    digest = _sha256_bytes(data)

    for existing in sorted(bucket_dir.iterdir()):
        if existing.is_file() and _sha256_bytes(existing.read_bytes()) == digest:
            rel_path = f"attachments/{safe_bucket}/{existing.name}"
            return {
                "rel_path": rel_path,
                "abs_path": str(existing),
                "bucket": safe_bucket,
                "sha256": digest,
                "size": len(data),
                "deduplicated": True,
                "source": src_path_or_url,
            }

    orig_path = Path(orig_name)
    stem = _sanitize_segment(orig_path.stem or "asset")
    ext = orig_path.suffix.lower() if orig_path.suffix else ""
    dest_name = f"{stem}-{digest[:8]}{ext}"
    dest = bucket_dir / dest_name
    dest.write_bytes(data)

    rel_path = f"attachments/{safe_bucket}/{dest_name}"
    return {
        "rel_path": rel_path,
        "abs_path": str(dest),
        "bucket": safe_bucket,
        "sha256": digest,
        "size": len(data),
        "deduplicated": False,
        "source": src_path_or_url,
    }


# ---------------------------------------------------------------------------
# 2. write_markdown & read_markdown
# ---------------------------------------------------------------------------


def _resolve_free_write_target(vault_root: Path, doc_path: str, directory: str | None = None) -> tuple[Path, str]:
    """Resolve an arbitrary relative Markdown path under `docs/` (forbidding `catalog.md` or path traversal)."""
    raw = str(doc_path or "").strip().strip("/")
    if not raw or ".." in Path(raw).parts:
        raise ValueError(f"Invalid document target path: {doc_path!r}")

    if directory:
        dir_clean = normalize_rel_path(directory).strip("/")
        if not dir_clean or ".." in Path(dir_clean).parts:
            raise ValueError(f"Invalid directory prefix: {directory!r}")
        if not raw.startswith(f"{dir_clean}/"):
            raw = f"{dir_clean}/{raw}"

    norm = normalize_rel_path(raw)
    if not norm or norm.startswith(".."):
        raise ValueError(f"Invalid document target path: {doc_path!r}")
    if not norm.endswith(".md"):
        norm = f"{norm}.md"
    if norm.startswith("attachments/") or norm.startswith(".obsidian/"):
        raise ValueError(f"Cannot write Markdown document inside reserved directory: {norm!r}")

    return resolve_vault_doc_path(vault_root, norm)


def _find_headings(text: str, level: int) -> list[tuple[int, int, str]]:
    prefix = "#" * level
    pat = re.compile(rf"^{prefix}[ \t]+(.+?)[ \t]*$")
    results: list[tuple[int, int, str]] = []
    in_fence = False
    fence_char = ""
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        fence_m = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_m:
            ch = fence_m.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_char = ch
            elif ch == fence_char:
                in_fence = False
        elif not in_fence:
            m = pat.match(line.rstrip("\r\n"))
            if m:
                results.append((offset, offset + len(line), m.group(1).strip()))
        offset += len(line)
    return results


def _first_h1(text: str) -> str | None:
    headings = _find_headings(text, 1)
    return headings[0][2] if headings else None


def _merge_h2_patch(existing_body: str, patch_body: str) -> str:
    """Patch existing markdown body by replacing matching H2 sections and appending new ones."""
    patch_matches = _find_headings(patch_body, 2)
    if not patch_matches:
        base = existing_body.rstrip()
        addition = patch_body.strip()
        return f"{base}\n\n{addition}\n" if base else f"{addition}\n"

    def split_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
        matches = _find_headings(text, 2)
        if not matches:
            return text, []
        preamble = text[: matches[0][0]]
        sections: list[tuple[str, str]] = []
        for idx, (start, _end, title) in enumerate(matches):
            sec_end = matches[idx + 1][0] if idx + 1 < len(matches) else len(text)
            sections.append((title, text[start:sec_end]))
        return preamble, sections

    preamble, existing_sections = split_sections(existing_body)
    _, patch_sections = split_sections(patch_body)

    sec_map = {title.lower(): i for i, (title, _) in enumerate(existing_sections)}
    for title, sec_text in patch_sections:
        key = title.lower()
        normalized_sec = sec_text.rstrip() + "\n\n"
        if key in sec_map:
            existing_sections[sec_map[key]] = (title, normalized_sec)
        else:
            sec_map[key] = len(existing_sections)
            existing_sections.append((title, normalized_sec))

    out = preamble.rstrip()
    if out:
        out += "\n\n"
    out += "".join(sec_text.rstrip() + "\n\n" for _, sec_text in existing_sections)
    return out.rstrip() + "\n"


def write_markdown(
    vault_root: Path | str,
    path: str,
    content: str,
    *,
    directory: str | None = None,
    frontmatter: dict[str, Any] | None = None,
    patch: bool = False,
    auto_index: bool = True,
) -> dict[str, Any]:
    """Write or patch a Markdown document at any free-form relative path inside `docs/`."""
    vault = Path(vault_root).resolve()
    target, rel_path = _resolve_free_write_target(vault, path, directory=directory)

    content_fm, content_body = split_frontmatter(content)

    table_issues = _find_illegal_table_images(content_body)
    if table_issues:
        details = "; ".join(f"line {ln}: {msg}" for ln, msg in table_issues)
        raise ValueError(f"Markdown table image convention violation: {details}")

    existing_fm: dict[str, Any] = {}
    existing_body = ""
    if patch and target.exists():
        existing_fm, existing_body = split_frontmatter(target.read_text(encoding="utf-8"))

    merged_fm: dict[str, Any] = {}
    merged_fm.update(existing_fm)
    merged_fm.update(content_fm)
    if frontmatter:
        merged_fm.update(frontmatter)

    if not merged_fm.get("title"):
        merged_fm["title"] = _first_h1(content_body) or _first_h1(existing_body) or Path(rel_path).stem
    merged_fm["updated_at"] = str(merged_fm.get("updated_at") or date.today().isoformat())

    normalized_body = normalize_math(content_body).strip() + "\n"
    if patch and existing_body:
        final_body = _merge_h2_patch(existing_body, normalized_body)
    else:
        final_body = normalized_body

    fm_block = render_frontmatter(merged_fm)
    final_text = f"{fm_block}\n{final_body}" if fm_block else final_body
    atomic_write_text(target, final_text)

    sha = sha256_text(final_text)
    result: dict[str, Any] = {
        "path": rel_path,
        "abs_path": str(target),
        "slug": Path(rel_path).stem,
        "frontmatter": merged_fm,
        "sha256": sha,
        "written": True,
        "patched": patch,
        "indexed": False,
    }

    if auto_index:
        try:
            index_vault(vault, paths=[rel_path])
            result["indexed"] = True
        except Exception as exc:
            result["index_warning"] = str(exc)

    return result


def read_markdown(
    vault_root: Path | str,
    path: str,
    section: str | None = None,
    lines: str | None = None,
) -> dict[str, Any]:
    """Read full Markdown document, specific section path ('H2 > H3'), or line range."""
    return read_document(vault_root, path, section=section, lines=lines)


# ---------------------------------------------------------------------------
# 3. Lean deterministic run_lint (links, attachments, table image syntax)
# ---------------------------------------------------------------------------


def _norm_title(title: str) -> str:
    return re.sub(r"[\s_\-:：/\\.,，。()（）\[\]]+", "", title.lower())


def run_lint(
    vault_root: Path | str,
    *,
    fix_links: bool = False,
) -> dict[str, Any]:
    """Run lean, zero-LLM structural health checks across `docs/`:
    - broken relative Markdown links & wikilinks (with optional `--fix-links`)
    - missing attachments / images
    - illegal Obsidian `|width` or inline `<img>` inside Markdown tables
    - frontmatter `tags` / `aliases` type sanity
    """
    vault = Path(vault_root).resolve()
    docs_root = (vault / "docs").resolve()
    doc_items = iter_indexable_docs(vault)

    issues: list[dict[str, Any]] = []
    fixed: list[dict[str, Any]] = []

    all_rel_paths: set[str] = set()
    by_stem: dict[str, list[str]] = {}
    by_norm_title: dict[str, list[str]] = {}
    doc_meta: dict[str, dict[str, Any]] = {}

    for abs_path, rel_path in doc_items:
        all_rel_paths.add(rel_path)
        text = abs_path.read_text(encoding="utf-8")
        fm, body = split_frontmatter(text)
        title = str(fm.get("title") or _first_h1(body) or abs_path.stem)
        doc_meta[rel_path] = {
            "abs_path": abs_path,
            "text": text,
            "fm": fm,
            "body": body,
            "title": title,
        }
        by_stem.setdefault(abs_path.stem.lower(), []).append(rel_path)
        nt = _norm_title(title)
        if nt:
            by_norm_title.setdefault(nt, []).append(rel_path)
        aliases = fm.get("aliases")
        if isinstance(aliases, list):
            for alias in aliases:
                if isinstance(alias, str) and alias.strip():
                    na = _norm_title(alias)
                    if na:
                        by_norm_title.setdefault(na, []).append(rel_path)

    broken_links_count = 0
    missing_att_count = 0

    for rel_path, meta in doc_meta.items():
        abs_path = meta["abs_path"]
        fm = meta["fm"]
        body = meta["body"]
        text = meta["text"]

        for list_field in ("aliases", "tags"):
            if list_field in fm and not isinstance(fm[list_field], (list, str)):
                issues.append(
                    {
                        "severity": "error",
                        "code": "invalid_frontmatter",
                        "path": rel_path,
                        "field": list_field,
                        "message": f"Frontmatter {list_field} must be a list or comma-separated string",
                    }
                )

        for lineno, reason in _find_illegal_table_images(body):
            issues.append(
                {
                    "severity": "error",
                    "code": "illegal_table_image",
                    "path": rel_path,
                    "line": lineno,
                    "message": reason,
                }
            )

        stripped_body = _strip_code_fences(body)
        rewrites: list[tuple[str, str]] = []

        for m in _MD_LINK_RE.finditer(stripped_body):
            is_img = m.group(1) == "!"
            raw_target = m.group(3).strip()
            if (
                not raw_target
                or raw_target.startswith("#")
                or raw_target.lower().startswith(EXTERNAL_SCHEMES)
            ):
                continue

            target_no_anchor, _, anchor = raw_target.partition("#")
            target_clean = target_no_anchor.split("?", 1)[0].strip()
            if not target_clean:
                continue
            target_decoded = urllib.parse.unquote(target_clean)
            resolved_posix = resolve_relative_path(rel_path, raw_target)
            ext = Path(target_decoded).suffix.lower()

            is_attachment = (
                is_img
                or "attachments/" in (resolved_posix or target_decoded)
                or ext in ATTACHMENT_EXTS
                or ext not in ("", ".md")
            )

            if is_attachment:
                target_exists = (
                    resolved_posix is not None and (docs_root / resolved_posix).resolve().exists()
                )
                if not target_exists:
                    missing_att_count += 1
                    issues.append(
                        {
                            "severity": "error",
                            "code": "missing_attachment",
                            "path": rel_path,
                            "target": raw_target,
                            "message": f"Missing attachment: {raw_target}",
                        }
                    )
                continue

            if resolved_posix is not None and (
                resolved_posix in all_rel_paths or f"{resolved_posix}.md" in all_rel_paths
            ):
                continue

            stem = Path(target_decoded).stem.lower()
            candidates = by_stem.get(stem, [])
            if len(candidates) != 1:
                nt = _norm_title(Path(target_decoded).stem)
                candidates = sorted(set(by_norm_title.get(nt, [])))

            if fix_links and len(candidates) == 1:
                dst_rel = candidates[0]
                new_rel = relative_md_link(rel_path, dst_rel)
                new_target = f"{new_rel}#{anchor}" if anchor else new_rel
                rewrites.append((raw_target, new_target))
                fixed.append(
                    {
                        "path": rel_path,
                        "old_target": raw_target,
                        "new_target": new_target,
                        "resolved_to": dst_rel,
                    }
                )
            else:
                broken_links_count += 1
                issues.append(
                    {
                        "severity": "error",
                        "code": "broken_link",
                        "path": rel_path,
                        "target": raw_target,
                        "suggestions": candidates,
                        "message": f"Broken link: {raw_target}",
                    }
                )

        for wm in _WIKILINK_RE.finditer(stripped_body):
            raw_wiki = wm.group(1).strip()
            if not raw_wiki:
                continue
            stem = Path(raw_wiki).stem.lower()
            candidates = by_stem.get(stem, [])
            if not candidates:
                candidates = sorted(set(by_norm_title.get(_norm_title(raw_wiki), [])))
            if not candidates:
                broken_links_count += 1
                issues.append(
                    {
                        "severity": "error",
                        "code": "broken_link",
                        "path": rel_path,
                        "target": f"[[{raw_wiki}]]",
                        "message": f"Broken wikilink: [[{raw_wiki}]]",
                    }
                )

        if fix_links and rewrites:
            updated_text = text
            for old_t, new_t in rewrites:
                updated_text = updated_text.replace(f"]({old_t})", f"]({new_t})")
            if updated_text != text:
                atomic_write_text(abs_path, updated_text)

    errors = sum(1 for i in issues if i["severity"] == "error")
    warnings = sum(1 for i in issues if i["severity"] == "warning")
    return {
        "ok": errors == 0,
        "issues": issues,
        "fixed": fixed,
        "summary": {
            "total_docs": len(doc_items),
            "total_issues": len(issues),
            "errors": errors,
            "warnings": warnings,
            "broken_links": broken_links_count,
            "missing_attachments": missing_att_count,
            "fixed_links": len(fixed),
        },
    }
