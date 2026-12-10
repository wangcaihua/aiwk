"""Stateless Markdown write/patch with advisory per-doc locking and optional L1/L2 indexing."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from aiwiki.errors import DocumentConflictError, InvalidDocPathError, VaultNotInitializedError
from aiwiki.fs_utils import (
    atomic_write_text,
    file_lock,
    is_indexable_doc_rel_path,
    normalize_rel_path,
    resolve_vault_doc_path,
    sha256_text,
)
from aiwiki.parsing import normalize_math, render_frontmatter, scan_headings, split_frontmatter
from aiwiki.vault.linter import find_illegal_table_images


def _resolve_free_write_target(
    vault_root: Path, doc_path: str, directory: str | None = None
) -> tuple[Path, str]:
    """Resolve an arbitrary relative Markdown path under `docs/` (forbidding reserved dirs/traversal)."""
    raw = str(doc_path or "").strip().strip("/")
    if not raw or ".." in Path(raw).parts:
        raise InvalidDocPathError(f"Invalid document target path: {doc_path!r}")

    if directory:
        dir_clean = normalize_rel_path(directory).strip("/")
        if not dir_clean or ".." in Path(dir_clean).parts:
            raise InvalidDocPathError(f"Invalid directory prefix: {directory!r}")
        if not raw.startswith(f"{dir_clean}/"):
            raw = f"{dir_clean}/{raw}"

    norm = normalize_rel_path(raw)
    if not norm or norm in (".", "..") or norm.startswith(".."):
        raise InvalidDocPathError(f"Invalid document target path: {doc_path!r}")
    if not norm.endswith(".md"):
        norm = f"{norm}.md"

    abs_target, resolved_rel = resolve_vault_doc_path(vault_root, norm)
    if not is_indexable_doc_rel_path(resolved_rel):
        raise InvalidDocPathError(
            f"Cannot write Markdown document inside reserved or hidden path: {resolved_rel!r}"
        )

    return abs_target, resolved_rel


def _first_h1(text: str) -> str | None:
    for _, level, title in scan_headings(text.splitlines()):
        if level == 1:
            return title
    return None


def _split_h2_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    lines = text.splitlines()
    h2_matches = [(idx, title) for idx, level, title in scan_headings(lines) if level == 2]
    if not h2_matches:
        return text, []
    preamble = "\n".join(lines[: h2_matches[0][0]])
    sections: list[tuple[str, str]] = []
    for idx, (start, title) in enumerate(h2_matches):
        end = h2_matches[idx + 1][0] if idx + 1 < len(h2_matches) else len(lines)
        sections.append((title, "\n".join(lines[start:end])))
    return preamble, sections


def _merge_preamble(existing_preamble: str, patch_preamble: str) -> str:
    """Merge patch preamble into existing preamble, preserving existing H1 when patch omits H1."""
    if not patch_preamble.strip():
        return existing_preamble

    patch_lines = patch_preamble.splitlines()
    if any(level == 1 for _, level, _ in scan_headings(patch_lines)):
        return patch_preamble.strip()

    existing_lines = existing_preamble.splitlines()
    first_non_empty = next((i for i, ln in enumerate(existing_lines) if ln.strip()), None)
    first_h1_idx = next(
        (idx for idx, level, _ in scan_headings(existing_lines) if level == 1),
        None,
    )
    if first_h1_idx is not None and first_h1_idx == first_non_empty:
        h1_line = existing_lines[first_h1_idx].rstrip()
        return f"{h1_line}\n\n{patch_preamble.strip()}"
    return patch_preamble.strip()


def _merge_h2_patch(existing_body: str, patch_body: str) -> str:
    """Patch existing markdown body by replacing matching H2 sections and appending new ones."""
    patch_preamble, patch_sections = _split_h2_sections(patch_body)
    if not patch_sections:
        base = existing_body.rstrip()
        addition = patch_body.strip()
        if not addition:
            return f"{base}\n" if base else "\n"
        return f"{base}\n\n{addition}\n" if base else f"{addition}\n"

    existing_preamble, existing_sections = _split_h2_sections(existing_body)
    preamble = _merge_preamble(existing_preamble, patch_preamble)

    sec_map: dict[tuple[str, int], int] = {}
    existing_counts: dict[str, int] = {}
    for i, (title, _) in enumerate(existing_sections):
        lower_title = title.lower()
        occ = existing_counts.get(lower_title, 0)
        existing_counts[lower_title] = occ + 1
        sec_map[(lower_title, occ)] = i

    patch_counts: dict[str, int] = {}
    for title, sec_text in patch_sections:
        lower_title = title.lower()
        occ = patch_counts.get(lower_title, 0)
        patch_counts[lower_title] = occ + 1
        key = (lower_title, occ)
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


def _perform_write(
    target: Path,
    rel_path: str,
    content_fm: dict[str, Any],
    content_body: str,
    frontmatter: dict[str, Any] | None,
    patch: bool,
) -> tuple[dict[str, Any], str]:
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
        merged_fm["title"] = (
            _first_h1(content_body) or _first_h1(existing_body) or Path(rel_path).stem
        )
    caller_provided_updated_at = (
        (frontmatter is not None and "updated_at" in frontmatter)
        or ("updated_at" in content_fm)
    )
    if caller_provided_updated_at and merged_fm.get("updated_at"):
        merged_fm["updated_at"] = str(merged_fm["updated_at"])
    else:
        merged_fm["updated_at"] = date.today().isoformat()

    normalized_body = normalize_math(content_body).strip()
    if patch and existing_body:
        if normalized_body:
            final_body = _merge_h2_patch(existing_body, normalized_body + "\n")
        else:
            stripped_existing = existing_body.strip()
            final_body = (stripped_existing + "\n") if stripped_existing else "\n"
    else:
        final_body = (normalized_body + "\n") if normalized_body else "\n"

    fm_block = render_frontmatter(merged_fm)
    final_text = f"{fm_block}\n{final_body}" if fm_block else final_body
    atomic_write_text(target, final_text)
    return merged_fm, sha256_text(final_text)


def _verify_if_match(target: Path, rel_path: str, if_match: str | None) -> None:
    """Verify optimistic concurrency precondition (`if_match`) inside the document lock."""
    if if_match is None:
        return
    expected = if_match.strip()
    if target.exists():
        actual_sha = sha256_text(target.read_text(encoding="utf-8"))
        if actual_sha == expected or (len(expected) >= 8 and actual_sha.startswith(expected)):
            return
        raise DocumentConflictError(rel_path, expected, actual_sha)
    if expected.lower() not in ("", "none"):
        raise DocumentConflictError(rel_path, expected, None)


def write_markdown(
    vault_root: Path | str,
    path: str,
    content: str,
    *,
    directory: str | None = None,
    frontmatter: dict[str, Any] | None = None,
    patch: bool = False,
    auto_index: bool = True,
    if_match: str | None = None,
) -> dict[str, Any]:
    """Write or patch a Markdown document at any free-form relative path inside `docs/`."""
    vault = Path(vault_root).expanduser().resolve()
    if not (vault / "docs").is_dir():
        raise VaultNotInitializedError(f"{vault}/docs 不存在，请先运行 aiwk init。")
    target, rel_path = _resolve_free_write_target(vault, path, directory=directory)
    content_fm, content_body = split_frontmatter(content)

    table_issues = find_illegal_table_images(content_body)
    if table_issues:
        details = "; ".join(f"line {ln}: {msg}" for ln, msg in table_issues)
        raise ValueError(f"Markdown table image convention violation: {details}")

    lock_path = vault / ".aiwiki" / "locks" / f"{sha256_text(rel_path)[:16]}.lock"
    with file_lock(lock_path):
        _verify_if_match(target, rel_path, if_match)
        merged_fm, sha = _perform_write(
            target, rel_path, content_fm, content_body, frontmatter, patch=patch
        )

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
            from aiwiki.indexing import index_vault

            idx_res = index_vault(vault, paths=[rel_path])
            failed = idx_res.get("failed") or []
            warnings = idx_res.get("warnings") or []
            if failed:
                first_err = failed[0]
                err_msg = first_err.get("error") if isinstance(first_err, dict) else str(first_err)
                result["index_warning"] = str(err_msg)
            elif warnings:
                result["index_warning"] = "; ".join(str(w) for w in warnings)
            else:
                result["indexed"] = True
        except Exception as exc:
            result["index_warning"] = str(exc)

    return result
