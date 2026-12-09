"""Deterministic Markdown linter: broken links, wikilinks, attachments, frontmatter, and table images."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any
import urllib.parse

from aiwiki.fs_utils import (
    ATTACHMENT_EXTS,
    EXTERNAL_SCHEMES,
    atomic_write_text,
    iter_indexable_docs,
    relative_md_link,
    resolve_relative_path,
)
from aiwiki.parsing import (
    iter_lines_with_fence_state,
    parse_str_list,
    scan_headings,
    split_fenced_blocks,
    split_frontmatter,
    strip_code_fences,
)

_MD_LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
_INLINE_CODE_SPAN_RE = re.compile(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)")
_TABLE_PIPE_WIDTH_RE = re.compile(r"!\[[^\]]*\|\s*\d+[^\]]*\]\([^)]+\)")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)


def find_illegal_table_images(markdown: str) -> list[tuple[int, str]]:
    """Return `(1-based line_no, reason)` for illegal image syntax inside Markdown tables."""
    issues: list[tuple[int, str]] = []
    for idx, line, in_fence in iter_lines_with_fence_state(markdown):
        if in_fence:
            continue
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            if _TABLE_PIPE_WIDTH_RE.search(line):
                issues.append((idx + 1, "Illegal Obsidian |width image syntax inside Markdown table"))
            if _HTML_IMG_RE.search(line):
                issues.append((idx + 1, "Illegal inline <img> tag inside Markdown table"))
    return issues


def _norm_title(title: str) -> str:
    return re.sub(r"[\s_\-:：/\\.,，。()（）\[\]]+", "", title.lower())


def _first_h1(body: str) -> str | None:
    for _, level, title in scan_headings(body.splitlines()):
        if level == 1:
            return title
    return None


def _strip_code_and_inline(body: str) -> str:
    return _INLINE_CODE_SPAN_RE.sub("", strip_code_fences(body, preserve_newlines=True))


def _replace_link_targets(prose: str, rewrites: list[tuple[str, str]]) -> str:
    updated = prose
    for old_t, new_t in rewrites:
        updated = updated.replace(f"]({old_t})", f"]({new_t})")
    return updated


def _rewrite_body_links_safe(body: str, rewrites: list[tuple[str, str]]) -> str:
    """Rewrite Markdown link targets only outside fenced code blocks and inline code spans."""
    parts: list[str] = []
    for is_fence, chunk in split_fenced_blocks(body):
        if is_fence:
            parts.append(chunk)
            continue
        start = 0
        for span in _INLINE_CODE_SPAN_RE.finditer(chunk):
            parts.append(_replace_link_targets(chunk[start : span.start()], rewrites))
            parts.append(span.group(0))
            start = span.end()
        parts.append(_replace_link_targets(chunk[start:], rewrites))
    return "".join(parts)


def _collect_doc_index(
    doc_items: list[tuple[Path, str]],
) -> tuple[set[str], dict[str, list[str]], dict[str, list[str]], dict[str, dict[str, Any]]]:
    all_rel_paths: set[str] = set()
    by_stem: dict[str, list[str]] = {}
    by_norm_title: dict[str, list[str]] = {}
    doc_meta: dict[str, dict[str, Any]] = {}

    for abs_path, rel_path in doc_items:
        all_rel_paths.add(rel_path)
        text = abs_path.read_text(encoding="utf-8")
        fm, body = split_frontmatter(text)
        title = str(fm.get("title") or _first_h1(body) or abs_path.stem)
        doc_meta[rel_path] = {"abs_path": abs_path, "text": text, "fm": fm, "body": body}
        by_stem.setdefault(abs_path.stem.lower(), []).append(rel_path)
        if nt := _norm_title(title):
            by_norm_title.setdefault(nt, []).append(rel_path)
        for alias in parse_str_list(fm.get("aliases")):
            if na := _norm_title(alias):
                by_norm_title.setdefault(na, []).append(rel_path)

    return all_rel_paths, by_stem, by_norm_title, doc_meta


def _check_frontmatter_and_tables(
    rel_path: str, fm: dict[str, Any], body: str, issues: list[dict[str, Any]]
) -> None:
    for list_field in ("aliases", "tags"):
        if list_field in fm and not isinstance(fm[list_field], (list, str)):
            issues.append({
                "severity": "error", "code": "invalid_frontmatter", "path": rel_path,
                "field": list_field,
                "message": f"Frontmatter {list_field} must be a list or comma-separated string",
            })
    for lineno, reason in find_illegal_table_images(body):
        issues.append({
            "severity": "error", "code": "illegal_table_image",
            "path": rel_path, "line": lineno, "message": reason,
        })


def _resolve_broken_md_link(
    rel_path: str, raw_target: str, target_decoded: str, anchor: str,
    by_stem: dict[str, list[str]], by_norm_title: dict[str, list[str]],
    fix_links: bool, rewrites: list[tuple[str, str]],
    fixed: list[dict[str, Any]], issues: list[dict[str, Any]],
) -> int:
    stem = Path(target_decoded).stem.lower()
    candidates = by_stem.get(stem, [])
    if len(candidates) != 1:
        candidates = sorted(set(by_norm_title.get(_norm_title(Path(target_decoded).stem), [])))

    if fix_links and len(candidates) == 1:
        dst_rel = candidates[0]
        new_rel = relative_md_link(rel_path, dst_rel)
        new_target = f"{new_rel}#{anchor}" if anchor else new_rel
        rewrites.append((raw_target, new_target))
        fixed.append({
            "path": rel_path, "old_target": raw_target,
            "new_target": new_target, "resolved_to": dst_rel,
        })
        return 0

    issues.append({
        "severity": "error", "code": "broken_link", "path": rel_path,
        "target": raw_target, "suggestions": candidates,
        "message": f"Broken link: {raw_target}",
    })
    return 1


def _check_md_links(
    rel_path: str, stripped_body: str, docs_root: Path, all_rel_paths: set[str],
    by_stem: dict[str, list[str]], by_norm_title: dict[str, list[str]],
    fix_links: bool, issues: list[dict[str, Any]], fixed: list[dict[str, Any]],
) -> tuple[list[tuple[str, str]], int, int]:
    rewrites: list[tuple[str, str]] = []
    broken_count = 0
    missing_att_count = 0

    for m in _MD_LINK_RE.finditer(stripped_body):
        raw_target = m.group(3).strip()
        if not raw_target or raw_target.startswith("#") or raw_target.lower().startswith(EXTERNAL_SCHEMES):
            continue
        target_no_anchor, _, anchor = raw_target.partition("#")
        target_clean = target_no_anchor.split("?", 1)[0].strip()
        if not target_clean:
            continue
        target_decoded = urllib.parse.unquote(target_clean)
        resolved_posix = resolve_relative_path(rel_path, raw_target)
        ext = Path(target_decoded).suffix.lower()
        is_attachment = (
            m.group(1) == "!" or "attachments/" in (resolved_posix or target_decoded)
            or ext in ATTACHMENT_EXTS or ext not in ("", ".md")
        )
        if is_attachment:
            if resolved_posix is None or not (docs_root / resolved_posix).resolve().exists():
                missing_att_count += 1
                issues.append({
                    "severity": "error", "code": "missing_attachment", "path": rel_path,
                    "target": raw_target, "message": f"Missing attachment: {raw_target}",
                })
            continue
        if resolved_posix is not None and (
            resolved_posix in all_rel_paths or f"{resolved_posix}.md" in all_rel_paths
        ):
            continue
        broken_count += _resolve_broken_md_link(
            rel_path, raw_target, target_decoded, anchor,
            by_stem, by_norm_title, fix_links, rewrites, fixed, issues,
        )
    return rewrites, broken_count, missing_att_count


def _check_wikilinks(
    rel_path: str, stripped_body: str, by_stem: dict[str, list[str]],
    by_norm_title: dict[str, list[str]], issues: list[dict[str, Any]],
) -> int:
    broken_count = 0
    for wm in _WIKILINK_RE.finditer(stripped_body):
        raw_wiki = wm.group(1).strip()
        if not raw_wiki:
            continue
        candidates = by_stem.get(Path(raw_wiki).stem.lower(), [])
        if not candidates:
            candidates = sorted(set(by_norm_title.get(_norm_title(raw_wiki), [])))
        if not candidates:
            broken_count += 1
            issues.append({
                "severity": "error", "code": "broken_link", "path": rel_path,
                "target": f"[[{raw_wiki}]]", "message": f"Broken wikilink: [[{raw_wiki}]]",
            })
    return broken_count


def run_lint(vault_root: Path | str, *, fix_links: bool = False) -> dict[str, Any]:
    """Run deterministic structural health checks across `docs/`."""
    vault = Path(vault_root).resolve()
    docs_root = (vault / "docs").resolve()
    doc_items = iter_indexable_docs(vault)

    issues: list[dict[str, Any]] = []
    fixed: list[dict[str, Any]] = []
    all_rel_paths, by_stem, by_norm_title, doc_meta = _collect_doc_index(doc_items)
    broken_links_count = 0
    missing_att_count = 0

    for rel_path, meta in doc_meta.items():
        _check_frontmatter_and_tables(rel_path, meta["fm"], meta["body"], issues)
        stripped_body = _strip_code_and_inline(meta["body"])
        rewrites, broken_md, missing_att = _check_md_links(
            rel_path, stripped_body, docs_root, all_rel_paths,
            by_stem, by_norm_title, fix_links, issues, fixed,
        )
        broken_links_count += broken_md
        missing_att_count += missing_att
        broken_links_count += _check_wikilinks(
            rel_path, stripped_body, by_stem, by_norm_title, issues
        )
        if fix_links and rewrites:
            raw_text, body = meta["text"], meta["body"]
            fm_prefix = raw_text[: len(raw_text) - len(body)]
            updated_text = fm_prefix + _rewrite_body_links_safe(body, rewrites)
            if updated_text != raw_text:
                atomic_write_text(meta["abs_path"], updated_text)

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


def render_lint_output(res: dict[str, Any], *, console: Any | None = None) -> None:
    """Render lint summary and issue table to a Rich console."""
    if console is None:
        from rich.console import Console

        console = Console()
    summary = res["summary"]
    color = "green" if res["ok"] else "yellow"
    console.print(
        f"[{color}]Lint 完成：[/{color}]docs={summary['total_docs']}, "
        f"errors={summary['errors']}, broken_links={summary['broken_links']}, "
        f"missing_attachments={summary['missing_attachments']}, fixed={summary['fixed_links']}"
    )
    if res["issues"]:
        from rich.table import Table

        table = Table(title="Lint 问题清单")
        table.add_column("级别", justify="center")
        table.add_column("类型", style="cyan")
        table.add_column("路径")
        table.add_column("说明")
        for issue in res["issues"]:
            table.add_row(
                str(issue.get("severity", "")),
                str(issue.get("code", "")),
                str(issue.get("path", "")),
                str(issue.get("message", "")),
            )
        console.print(table)
