"""Deterministic agent-native ingest, PDF parsing, markdown write/read, and lint tools.

Used by aiwiki-daemon, aiwiki CLI, and thin MCP server.
"""

from __future__ import annotations

import hashlib
import os
import re
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

from aiwiki.markdown import normalize_math
from aiwiki.parser import (
    ATTACHMENT_EXTS,
    EXTERNAL_SCHEMES,
    IGNORED_DIRS,
    VALID_ZONES,
    infer_zone,
    normalize_rel_path,
    render_frontmatter,
    resolve_relative_path,
    sha256_text,
    split_frontmatter,
)
from aiwiki.vault_ops import atomic_write_text, relative_md_link, resolve_vault_doc_path

VALID_KINDS = {"topic", "entity", "note", "paper", "feishu", "web", "memory"}
VALID_ENTITY_TYPES = {"concept", "method", "model", "project", "person", "decision", "paper"}
VALID_STATUSES = {"active", "draft", "archived"}

_IGNORED_DIRS = IGNORED_DIRS

_MD_LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
_TABLE_PIPE_WIDTH_RE = re.compile(r"!\[[^\]]*\|\s*\d+[^\]]*\]\([^)]+\)")
_HTML_IMG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n.*?^[ \t]{0,3}\1[ \t]*(?=\n|$)", re.MULTILINE | re.DOTALL)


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
    """Return list of (1-based line_no, reason) for illegal image syntax inside Markdown tables."""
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
        headers={"User-Agent": "aiwiki/0.1 (+https://github.com/aiwiki)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
        content_type = resp.headers.get("Content-Type", "")
    parsed = urllib.parse.urlparse(url)
    filename = Path(urllib.parse.unquote(parsed.path)).name or "download"
    if "." not in filename:
        if "pdf" in content_type.lower():
            filename += ".pdf"
        elif "png" in content_type.lower():
            filename += ".png"
        elif "jpeg" in content_type.lower() or "jpg" in content_type.lower():
            filename += ".jpg"
        elif "webp" in content_type.lower():
            filename += ".webp"
    return data, filename


# ---------------------------------------------------------------------------
# 1. put_media
# ---------------------------------------------------------------------------


def put_media(vault_root: Path, src_path_or_url: str, bucket: str) -> dict[str, Any]:
    """Archive a local file or HTTP(S) URL into docs/attachments/<bucket>/ with SHA-256 dedup."""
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

    # Check existing files in bucket for exact SHA-256 deduplication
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
# 2. parse_pdf
# ---------------------------------------------------------------------------


def parse_pdf(vault_root: Path, path_or_url: str, bucket: str | None = None) -> dict[str, Any]:
    """Archive a local PDF or PDF URL and extract markdown + embedded images via pymupdf/pymupdf4llm."""
    import pymupdf

    vault = Path(vault_root).resolve()

    if bucket is None:
        if _is_url(path_or_url):
            raw_name = Path(urllib.parse.urlparse(path_or_url).path).stem or "paper"
        else:
            raw_name = Path(path_or_url).stem or "paper"
        bucket = _sanitize_segment(raw_name)
    else:
        bucket = _sanitize_segment(bucket)

    archived = put_media(vault, path_or_url, bucket=bucket)
    pdf_abs = Path(archived["abs_path"])
    bucket_dir = vault / "docs" / "attachments" / bucket

    # Extract markdown via pymupdf4llm (fallback to pymupdf page text)
    md_text = ""
    try:
        import pymupdf4llm

        md_text = pymupdf4llm.to_markdown(str(pdf_abs))
    except Exception:
        md_text = ""

    images: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    page_count = 0
    doc_title = ""

    with pymupdf.open(str(pdf_abs)) as doc:
        page_count = len(doc)
        doc_title = (doc.metadata or {}).get("title") or pdf_abs.stem

        if not md_text.strip():
            parts = []
            for idx, page in enumerate(doc, start=1):
                txt = page.get_text("text").strip()
                if txt:
                    parts.append(f"## Page {idx}\n\n{txt}")
            md_text = "\n\n".join(parts)

        for page_idx, page in enumerate(doc, start=1):
            for img_idx, img_info in enumerate(page.get_images(full=True), start=1):
                xref = img_info[0]
                try:
                    extracted = doc.extract_image(xref)
                except Exception:
                    continue
                img_bytes = extracted.get("image")
                if not img_bytes:
                    continue
                img_hash = _sha256_bytes(img_bytes)
                if img_hash in seen_hashes:
                    continue
                seen_hashes.add(img_hash)
                ext = extracted.get("ext", "png")
                img_name = f"fig-p{page_idx}-{img_idx}-{img_hash[:8]}.{ext}"
                img_path = bucket_dir / img_name
                if not img_path.exists():
                    img_path.write_bytes(img_bytes)
                images.append(
                    {
                        "page": page_idx,
                        "rel_path": f"attachments/{bucket}/{img_name}",
                        "abs_path": str(img_path),
                        "width": extracted.get("width", 0),
                        "height": extracted.get("height", 0),
                        "sha256": img_hash,
                    }
                )

    return {
        "source": path_or_url,
        "bucket": bucket,
        "pdf_rel_path": archived["rel_path"],
        "pdf_abs_path": str(pdf_abs),
        "pdf_sha256": archived["sha256"],
        "page_count": page_count,
        "title": doc_title,
        "markdown": md_text.strip(),
        "images": images,
    }


# ---------------------------------------------------------------------------
# 3. write_markdown & read_markdown
# ---------------------------------------------------------------------------


def _record_wiki_ai_sha(state_db: Any | None, rel_path: str, sha: str) -> None:
    """Sync `last_ai_sha256` (or pending cursor before initial sync) for AI-written wiki/ files."""
    if state_db is None:
        return
    if (
        hasattr(state_db, "get_document")
        and hasattr(state_db, "set_last_ai_sha256")
        and state_db.get_document(rel_path) is not None
    ):
        state_db.set_last_ai_sha256(rel_path, sha)
    elif hasattr(state_db, "set_cursor"):
        state_db.set_cursor(f"pending_ai_sha:{rel_path}", sha)


def _resolve_write_target(vault_root: Path, zone: str, slug: str) -> tuple[Path, str, str]:
    """Return (abs_path, rel_path_from_docs, canonical_zone)."""
    zone_clean = normalize_rel_path(zone)
    sub_prefix = ""
    if zone_clean in ("wiki/topics", "wiki/entities"):
        canonical_zone = "wiki"
        sub_prefix = zone_clean.split("/", 1)[1]
    elif zone_clean in VALID_ZONES:
        canonical_zone = zone_clean
    else:
        raise ValueError(f"Invalid zone {zone!r}; must be one of wiki, notes, sources (or wiki/topics, wiki/entities)")

    slug_raw = slug.strip().strip("/")
    if not slug_raw or ".." in Path(slug_raw).parts:
        raise ValueError(f"Invalid slug: {slug!r}")
    slug_clean = normalize_rel_path(slug_raw)
    if not slug_clean or slug_clean.startswith(".."):
        raise ValueError(f"Invalid slug: {slug!r}")
    if not slug_clean.endswith(".md"):
        slug_clean = f"{slug_clean}.md"

    parts = [canonical_zone]
    if sub_prefix and not slug_clean.startswith(f"{sub_prefix}/"):
        parts.append(sub_prefix)
    parts.append(slug_clean)
    abs_path, rel_path = resolve_vault_doc_path(vault_root, "/".join(parts))
    return abs_path, rel_path, canonical_zone


def _find_headings(text: str, level: int) -> list[tuple[int, int, str]]:
    """Find ATX headings of `level` (# or ##) outside fenced code blocks.

    Returns list of (start_offset, end_offset, title_text).
    """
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
    vault_root: Path,
    zone: str,
    slug: str,
    content: str,
    frontmatter: dict[str, Any] | None = None,
    patch: bool = False,
    state_db: Any | None = None,
) -> dict[str, Any]:
    """Write or patch a Markdown document following AIWiki format conventions.

    - Merges frontmatter (existing -> content -> explicit frontmatter)
    - Normalizes math delimiters via aiwiki.markdown.normalize_math
    - Rejects illegal table |width or inline <img> inside Markdown tables
    - Writes atomically via `atomic_write_text` and syncs `last_ai_sha256` on `wiki/` pages
    """
    vault = Path(vault_root).resolve()
    target, rel_path, canonical_zone = _resolve_write_target(vault, zone, slug)

    content_fm, content_body = split_frontmatter(content)

    # Validate table image rules on incoming content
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

    # Ensure required defaults
    if "title" not in merged_fm or not merged_fm["title"]:
        merged_fm["title"] = _first_h1(content_body) or _first_h1(existing_body) or Path(rel_path).stem
    merged_fm.setdefault("zone", canonical_zone)
    merged_fm.setdefault("status", "active")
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
    if canonical_zone == "wiki":
        _record_wiki_ai_sha(state_db, rel_path, sha)

    result: dict[str, Any] = {
        "path": rel_path,
        "abs_path": str(target),
        "zone": canonical_zone,
        "slug": Path(rel_path).stem,
        "frontmatter": merged_fm,
        "sha256": sha,
        "written": True,
        "patched": patch,
    }
    if canonical_zone == "wiki":
        result["ai_sha256"] = sha
    return result


def read_markdown(vault_root: Path, path: str, section: str | None = None) -> dict[str, Any]:
    """Read a full Markdown document or a specific H2 section."""
    target, rel_path = resolve_vault_doc_path(vault_root, path)
    if not target.is_file():
        raise FileNotFoundError(f"Document not found: {rel_path}")

    raw_text = target.read_text(encoding="utf-8")
    fm, body = split_frontmatter(raw_text)
    title = str(fm.get("title") or _first_h1(body) or target.stem)

    matches = _find_headings(body, 2)
    sections = [t for _, _, t in matches]

    if section is None:
        return {
            "path": rel_path,
            "title": title,
            "frontmatter": fm,
            "section": None,
            "sections": sections,
            "content": body.strip(),
        }

    # Find matching H2 section (exact case-insensitive first, then substring)
    sec_lower = section.strip().lower()
    matched_idx: int | None = None
    for idx, (_start, _end, heading_title) in enumerate(matches):
        if heading_title.lower() == sec_lower:
            matched_idx = idx
            break
    if matched_idx is None:
        for idx, (_start, _end, heading_title) in enumerate(matches):
            if sec_lower in heading_title.lower():
                matched_idx = idx
                break

    if matched_idx is None:
        raise KeyError(f"Section {section!r} not found in {rel_path}; available: {sections}")

    start = matches[matched_idx][0]
    end = matches[matched_idx + 1][0] if matched_idx + 1 < len(matches) else len(body)
    return {
        "path": rel_path,
        "title": title,
        "frontmatter": fm,
        "section": matches[matched_idx][2],
        "sections": sections,
        "content": body[start:end].strip(),
    }


# ---------------------------------------------------------------------------
# 4. run_lint
# ---------------------------------------------------------------------------


def _iter_vault_docs(vault_root: Path) -> list[Path]:
    docs_root = (vault_root / "docs").resolve()
    if not docs_root.is_dir():
        return []
    result: list[Path] = []
    for root, dirs, files in os.walk(docs_root):
        dirs[:] = sorted(d for d in dirs if d not in _IGNORED_DIRS and not d.startswith("."))
        for fname in sorted(files):
            if fname.endswith(".md"):
                result.append(Path(root) / fname)
    return result


def _norm_title(title: str) -> str:
    return re.sub(r"[\s_\-:：/\\.,，。()（）\[\]]+", "", title.lower())


# Backward-compatible alias reusing aiwiki.parser.infer_zone
_doc_zone = infer_zone


def _doc_timestamp(meta: dict[str, Any]) -> tuple[str, float]:
    """Return (display_updated_at, comparable_utc_epoch) for staleness comparison."""
    from datetime import datetime as _dt, timezone as _tz

    fm = meta["fm"]
    raw_upd = fm.get("updated_at")
    mtime = meta["abs_path"].stat().st_mtime
    if raw_upd:
        s = str(raw_upd).strip()
        try:
            if len(s) == 10 and s[4] == "-" and s[7] == "-":
                parsed = _dt.strptime(s, "%Y-%m-%d").replace(tzinfo=_tz.utc)
                return s, parsed.timestamp()
            parsed = _dt.fromisoformat(s.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=_tz.utc)
            return s, parsed.timestamp()
        except ValueError:
            pass
    iso = _dt.fromtimestamp(mtime, tz=_tz.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return iso, mtime


def _default_semantic_contradiction_llm(pair_ctx: dict[str, Any]) -> dict[str, Any]:
    """Default LLM contradiction check using aiwiki.llm.chat_json with safe fallback."""
    try:
        from aiwiki.llm import chat_json

        system = (
            "You are a knowledge-base auditor. Given two related wiki pages, determine if they "
            "contain a clear factual contradiction. Respond strictly in JSON: "
            '{"contradiction": true|false, "claim_a": "...", "claim_b": "...", "reason": "..."}.'
        )
        user = (
            f"Page A ({pair_ctx['page_a']} - {pair_ctx['title_a']}):\n"
            f"{pair_ctx['content_a'][:2500]}\n\n"
            f"Page B ({pair_ctx['page_b']} - {pair_ctx['title_b']}):\n"
            f"{pair_ctx['content_b'][:2500]}"
        )
        res = chat_json(system, user)
        return res if isinstance(res, dict) else {"contradiction": False}
    except Exception:
        return {"contradiction": False}


def _run_semantic_lint(
    doc_meta: dict[str, dict[str, Any]],
    resolved_edges: set[tuple[str, str]],
    llm_fn: Any | None = None,
    max_pairs: int = 20,
) -> dict[str, Any]:
    """Detect stale wiki pages (older than linked upstream notes/sources) and cross-page contradictions."""
    zones = {p: infer_zone(p, m["fm"]) for p, m in doc_meta.items()}

    # 1. Stale wiki pages relative to linked upstream sources/ or notes/
    stale_pages: list[dict[str, Any]] = []
    seen_stale: set[tuple[str, str]] = set()
    for src, dst in sorted(resolved_edges):
        if src not in doc_meta or dst not in doc_meta:
            continue
        z_src, z_dst = zones[src], zones[dst]
        wiki_p: str | None = None
        up_p: str | None = None
        if z_src == "wiki" and z_dst in ("sources", "notes"):
            wiki_p, up_p = src, dst
        elif z_dst == "wiki" and z_src in ("sources", "notes"):
            wiki_p, up_p = dst, src
        if wiki_p is None or up_p is None or (wiki_p, up_p) in seen_stale:
            continue
        seen_stale.add((wiki_p, up_p))

        wiki_upd_str, wiki_ts = _doc_timestamp(doc_meta[wiki_p])
        up_upd_str, up_ts = _doc_timestamp(doc_meta[up_p])
        if up_ts > wiki_ts:
            stale_pages.append(
                {
                    "wiki_path": wiki_p,
                    "upstream_path": up_p,
                    "wiki_updated_at": wiki_upd_str,
                    "upstream_updated_at": up_upd_str,
                }
            )

    # 2. Candidate related wiki/ page pairs (directly linked or sharing tags/upstream)
    candidate_pairs: set[tuple[str, str]] = set()
    for src, dst in resolved_edges:
        if src in doc_meta and dst in doc_meta and src != dst:
            if zones[src] == "wiki" and zones[dst] == "wiki":
                a, b = sorted((src, dst))
                candidate_pairs.add((a, b))

    # Also pair wiki pages sharing a tag
    tag_to_wikis: dict[str, list[str]] = {}
    for p, m in doc_meta.items():
        if zones[p] != "wiki":
            continue
        for tag in m["fm"].get("tags") or []:
            if isinstance(tag, str) and tag.strip():
                tag_to_wikis.setdefault(tag.strip().lower(), []).append(p)
    for wikis in tag_to_wikis.values():
        uniq = sorted(set(wikis))
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                candidate_pairs.add((uniq[i], uniq[j]))

    contradictions: list[dict[str, Any]] = []
    checker = llm_fn or _default_semantic_contradiction_llm
    for page_a, page_b in sorted(candidate_pairs)[:max_pairs]:
        ctx = {
            "page_a": page_a,
            "title_a": doc_meta[page_a]["title"],
            "content_a": doc_meta[page_a]["body"],
            "page_b": page_b,
            "title_b": doc_meta[page_b]["title"],
            "content_b": doc_meta[page_b]["body"],
        }
        try:
            raw = checker(ctx)
        except Exception:
            continue
        items: list[dict[str, Any]] = []
        if isinstance(raw, list):
            items = [x for x in raw if isinstance(x, dict)]
        elif isinstance(raw, dict):
            if isinstance(raw.get("contradictions"), list):
                items = [x for x in raw["contradictions"] if isinstance(x, dict)]
            elif raw.get("contradiction"):
                items = [raw]
        for item in items:
            contradictions.append(
                {
                    "page_a": str(item.get("page_a") or page_a),
                    "page_b": str(item.get("page_b") or page_b),
                    "claim_a": str(item.get("claim_a") or ""),
                    "claim_b": str(item.get("claim_b") or ""),
                    "reason": str(item.get("reason") or ""),
                }
            )

    return {
        "stale_pages": stale_pages,
        "contradictions": contradictions,
    }


def run_lint(
    vault_root: Path,
    state_db: Any | None = None,
    fix_links: bool = False,
    semantic: bool = False,
    llm_fn: Any | None = None,
) -> dict[str, Any]:
    """Run deterministic consistency checks across the vault.

    Checks:
    - broken links (Markdown & wikilinks)
    - missing attachments / images
    - orphan pages (0 inlinks, excluding index.md)
    - frontmatter schema validity
    - illegal table |width or inline <img>
    - duplicate normalized titles

    When fix_links=True, safely rewrites uniquely resolvable broken relative Markdown links.
    """
    vault = Path(vault_root).resolve()
    docs_root = (vault / "docs").resolve()
    doc_files = _iter_vault_docs(vault)

    issues: list[dict[str, Any]] = []
    fixed: list[dict[str, Any]] = []

    # Build lookup tables for resolution and duplicate title detection
    all_rel_paths: set[str] = set()
    by_stem: dict[str, list[str]] = {}
    by_norm_title: dict[str, list[str]] = {}
    inlink_counts: dict[str, int] = {}
    resolved_edges: set[tuple[str, str]] = set()

    doc_meta: dict[str, dict[str, Any]] = {}
    for abs_path in doc_files:
        rel_path = normalize_rel_path(abs_path.relative_to(docs_root).as_posix())
        all_rel_paths.add(rel_path)
        inlink_counts.setdefault(rel_path, 0)
        text = abs_path.read_text(encoding="utf-8")
        fm, body = split_frontmatter(text)
        title = str(fm.get("title") or _first_h1(body) or abs_path.stem)
        doc_meta[rel_path] = {"abs_path": abs_path, "text": text, "fm": fm, "body": body, "title": title}

        by_stem.setdefault(abs_path.stem.lower(), []).append(rel_path)
        nt = _norm_title(title)
        if nt:
            by_norm_title.setdefault(nt, []).append(rel_path)
        for alias in fm.get("aliases") or []:
            if isinstance(alias, str) and alias.strip():
                na = _norm_title(alias)
                if na:
                    by_norm_title.setdefault(na, []).append(rel_path)

    # Duplicate normalized titles
    duplicate_count = 0
    for nt, paths in by_norm_title.items():
        unique_paths = sorted(set(paths))
        if len(unique_paths) > 1:
            duplicate_count += 1
            issues.append(
                {
                    "severity": "warning",
                    "code": "duplicate_title",
                    "path": unique_paths[0],
                    "paths": unique_paths,
                    "message": f"Duplicate normalized title/alias ({nt}): {', '.join(unique_paths)}",
                }
            )

    broken_links_count = 0
    missing_att_count = 0

    for rel_path, meta in doc_meta.items():
        abs_path: Path = meta["abs_path"]
        fm: dict[str, Any] = meta["fm"]
        body: str = meta["body"]
        text: str = meta["text"]

        # 1. Frontmatter schema checks
        if "zone" in fm and fm["zone"] not in VALID_ZONES:
            issues.append(
                {
                    "severity": "error",
                    "code": "invalid_frontmatter",
                    "path": rel_path,
                    "field": "zone",
                    "message": f"Invalid frontmatter zone: {fm['zone']!r}",
                }
            )
        if "kind" in fm and fm["kind"] not in VALID_KINDS:
            issues.append(
                {
                    "severity": "error",
                    "code": "invalid_frontmatter",
                    "path": rel_path,
                    "field": "kind",
                    "message": f"Invalid frontmatter kind: {fm['kind']!r}",
                }
            )
        if "entity_type" in fm and fm["entity_type"] not in VALID_ENTITY_TYPES:
            issues.append(
                {
                    "severity": "error",
                    "code": "invalid_frontmatter",
                    "path": rel_path,
                    "field": "entity_type",
                    "message": f"Invalid frontmatter entity_type: {fm['entity_type']!r}",
                }
            )
        if "status" in fm and fm["status"] not in VALID_STATUSES:
            issues.append(
                {
                    "severity": "error",
                    "code": "invalid_frontmatter",
                    "path": rel_path,
                    "field": "status",
                    "message": f"Invalid frontmatter status: {fm['status']!r}",
                }
            )
        if "aliases" in fm and not isinstance(fm["aliases"], list):
            issues.append(
                {
                    "severity": "error",
                    "code": "invalid_frontmatter",
                    "path": rel_path,
                    "field": "aliases",
                    "message": "Frontmatter aliases must be a list",
                }
            )

        # 2. Illegal table |width or <img>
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

        # 3. Markdown links & attachments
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

            # Document link (exclude self-links from inlink counts)
            if resolved_posix is not None and resolved_posix in all_rel_paths:
                if resolved_posix != rel_path:
                    inlink_counts[resolved_posix] = inlink_counts.get(resolved_posix, 0) + 1
                resolved_edges.add((rel_path, resolved_posix))
                continue
            if resolved_posix is not None and f"{resolved_posix}.md" in all_rel_paths:
                dst = f"{resolved_posix}.md"
                if dst != rel_path:
                    inlink_counts[dst] = inlink_counts.get(dst, 0) + 1
                resolved_edges.add((rel_path, dst))
                continue

            # Broken doc link: try to resolve uniquely for --fix-links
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
                inlink_counts[dst_rel] = inlink_counts.get(dst_rel, 0) + 1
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

        # 4. Wikilinks
        for wm in _WIKILINK_RE.finditer(stripped_body):
            raw_wiki = wm.group(1).strip()
            if not raw_wiki:
                continue
            stem = Path(raw_wiki).stem.lower()
            candidates = by_stem.get(stem, [])
            if not candidates:
                candidates = sorted(set(by_norm_title.get(_norm_title(raw_wiki), [])))
            if candidates:
                if candidates[0] != rel_path:
                    inlink_counts[candidates[0]] = inlink_counts.get(candidates[0], 0) + 1
                resolved_edges.add((rel_path, candidates[0]))
            else:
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
                if infer_zone(rel_path, fm) == "wiki":
                    _record_wiki_ai_sha(state_db, rel_path, sha256_text(updated_text))

    # 5. Orphans (0 incoming links, excluding index.md)
    orphan_paths: list[str] = []
    used_db = False
    if not fix_links and state_db is not None and hasattr(state_db, "list_orphans"):
        try:
            db_orphans = state_db.list_orphans()
            used_db = True
            for item in db_orphans:
                p = item["path"] if isinstance(item, dict) else str(item)
                if p != "index.md" and p in all_rel_paths:
                    orphan_paths.append(p)
        except Exception:
            orphan_paths = []
            used_db = False

    if not used_db:
        orphan_paths = sorted(
            p for p, cnt in inlink_counts.items() if cnt == 0 and p != "index.md"
        )

    for op in orphan_paths:
        issues.append(
            {
                "severity": "info",
                "code": "orphan",
                "path": op,
                "message": f"Orphan document (no incoming links): {op}",
            }
        )

    errors = sum(1 for i in issues if i["severity"] == "error")
    warnings = sum(1 for i in issues if i["severity"] == "warning")

    result: dict[str, Any] = {
        "ok": errors == 0,
        "issues": issues,
        "fixed": fixed,
        "summary": {
            "total_docs": len(doc_files),
            "total_issues": len(issues),
            "errors": errors,
            "warnings": warnings,
            "broken_links": broken_links_count,
            "missing_attachments": missing_att_count,
            "orphans": len(orphan_paths),
            "duplicate_titles": duplicate_count,
            "fixed_links": len(fixed),
        },
    }
    if semantic:
        sem_report = _run_semantic_lint(doc_meta, resolved_edges, llm_fn=llm_fn)
        result["semantic"] = sem_report
        result["summary"]["stale_pages"] = len(sem_report["stale_pages"])
        result["summary"]["contradictions"] = len(sem_report["contradictions"])
    return result
