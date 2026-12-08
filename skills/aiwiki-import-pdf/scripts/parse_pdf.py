#!/usr/bin/env python3
"""Standalone, token-saving PDF parser & archiver for the aiwiki-import-pdf skill.

Zero daemon dependency: works with any Agent runtime (Antigravity, Claude Code,
Codex, Cursor, OpenCode, etc.) using only standard library + pymupdf (+ optional pymupdf4llm).

Usage:
    python scripts/parse_pdf.py <pdf_path_or_url> \\
        [--vault <vault_root>] [--bucket <bucket>] [--out-dir <workdir>] \\
        [--min-width 120] [--min-height 80] [--keep-appendix] [--json]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Helpers (ported from aiwiki/ingest_tools.py for standalone portability)
# ---------------------------------------------------------------------------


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


def _download_bytes(url: str, timeout: float = 30.0) -> tuple[bytes, str]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "aiwiki-import-pdf/1.0 (+https://github.com/aiwiki)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
        content_type = resp.headers.get("Content-Type", "")
    parsed = urllib.parse.urlparse(url)
    filename = Path(urllib.parse.unquote(parsed.path)).name or "paper"
    if "." not in filename:
        ct = content_type.lower()
        if "pdf" in ct:
            filename += ".pdf"
        elif "png" in ct:
            filename += ".png"
        elif "jpeg" in ct or "jpg" in ct:
            filename += ".jpg"
        elif "webp" in ct:
            filename += ".webp"
        else:
            filename += ".pdf"
    return data, filename


def archive_pdf(
    src_path_or_url: str,
    bucket_dir: Path,
    bucket: str,
) -> dict[str, Any]:
    """Archive a local PDF or HTTP(S) PDF URL into bucket_dir with SHA-256 deduplication."""
    bucket_dir.mkdir(parents=True, exist_ok=True)

    if _is_url(src_path_or_url):
        data, orig_name = _download_bytes(src_path_or_url)
    else:
        src = Path(src_path_or_url).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"PDF source not found: {src_path_or_url}")
        data = src.read_bytes()
        orig_name = src.name

    digest = _sha256_bytes(data)

    # Check existing files in bucket for exact SHA-256 deduplication
    for existing in sorted(bucket_dir.iterdir()):
        if existing.is_file() and _sha256_bytes(existing.read_bytes()) == digest:
            return {
                "filename": existing.name,
                "rel_path": f"../attachments/{bucket}/{existing.name}",
                "abs_path": str(existing.resolve()),
                "bucket": bucket,
                "sha256": digest,
                "size": len(data),
                "deduplicated": True,
                "source": src_path_or_url,
            }

    orig_path = Path(orig_name)
    stem = _sanitize_segment(orig_path.stem or "paper")
    ext = orig_path.suffix.lower() if orig_path.suffix else ".pdf"
    dest_name = f"{stem}-{digest[:8]}{ext}"
    dest = bucket_dir / dest_name
    dest.write_bytes(data)

    return {
        "filename": dest_name,
        "rel_path": f"../attachments/{bucket}/{dest_name}",
        "abs_path": str(dest.resolve()),
        "bucket": bucket,
        "sha256": digest,
        "size": len(data),
        "deduplicated": False,
        "source": src_path_or_url,
    }


# ---------------------------------------------------------------------------
# Deterministic Token-Saving Section Stripping
# ---------------------------------------------------------------------------

_PRIMARY_STRIP_KEYWORDS = (
    r"references"
    r"|bibliography"
    r"|works\s+cited"
    r"|appendix(?:\s+[a-z0-9]+(?:\.[a-z0-9]+)*)?"
    r"|appendices"
    r"|supplementary(?:\s+(?:material|materials|information))?"
    r"|supporting\s+information"
    r"|参考文献"
    r"|附录(?:[\sA-Z0-9一二三四五六七八九十]+)?"
    r"|补充材料"
)

_SECONDARY_STRIP_KEYWORDS = (
    r"acknowledg(?:e)?ments?"
    r"|funding"
    r"|ethics\s+statement"
    r"|broader\s+impact"
    r"|impact\s+statement"
    r"|reproducibility\s+statement"
    r"|author\s+contributions?"
    r"|致谢"
    r"|鸣谢"
)

# Lettered appendix sections like "**A. Proof of Theorem 1**" or "## A. Additional Experiments"
_LETTERED_APPENDIX_RE = re.compile(
    r"^(?:#{1,4}\s+|\*\*)[A-Z]\.(?:\d+)?\s+"
    r"(?:proof|proofs|additional|more|implementation|experimental|hyperparameter|"
    r"details|supplementary|ablation|dataset|datasets|prompt|prompts|algorithm|notation|appendix)\b",
    re.IGNORECASE,
)

# Optional leading section number like "7.", "A.", "A.1", "8 "
_OPT_NUM = r"(?:[A-Z0-9]+(?:\.[A-Z0-9]+)*\.?\s+)?"

_PRIMARY_HEADING_RE = re.compile(
    rf"^(?:#{{1,4}}\s+{_OPT_NUM}(?:{_PRIMARY_STRIP_KEYWORDS})(?:\s*[:：\-—].*)?$"
    rf"|\*\*\s*{_OPT_NUM}(?:{_PRIMARY_STRIP_KEYWORDS})(?:\s*[:：\-—].*)?\*\*\s*$"
    rf"|{_OPT_NUM}(?:{_PRIMARY_STRIP_KEYWORDS})\s*$)",
    re.IGNORECASE,
)

_SECONDARY_HEADING_RE = re.compile(
    rf"^(?:#{{1,4}}\s+{_OPT_NUM}(?:{_SECONDARY_STRIP_KEYWORDS})(?:\s*[:：\-—].*)?$"
    rf"|\*\*\s*{_OPT_NUM}(?:{_SECONDARY_STRIP_KEYWORDS})(?:\s*[:：\-—].*)?\*\*\s*$"
    rf"|{_OPT_NUM}(?:{_SECONDARY_STRIP_KEYWORDS})\s*$)",
    re.IGNORECASE,
)

_TOC_DOTS_RE = re.compile(r"\.{3,}\s*\d+\s*$")


def _clean_heading_label(line: str) -> str:
    label = line.strip()
    label = re.sub(r"^#{1,6}\s+", "", label)
    label = re.sub(r"^\*\*|\*\*$", "", label).strip()
    return label


def strip_trailing_sections(markdown: str) -> tuple[str, list[str]]:
    """Strip trailing References / Appendix / Acknowledgments sections to save tokens.

    Returns (cleaned_markdown, stripped_section_titles).
    """
    if not markdown.strip():
        return markdown, []

    lines = markdown.splitlines(keepends=True)
    total_len = len(markdown)

    # Compute character offset for each line
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)

    in_fence = False
    fence_marker = ""
    cut_line_idx: int | None = None
    matched_sections: list[tuple[int, str]] = []

    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()

        # Track fenced code blocks so we never match inside them
        fence_match = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_match:
            marker = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
            continue
        if in_fence or not stripped or len(stripped) > 120:
            continue
        if _TOC_DOTS_RE.search(stripped):
            continue

        line_offset = offsets[idx]
        # Avoid stripping lines at the very start of the document (e.g., title/TOC)
        min_primary_offset = min(150, int(total_len * 0.15))
        is_primary = bool(_PRIMARY_HEADING_RE.match(stripped)) and line_offset >= min_primary_offset
        is_lettered_appendix = (
            bool(_LETTERED_APPENDIX_RE.match(stripped)) and line_offset >= int(total_len * 0.45)
        )
        is_secondary = (
            bool(_SECONDARY_HEADING_RE.match(stripped)) and line_offset >= int(total_len * 0.50)
        )

        # For bare plain-text headings (neither # nor **), require a blank line before it
        is_plain = not stripped.startswith("#") and not stripped.startswith("**")
        if is_plain and idx > 0 and lines[idx - 1].strip() != "":
            is_primary = False
            is_secondary = False

        if is_primary or is_lettered_appendix or is_secondary:
            label = _clean_heading_label(stripped)
            matched_sections.append((idx, label))
            if cut_line_idx is None:
                cut_line_idx = idx

    if cut_line_idx is None:
        return markdown.strip(), []

    cleaned = "".join(lines[:cut_line_idx]).rstrip()
    stripped_titles = [label for line_i, label in matched_sections if line_i >= cut_line_idx]
    return cleaned, stripped_titles


# ---------------------------------------------------------------------------
# Caption Scanning & Image Extraction
# ---------------------------------------------------------------------------

_CAPTION_RE = re.compile(
    r"^(?:Figure|Fig\.?|Table|Tab\.?|图|表)\s*\d+(?:\.\d+)?(?:\s*[:.：\-—]|\s+\S)",
    re.IGNORECASE,
)


def extract_page_captions(page_text: str) -> list[str]:
    """Scan a page's plain text for Figure / Fig. / Table / 图 caption lines."""
    lines = [ln.strip() for ln in page_text.splitlines()]
    captions: list[str] = []
    seen: set[str] = set()

    for i, line in enumerate(lines):
        if not line:
            continue
        if _CAPTION_RE.match(line):
            caption = re.sub(r"\s+", " ", line)
            # If the caption line is very short (e.g., "Figure 1:"), attach next line if non-empty
            if len(caption) < 20 and i + 1 < len(lines) and lines[i + 1]:
                next_ln = re.sub(r"\s+", " ", lines[i + 1])
                if not _CAPTION_RE.match(next_ln):
                    caption = f"{caption} {next_ln}"
            if len(caption) > 220:
                caption = caption[:217].rstrip() + "..."
            if caption not in seen:
                seen.add(caption)
                captions.append(caption)

    return captions


# ---------------------------------------------------------------------------
# Main PDF Parsing Pipeline
# ---------------------------------------------------------------------------


def parse_pdf(
    pdf_path_or_url: str,
    *,
    vault_root: Path | None = None,
    bucket: str | None = None,
    out_dir: Path | None = None,
    min_width: int = 120,
    min_height: int = 80,
    keep_appendix: bool = False,
) -> dict[str, Any]:
    """Archive PDF, extract cleaned Markdown + filtered figures, write body.md & manifest.json."""
    import pymupdf

    if bucket is None:
        if _is_url(pdf_path_or_url):
            raw_name = Path(urllib.parse.urlparse(pdf_path_or_url).path).stem or "paper"
        else:
            raw_name = Path(pdf_path_or_url).stem or "paper"
        safe_bucket = _sanitize_segment(raw_name)
    else:
        safe_bucket = _sanitize_segment(bucket)

    if vault_root is not None:
        vault = Path(vault_root).expanduser().resolve()
        bucket_dir = vault / "docs" / "attachments" / safe_bucket
        resolved_out_dir = (
            Path(out_dir).expanduser().resolve()
            if out_dir is not None
            else (vault / ".aiwiki" / "tmp" / safe_bucket)
        )
    else:
        resolved_out_dir = (
            Path(out_dir).expanduser().resolve()
            if out_dir is not None
            else (Path(tempfile.gettempdir()) / f"aiwiki-pdf-{safe_bucket}")
        )
        bucket_dir = resolved_out_dir / "attachments" / safe_bucket

    resolved_out_dir.mkdir(parents=True, exist_ok=True)

    archived = archive_pdf(pdf_path_or_url, bucket_dir=bucket_dir, bucket=safe_bucket)
    pdf_abs = Path(archived["abs_path"])

    # Extract Markdown via pymupdf4llm (graceful fallback to pymupdf page text).
    # Redirect stdout -> stderr during pymupdf4llm import/execution so parser
    # warnings (e.g. missing RapidOCR) never corrupt JSON output on stdout.
    raw_md = ""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import pymupdf4llm

            raw_md = pymupdf4llm.to_markdown(str(pdf_abs)) or ""
    except Exception:
        raw_md = ""

    images: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    filtered_small_count = 0
    page_count = 0
    doc_title = ""

    with pymupdf.open(str(pdf_abs)) as doc:
        page_count = len(doc)
        doc_title = ((doc.metadata or {}).get("title") or "").strip() or pdf_abs.stem

        if not raw_md.strip():
            parts: list[str] = []
            for idx, page in enumerate(doc, start=1):
                txt = page.get_text("text").strip()
                if txt:
                    parts.append(f"## Page {idx}\n\n{txt}")
            raw_md = "\n\n".join(parts)

        for page_idx, page in enumerate(doc, start=1):
            page_text = page.get_text("text") or ""
            page_captions = extract_page_captions(page_text)

            for img_idx, img_info in enumerate(page.get_images(full=True), start=1):
                xref = img_info[0]
                try:
                    extracted = doc.extract_image(xref)
                except Exception:
                    continue
                img_bytes = extracted.get("image")
                if not img_bytes:
                    continue

                width = int(extracted.get("width", 0) or 0)
                height = int(extracted.get("height", 0) or 0)
                if width < min_width or height < min_height:
                    filtered_small_count += 1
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
                        "rel_path": f"../attachments/{safe_bucket}/{img_name}",
                        "abs_path": str(img_path.resolve()),
                        "width": width,
                        "height": height,
                        "nearby_captions": page_captions,
                    }
                )

    raw_md = raw_md.strip()
    original_chars = len(raw_md)
    if keep_appendix:
        cleaned_md = raw_md
        stripped_sections: list[str] = []
    else:
        cleaned_md, stripped_sections = strip_trailing_sections(raw_md)

    stripped_chars = len(cleaned_md)
    saved_pct = (
        round(((original_chars - stripped_chars) / original_chars) * 100.0, 2)
        if original_chars > 0
        else 0.0
    )

    body_md_path = resolved_out_dir / "body.md"
    manifest_path = resolved_out_dir / "manifest.json"

    body_md_path.write_text(cleaned_md + ("\n" if cleaned_md else ""), encoding="utf-8")

    summary: dict[str, Any] = {
        "title": doc_title,
        "source": pdf_path_or_url,
        "bucket": safe_bucket,
        "pdf_rel_path": archived["rel_path"],
        "pdf_abs_path": archived["abs_path"],
        "pdf_sha256": archived["sha256"],
        "pdf_deduplicated": archived["deduplicated"],
        "page_count": page_count,
        "body_md_path": str(body_md_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "original_chars": original_chars,
        "stripped_chars": stripped_chars,
        "saved_pct": saved_pct,
        "stripped_sections": stripped_sections,
        "filtered_small_images": filtered_small_count,
        "images": images,
    }

    manifest_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Archive a local PDF or PDF URL, strip trailing References/Appendix "
            "to save tokens, extract filtered figures with nearby captions, and "
            "write body.md + manifest.json."
        )
    )
    parser.add_argument(
        "pdf",
        help="Local PDF file path or HTTP(S) PDF URL.",
    )
    parser.add_argument(
        "--vault",
        type=Path,
        default=None,
        help="AIWiki Vault root directory (archives into <vault>/docs/attachments/<bucket>/).",
    )
    parser.add_argument(
        "--bucket",
        default=None,
        help="Attachment bucket name (e.g. paper-flash-attention). Defaults to sanitized filename stem.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output working directory for body.md and manifest.json.",
    )
    parser.add_argument(
        "--min-width",
        type=int,
        default=120,
        help="Minimum embedded image width in pixels (default: 120).",
    )
    parser.add_argument(
        "--min-height",
        type=int,
        default=80,
        help="Minimum embedded image height in pixels (default: 80).",
    )
    parser.add_argument(
        "--keep-appendix",
        action="store_true",
        help="Disable automatic stripping of trailing References / Appendix / Acknowledgments.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print compact JSON summary to stdout (JSON is always printed; this flag outputs compact form).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        # Ensure third-party PDF parser libraries never pollute stdout JSON
        with contextlib.redirect_stdout(sys.stderr):
            summary = parse_pdf(
                args.pdf,
                vault_root=args.vault,
                bucket=args.bucket,
                out_dir=args.out_dir,
                min_width=args.min_width,
                min_height=args.min_height,
                keep_appendix=args.keep_appendix,
            )
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
