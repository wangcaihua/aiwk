#!/usr/bin/env python3
"""Token-saving PDF parser & archiver for the aiwiki-import-pdf skill."""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aiwiki.fs_utils import (  # noqa: E402
    archive_bytes_dedup, atomic_write_text, download_url_bytes,
    is_http_url, sanitize_segment, sha256_bytes,
)
from aiwiki.parsing.fences import iter_lines_with_fence_state  # noqa: E402

_PRIMARY_STRIP_KEYWORDS = (
    r"references|bibliography|works\s+cited"
    r"|appendix(?:\s+[a-z0-9]+(?:\.[a-z0-9]+)*)?|appendices"
    r"|supplementary(?:\s+(?:material|materials|information))?|supporting\s+information"
    r"|参考文献|附录(?:[\sA-Z0-9一二三四五六七八九十]+)?|补充材料"
)
_SECONDARY_STRIP_KEYWORDS = (
    r"acknowledg(?:e)?ments?|funding|ethics\s+statement|broader\s+impact"
    r"|impact\s+statement|reproducibility\s+statement|author\s+contributions?|致谢|鸣谢"
)
_LETTERED_APPENDIX_RE = re.compile(
    r"^(?:#{1,4}\s+|\*\*)[A-Z]\.(?:\d+)?\s+"
    r"(?:proof|proofs|additional|more|implementation|experimental|hyperparameter|"
    r"details|supplementary|ablation|dataset|datasets|prompt|prompts|algorithm|notation|appendix)\b",
    re.IGNORECASE,
)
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
_CAPTION_RE = re.compile(
    r"^(?:Figure|Fig\.?|Table|Tab\.?|图|表)\s*\d+(?:\.\d+)?(?:\s*[:.：\-—]|\s+\S)",
    re.IGNORECASE,
)


def archive_pdf(src_path_or_url: str, bucket_dir: Path, bucket: str) -> dict[str, Any]:
    """Archive a local PDF or HTTP(S) PDF URL into bucket_dir with SHA-256 deduplication."""
    if is_http_url(src_path_or_url):
        data, orig_name = download_url_bytes(src_path_or_url, default_stem="paper", default_ext=".pdf")
    else:
        src = Path(src_path_or_url).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"PDF source not found: {src_path_or_url}")
        data, orig_name = src.read_bytes(), src.name

    dest_path, digest, deduplicated = archive_bytes_dedup(
        data, orig_name, bucket_dir, default_stem="paper", default_ext=".pdf"
    )
    return {
        "filename": dest_path.name, "rel_path": f"../attachments/{bucket}/{dest_path.name}",
        "abs_path": str(dest_path), "bucket": bucket, "sha256": digest,
        "size": len(data), "deduplicated": deduplicated, "source": src_path_or_url,
    }


def _is_trailing_heading(stripped: str, prev_blank: bool, line_offset: int, total_len: int) -> bool:
    is_primary = bool(_PRIMARY_HEADING_RE.match(stripped)) and line_offset >= min(150, int(total_len * 0.15))
    is_lettered = bool(_LETTERED_APPENDIX_RE.match(stripped)) and line_offset >= int(total_len * 0.45)
    is_secondary = bool(_SECONDARY_HEADING_RE.match(stripped)) and line_offset >= int(total_len * 0.50)
    if not stripped.startswith("#") and not stripped.startswith("**") and not prev_blank:
        is_primary = is_secondary = False
    return is_primary or is_lettered or is_secondary


def strip_trailing_sections(markdown: str) -> tuple[str, list[str]]:
    """Strip trailing References / Appendix / Acknowledgments sections to save tokens."""
    if not markdown.strip():
        return markdown, []
    lines = markdown.splitlines(keepends=True)
    total_len, offsets, pos = len(markdown), [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)

    cut_line_idx: int | None = None
    matched_sections: list[tuple[int, str]] = []
    for idx, raw_line, in_fence in iter_lines_with_fence_state(markdown, keepends=True):
        stripped = raw_line.strip()
        if in_fence or not stripped or len(stripped) > 120 or _TOC_DOTS_RE.search(stripped):
            continue
        prev_blank = idx == 0 or lines[idx - 1].strip() == ""
        if _is_trailing_heading(stripped, prev_blank, offsets[idx], total_len):
            label = re.sub(r"^\*\*|\*\*$", "", re.sub(r"^#{1,6}\s+", "", stripped)).strip()
            matched_sections.append((idx, label))
            if cut_line_idx is None:
                cut_line_idx = idx

    if cut_line_idx is None:
        return markdown.strip(), []
    cleaned = "".join(lines[:cut_line_idx]).rstrip()
    return cleaned, [label for line_i, label in matched_sections if line_i >= cut_line_idx]


def extract_page_captions(page_text: str) -> list[str]:
    """Scan a page's plain text for Figure / Fig. / Table / 图 caption lines."""
    lines = [ln.strip() for ln in page_text.splitlines()]
    captions: list[str] = []
    seen: set[str] = set()
    for i, line in enumerate(lines):
        if not line or not _CAPTION_RE.match(line):
            continue
        caption = re.sub(r"\s+", " ", line)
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


def _resolve_pdf_dirs(
    pdf_path_or_url: str, vault_root: Path | None, bucket: str | None, out_dir: Path | None
) -> tuple[str, Path, Path]:
    raw_path = urllib.parse.urlparse(pdf_path_or_url).path if is_http_url(pdf_path_or_url) else pdf_path_or_url
    safe_bucket = sanitize_segment(bucket if bucket is not None else (Path(raw_path).stem or "paper"))
    if vault_root is not None:
        vault = Path(vault_root).expanduser().resolve()
        bucket_dir = vault / "docs" / "attachments" / safe_bucket
        resolved_out = Path(out_dir).expanduser().resolve() if out_dir is not None else (vault / ".aiwiki" / "tmp" / safe_bucket)
    else:
        resolved_out = Path(out_dir).expanduser().resolve() if out_dir is not None else (Path(tempfile.gettempdir()) / f"aiwiki-pdf-{safe_bucket}")
        bucket_dir = resolved_out / "attachments" / safe_bucket
    resolved_out.mkdir(parents=True, exist_ok=True)
    return safe_bucket, bucket_dir, resolved_out


def _extract_page_images(
    doc: Any, page: Any, page_idx: int, safe_bucket: str, bucket_dir: Path,
    min_width: int, min_height: int, seen_hashes: set[str], page_captions: list[str],
) -> tuple[list[dict[str, Any]], int]:
    found: list[dict[str, Any]] = []
    filtered_small = 0
    for img_idx, img_info in enumerate(page.get_images(full=True), start=1):
        try:
            extracted = doc.extract_image(img_info[0])
        except Exception:
            continue
        img_bytes = extracted.get("image")
        if not img_bytes:
            continue
        width, height = int(extracted.get("width", 0) or 0), int(extracted.get("height", 0) or 0)
        if width < min_width or height < min_height:
            filtered_small += 1
            continue
        img_hash = sha256_bytes(img_bytes)
        if img_hash in seen_hashes:
            continue
        seen_hashes.add(img_hash)
        img_name = f"fig-p{page_idx}-{img_idx}-{img_hash[:8]}.{extracted.get('ext', 'png')}"
        img_path = bucket_dir / img_name
        if not img_path.exists():
            img_path.write_bytes(img_bytes)
        found.append({
            "page": page_idx, "rel_path": f"../attachments/{safe_bucket}/{img_name}",
            "abs_path": str(img_path.resolve()), "width": width, "height": height,
            "nearby_captions": page_captions,
        })
    return found, filtered_small


def _extract_pdf_markdown_and_images(
    pdf_abs: Path, safe_bucket: str, bucket_dir: Path, min_width: int, min_height: int
) -> tuple[str, str, int, list[dict[str, Any]], int]:
    import pymupdf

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
    with pymupdf.open(str(pdf_abs)) as doc:
        page_count = len(doc)
        doc_title = ((doc.metadata or {}).get("title") or "").strip() or pdf_abs.stem
        if not raw_md.strip():
            raw_md = "\n\n".join(
                f"## Page {idx}\n\n{txt}"
                for idx, page in enumerate(doc, start=1)
                if (txt := page.get_text("text").strip())
            )
        for page_idx, page in enumerate(doc, start=1):
            captions = extract_page_captions(page.get_text("text") or "")
            page_imgs, small_cnt = _extract_page_images(
                doc, page, page_idx, safe_bucket, bucket_dir, min_width, min_height, seen_hashes, captions
            )
            images.extend(page_imgs)
            filtered_small_count += small_cnt
    return doc_title, raw_md.strip(), page_count, images, filtered_small_count


def _write_pdf_outputs(
    *, pdf_path_or_url: str, safe_bucket: str, archived: dict[str, Any], doc_title: str,
    raw_md: str, page_count: int, images: list[dict[str, Any]], filtered_small_count: int,
    resolved_out_dir: Path, keep_appendix: bool,
) -> dict[str, Any]:
    original_chars = len(raw_md)
    cleaned_md, stripped_sections = (raw_md, []) if keep_appendix else strip_trailing_sections(raw_md)
    stripped_chars = len(cleaned_md)
    saved_pct = round(((original_chars - stripped_chars) / original_chars) * 100.0, 2) if original_chars > 0 else 0.0

    body_md_path, manifest_path = resolved_out_dir / "body.md", resolved_out_dir / "manifest.json"
    atomic_write_text(body_md_path, cleaned_md + ("\n" if cleaned_md else ""))
    summary: dict[str, Any] = {
        "title": doc_title, "source": pdf_path_or_url, "bucket": safe_bucket,
        "pdf_rel_path": archived["rel_path"], "pdf_abs_path": archived["abs_path"],
        "pdf_sha256": archived["sha256"], "pdf_deduplicated": archived["deduplicated"],
        "page_count": page_count, "body_md_path": str(body_md_path.resolve()),
        "manifest_path": str(manifest_path.resolve()), "original_chars": original_chars,
        "stripped_chars": stripped_chars, "saved_pct": saved_pct,
        "stripped_sections": stripped_sections, "filtered_small_images": filtered_small_count,
        "images": images,
    }
    atomic_write_text(manifest_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def parse_pdf(
    pdf_path_or_url: str, *, vault_root: Path | None = None, bucket: str | None = None,
    out_dir: Path | None = None, min_width: int = 120, min_height: int = 80, keep_appendix: bool = False,
) -> dict[str, Any]:
    """Archive PDF, extract cleaned Markdown + filtered figures, write body.md & manifest.json."""
    safe_bucket, bucket_dir, resolved_out_dir = _resolve_pdf_dirs(pdf_path_or_url, vault_root, bucket, out_dir)
    archived = archive_pdf(pdf_path_or_url, bucket_dir=bucket_dir, bucket=safe_bucket)
    doc_title, raw_md, page_count, images, filtered_small_count = _extract_pdf_markdown_and_images(
        Path(archived["abs_path"]), safe_bucket, bucket_dir, min_width, min_height
    )
    return _write_pdf_outputs(
        pdf_path_or_url=pdf_path_or_url, safe_bucket=safe_bucket, archived=archived,
        doc_title=doc_title, raw_md=raw_md, page_count=page_count, images=images,
        filtered_small_count=filtered_small_count, resolved_out_dir=resolved_out_dir, keep_appendix=keep_appendix,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Archive a PDF, strip trailing sections, and extract figures.")
    parser.add_argument("pdf", help="Local PDF file path or HTTP(S) PDF URL.")
    parser.add_argument("--vault", type=Path, default=None, help="AIWiki Vault root directory.")
    parser.add_argument("--bucket", default=None, help="Attachment bucket name.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for body.md and manifest.json.")
    parser.add_argument("--min-width", type=int, default=120, help="Minimum image width in pixels (default: 120).")
    parser.add_argument("--min-height", type=int, default=80, help="Minimum image height in pixels (default: 80).")
    parser.add_argument("--keep-appendix", action="store_true", help="Disable stripping of trailing sections.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print compact JSON summary to stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            summary = parse_pdf(
                args.pdf, vault_root=args.vault, bucket=args.bucket, out_dir=args.out_dir,
                min_width=args.min_width, min_height=args.min_height, keep_appendix=args.keep_appendix,
            )
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False) if args.as_json else json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
