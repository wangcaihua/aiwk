#!/usr/bin/env python3
"""Deterministic Feishu / Lark document fetcher, media localizer, and Markdown converter.

Replaces multi-turn Agent XML parsing and N separate `aiwiki media put` CLI calls
with a single fast, concurrent, runtime-agnostic command.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any


_TOKEN_URL_RE = re.compile(r"/(?:docx|wiki)/([A-Za-z0-9]+)")


def extract_doc_token(doc_or_url: str) -> str:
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


def _make_slug(text: str, default: str = "doc") -> str:
    cleaned = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "-", text.strip().lower()).strip("-")
    return cleaned or default


def _sanitize_segment(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-.")
    return cleaned or "asset"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _lark_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("LARK_CLI_NO_PROXY", "1")
    env.setdefault("LARKSUITE_CLI_NO_UPDATE_NOTIFIER", "1")
    env.setdefault("LARKSUITE_CLI_NO_SKILLS_NOTIFIER", "1")
    return env


def _run_lark_json(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
    lark_bin = os.environ.get("AIWIKI_LARK_CLI", "lark-cli").strip() or "lark-cli"
    proc = subprocess.run(
        [lark_bin, *args],
        capture_output=True,
        text=True,
        env=_lark_env(),
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"lark-cli failed (exit {proc.returncode}): {msg}")
    stdout = (proc.stdout or "").strip()
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start == -1 or end <= start:
        raise RuntimeError(f"lark-cli returned non-JSON output: {stdout[:300]}")
    data = json.loads(stdout[start : end + 1])
    if data.get("ok") is False:
        raise RuntimeError(f"lark-cli error: {data.get('error') or data}")
    return data


def _archive_file_dedup(src_file: Path, bucket_dir: Path, bucket: str) -> str:
    bucket_dir.mkdir(parents=True, exist_ok=True)
    data = src_file.read_bytes()
    digest = _sha256_bytes(data)
    for existing in sorted(bucket_dir.iterdir()):
        if existing.is_file() and _sha256_bytes(existing.read_bytes()) == digest:
            return f"../attachments/{bucket}/{existing.name}"
    stem = _sanitize_segment(src_file.stem or "asset")
    ext = src_file.suffix.lower() or ".png"
    dest_name = f"{stem}-{digest[:8]}{ext}"
    dest = bucket_dir / dest_name
    dest.write_bytes(data)
    return f"../attachments/{bucket}/{dest_name}"


def _download_media_item(
    token: str,
    media_type: str,
    idx: int,
    tmp_dir: Path,
    bucket_dir: Path,
    bucket: str,
) -> tuple[str, str]:
    out_prefix = tmp_dir / f"{media_type}-{idx}-{token[:8]}"
    args = ["docs", "+media-download", "--as", "user", "--token", token, "--output", str(out_prefix)]
    if media_type == "whiteboard":
        args.extend(["--type", "whiteboard"])
    res = _run_lark_json(args, timeout=60.0)
    saved_raw = (res.get("data") or {}).get("saved_path")
    if saved_raw and Path(saved_raw).is_file():
        saved = Path(saved_raw)
    else:
        candidates = sorted(tmp_dir.glob(f"{out_prefix.name}*"))
        if not candidates:
            raise RuntimeError(f"Downloaded file not found for token {token}")
        saved = candidates[0]
    rel_path = _archive_file_dedup(saved, bucket_dir, bucket)
    return token, rel_path


def _render_inline(el: ET.Element, img_map: dict[str, str]) -> str:
    parts: list[str] = []
    if el.text:
        parts.append(el.text)
    for child in el:
        tag = child.tag
        inner = _render_inline(child, img_map)
        if tag == "b":
            parts.append(f"**{inner}**")
        elif tag == "i":
            parts.append(f"*{inner}*")
        elif tag == "code":
            parts.append(f"`{inner}`")
        elif tag == "latex":
            parts.append(f"${inner.strip()}$")
        elif tag == "a":
            href = child.attrib.get("href", "")
            parts.append(f"[{inner}]({href})")
        elif tag == "img":
            tok = child.attrib.get("src") or child.attrib.get("token") or ""
            alt = (child.attrib.get("alt") or "image").replace("\n", " ").strip()[:60]
            rel = img_map.get(tok, tok)
            parts.append(f"![{alt}]({rel})")
        elif tag == "whiteboard":
            tok = child.attrib.get("token") or child.attrib.get("src") or ""
            rel = img_map.get(tok, tok)
            parts.append(f"![白板]({rel})")
        elif tag == "br":
            parts.append("  \n")
        else:
            parts.append(inner)
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def _render_block_children(container: ET.Element, img_map: dict[str, str]) -> list[str]:
    out: list[str] = []
    for child in container:
        tag = child.tag
        if tag == "p":
            sub = list(child)
            if (
                len(sub) == 1
                and sub[0].tag == "latex"
                and not (child.text or "").strip()
                and not (sub[0].tail or "").strip()
            ):
                expr = (sub[0].text or "").strip()
                out.append(f"$$\n{expr}\n$$")
            else:
                txt = _render_inline(child, img_map).strip()
                if txt:
                    out.append(txt)
        elif tag == "img":
            tok = child.attrib.get("src") or child.attrib.get("token") or ""
            alt = (child.attrib.get("alt") or "image").replace("\n", " ").strip()[:60]
            rel = img_map.get(tok, tok)
            out.append(f"![{alt}]({rel})")
        elif tag == "whiteboard":
            tok = child.attrib.get("token") or child.attrib.get("src") or ""
            rel = img_map.get(tok, tok)
            out.append(f"![白板]({rel})")
        elif tag in ("ul", "ol"):
            for idx, li in enumerate(child, start=1):
                prefix = f"{idx}." if tag == "ol" else "-"
                txt = _render_inline(li, img_map).strip()
                if txt:
                    out.append(f"{prefix} {txt}")
        else:
            txt = _render_inline(child, img_map).strip()
            if txt:
                out.append(txt)
    return out


def convert_feishu_xml_to_markdown(
    xml_content: str,
    *,
    doc_token: str,
    source_url: str,
    img_map: dict[str, str],
    fallback_title: str = "Feishu Document",
) -> tuple[str, str]:
    """Convert Feishu XML document content into markdown-spec.md compliant Markdown."""
    root = ET.fromstring(f"<doc>{xml_content}</doc>")

    title_txt = fallback_title
    body_lines: list[str] = []

    for child in root:
        tag = child.tag
        if tag == "title":
            extracted = _render_inline(child, img_map).strip()
            if extracted:
                title_txt = extracted
            body_lines.append(f"# {title_txt}\n")
        elif tag == "h1":
            body_lines.append(f"\n## {_render_inline(child, img_map).strip()}\n")
        elif tag == "h2":
            body_lines.append(f"\n### {_render_inline(child, img_map).strip()}\n")
        elif tag == "h3":
            body_lines.append(f"\n#### {_render_inline(child, img_map).strip()}\n")
        elif tag == "h4":
            body_lines.append(f"\n##### {_render_inline(child, img_map).strip()}\n")
        elif tag == "callout":
            emoji = child.attrib.get("emoji", "💡")
            c_lines = [f"> {line}" for line in _render_block_children(child, img_map)]
            if c_lines:
                body_lines.append(f"> [!NOTE] {emoji}\n" + "\n".join(c_lines) + "\n")
        elif tag == "grid":
            cols = [c for c in child if c.tag == "column"]
            if cols:
                col_cells: list[str] = []
                cap_cells: list[str] = []
                for col in cols:
                    items = _render_block_children(col, img_map)
                    img_item = next((it for it in items if it.startswith("![")), "")
                    cap_items = [it for it in items if it != img_item]
                    col_cells.append(img_item or " ")
                    cap_cells.append(" ".join(cap_items))
                if any(c.startswith("![") for c in col_cells):
                    body_lines.append("| " + " | ".join(col_cells) + " |")
                    body_lines.append("| " + " | ".join([":---:"] * len(col_cells)) + " |")
                    if any(c.strip() for c in cap_cells):
                        body_lines.append("| " + " | ".join(c or " " for c in cap_cells) + " |")
                    body_lines.append("")
                    continue
            for col in cols:
                body_lines.extend(_render_block_children(col, img_map))
                body_lines.append("")
        elif tag == "img":
            tok = child.attrib.get("src") or child.attrib.get("token") or ""
            alt = (child.attrib.get("alt") or "image").replace("\n", " ").strip()[:60]
            rel = img_map.get(tok, tok)
            body_lines.append(f"\n![{alt}]({rel})\n")
        elif tag == "whiteboard":
            tok = child.attrib.get("token") or child.attrib.get("src") or ""
            rel = img_map.get(tok, tok)
            body_lines.append(f"\n![白板]({rel})\n")
        elif tag == "p":
            sub = list(child)
            if (
                len(sub) == 1
                and sub[0].tag == "latex"
                and not (child.text or "").strip()
                and not (sub[0].tail or "").strip()
            ):
                expr = (sub[0].text or "").strip()
                body_lines.append(f"$$\n{expr}\n$$")
            else:
                txt = _render_inline(child, img_map).strip()
                if txt:
                    body_lines.append(f"{txt}\n")
        elif tag in ("ul", "ol"):
            for idx, li in enumerate(child, start=1):
                prefix = f"{idx}." if tag == "ol" else "-"
                txt = _render_inline(li, img_map).strip()
                body_lines.append(f"{prefix} {txt}")
            body_lines.append("")
        elif tag == "table":
            rows: list[list[str]] = []
            for section in child:
                if section.tag in ("thead", "tbody"):
                    for tr in section:
                        cells: list[str] = []
                        for cell in tr:
                            cell_txt = " ".join(_render_inline(p, img_map).strip() for p in cell).strip()
                            if not cell_txt:
                                cell_txt = _render_inline(cell, img_map).strip()
                            cell_txt = cell_txt.replace("\n", "<br>").replace("|", "\\|")
                            cells.append(cell_txt)
                        rows.append(cells)
            if rows:
                ncols = len(rows[0])
                body_lines.append("| " + " | ".join(rows[0]) + " |")
                body_lines.append("| " + " | ".join(["---"] * ncols) + " |")
                for r in rows[1:]:
                    r_pad = r + [""] * (ncols - len(r))
                    body_lines.append("| " + " | ".join(r_pad[:ncols]) + " |")
                body_lines.append("")
        elif tag == "code":
            lang = child.attrib.get("lang", "").lower()
            code_txt = (child.text or "").rstrip()
            body_lines.append(f"```{lang}\n{code_txt}\n```\n")
        else:
            txt = _render_inline(child, img_map).strip()
            if txt:
                body_lines.append(f"{txt}\n")

    if not body_lines or not body_lines[0].startswith("# "):
        body_lines.insert(0, f"# {title_txt}\n")

    fm_lines = [
        "---",
        f"title: {json.dumps(title_txt, ensure_ascii=False)}",
        "zone: sources",
        "kind: feishu",
        "aliases: []",
        "tags: []",
        f"source_url: {source_url}",
        f"feishu_doc_token: {doc_token}",
        "skill: aiwiki-import-feishu",
        "status: active",
        f"updated_at: {date.today().isoformat()}",
        "---",
        "",
    ]
    full_md = "\n".join(fm_lines) + "\n".join(body_lines).strip() + "\n"
    return title_txt, full_md


def import_feishu_doc(
    doc_or_url: str,
    *,
    vault_root: Path | None = None,
    slug: str | None = None,
    out_dir: Path | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    doc_token = extract_doc_token(doc_or_url)
    source_url = (
        doc_or_url.strip()
        if doc_or_url.strip().startswith(("http://", "https://"))
        else f"https://feishu.cn/docx/{doc_token}"
    )

    fetched = _run_lark_json(
        ["docs", "+fetch", "--as", "user", "--doc", doc_or_url, "--format", "json"],
        timeout=60.0,
    )
    doc_data = (fetched.get("data") or {}).get("document") or {}
    xml_content = str(doc_data.get("content") or "")
    doc_token = str(doc_data.get("document_id") or doc_token)
    bucket = f"feishu-{doc_token}"

    work_dir = (
        out_dir.expanduser().resolve()
        if out_dir is not None
        else (
            vault_root.expanduser().resolve() / ".aiwiki" / "tmp" / bucket
            if vault_root is not None
            else Path(tempfile.gettempdir()) / f"aiwiki-{bucket}"
        )
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    bucket_dir = (
        vault_root.expanduser().resolve() / "docs" / "attachments" / bucket
        if vault_root is not None
        else work_dir / "attachments" / bucket
    )

    root = ET.fromstring(f"<doc>{xml_content}</doc>")
    media_tasks: list[tuple[str, str]] = []
    seen_tokens: set[str] = set()
    for elem in root.iter():
        if elem.tag == "img":
            tok = elem.attrib.get("src") or elem.attrib.get("token") or ""
            if tok and tok not in seen_tokens:
                seen_tokens.add(tok)
                media_tasks.append((tok, "media"))
        elif elem.tag == "whiteboard":
            tok = elem.attrib.get("token") or elem.attrib.get("src") or ""
            if tok and tok not in seen_tokens:
                seen_tokens.add(tok)
                media_tasks.append((tok, "whiteboard"))

    img_map: dict[str, str] = {}
    if media_tasks:
        dl_parent = Path("/tmp") if Path("/tmp").is_dir() else work_dir
        with tempfile.TemporaryDirectory(prefix="aiwiki-feishu-dl-", dir=str(dl_parent)) as tmp:
            tmp_dir = Path(tmp)
            max_w = max(1, min(workers, len(media_tasks)))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                futures = [
                    pool.submit(_download_media_item, tok, mtype, idx, tmp_dir, bucket_dir, bucket)
                    for idx, (tok, mtype) in enumerate(media_tasks, start=1)
                ]
                for fut in futures:
                    tok, rel = fut.result()
                    img_map[tok] = rel

    title_txt, prepared_md = convert_feishu_xml_to_markdown(
        xml_content,
        doc_token=doc_token,
        source_url=source_url,
        img_map=img_map,
    )
    final_slug = slug or f"feishu-{_make_slug(title_txt, default=doc_token[:12].lower())}"
    prepared_path = work_dir / "prepared.md"
    prepared_path.write_text(prepared_md, encoding="utf-8")

    return {
        "title": title_txt,
        "slug": final_slug,
        "doc_token": doc_token,
        "source_url": source_url,
        "bucket": bucket,
        "downloaded_images": img_map,
        "prepared_md_path": str(prepared_path),
        "chars": len(prepared_md),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch a Feishu doc, concurrently archive media, and emit compliant Markdown."
    )
    parser.add_argument("doc", help="Feishu doc URL or token")
    parser.add_argument("--vault", type=Path, default=None, help="Target AIWiki vault root")
    parser.add_argument("--slug", default=None, help="Target slug (defaults to feishu-<title-slug>)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output dir for prepared.md")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent media download workers")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    args = parser.parse_args(argv)

    res = import_feishu_doc(
        args.doc,
        vault_root=args.vault,
        slug=args.slug,
        out_dir=args.out_dir,
        workers=args.workers,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"Prepared {res['prepared_md_path']} (slug={res['slug']}, images={len(res['downloaded_images'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
