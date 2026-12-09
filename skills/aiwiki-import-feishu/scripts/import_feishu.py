#!/usr/bin/env python3
"""Deterministic Feishu / Lark document fetcher, media localizer, and Markdown converter.

Replaces multi-turn Agent XML parsing and N separate `aiwiki media put` CLI calls
with a single fast, concurrent, runtime-agnostic command.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parents[2]
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aiwiki.fs_utils import atomic_write_text, iter_indexable_docs, make_slug  # noqa: E402
from aiwiki.parsing.frontmatter import split_frontmatter  # noqa: E402
from feishu_lib.lark_client import (  # noqa: E402
    download_media_item,
    extract_doc_token,
    fetch_feishu_doc,
    run_lark_json,
)
from feishu_lib.whiteboard import trim_vault_whiteboards, trim_whiteboard_whitespace  # noqa: E402
from feishu_lib.xml_converter import (  # noqa: E402
    convert_feishu_xml_to_markdown,
    count_markdown_tables,
    render_markdown_with_frontmatter,
)

# Re-exported for test monkeypatching (`monkeypatch.setattr(mod, "_run_lark_json", ...)`)
_run_lark_json = run_lark_json


def _resolve_feishu_dirs(
    bucket: str, vault_root: Path | None, out_dir: Path | None
) -> tuple[Path, Path]:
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
    return work_dir, bucket_dir


def _collect_media_tasks(xml_content: str) -> tuple[int, list[tuple[str, str]]]:
    root = ET.fromstring(f"<doc>{xml_content}</doc>")
    table_count = sum(1 for elem in root.iter() if elem.tag == "table")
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
    return table_count, media_tasks


def import_feishu_doc(
    doc_or_url: str,
    *,
    vault_root: Path | None = None,
    slug: str | None = None,
    out_dir: Path | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Fetch a Feishu document, download media concurrently, and write prepared.md."""
    doc_token, xml_content, source_url = fetch_feishu_doc(doc_or_url, run_lark_fn=_run_lark_json)
    bucket = f"feishu-{doc_token}"
    work_dir, bucket_dir = _resolve_feishu_dirs(bucket, vault_root, out_dir)
    table_count, media_tasks = _collect_media_tasks(xml_content)

    img_map: dict[str, str] = {}
    if media_tasks:
        dl_parent = Path("/tmp") if Path("/tmp").is_dir() else work_dir
        with tempfile.TemporaryDirectory(prefix="aiwiki-feishu-dl-", dir=str(dl_parent)) as tmp:
            tmp_dir = Path(tmp)
            max_w = max(1, min(workers, len(media_tasks)))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                futures = [
                    pool.submit(
                        download_media_item,
                        tok, mtype, idx, tmp_dir, bucket_dir, bucket,
                        run_lark_fn=_run_lark_json,
                    )
                    for idx, (tok, mtype) in enumerate(media_tasks, start=1)
                ]
                for fut in futures:
                    tok, rel = fut.result()
                    img_map[tok] = rel

    title_txt, prepared_md = convert_feishu_xml_to_markdown(
        xml_content, doc_token=doc_token, source_url=source_url, img_map=img_map
    )
    final_slug = slug or f"feishu-{make_slug(title_txt, default=doc_token[:12].lower())}"
    prepared_path = work_dir / "prepared.md"
    atomic_write_text(prepared_path, prepared_md)
    return {
        "title": title_txt, "slug": final_slug, "doc_token": doc_token,
        "source_url": source_url, "bucket": bucket, "downloaded_images": img_map,
        "prepared_md_path": str(prepared_path), "table_count": table_count,
        "chars": len(prepared_md),
    }


def _collect_reimport_targets(
    vault_path: Path,
) -> list[tuple[Path, str, str, dict[str, Any]]]:
    targets: list[tuple[Path, str, str, dict[str, Any]]] = []
    for doc_path, rel_path in iter_indexable_docs(vault_path):
        if rel_path == "catalog.md":
            continue
        try:
            orig_text = doc_path.read_text(encoding="utf-8")
        except OSError:
            continue
        fm, _ = split_frontmatter(orig_text)
        has_feishu_marker = bool(
            fm.get("feishu_doc_token")
            or str(fm.get("skill") or "").strip() == "aiwiki-import-feishu"
            or str(fm.get("kind") or "").strip().lower() == "feishu"
        )
        source_url = str(fm.get("source_url") or "").strip()
        if has_feishu_marker and source_url:
            targets.append((doc_path, source_url, orig_text, fm))
    return targets


def _reimport_single_doc(
    vault_path: Path, item: tuple[Path, str, str, dict[str, Any]]
) -> dict[str, Any]:
    doc_path, source_url, orig_text, orig_fm = item
    slug = doc_path.stem
    res = import_feishu_doc(source_url, vault_root=vault_path, slug=slug, workers=2)
    prepared_md = Path(res["prepared_md_path"]).read_text(encoding="utf-8")
    final_md = render_markdown_with_frontmatter(
        prepared_md,
        preserved_aliases=orig_fm.get("aliases") or None,
        preserved_tags=orig_fm.get("tags") or None,
    )
    raw_tc = res.get("table_count")
    table_count = raw_tc if isinstance(raw_tc, int) else count_markdown_tables(final_md)
    changed = final_md != orig_text
    atomic_write_text(doc_path, final_md)
    return {
        "slug": slug,
        "path": doc_path.relative_to(vault_path).as_posix(),
        "title": res.get("title", ""),
        "doc_token": res.get("doc_token", ""),
        "source_url": source_url,
        "table_count": table_count,
        "changed": changed,
    }


def reimport_vault_feishu_docs(vault_root: Path, *, workers: int = 6) -> dict[str, Any]:
    """Concurrently re-import all Feishu-sourced documents across `<vault_root>/docs/**/*.md`."""
    vault_path = Path(vault_root).expanduser().resolve()
    targets = _collect_reimport_targets(vault_path)
    if not targets:
        return {
            "vault_root": str(vault_path), "reimported_count": 0,
            "docs_with_tables": [], "changed_docs": [], "documents": [], "failed": [],
        }

    doc_results: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    max_w = max(1, min(workers, len(targets)))
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        future_map = {pool.submit(_reimport_single_doc, vault_path, item): item[0] for item in targets}
        for fut in as_completed(future_map):
            doc_path = future_map[fut]
            try:
                doc_results.append(fut.result())
            except Exception as exc:
                failed.append({"path": doc_path.relative_to(vault_path).as_posix(), "error": str(exc)})

    doc_results.sort(key=lambda r: r["path"])
    return {
        "vault_root": str(vault_path),
        "reimported_count": len(doc_results),
        "docs_with_tables": [r["slug"] for r in doc_results if r["table_count"] > 0],
        "changed_docs": [r["slug"] for r in doc_results if r["changed"]],
        "documents": doc_results,
        "failed": failed,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch a Feishu doc, concurrently archive media, and emit compliant Markdown."
    )
    parser.add_argument("doc", nargs="?", default=None, help="Feishu doc URL or token")
    parser.add_argument("--vault", type=Path, default=None, help="Target AIWiki vault root")
    parser.add_argument("--slug", default=None, help="Target slug (defaults to feishu-<title-slug>)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output dir for prepared.md")
    parser.add_argument("--workers", type=int, default=None, help="Concurrent workers")
    parser.add_argument("--trim-whiteboards", action="store_true", help="Batch auto-crop whiteboard images")
    parser.add_argument("--reimport-vault", action="store_true", help="Concurrently re-import Feishu docs")
    parser.add_argument("--padding", type=int, default=24, help="Margin in pixels around trimmed diagrams")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.trim_whiteboards:
        if args.vault is None:
            parser.error("--vault is required when --trim-whiteboards is passed")
        res = trim_vault_whiteboards(args.vault, padding=args.padding)
        print(
            json.dumps(res, ensure_ascii=False, indent=2)
            if args.json
            else f"Trimmed {res['trimmed_count']}/{res['discovered_count']} whiteboard images "
                 f"(updated {len(res['updated_markdown_files'])} markdown files)"
        )
        return 0
    if args.reimport_vault:
        if args.vault is None:
            parser.error("--vault is required when --reimport-vault is passed")
        res = reimport_vault_feishu_docs(args.vault, workers=args.workers if args.workers is not None else 6)
        print(
            json.dumps(res, ensure_ascii=False, indent=2)
            if args.json
            else f"Re-imported {res['reimported_count']} Feishu docs "
                 f"({len(res['changed_docs'])} changed, {len(res['docs_with_tables'])} with tables)"
        )
        return 0
    if not args.doc:
        parser.error("the following arguments are required: doc (unless --trim-whiteboards or --reimport-vault is passed)")
    res = import_feishu_doc(
        args.doc, vault_root=args.vault, slug=args.slug, out_dir=args.out_dir,
        workers=args.workers if args.workers is not None else 4,
    )
    print(
        json.dumps(res, ensure_ascii=False, indent=2)
        if args.json
        else f"Prepared {res['prepared_md_path']} (slug={res['slug']}, images={len(res['downloaded_images'])})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
