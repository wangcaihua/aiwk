#!/usr/bin/env python3
"""Deterministic Feishu / Lark document fetcher, media localizer, and Markdown converter.

Replaces multi-turn Agent XML parsing and N separate `aiwk media put` CLI calls
with a single fast, concurrent, runtime-agnostic command.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parents[2]
for _p in (str(_SCRIPTS_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aiwiki.fs_utils import atomic_write_text, iter_indexable_docs, make_slug, normalize_rel_path  # noqa: E402
from aiwiki.parsing.frontmatter import split_frontmatter  # noqa: E402
from aiwiki.vault.linter import run_lint  # noqa: E402
from aiwiki.vault.writer import write_markdown  # noqa: E402
from feishu_lib.directory_import import import_feishu_directory  # noqa: E402
from feishu_lib.lark_client import (  # noqa: E402
    compute_attachments_rel_prefix,
    detect_feishu_wiki_target,
    download_media_item,
    extract_doc_token,
    fetch_feishu_doc,
    fetch_feishu_doc_with_meta,
    is_feishu_folder_url,
    is_feishu_wiki_url,
    run_lark_json,
)
from feishu_lib.vault_sync import (  # noqa: E402
    FeishuVaultEntry,
    build_feishu_vault_index,
    build_token_to_rel_path,
    find_existing_feishu_doc,
    is_feishu_doc_unchanged,
    rewrite_feishu_internal_links,
)
from feishu_lib.whiteboard import trim_vault_whiteboards, trim_whiteboard_whitespace  # noqa: E402
from feishu_lib.xml_converter import (  # noqa: E402
    convert_feishu_xml_to_markdown,
    count_markdown_tables,
    extract_media_tasks,
    render_markdown_with_frontmatter,
)

# Re-exported for test monkeypatching (`monkeypatch.setattr(mod, "_run_lark_json", ...)`)
_run_lark_json = run_lark_json
_WIKI_TOKEN_RE = re.compile(r"/wiki/([A-Za-z0-9]+)")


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
    tasks = extract_media_tasks(xml_content)
    media_tasks: list[tuple[str, str]] = [
        (item["token"], "media" if item["type"] == "image" else item["type"])
        for item in tasks
    ]
    return table_count, media_tasks


def _analyze_xml_media(xml_content: str) -> tuple[int, list[dict[str, str]]]:
    root = ET.fromstring(f"<doc>{xml_content}</doc>")
    table_count = sum(1 for elem in root.iter() if elem.tag == "table")
    return table_count, extract_media_tasks(xml_content)


def _normalize_target_subdir(target_dir: str | None) -> str | None:
    if target_dir is None:
        return None
    norm_dir = normalize_rel_path(target_dir).strip("/")
    return "" if norm_dir == "." else norm_dir


def _format_lint_summary(lint_res: dict[str, Any]) -> dict[str, Any]:
    return {"ok": bool(lint_res.get("ok")), **(lint_res.get("summary") or {})}


def _read_existing_frontmatter(entry: FeishuVaultEntry | None) -> dict[str, Any]:
    if entry is None:
        return {}
    try:
        fm, _ = split_frontmatter(entry.abs_path.read_text(encoding="utf-8"))
        return fm if isinstance(fm, dict) else {}
    except OSError:
        return {}


def import_feishu_doc(
    doc_or_url: str,
    *,
    vault_root: Path | None = None,
    slug: str | None = None,
    target_dir: str | None = None,
    out_dir: Path | None = None,
    workers: int = 4,
    write: bool = False,
    auto_index: bool = True,
    force: bool = False,
    wiki_token: str | None = None,
    source_url: str | None = None,
    fallback_title: str | None = None,
    preserve_frontmatter: dict[str, Any] | None = None,
    vault_index: dict[str, FeishuVaultEntry] | None = None,
    token_to_rel_path: dict[str, str] | None = None,
    run_lint_on_write: bool | None = None,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch a Feishu document, download media concurrently, and write prepared.md (and optionally to Vault)."""
    lark_fn = run_lark_fn or _run_lark_json
    stripped_ref = doc_or_url.strip()
    resolved_wiki_token = (wiki_token or "").strip() or None
    if not resolved_wiki_token:
        m_wiki = _WIKI_TOKEN_RE.search(stripped_ref)
        if m_wiki and is_feishu_wiki_url(stripped_ref):
            resolved_wiki_token = m_wiki.group(1)

    meta = fetch_feishu_doc_with_meta(doc_or_url, run_lark_fn=lark_fn)
    doc_token = meta["doc_token"]
    xml_content = meta["xml_content"]
    revision_id = meta.get("revision_id")
    modified_time = meta.get("modified_time")
    resolved_source_url = (
        (source_url or "").strip()
        or (stripped_ref if stripped_ref.startswith(("http://", "https://")) else "")
        or (f"https://feishu.cn/wiki/{resolved_wiki_token}" if resolved_wiki_token else "")
        or meta.get("url")
        or f"https://feishu.cn/docx/{doc_token}"
    )

    v_root = vault_root.expanduser().resolve() if vault_root is not None else None
    idx: dict[str, FeishuVaultEntry] = {}
    existing_entry: FeishuVaultEntry | None = None
    if v_root is not None:
        idx = vault_index if vault_index is not None else build_feishu_vault_index(v_root)
        existing_entry = find_existing_feishu_doc(
            idx,
            doc_token=doc_token,
            wiki_token=resolved_wiki_token,
            source_url=resolved_source_url,
        )

    explicit_norm_dir = _normalize_target_subdir(target_dir)
    if existing_entry is not None and explicit_norm_dir is None:
        existing_dir = posixpath.dirname(existing_entry.rel_path)
        effective_dir: str | None = "" if existing_dir == "." else existing_dir
    elif explicit_norm_dir is not None:
        effective_dir = explicit_norm_dir
    elif write:
        effective_dir = "sources"
    else:
        effective_dir = None

    effective_slug_hint = slug or (existing_entry.abs_path.stem if existing_entry is not None else None)
    planned_rel_path: str | None = None
    if effective_dir is not None and effective_slug_hint:
        planned_rel_path = (
            f"{effective_dir}/{effective_slug_hint}.md" if effective_dir else f"{effective_slug_hint}.md"
        )

    if (
        existing_entry is not None
        and not force
        and (planned_rel_path is None or planned_rel_path == existing_entry.rel_path)
        and is_feishu_doc_unchanged(
            existing_entry,
            remote_revision_id=revision_id,
            remote_modified_time=modified_time,
        )
    ):
        return {
            "status": "skipped_unchanged",
            "skipped_unchanged": True,
            "title": existing_entry.title or meta.get("title") or fallback_title or "",
            "slug": existing_entry.abs_path.stem,
            "doc_token": doc_token,
            "wiki_token": resolved_wiki_token,
            "revision_id": revision_id,
            "modified_time": modified_time,
            "source_url": resolved_source_url,
            "rel_path": existing_entry.rel_path,
            "target_rel_path": existing_entry.rel_path,
            "written_path": str(existing_entry.abs_path),
            "downloaded_images": {},
            "table_count": 0,
            "chars": 0,
            "rewritten_links": 0,
        }

    merged_preserve_fm = dict(_read_existing_frontmatter(existing_entry))
    if preserve_frontmatter:
        for k, v in preserve_frontmatter.items():
            if v is not None:
                merged_preserve_fm[k] = v

    bucket = f"feishu-{doc_token}"
    work_dir, bucket_dir = _resolve_feishu_dirs(bucket, v_root, out_dir)
    table_count, task_items = _analyze_xml_media(xml_content)
    att_prefix = compute_attachments_rel_prefix(effective_dir)

    img_map: dict[str, str] = {}
    if task_items:
        dl_parent = Path("/tmp") if Path("/tmp").is_dir() else work_dir
        with tempfile.TemporaryDirectory(prefix="aiwiki-feishu-dl-", dir=str(dl_parent)) as tmp:
            tmp_dir = Path(tmp)
            max_w = max(1, min(workers, len(task_items)))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                futures = []
                for idx_num, item in enumerate(task_items, start=1):
                    raw_type = item["type"]
                    dl_type = "media" if raw_type == "image" else raw_type
                    fname = item.get("name") or None if dl_type == "file" else None
                    futures.append(
                        pool.submit(
                            download_media_item,
                            item["token"],
                            dl_type,
                            idx_num,
                            tmp_dir,
                            bucket_dir,
                            bucket,
                            filename=fname,
                            attachments_rel_prefix=att_prefix,
                            run_lark_fn=lark_fn,
                        )
                    )
                for fut in futures:
                    tok, rel = fut.result()
                    img_map[tok] = rel

    title_txt, prepared_md = convert_feishu_xml_to_markdown(
        xml_content,
        doc_token=doc_token,
        source_url=resolved_source_url,
        img_map=img_map,
        fallback_title=fallback_title or meta.get("title") or "Feishu Document",
        feishu_wiki_token=resolved_wiki_token,
        feishu_revision_id=revision_id,
        feishu_modified_time=modified_time,
        preserve_frontmatter=merged_preserve_fm or None,
    )
    final_slug = (
        slug
        or (existing_entry.abs_path.stem if existing_entry is not None else None)
        or f"feishu-{make_slug(title_txt, default=doc_token[:12].lower())}"
    )

    target_rel_path: str | None = None
    if effective_dir is not None:
        target_rel_path = f"{effective_dir}/{final_slug}.md" if effective_dir else f"{final_slug}.md"

    rewritten_links = 0
    if target_rel_path is not None and (write or token_to_rel_path or idx):
        link_map = dict(token_to_rel_path) if token_to_rel_path is not None else build_token_to_rel_path(idx)
        if doc_token:
            link_map.setdefault(f"docx:{doc_token}", target_rel_path)
            link_map.setdefault(doc_token, target_rel_path)
        if resolved_wiki_token:
            link_map.setdefault(f"wiki:{resolved_wiki_token}", target_rel_path)
            link_map.setdefault(resolved_wiki_token, target_rel_path)
        prepared_md, rewritten_links = rewrite_feishu_internal_links(
            prepared_md,
            current_rel_path=target_rel_path,
            token_to_rel_path=link_map,
        )

    prepared_path = work_dir / "prepared.md"
    atomic_write_text(prepared_path, prepared_md)
    result: dict[str, Any] = {
        "status": "updated" if existing_entry is not None else "imported",
        "skipped_unchanged": False,
        "title": title_txt,
        "slug": final_slug,
        "doc_token": doc_token,
        "source_url": resolved_source_url,
        "bucket": bucket,
        "downloaded_images": img_map,
        "prepared_md_path": str(prepared_path),
        "table_count": table_count,
        "chars": len(prepared_md),
        "rewritten_links": rewritten_links,
    }
    if resolved_wiki_token:
        result["wiki_token"] = resolved_wiki_token
    if revision_id is not None:
        result["revision_id"] = revision_id
    if modified_time is not None:
        result["modified_time"] = modified_time
    if effective_dir is not None and target_rel_path is not None:
        result["target_dir"] = effective_dir
        result["target_rel_path"] = target_rel_path

    if write:
        if v_root is None:
            raise ValueError("vault_root is required when write=True")
        assert target_rel_path is not None
        write_res = write_markdown(
            v_root,
            target_rel_path,
            prepared_md,
            auto_index=auto_index,
        )
        result["written_path"] = write_res["abs_path"]
        result["rel_path"] = write_res["path"]
        result["indexed"] = bool(write_res.get("indexed", False))
        if write_res.get("index_warning"):
            result["index_warning"] = write_res["index_warning"]
        should_lint = True if run_lint_on_write is None else run_lint_on_write
        if should_lint:
            result["lint"] = _format_lint_summary(run_lint(v_root, fix_links=True))
    return result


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
            or fm.get("feishu_wiki_token")
            or str(fm.get("skill") or "").strip() == "aiwiki-import-feishu"
            or str(fm.get("kind") or "").strip().lower() == "feishu"
        )
        source_url = str(fm.get("source_url") or "").strip()
        if has_feishu_marker and source_url:
            targets.append((doc_path, source_url, orig_text, fm))
    return targets


def _reimport_single_doc(
    vault_path: Path,
    item: tuple[Path, str, str, dict[str, Any]],
    *,
    force: bool = False,
    vault_index: dict[str, FeishuVaultEntry] | None = None,
    token_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    doc_path, source_url, orig_text, orig_fm = item
    slug = doc_path.stem
    rel_dir = doc_path.parent.relative_to(vault_path / "docs").as_posix()
    target_dir = "" if rel_dir == "." else rel_dir
    rel_path_from_docs = doc_path.relative_to(vault_path / "docs").as_posix()
    res = import_feishu_doc(
        source_url,
        vault_root=vault_path,
        slug=slug,
        target_dir=target_dir,
        workers=2,
        force=force,
        wiki_token=str(orig_fm.get("feishu_wiki_token") or "").strip() or None,
        source_url=source_url,
        preserve_frontmatter=orig_fm,
        vault_index=vault_index,
        token_to_rel_path=token_map,
    )
    if res.get("status") == "skipped_unchanged":
        return {
            "slug": slug,
            "path": doc_path.relative_to(vault_path).as_posix(),
            "rel_path": rel_path_from_docs,
            "title": res.get("title", ""),
            "doc_token": res.get("doc_token", ""),
            "source_url": source_url,
            "table_count": 0,
            "changed": False,
            "status": "skipped_unchanged",
            "skipped_unchanged": True,
        }

    prepared_md = Path(res["prepared_md_path"]).read_text(encoding="utf-8")
    final_md = render_markdown_with_frontmatter(
        prepared_md,
        preserved_aliases=orig_fm.get("aliases") or None,
        preserved_tags=orig_fm.get("tags") or None,
        feishu_wiki_token=res.get("wiki_token") or orig_fm.get("feishu_wiki_token"),
        feishu_revision_id=res.get("revision_id"),
        feishu_modified_time=res.get("modified_time"),
        preserve_frontmatter=orig_fm,
    )
    if token_map:
        final_md, _ = rewrite_feishu_internal_links(
            final_md,
            current_rel_path=rel_path_from_docs,
            token_to_rel_path=token_map,
        )
    raw_tc = res.get("table_count")
    table_count = raw_tc if isinstance(raw_tc, int) else count_markdown_tables(final_md)
    write_res = write_markdown(vault_path, rel_path_from_docs, final_md, auto_index=False)
    written_text = Path(write_res["abs_path"]).read_text(encoding="utf-8")
    changed = written_text != orig_text
    return {
        "slug": slug,
        "path": doc_path.relative_to(vault_path).as_posix(),
        "rel_path": write_res["path"],
        "title": res.get("title", ""),
        "doc_token": res.get("doc_token", ""),
        "source_url": source_url,
        "table_count": table_count,
        "changed": changed,
        "status": "updated",
        "skipped_unchanged": False,
    }


def reimport_vault_feishu_docs(
    vault_root: Path,
    *,
    workers: int = 6,
    force: bool = False,
    auto_index: bool = False,
) -> dict[str, Any]:
    """Concurrently re-import all Feishu-sourced documents across `<vault_root>/docs/**/*.md`."""
    vault_path = Path(vault_root).expanduser().resolve()
    targets = _collect_reimport_targets(vault_path)
    if not targets:
        lint_res = run_lint(vault_path, fix_links=True) if (vault_path / "docs").is_dir() else {"ok": True, "summary": {}}
        return {
            "vault_root": str(vault_path),
            "reimported_count": 0,
            "skipped_unchanged_count": 0,
            "docs_with_tables": [],
            "changed_docs": [],
            "documents": [],
            "skipped_unchanged": [],
            "failed": [],
            "indexed": False,
            "lint": _format_lint_summary(lint_res),
        }

    vault_index = build_feishu_vault_index(vault_path)
    token_map = build_token_to_rel_path(vault_index)

    doc_results: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    max_w = max(1, min(workers, len(targets)))
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        future_map = {
            pool.submit(
                _reimport_single_doc,
                vault_path,
                item,
                force=force,
                vault_index=vault_index,
                token_map=token_map,
            ): item[0]
            for item in targets
        }
        for fut in as_completed(future_map):
            doc_path = future_map[fut]
            try:
                doc_results.append(fut.result())
            except Exception as exc:
                failed.append({"path": doc_path.relative_to(vault_path).as_posix(), "error": str(exc)})

    doc_results.sort(key=lambda r: r["path"])
    reimported = [r for r in doc_results if not r.get("skipped_unchanged")]
    unchanged = [r for r in doc_results if r.get("skipped_unchanged")]

    lint_res = run_lint(vault_path, fix_links=True)
    indexed = False
    if auto_index and reimported:
        from aiwiki.indexing.pipeline import index_vault

        index_vault(vault_path, paths=[r["rel_path"] for r in reimported])
        indexed = True

    return {
        "vault_root": str(vault_path),
        "reimported_count": len(reimported),
        "skipped_unchanged_count": len(unchanged),
        "docs_with_tables": [r["slug"] for r in reimported if r["table_count"] > 0],
        "changed_docs": [r["slug"] for r in reimported if r["changed"]],
        "documents": doc_results,
        "skipped_unchanged": unchanged,
        "failed": failed,
        "indexed": indexed,
        "lint": _format_lint_summary(lint_res),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch a Feishu doc, concurrently archive media, and emit compliant Markdown."
    )
    parser.add_argument("doc", nargs="?", default=None, help="Feishu doc/folder/wiki URL or token")
    parser.add_argument("--vault", type=Path, default=None, help="Target AIWiki vault root")
    parser.add_argument("--slug", default=None, help="Target slug (defaults to feishu-<title-slug>)")
    parser.add_argument("--dir", "-d", default=None, help="Target directory inside <vault>/docs/ (e.g. triton)")
    parser.add_argument("--write", action="store_true", help="Write directly to <vault>/docs/ via write_markdown and run run_lint")
    parser.add_argument("--force", action="store_true", help="Force re-import even when revision/modified time matches vault note")
    parser.add_argument("--single", action="store_true", help="Import a Wiki node as a single doc even if it has child nodes")
    parser.add_argument("--folder", action="store_true", help="Treat input as a Feishu Drive folder")
    parser.add_argument("--recursive", action="store_true", help="Recursively import a Drive folder or Wiki subtree")
    parser.add_argument("--no-index", action="store_true", help="Skip indexing after --write or directory import")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output dir for prepared.md")
    parser.add_argument("--workers", type=int, default=None, help="Concurrent workers")
    parser.add_argument("--trim-whiteboards", action="store_true", help="Batch auto-crop whiteboard images")
    parser.add_argument("--reimport-vault", action="store_true", help="Concurrently re-import Feishu docs")
    parser.add_argument("--padding", type=int, default=24, help="Margin in pixels around trimmed diagrams")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    return parser


def _should_probe_wiki_target(doc_arg: str) -> bool:
    raw = doc_arg.strip()
    if is_feishu_wiki_url(raw):
        return True
    if "://" in raw:
        return False
    return not raw.lower().startswith(("dox", "doc", "fld", "sht", "bas"))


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
        res = reimport_vault_feishu_docs(
            args.vault,
            workers=args.workers if args.workers is not None else 6,
            force=bool(args.force),
            auto_index=bool(args.write and not args.no_index),
        )
        print(
            json.dumps(res, ensure_ascii=False, indent=2)
            if args.json
            else f"Re-imported {res['reimported_count']} Feishu docs "
                 f"({len(res['changed_docs'])} changed, {len(res['docs_with_tables'])} with tables, "
                 f"{res['skipped_unchanged_count']} skipped unchanged)"
        )
        return 0
    if not args.doc:
        parser.error("the following arguments are required: doc (unless --trim-whiteboards or --reimport-vault is passed)")
    if args.single and (args.recursive or args.folder or is_feishu_folder_url(args.doc)):
        parser.error("--single cannot be combined with --recursive, --folder, or a Drive folder URL")

    run_directory = bool(args.folder or args.recursive or is_feishu_folder_url(args.doc))
    wiki_info: dict[str, Any] | None = None
    if not run_directory and _should_probe_wiki_target(args.doc):
        wiki_info = detect_feishu_wiki_target(args.doc, run_lark_fn=_run_lark_json)
        if wiki_info.get("is_wiki") and wiki_info.get("should_recurse") and not args.single:
            run_directory = True

    if run_directory:
        if args.vault is None:
            parser.error("--vault is required for directory/folder import")
        res = import_feishu_directory(
            args.doc,
            vault_root=args.vault,
            target_dir=args.dir,
            force_folder=bool(args.folder),
            workers=args.workers if args.workers is not None else 4,
            auto_index=not args.no_index,
            force=bool(args.force),
            import_doc_fn=import_feishu_doc,
            run_lark_fn=_run_lark_json,
        )
        print(
            json.dumps(res, ensure_ascii=False, indent=2)
            if args.json
            else f"Imported {res['imported_count']} docs into {res['vault_dir_path']} "
                 f"(indexed={res['indexed']}, skipped_unchanged={res.get('skipped_unchanged_count', 0)})"
        )
        return 0

    if args.write and args.vault is None:
        parser.error("--vault is required when --write is passed")

    doc_ref = args.doc
    wiki_token: str | None = None
    source_url: str | None = None
    fallback_title: str | None = None
    if wiki_info and wiki_info.get("is_wiki"):
        wiki_token = str(wiki_info.get("node_token") or "").strip() or None
        obj_token = str(wiki_info.get("obj_token") or "").strip()
        if obj_token:
            doc_ref = obj_token
        raw_doc = args.doc.strip()
        if raw_doc.startswith(("http://", "https://")):
            source_url = raw_doc
        elif wiki_token:
            source_url = f"https://feishu.cn/wiki/{wiki_token}"
        fallback_title = wiki_info.get("title") or None

    res = import_feishu_doc(
        doc_ref,
        vault_root=args.vault,
        slug=args.slug,
        target_dir=args.dir,
        out_dir=args.out_dir,
        workers=args.workers if args.workers is not None else 4,
        write=bool(args.write),
        auto_index=not args.no_index,
        force=bool(args.force),
        wiki_token=wiki_token,
        source_url=source_url,
        fallback_title=fallback_title,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif res.get("status") == "skipped_unchanged":
        print(f"Skipped unchanged {res.get('rel_path') or res['doc_token']}")
    elif args.write:
        print(
            f"Wrote {res['written_path']} (slug={res['slug']}, "
            f"images={len(res['downloaded_images'])}, indexed={res.get('indexed', False)})"
        )
    else:
        print(f"Prepared {res['prepared_md_path']} (slug={res['slug']}, images={len(res['downloaded_images'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
