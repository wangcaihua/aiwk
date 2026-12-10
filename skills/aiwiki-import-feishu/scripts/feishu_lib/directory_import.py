"""Feishu Drive folder and Wiki subtree recursive discovery and Vault directory import."""

from __future__ import annotations

import inspect
import posixpath
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from aiwiki.fs_utils import make_slug, normalize_rel_path
from aiwiki.parsing.frontmatter import split_frontmatter
from aiwiki.vault.linter import run_lint
from aiwiki.vault.writer import write_markdown
from feishu_lib.lark_client import (
    extract_doc_token,
    extract_folder_token,
    get_wiki_node,
    inspect_feishu_resource,
    is_feishu_folder_url,
    list_drive_folder_items,
    list_wiki_child_nodes,
    run_lark_json,
)
from feishu_lib.vault_sync import (
    FeishuVaultEntry,
    build_feishu_vault_index,
    build_token_to_rel_path,
    find_existing_feishu_doc,
    rewrite_feishu_internal_links,
)
from feishu_lib.xml_converter import render_markdown_with_frontmatter

_DOC_TYPES = frozenset({"docx", "doc", "wiki"})
_WIKI_DOC_TYPES = frozenset({"docx", "doc"})


def _normalize_target_dir(target_dir: str | None, fallback_name: str, fallback_default: str) -> str:
    if target_dir is not None:
        cleaned = normalize_rel_path(target_dir).strip("/")
        if cleaned and cleaned != ".":
            return cleaned
    return make_slug(fallback_name, default=fallback_default)


def _allocate_unique_slug(used_by_dir: dict[str, set[str]], cur_dir: str, title: str, token: str) -> str:
    used = used_by_dir.setdefault(cur_dir, set())
    base = f"feishu-{make_slug(title, default=token[:12].lower())}"
    cand = base
    suffix = 2
    while cand in used:
        cand = f"{base}-{suffix}"
        suffix += 1
    used.add(cand)
    return cand


def _resolve_drive_item(item: dict[str, Any]) -> tuple[str, str, str, str]:
    item_type = str(item.get("type") or "").strip().lower()
    token = str(item.get("token") or "").strip()
    name = str(item.get("name") or token or "untitled").strip()
    url = str(item.get("url") or "").strip()
    if item_type == "shortcut":
        sc = item.get("shortcut_info")
        if isinstance(sc, dict):
            item_type = str(sc.get("target_type") or "").strip().lower()
            token = str(sc.get("target_token") or token).strip()
            url = ""
    return item_type, token, name, url


def discover_drive_folder_tree(
    folder_url_or_token: str,
    *,
    target_dir: str | None = None,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, str]]]:
    """Recursively discover importable documents in a Feishu Drive folder tree."""
    runner = run_lark_fn or run_lark_json
    root_token = extract_folder_token(folder_url_or_token) or extract_doc_token(folder_url_or_token)
    meta = inspect_feishu_resource(folder_url_or_token, resource_type="folder", run_lark_fn=runner)
    root_name = str(meta.get("title") or meta.get("name") or "").strip()
    root_dir = _normalize_target_dir(target_dir, root_name, f"feishu-{root_token[:8].lower()}")

    docs: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    used_slugs: dict[str, set[str]] = {}
    visited_folders: set[str] = set()

    def _walk(folder_tok: str, cur_dir: str) -> None:
        if not folder_tok or folder_tok in visited_folders:
            return
        visited_folders.add(folder_tok)
        for item in list_drive_folder_items(folder_tok, run_lark_fn=runner):
            itype, tok, name, url = _resolve_drive_item(item)
            if not tok:
                continue
            if itype == "folder":
                seg = make_slug(name, default=tok[:8].lower())
                _walk(tok, f"{cur_dir}/{seg}")
                continue
            if itype in _DOC_TYPES:
                slug = _allocate_unique_slug(used_slugs, cur_dir, name, tok)
                ref = url or (f"https://feishu.cn/wiki/{tok}" if itype == "wiki" else tok)
                docs.append({
                    "url_or_token": ref,
                    "title": name,
                    "slug": slug,
                    "target_dir": cur_dir,
                    "rel_path": f"{cur_dir}/{slug}.md",
                    "doc_token": tok if itype in ("docx", "doc") else None,
                    "wiki_token": tok if itype == "wiki" else None,
                })
            else:
                skipped.append({"token": tok, "name": name, "type": itype or "unknown"})

    _walk(root_token, root_dir)
    return root_dir, docs, skipped


def discover_wiki_tree(
    wiki_url_or_token: str,
    *,
    target_dir: str | None = None,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, str]]]:
    """Recursively discover importable documents under a Feishu Wiki node subtree."""
    runner = run_lark_fn or run_lark_json
    root_node = get_wiki_node(wiki_url_or_token, run_lark_fn=runner)
    space_id = str(root_node.get("space_id") or "").strip()
    root_node_token = str(root_node.get("node_token") or extract_doc_token(wiki_url_or_token)).strip()
    root_title = str(root_node.get("title") or "").strip()
    root_dir = _normalize_target_dir(target_dir, root_title, f"feishu-{root_node_token[:8].lower()}")

    docs: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    used_slugs: dict[str, set[str]] = {}
    visited_nodes: set[str] = set()

    def _record_node(node: dict[str, Any], cur_dir: str) -> None:
        node_tok = str(node.get("node_token") or "").strip()
        obj_tok = str(node.get("obj_token") or node_tok).strip()
        obj_type = str(node.get("obj_type") or "").strip().lower()
        title = str(node.get("title") or obj_tok or "untitled").strip()
        if obj_type in _WIKI_DOC_TYPES and obj_tok:
            slug = _allocate_unique_slug(used_slugs, cur_dir, title, obj_tok)
            docs.append({
                "url_or_token": f"https://feishu.cn/wiki/{node_tok}" if node_tok else obj_tok,
                "title": title,
                "slug": slug,
                "target_dir": cur_dir,
                "rel_path": f"{cur_dir}/{slug}.md",
                "doc_token": obj_tok,
                "wiki_token": node_tok or None,
            })
        elif obj_tok:
            skipped.append({"token": obj_tok, "name": title, "type": obj_type or "unknown"})

    def _walk(parent_tok: str, cur_dir: str) -> None:
        if not space_id or not parent_tok or parent_tok in visited_nodes:
            return
        visited_nodes.add(parent_tok)
        for child in list_wiki_child_nodes(space_id, parent_tok, run_lark_fn=runner):
            child_tok = str(child.get("node_token") or "").strip()
            child_title = str(child.get("title") or child_tok or "section").strip()
            if child.get("has_child"):
                sub_dir = f"{cur_dir}/{make_slug(child_title, default=child_tok[:8].lower())}"
                _record_node(child, sub_dir)
                _walk(child_tok, sub_dir)
            else:
                _record_node(child, cur_dir)

    _record_node(root_node, root_dir)
    _walk(root_node_token, root_dir)
    return root_dir, docs, skipped


def _read_entry_frontmatter(entry: FeishuVaultEntry | None) -> dict[str, Any]:
    if entry is None:
        return {}
    try:
        fm, _ = split_frontmatter(entry.abs_path.read_text(encoding="utf-8"))
        return fm if isinstance(fm, dict) else {}
    except OSError:
        return {}


def import_feishu_directory(
    url_or_token: str,
    *,
    vault_root: Path,
    target_dir: str | None = None,
    force_folder: bool = False,
    workers: int = 4,
    auto_index: bool = True,
    force: bool = False,
    import_doc_fn: Callable[..., dict[str, Any]] | None = None,
    run_lark_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Import a Feishu Drive folder or Wiki subtree into a matching `<vault>/docs/<dir>/` folder."""
    vault_path = Path(vault_root).expanduser().resolve()
    runner = run_lark_fn or run_lark_json
    if force_folder or is_feishu_folder_url(url_or_token):
        root_dir, docs, skipped = discover_drive_folder_tree(
            url_or_token, target_dir=target_dir, run_lark_fn=runner
        )
    else:
        root_dir, docs, skipped = discover_wiki_tree(
            url_or_token, target_dir=target_dir, run_lark_fn=runner
        )

    vault_dir_path = (vault_path / "docs" / root_dir).resolve()
    vault_dir_path.mkdir(parents=True, exist_ok=True)

    if import_doc_fn is None:
        from import_feishu import import_feishu_doc

        import_doc_fn = import_feishu_doc

    vault_index = build_feishu_vault_index(vault_path)
    token_map = build_token_to_rel_path(vault_index)

    existing_by_rel: dict[str, FeishuVaultEntry] = {}
    for item in docs:
        existing = find_existing_feishu_doc(
            vault_index,
            doc_token=item.get("doc_token"),
            wiki_token=item.get("wiki_token"),
            source_url=item["url_or_token"],
        )
        if existing is not None:
            if target_dir is None:
                existing_dir = posixpath.dirname(existing.rel_path)
                item["rel_path"] = existing.rel_path
                item["slug"] = existing.abs_path.stem
                item["target_dir"] = "" if existing_dir == "." else existing_dir
            existing_by_rel[item["rel_path"]] = existing
        doc_tok = item.get("doc_token")
        wiki_tok = item.get("wiki_token")
        if doc_tok:
            token_map[f"docx:{doc_tok}"] = item["rel_path"]
            token_map[doc_tok] = item["rel_path"]
        if wiki_tok:
            token_map[f"wiki:{wiki_tok}"] = item["rel_path"]
            token_map[wiki_tok] = item["rel_path"]
        raw_ref = str(item.get("url_or_token") or "").strip()
        if raw_ref and "://" not in raw_ref:
            token_map.setdefault(raw_ref, item["rel_path"])

    sig = inspect.signature(import_doc_fn)
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    accepted_params = set(sig.parameters.keys())

    imported: list[dict[str, Any]] = []
    unchanged: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        existing = existing_by_rel.get(item["rel_path"])
        existing_fm = _read_entry_frontmatter(existing)
        kwargs: dict[str, Any] = {
            "vault_root": vault_path,
            "slug": item["slug"],
            "target_dir": item["target_dir"],
            "workers": 2,
        }
        if run_lark_fn is not None:
            kwargs["run_lark_fn"] = run_lark_fn
        optional_kwargs: dict[str, Any] = {
            "force": force,
            "wiki_token": item.get("wiki_token"),
            "vault_index": vault_index,
            "token_to_rel_path": token_map,
            "preserve_frontmatter": existing_fm or None,
        }
        for key, val in optional_kwargs.items():
            if accepts_kwargs or key in accepted_params:
                kwargs[key] = val

        res = import_doc_fn(item["url_or_token"], **kwargs)
        if (
            res.get("status") == "skipped_unchanged"
            and (vault_path / "docs" / item["rel_path"]).is_file()
        ):
            return {
                "path": item["rel_path"],
                "title": res.get("title") or item["title"],
                "slug": item["slug"],
                "doc_token": res.get("doc_token") or item.get("doc_token") or "",
                "table_count": 0,
                "status": "skipped_unchanged",
                "skipped_unchanged": True,
                "rewritten_links": 0,
            }

        prepared_md = Path(res["prepared_md_path"]).read_text(encoding="utf-8")
        if existing_fm and not (accepts_kwargs or "preserve_frontmatter" in accepted_params):
            prepared_md = render_markdown_with_frontmatter(
                prepared_md,
                feishu_wiki_token=item.get("wiki_token"),
                preserve_frontmatter=existing_fm,
            )
        final_md, batch_rewritten = rewrite_feishu_internal_links(
            prepared_md,
            current_rel_path=item["rel_path"],
            token_to_rel_path=token_map,
        )
        write_markdown(vault_path, item["rel_path"], final_md, auto_index=False)
        return {
            "path": item["rel_path"],
            "title": res.get("title") or item["title"],
            "slug": item["slug"],
            "doc_token": res.get("doc_token", ""),
            "table_count": res.get("table_count", 0),
            "status": res.get("status", "imported"),
            "skipped_unchanged": False,
            "rewritten_links": max(int(res.get("rewritten_links", 0)), batch_rewritten),
        }

    if docs:
        max_w = max(1, min(workers, len(docs)))
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            fut_map = {pool.submit(_run_one, item): item["rel_path"] for item in docs}
            for fut in as_completed(fut_map):
                rel_p = fut_map[fut]
                try:
                    res_item = fut.result()
                    if res_item.get("skipped_unchanged"):
                        unchanged.append(res_item)
                    else:
                        imported.append(res_item)
                except Exception as exc:
                    failed.append({"path": rel_p, "error": str(exc)})

    imported.sort(key=lambda d: d["path"])
    unchanged.sort(key=lambda d: d["path"])
    failed.sort(key=lambda d: d["path"])

    lint_res = run_lint(vault_path, fix_links=True)

    indexed = False
    if auto_index and imported:
        from aiwiki.indexing.pipeline import index_vault

        index_vault(vault_path, paths=[d["path"] for d in imported])
        indexed = True

    return {
        "vault_root": str(vault_path),
        "root_dir": root_dir,
        "vault_dir_path": str(vault_dir_path),
        "imported_count": len(imported),
        "skipped_unchanged_count": len(unchanged),
        "documents": imported,
        "skipped_unchanged": unchanged,
        "skipped": skipped,
        "failed": failed,
        "indexed": indexed,
        "rewritten_links_count": sum(int(d.get("rewritten_links", 0)) for d in imported),
        "lint": {"ok": bool(lint_res.get("ok")), **(lint_res.get("summary") or {})},
    }
