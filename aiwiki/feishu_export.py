"""Feishu / Lark document exporter with multi-image <grid> layout conversion and feishu_doc_token binding."""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from aiwiki.parser import (
    EXTERNAL_SCHEMES,
    normalize_rel_path,
    parse_document,
    replace_frontmatter,
    resolve_relative_path,
)
from aiwiki.state_db import StateDB
from aiwiki.vault_ops import load_vault_config, make_slug

_MD_IMAGE_RE = re.compile(r"!\[([^\[\]\n]*)\]\(([^)\n]+)\)")
_WIKI_EMBED_RE = re.compile(r"!\[\[([^\n]+?)\]\]")
_TABLE_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")


@dataclass
class FeishuConversionResult:
    content: str
    local_images: list[dict[str, str]] = field(default_factory=list)
    grid_tables_converted: int = 0


def _split_table_row(line: str) -> list[str] | None:
    s = line.strip()
    if "|" not in s:
        return None
    if not (s.startswith("|") or s.endswith("|")):
        return None
    inner = s.strip("|")
    cells = [c.strip() for c in inner.split("|")]
    return cells if len(cells) >= 2 else None


def _is_separator_row(cells: list[str] | None) -> bool:
    if not cells:
        return False
    return all(bool(_TABLE_SEP_CELL_RE.match(c)) for c in cells)


def _is_multi_image_row(cells: list[str] | None) -> bool:
    if not cells or len(cells) < 2:
        return False
    non_empty = [c for c in cells if c]
    if len(non_empty) < 2:
        return False
    return all(bool(_MD_IMAGE_RE.search(c) or _WIKI_EMBED_RE.search(c)) for c in non_empty)


def _resolve_local_image(
    raw_target: str,
    src_rel_path: str,
    docs_dir: Path,
) -> tuple[Path | None, str]:
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")].strip()
    else:
        target = target.split()[0].strip() if target else ""
    if not target or target.lower().startswith(EXTERNAL_SCHEMES):
        return None, ""
    target = target.split("#", 1)[0].split("?", 1)[0].strip()
    if not target:
        return None, ""

    resolved = resolve_relative_path(src_rel_path, target)
    if resolved:
        candidate = (docs_dir / resolved).resolve()
        if candidate.exists() and candidate.is_file():
            return candidate, resolved

    # Fallback: search under docs/attachments/ by literal filename (Obsidian embeds)
    att_dir = docs_dir / "attachments"
    if att_dir.exists():
        matches = list(att_dir.rglob(glob.escape(Path(target).name)))
        if matches:
            cand = matches[0].resolve()
            rel = normalize_rel_path(str(cand.relative_to(docs_dir.resolve())))
            return cand, rel

    return None, resolved or target


def convert_markdown_for_feishu(
    body: str,
    src_rel_path: str,
    docs_dir: Path,
) -> FeishuConversionResult:
    """Convert multi-image Markdown tables to Feishu <grid> blocks and collect local images."""
    lines = body.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    out_lines: list[str] = []
    local_images: list[dict[str, str]] = []
    seen_abs: set[str] = set()
    grid_count = 0

    in_fence = False
    fence_marker = ""
    i = 0
    n = len(lines)

    def _collect_images_from_line(text: str) -> None:
        for m in _MD_IMAGE_RE.finditer(text):
            alt, raw_path = m.group(1).strip(), m.group(2).strip()
            abs_p, rel_p = _resolve_local_image(raw_path, src_rel_path, docs_dir)
            if abs_p is not None and str(abs_p) not in seen_abs:
                seen_abs.add(str(abs_p))
                local_images.append(
                    {
                        "raw_path": raw_path,
                        "abs_path": str(abs_p),
                        "rel_path": rel_p,
                        "alt": alt,
                    }
                )
        for m in _WIKI_EMBED_RE.finditer(text):
            inner = m.group(1).strip()
            raw_path = inner.partition("|")[0].split("#", 1)[0].strip()
            abs_p, rel_p = _resolve_local_image(raw_path, src_rel_path, docs_dir)
            if abs_p is not None and str(abs_p) not in seen_abs:
                seen_abs.add(str(abs_p))
                local_images.append(
                    {
                        "raw_path": raw_path,
                        "abs_path": str(abs_p),
                        "rel_path": rel_p,
                        "alt": Path(raw_path).stem,
                    }
                )

    while i < n:
        line = lines[i]
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_marker = stripped[:3]
            out_lines.append(line)
            i += 1
            continue
        if in_fence:
            out_lines.append(line)
            if stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            i += 1
            continue

        # Check for multi-image Markdown table (row 0 images + row 1 separator + optional row 2 captions)
        img_cells = _split_table_row(line)
        sep_cells = _split_table_row(lines[i + 1]) if i + 1 < n else None
        if _is_multi_image_row(img_cells) and _is_separator_row(sep_cells):
            assert img_cells is not None
            _collect_images_from_line(line)
            cap_cells: list[str] | None = None
            consumed = 2
            if i + 2 < n:
                cand_cap = _split_table_row(lines[i + 2])
                if cand_cap and not _is_separator_row(cand_cap):
                    cap_cells = cand_cap
                    consumed = 3

            cols = len(img_cells)
            out_lines.append(f'<grid cols="{cols}">')
            for idx, img_cell in enumerate(img_cells):
                cap = cap_cells[idx].strip() if (cap_cells and idx < len(cap_cells)) else ""
                out_lines.append("<column>")
                out_lines.append(img_cell)
                if cap:
                    out_lines.append("")
                    out_lines.append(cap)
                out_lines.append("</column>")
            out_lines.append("</grid>")
            grid_count += 1
            i += consumed
            continue

        _collect_images_from_line(line)
        out_lines.append(line)
        i += 1

    return FeishuConversionResult(
        content="\n".join(out_lines).strip() + "\n",
        local_images=local_images,
        grid_tables_converted=grid_count,
    )


def update_frontmatter_token(md_path: Path, doc_token: str) -> None:
    """Persist feishu_doc_token into md_path YAML frontmatter without disturbing body or other fields."""
    raw = md_path.read_text(encoding="utf-8")
    updated = replace_frontmatter(raw, {"feishu_doc_token": doc_token})
    md_path.write_text(updated, encoding="utf-8")


def _default_lark_runner(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
    lark_bin = os.environ.get("AIWIKI_LARK_CLI", "lark-cli").strip() or "lark-cli"
    try:
        proc = subprocess.run(
            [lark_bin, *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"lark-cli timed out after {timeout}s: {' '.join(args[:3])}") from exc
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"lark-cli failed (exit {proc.returncode}): {msg}")
    stdout = (proc.stdout or "").strip()
    if not stdout:
        return {}
    try:
        parsed = json.loads(stdout)
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    except json.JSONDecodeError:
        # Try extracting trailing JSON object if CLI printed log lines before JSON
        start = stdout.find("{")
        end = stdout.rfind("}")
        if start != -1 and end > start:
            parsed = json.loads(stdout[start : end + 1])
            return parsed if isinstance(parsed, dict) else {"result": parsed}
        return {"raw_output": stdout}


def _extract_token_and_url(res: dict[str, Any], fallback_token: str | None = None) -> tuple[str | None, str | None]:
    data = res.get("data") if isinstance(res.get("data"), dict) else {}
    doc_obj = data.get("document") if isinstance(data.get("document"), dict) else {}

    token = (
        res.get("doc_token")
        or res.get("document_id")
        or res.get("token")
        or data.get("doc_token")
        or data.get("document_id")
        or data.get("token")
        or doc_obj.get("document_id")
        or fallback_token
    )
    url = (
        res.get("url")
        or res.get("doc_url")
        or data.get("url")
        or data.get("doc_url")
        or doc_obj.get("url")
    )
    if not url and token:
        url = f"https://feishu.cn/docx/{token}"
    return (str(token) if token else None), (str(url) if url else None)


class FeishuExporter:
    """Export single Markdown pages or synthesized topics to Feishu Docs with token binding."""

    def __init__(
        self,
        vault_root: Path | str,
        state_db: StateDB | None = None,
        search_index: Any | None = None,
        lark_runner: Callable[[list[str]], dict[str, Any]] | None = None,
        llm_fn: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.docs_dir = self.vault_root / "docs"
        self.state_db = state_db
        self.search_index = search_index
        self.lark_runner = lark_runner or _default_lark_runner
        self.llm_fn = llm_fn

    def resolve_folder_token(self, folder_token: str | None = None) -> str | None:
        """Resolve Feishu folder token: explicit arg > .aiwiki/config.yaml > None."""
        if folder_token and str(folder_token).strip():
            return str(folder_token).strip()
        cfg = load_vault_config(self.vault_root)
        tok = str(cfg.get("feishu_folder_token") or "").strip()
        return tok or None

    def _resolve_md_path(self, md_path: Path | str) -> tuple[Path, str]:
        raw = Path(md_path)
        if raw.is_absolute():
            abs_path = raw.resolve()
        elif (self.vault_root / raw).exists():
            abs_path = (self.vault_root / raw).resolve()
        elif (self.docs_dir / raw).exists():
            abs_path = (self.docs_dir / raw).resolve()
        else:
            raise FileNotFoundError(f"Markdown file not found: {md_path}")

        if not abs_path.exists():
            raise FileNotFoundError(f"Markdown file not found: {abs_path}")

        try:
            rel = normalize_rel_path(str(abs_path.relative_to(self.docs_dir)))
        except ValueError:
            try:
                rel = normalize_rel_path(str(abs_path.relative_to(self.vault_root)))
            except ValueError:
                rel = abs_path.name
        return abs_path, rel

    def export_file(
        self,
        md_path: Path | str,
        folder_token: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Export a single Markdown file to Feishu (+create or in-place +update via feishu_doc_token)."""
        abs_path, source_path = self._resolve_md_path(md_path)
        raw_content = abs_path.read_text(encoding="utf-8")
        parsed = parse_document(source_path, raw_content)

        existing_token = str(parsed.frontmatter.get("feishu_doc_token") or "").strip() or None
        eff_folder = self.resolve_folder_token(folder_token)
        conv = convert_markdown_for_feishu(parsed.body, source_path, self.docs_dir)
        action = "update" if existing_token else "create"

        if dry_run:
            return {
                "dry_run": True,
                "mode": "file",
                "source_path": source_path,
                "title": parsed.title,
                "doc_token": existing_token,
                "url": f"https://feishu.cn/docx/{existing_token}" if existing_token else None,
                "folder_token": eff_folder,
                "action": action,
                "uploaded_images": [img["rel_path"] for img in conv.local_images],
                "grid_tables_converted": conv.grid_tables_converted,
            }

        if action == "create":
            args = [
                "docs",
                "+create",
                "--as",
                "user",
                "--title",
                parsed.title,
                "--content",
                conv.content,
            ]
            if eff_folder:
                args.extend(["--folder-token", eff_folder])
            res = self.lark_runner(args)
            doc_token, url = _extract_token_and_url(res)
            if not doc_token:
                raise RuntimeError(f"Feishu +create did not return a doc_token: {res}")
            # Persist token immediately after +create so retries after partial media failures update in place
            update_frontmatter_token(abs_path, doc_token)
        else:
            assert existing_token is not None
            args = [
                "docs",
                "+update",
                "--as",
                "user",
                "--doc",
                existing_token,
                "--command",
                "overwrite",
                "--content",
                conv.content,
            ]
            res = self.lark_runner(args)
            doc_token, url = _extract_token_and_url(res, fallback_token=existing_token)

        uploaded_images: list[str] = []
        assert doc_token is not None
        for img in conv.local_images:
            self.lark_runner(
                [
                    "docs",
                    "+media-insert",
                    "--as",
                    "user",
                    "--doc",
                    doc_token,
                    "--file",
                    img["abs_path"],
                ]
            )
            uploaded_images.append(img["rel_path"])

        return {
            "dry_run": False,
            "mode": "file",
            "source_path": source_path,
            "title": parsed.title,
            "doc_token": doc_token,
            "url": url,
            "folder_token": eff_folder,
            "action": action,
            "uploaded_images": uploaded_images,
            "grid_tables_converted": conv.grid_tables_converted,
        }

    def export_topic(
        self,
        topic: str,
        top_k: int = 5,
        folder_token: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Retrieve relevant wiki pages, synthesize a cohesive doc, and export/update via cursor binding."""
        if self.search_index is None:
            raise ValueError("search_index is required for export_topic()")

        hits = self.search_index.search(topic, mode="hybrid", scope="wiki", top_k=top_k)
        source_pages: list[str] = []
        seen_pages: set[str] = set()
        page_contexts: list[dict[str, Any]] = []

        for h in hits:
            payload = h.get("payload") if isinstance(h.get("payload"), dict) else {}
            raw_path = (
                payload.get("doc_path")
                or payload.get("path")
                or h.get("doc_path")
                or h.get("path")
                or ""
            )
            doc_path = normalize_rel_path(str(raw_path))
            if not doc_path or doc_path in seen_pages:
                continue
            seen_pages.add(doc_path)
            source_pages.append(doc_path)
            full_path = self.docs_dir / doc_path
            if full_path.exists():
                raw = full_path.read_text(encoding="utf-8")
                parsed = parse_document(doc_path, raw)
                page_contexts.append(
                    {
                        "path": doc_path,
                        "title": parsed.title,
                        "content": parsed.body,
                    }
                )
            else:
                title_val = payload.get("title") or h.get("title") or Path(doc_path).stem
                text_val = payload.get("text") or h.get("text") or ""
                page_contexts.append(
                    {
                        "path": doc_path,
                        "title": str(title_val),
                        "content": str(text_val),
                    }
                )

        if self.llm_fn is not None:
            synthesized = self.llm_fn({"topic": topic, "pages": page_contexts})
        else:
            sections = [f"# {topic}\n"]
            for p in page_contexts:
                sections.append(f"## {p['title']}\n\n{p['content'].strip()}\n")
            synthesized = "\n".join(sections)

        conv = convert_markdown_for_feishu(synthesized, "index.md", self.docs_dir)
        cursor_key = f"feishu_topic:{make_slug(topic)}"
        existing_token = self.state_db.get_cursor(cursor_key) if self.state_db is not None else None
        eff_folder = self.resolve_folder_token(folder_token)
        action = "update" if existing_token else "create"

        if dry_run:
            return {
                "dry_run": True,
                "mode": "topic",
                "topic": topic,
                "source_pages": source_pages,
                "doc_token": existing_token,
                "url": f"https://feishu.cn/docx/{existing_token}" if existing_token else None,
                "folder_token": eff_folder,
                "action": action,
            }

        if action == "create":
            args = [
                "docs",
                "+create",
                "--as",
                "user",
                "--title",
                topic,
                "--content",
                conv.content,
            ]
            if eff_folder:
                args.extend(["--folder-token", eff_folder])
            res = self.lark_runner(args)
            doc_token, url = _extract_token_and_url(res)
            if not doc_token:
                raise RuntimeError(f"Feishu +create did not return a doc_token: {res}")
            if self.state_db is not None:
                self.state_db.set_cursor(cursor_key, doc_token)
        else:
            assert existing_token is not None
            args = [
                "docs",
                "+update",
                "--as",
                "user",
                "--doc",
                existing_token,
                "--command",
                "overwrite",
                "--content",
                conv.content,
            ]
            res = self.lark_runner(args)
            doc_token, url = _extract_token_and_url(res, fallback_token=existing_token)

        uploaded_images: list[str] = []
        assert doc_token is not None
        for img in conv.local_images:
            self.lark_runner(
                [
                    "docs",
                    "+media-insert",
                    "--as",
                    "user",
                    "--doc",
                    doc_token,
                    "--file",
                    img["abs_path"],
                ]
            )
            uploaded_images.append(img["rel_path"])

        return {
            "dry_run": False,
            "mode": "topic",
            "topic": topic,
            "source_pages": source_pages,
            "doc_token": doc_token,
            "url": url,
            "folder_token": eff_folder,
            "action": action,
            "uploaded_images": uploaded_images,
        }
