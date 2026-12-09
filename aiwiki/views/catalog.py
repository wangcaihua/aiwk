"""L1 SQLite catalog view builder and Markdown renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aiwiki.errors import VaultNotInitializedError
from aiwiki.parsing.frontmatter import parse_str_list
from aiwiki.storage import DocCatalogItem, IndexStore


def _format_catalog_entry(doc: DocCatalogItem) -> list[str]:
    tags = parse_str_list((doc.frontmatter or {}).get("tags"))
    meta_parts = [
        f"**路径**: `{doc.doc_path}`",
        f"**规模**: {int(doc.char_count):,} 字"
        + (f" · {len(doc.h2_titles)} 节" if doc.h2_titles else ""),
    ]
    if tags:
        meta_parts.append(f"**标签**: {', '.join(f'`{t}`' for t in tags[:8])}")

    lines = [f"### {doc.title}", "- " + " | ".join(meta_parts)]
    if doc.h2_titles:
        preview_h2 = " / ".join(doc.h2_titles[:8])
        if len(doc.h2_titles) > 8:
            preview_h2 += f" … (+{len(doc.h2_titles) - 8})"
        lines.append(f"- **结构**: {preview_h2}")
    lines.append(f"- **摘要**: {doc.doc_summary or ''}")
    lines.append("")
    return lines


def render_catalog_markdown(docs: list[DocCatalogItem]) -> str:
    """Format L1 document summaries stored in SQLite into clean Markdown."""
    lines: list[str] = [
        "# 知识库全局摘要目录 (L1 Catalog)",
        "",
        f"> 共收录 **{len(docs)}** 篇文档（存储于 `.aiwiki/index.db`，不污染 Obsidian `docs/` 目录）。",
        "> 渐进式披露下一步：`aiwiki outline <路径>` 查看 L2 文档骨架与 H3 摘要 → `aiwiki read <路径> --section \"...\"` 读取 L3 原文。",
        "",
    ]
    if not docs:
        lines.extend(["*当前索引为空，请先运行 `aiwiki index`。*", ""])
        return "\n".join(lines)

    groups: dict[str, list[DocCatalogItem]] = {}
    for doc in docs:
        groups.setdefault(doc.top_dir or "", []).append(doc)

    ordered_keys = sorted(groups.keys(), key=lambda k: (0, "") if k == "" else (1, k))
    for top_dir in ordered_keys:
        heading_label = "根目录" if top_dir == "" else f"`{top_dir}/`"
        lines.extend([f"## {heading_label}", ""])
        for doc in sorted(groups[top_dir], key=lambda item: item.doc_path):
            lines.extend(_format_catalog_entry(doc))

    return "\n".join(lines).rstrip() + "\n"


def build_catalog_view(
    vault_root: Path | str,
    *,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Read L1 global catalog records from SQLite without touching Obsidian `docs/`."""
    vault = Path(vault_root).resolve()
    if not (vault / "docs").is_dir():
        raise VaultNotInitializedError(
            f"{vault}/docs does not exist; run `aiwiki init` first."
        )

    with IndexStore(vault, create_if_missing=False) as store:
        docs = store.list_catalog_items(prefix=prefix)

    items = [
        {
            "path": d.doc_path,
            "top_dir": d.top_dir,
            "title": d.title,
            "tags": (d.frontmatter or {}).get("tags") or [],
            "char_count": d.char_count,
            "h2_sections": d.h2_titles,
            "summary": d.doc_summary,
            "updated_at": d.updated_at,
        }
        for d in docs
    ]
    return {
        "vault_root": str(vault),
        "prefix": prefix,
        "total_docs": len(items),
        "documents": items,
        "catalog_markdown": render_catalog_markdown(docs),
    }


def render_catalog_table(
    res: dict[str, Any],
    prefix: str | None,
    *,
    console: Any | None = None,
) -> None:
    """Render L1 catalog summary table to a Rich console."""
    if console is None:
        from rich.console import Console

        console = Console()
    docs = res["documents"]
    if not docs:
        console.print("[yellow]当前 SQLite 摘要库为空，请先运行 `aiwiki index`。[/yellow]")
        return
    from rich.table import Table

    table = Table(
        title=f"L1 全局文档摘要目录（共 {res['total_docs']} 篇）"
        + (f" · 目录={prefix}" if prefix else "")
    )
    table.add_column("#", justify="center", style="dim")
    table.add_column("文档 / 路径", style="cyan")
    table.add_column("规模", justify="right")
    table.add_column("H2 章节数", justify="center")
    table.add_column("L1 全文摘要")
    for idx, item in enumerate(docs, start=1):
        loc = f"{item['title']}\n[dim]{item['path']}[/dim]"
        table.add_row(
            str(idx),
            loc,
            f"{item['char_count']:,} 字",
            str(len(item["h2_sections"])),
            str(item.get("summary") or ""),
        )
    console.print(table)
