"""Progressive-disclosure read commands: L1 catalog/search, L2 outline, L3 raw read."""

from __future__ import annotations

from typing import Any, Optional

import typer

from aiwiki.cli.common import VaultOption, console, echo_json, fail_cli
from aiwiki.cli.completion import (
    complete_doc_section,
    complete_search_mode,
    complete_vault_dir_path,
    complete_vault_doc_path,
)
from aiwiki.errors import AiwikiError, AmbiguousSectionError, VaultNotInitializedError

DEFAULT_THRESHOLD = 0.25


def search_l1(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Lazily delegate L1 search so unrelated CLI commands avoid importing search/numpy."""
    from aiwiki.search import search_l1 as _search_l1

    return _search_l1(*args, **kwargs)


def _render_catalog_table(res: dict[str, Any], prefix: str | None) -> None:
    from aiwiki.views.catalog import render_catalog_table

    render_catalog_table(res, prefix, console=console)


def _render_search_table(
    res: dict[str, Any], *, mode: str, prefix: str | None, query: str, explain: bool
) -> None:
    from aiwiki.search.hybrid import render_search_table

    render_search_table(res, mode=mode, prefix=prefix, query=query, explain=explain, console=console)


def catalog(
    output: VaultOption,
    prefix: Optional[str] = typer.Option(
        None,
        "--prefix",
        "-p",
        autocompletion=complete_vault_dir_path,
        help="按目录前缀筛选（如 papers 或 sources/）",
    ),
    markdown: bool = typer.Option(False, "--markdown", "--md", help="以 Markdown 目录格式输出（便于管道或 Agent 直接阅读）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """【L1 查看】从 SQLite 查看全局文档摘要目录（不在 Obsidian docs/ 下生成冗余文件）。"""
    from aiwiki.views.catalog import build_catalog_view

    try:
        res = build_catalog_view(output, prefix=prefix)
    except (AiwikiError, FileNotFoundError, ValueError) as exc:
        fail_cli(exc, json_out=json_out)
    if json_out:
        echo_json(res)
        return
    if markdown:
        typer.echo(res["catalog_markdown"])
        return
    _render_catalog_table(res, prefix)


def search(
    output: VaultOption,
    query: str = typer.Argument(..., help="搜索查询，仅检索 L1 文档级摘要"),
    mode: str = typer.Option(
        "hybrid",
        "--mode",
        "-m",
        autocompletion=complete_search_mode,
        help="检索模式：hybrid（混合）/ semantic（向量）/ keyword（BM25）",
    ),
    prefix: Optional[str] = typer.Option(
        None,
        "--prefix",
        "-p",
        autocompletion=complete_vault_dir_path,
        help="可选目录前缀过滤（如 papers 或 sources/）",
    ),
    top_k: int = typer.Option(5, "--top-k", "-k", min=1, max=50, help="返回文档数"),
    threshold: float = typer.Option(DEFAULT_THRESHOLD, "--threshold", min=0.0, max=1.0, help="语义相似度准入阈值"),
    explain: bool = typer.Option(False, "--explain", help="展示向量与 BM25 分项得分"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """【L1 检索】对全局文档摘要执行向量 + BM25 混合检索，定位目标文档路径。"""
    if mode not in ("hybrid", "semantic", "keyword"):
        raise typer.BadParameter("--mode 仅支持 hybrid / semantic / keyword")
    from aiwiki.settings import Settings
    from aiwiki.storage import IndexStore

    try:
        if not (output / "docs").is_dir():
            raise VaultNotInitializedError(f"{output}/docs 不存在，请先初始化 Vault。")
        settings = Settings.load(output)
        with IndexStore(output, create_if_missing=False) as store:
            res = search_l1(
                store, query, mode=mode, prefix=prefix, top_k=top_k,
                threshold=threshold, settings=settings,
            )
    except (AiwikiError, FileNotFoundError, ValueError) as exc:
        fail_cli(exc, json_out=json_out)
    if json_out:
        echo_json(res)
        return
    _render_search_table(res, mode=mode, prefix=prefix, query=query, explain=explain)


def outline(
    output: VaultOption,
    path: str = typer.Argument(
        ...,
        autocompletion=complete_vault_doc_path,
        help="文档相对路径（相对 docs/，如 papers/flash-attention.md）",
    ),
    auto_index: bool = typer.Option(False, "--auto-index", help="若尚未建索引则自动对该文档生成摘要"),
    raw: bool = typer.Option(False, "--raw", help="输出原始 Markdown 纯文本（不做终端渲染）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """【L2 披露】展示文档完整标题结构树，并将 H3 及以下（与超长无 H3 章节）折叠为摘要与寻址标注。"""
    from aiwiki.views.outline import build_document_outline

    try:
        res = build_document_outline(output, path, auto_index=auto_index)
    except (AiwikiError, FileNotFoundError, ValueError) as exc:
        fail_cli(exc, json_out=json_out)
    if json_out:
        echo_json(res)
        return
    if raw:
        typer.echo(res["outline_markdown"])
        return
    from rich.markdown import Markdown

    console.print(Markdown(res["outline_markdown"]))


def read(
    output: VaultOption,
    path: str = typer.Argument(
        ...,
        autocompletion=complete_vault_doc_path,
        help="文档相对路径（相对 docs/）",
    ),
    section: Optional[str] = typer.Option(
        None,
        "--section",
        "-s",
        autocompletion=complete_doc_section,
        help='按章节路径读取原文（如 "Forward计算 > 内层计算"）',
    ),
    lines: Optional[str] = typer.Option(None, "--lines", "-l", help="按 1-based 行号区间读取原文（如 42-108）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """【L3 精读】按章节层级路径、行号区间或整篇读取原始 Markdown。"""
    from aiwiki.views.reader import read_document

    try:
        res = read_document(output, path, section=section, lines=lines)
    except AmbiguousSectionError as exc:
        if json_out:
            fail_cli(exc, json_out=True, extra={"candidates": exc.candidates})
        console.print(f"[yellow]章节名存在重名歧义：[/yellow]{exc.query}")
        for cand in exc.candidates:
            console.print(f'  - --section "{cand}"')
        raise typer.Exit(code=1) from exc
    except (AiwikiError, FileNotFoundError, KeyError, ValueError) as exc:
        fail_cli(exc, json_out=json_out)

    if json_out:
        echo_json(res)
        return
    header = f"[bold cyan]{res['title']}[/bold cyan] ({res['path']} · L{res['start_line']}-L{res['end_line']})"
    console.print(header)
    if res.get("section"):
        console.print(f"[dim]Section: {res['section']}[/dim]")
    typer.echo(res["content"])


def register_read_commands(app: typer.Typer) -> None:
    """Register `catalog`, `search`, `outline`, and `read` commands on `app`."""
    app.command()(catalog)
    app.command()(search)
    app.command()(outline)
    app.command()(read)
