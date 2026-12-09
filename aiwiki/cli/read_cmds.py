"""Progressive-disclosure read commands: L1 catalog/search, L2 outline, L3 raw read."""

from __future__ import annotations

from typing import Any, Optional

from rich.table import Table
import typer

from aiwiki.cli.common import VaultOption, console, echo_json, fail_cli
from aiwiki.errors import AiwikiError, AmbiguousSectionError, VaultNotInitializedError
from aiwiki.search import search_l1
from aiwiki.settings import SearchSettings, Settings
from aiwiki.storage import IndexStore

DEFAULT_THRESHOLD = SearchSettings().default_threshold


def _render_catalog_table(res: dict[str, Any], prefix: str | None) -> None:
    docs = res["documents"]
    if not docs:
        console.print("[yellow]当前 SQLite 摘要库为空，请先运行 `aiwiki index`。[/yellow]")
        return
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


def _render_search_table(
    res: dict[str, Any], *, mode: str, prefix: str | None, query: str, explain: bool
) -> None:
    for warn in res.get("warnings") or []:
        console.print(f"[yellow]警告（已降级为 keyword 检索）：{warn}[/yellow]")
    results = res.get("results") or []
    if not results:
        if res.get("total_indexed", 0) == 0:
            console.print("[yellow]当前索引为空，请先运行 `aiwiki index` 建立摘要索引。[/yellow]")
        else:
            console.print("[yellow]未检索到匹配文档，可尝试降低 --threshold 或换用 keyword/semantic 模式。[/yellow]")
        return
    table = Table(
        title=f"L1 文档检索 · 模式={mode}"
        + (f" · 目录={prefix}" if prefix else "")
        + f" · 查询：{query}"
    )
    table.add_column("#", justify="center", style="dim")
    table.add_column("文档 / 路径", style="cyan")
    table.add_column("规模", justify="right")
    table.add_column("得分", justify="center")
    if explain:
        table.add_column("语义 / BM25", justify="center")
    table.add_column("L1 全文摘要 / 命中章节")
    for rank, item in enumerate(results, start=1):
        loc = f"{item['title']}\n[dim]{item['path']}[/dim]"
        row = [str(rank), loc, f"{item['char_count']:,} 字", f"{item['score']:.3f}"]
        if explain:
            det = item.get("score_details") or {}
            row.append(f"{det.get('semantic_score', 0.0):.3f} / {det.get('bm25_score', 0.0):.3f}")
        summary_cell = str(item.get("summary") or "")
        matched = item.get("matched_sections") or []
        if matched:
            sec_name = str(matched[0].get("section") or "")
            if sec_name:
                hint = f'[dim]命中章节: --section "{sec_name}"[/dim]'
                summary_cell = f"{summary_cell}\n{hint}" if summary_cell else hint
        row.append(summary_cell)
        table.add_row(*row)
    console.print(table)
    console.print('[dim]下一步：运行 `aiwiki outline <路径>` 或 `aiwiki read <路径> --section "<章节>"` 查看详情。[/dim]')


def catalog(
    output: VaultOption,
    prefix: Optional[str] = typer.Option(None, "--prefix", "-p", help="按目录前缀筛选（如 papers 或 sources/）"),
    markdown: bool = typer.Option(False, "--markdown", "--md", help="以 Markdown 目录格式输出（便于管道或 Agent 直接阅读）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """【L1 查看】从 SQLite 查看全局文档摘要目录（不在 Obsidian docs/ 下生成冗余文件）。"""
    from aiwiki.views import build_catalog_view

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
    mode: str = typer.Option("hybrid", "--mode", "-m", help="检索模式：hybrid（混合）/ semantic（向量）/ keyword（BM25）"),
    prefix: Optional[str] = typer.Option(None, "--prefix", "-p", help="可选目录前缀过滤（如 papers 或 sources/）"),
    top_k: int = typer.Option(5, "--top-k", "-k", min=1, max=50, help="返回文档数"),
    threshold: float = typer.Option(DEFAULT_THRESHOLD, "--threshold", min=0.0, max=1.0, help="语义相似度准入阈值"),
    explain: bool = typer.Option(False, "--explain", help="展示向量与 BM25 分项得分"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """【L1 检索】对全局文档摘要执行向量 + BM25 混合检索，定位目标文档路径。"""
    if mode not in ("hybrid", "semantic", "keyword"):
        raise typer.BadParameter("--mode 仅支持 hybrid / semantic / keyword")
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
    path: str = typer.Argument(..., help="文档相对路径（相对 docs/，如 papers/flash-attention.md）"),
    auto_index: bool = typer.Option(False, "--auto-index", help="若尚未建索引则自动对该文档生成摘要"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """【L2 披露】展示文档完整标题结构树，并将 H3 及以下（与超长无 H3 章节）折叠为摘要与寻址标注。"""
    from aiwiki.views import build_document_outline

    try:
        res = build_document_outline(output, path, auto_index=auto_index)
    except (AiwikiError, FileNotFoundError, ValueError) as exc:
        fail_cli(exc, json_out=json_out)
    if json_out:
        echo_json(res)
        return
    typer.echo(res["outline_markdown"])


def read(
    output: VaultOption,
    path: str = typer.Argument(..., help="文档相对路径（相对 docs/）"),
    section: Optional[str] = typer.Option(None, "--section", "-s", help='按章节路径读取原文（如 "Forward计算 > 内层计算"）'),
    lines: Optional[str] = typer.Option(None, "--lines", "-l", help="按 1-based 行号区间读取原文（如 42-108）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """【L3 精读】按章节层级路径、行号区间或整篇读取原始 Markdown。"""
    from aiwiki.views import read_document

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
