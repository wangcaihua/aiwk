"""Stateless AIWiki CLI: 3-level progressive disclosure (L1 Catalog/Search, L2 Outline, L3 Read) + Git hooks."""

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional
from urllib.parse import quote

from rich.console import Console
from rich.table import Table
import typer

from aiwiki.builder import scaffold
from aiwiki.git_hooks import hooks_status, install_hooks, uninstall_hooks
from aiwiki.index_store import IndexStore
from aiwiki.ingest_tools import put_media, run_lint, write_markdown
from aiwiki.parser import AmbiguousSectionError
from aiwiki.progressive import (
    DEFAULT_INDEX_WORKERS,
    build_catalog_view,
    build_document_outline,
    index_vault,
    read_document,
)
from aiwiki.session_hook import (
    build_session_start_context,
    format_session_start_payload,
    install_agent_session_hook,
    uninstall_agent_session_hook,
)

DEFAULT_THRESHOLD = 0.25

app = typer.Typer(
    help="AIWiki：以 Obsidian Markdown 为唯一数据源的三级渐进式披露（L1 SQLite 摘要目录与检索 / L2 文档骨架 / L3 按需原文）工具。"
)
media_app = typer.Typer(help="本地或远程媒体附件去重归档工具。")
hooks_app = typer.Typer(help="管理 Git 自动触发钩子（post-commit / post-merge / post-checkout）。")
app.add_typer(media_app, name="media")
app.add_typer(hooks_app, name="hooks")
console = Console()


def _default_vault() -> Path:
    """解析默认 Vault 路径：环境变量 AIWIKI_VAULT / AIWIKI_VAULT_ROOT > 向上探测 .aiwiki/ > ./wiki_out。"""
    for env_key in ("AIWIKI_VAULT", "AIWIKI_VAULT_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return Path(val).expanduser()
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if (parent / ".aiwiki").is_dir():
            return parent
    return Path("wiki_out")


def _echo_json(data: Any) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2))


@app.command()
def init(
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
    no_hooks: bool = typer.Option(False, "--no-hooks", help="跳过自动安装 Git 自动触发钩子"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """初始化极简 Obsidian Vault（docs/、attachments/、SQLite 摘要库、Git/.gitignore 与 Git Hooks）。"""
    vault_path = scaffold(output)
    hook_res: dict[str, Any] | None = None
    if not no_hooks:
        hook_res = install_hooks(vault_path)

    if json_out:
        _echo_json({"vault": str(vault_path), "hooks": hook_res})
        return
    console.print(f"[green]已初始化 Vault：[/green]{vault_path}")
    if hook_res and hook_res.get("installed"):
        console.print(
            f"[green]已安装 Git 自动触发钩子：[/green]{', '.join(hook_res.get('hooks', []))}"
        )


@app.command()
def index(
    paths: Optional[list[str]] = typer.Option(
        None, "--path", "-p", help="仅增量索引指定相对路径文档（可重复传入）"
    ),
    workers: int = typer.Option(
        DEFAULT_INDEX_WORKERS, "--workers", "-w", min=1, max=32, help="多文档并行更新线程数"
    ),
    full: bool = typer.Option(False, "--full", help="强制全量重算所有小节摘要与全文摘要"),
    dry_run: bool = typer.Option(False, "--dry-run", help="仅诊断需要重算的文档与小节，不落盘"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="静默模式（供 Git Hooks 调用）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """并行执行单文档 L3 -> (smart 防抖) -> L2 -> L1 级联更新，摘要与向量全部存入 SQLite。"""
    if not (output / "docs").is_dir():
        raise typer.BadParameter(f"{output}/docs 不存在，请先运行 aiwiki init。")

    res = index_vault(output, paths=paths or None, full=full, dry_run=dry_run, workers=workers)
    if json_out:
        _echo_json(res)
        return
    if quiet:
        return

    stats = res["stats"]
    mode_label = "DRY-RUN" if dry_run else ("FULL" if full else "INCREMENTAL")
    console.print(
        f"[green]索引完成 ({mode_label}, workers={res['workers']})：[/green]"
        f"created={len(res['created'])}, updated={len(res['updated'])}, "
        f"deleted={len(res['deleted'])}, skipped={len(res['skipped'])}"
    )
    console.print(
        f"  [dim]L2 小节：重算={stats['sections_summarized']} (红线触发={stats.get('sections_redline_vetoed', 0)}), "
        f"精确复用={stats['sections_reused_exact']}, 微改防抖={stats['sections_reused_minor']}, "
        f"模糊搬移复用={stats.get('sections_reused_fuzzy_move', 0)}, 短节直出={stats['sections_inline_short']} | "
        f"L1 级联重算={stats['l1_summaries_generated']}[/dim]"
    )


@app.command()
def catalog(
    prefix: Optional[str] = typer.Option(
        None, "--prefix", "-p", help="按目录前缀筛选（如 papers 或 sources/）"
    ),
    markdown: bool = typer.Option(
        False, "--markdown", "--md", help="以 Markdown 目录格式输出（便于管道或 Agent 直接阅读）"
    ),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """【L1 查看】从 SQLite 查看全局文档摘要目录（不在 Obsidian docs/ 下生成冗余文件）。"""
    res = build_catalog_view(output, prefix=prefix)
    if json_out:
        _echo_json(res)
        return
    if markdown:
        typer.echo(res["catalog_markdown"])
        return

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


@app.command()
def search(
    query: str = typer.Argument(..., help="搜索查询，仅检索 L1 文档级摘要"),
    mode: str = typer.Option(
        "hybrid", "--mode", "-m", help="检索模式：hybrid（混合）/ semantic（向量）/ keyword（BM25）"
    ),
    prefix: Optional[str] = typer.Option(
        None, "--prefix", "-p", help="可选目录前缀过滤（如 papers 或 sources/）"
    ),
    top_k: int = typer.Option(5, "--top-k", "-k", min=1, max=50, help="返回文档数"),
    threshold: float = typer.Option(
        DEFAULT_THRESHOLD, "--threshold", min=0.0, max=1.0, help="语义相似度准入阈值"
    ),
    explain: bool = typer.Option(False, "--explain", help="展示向量与 BM25 分项得分"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """【L1 检索】对全局文档摘要执行向量 + BM25 混合检索，定位目标文档路径。"""
    if mode not in ("hybrid", "semantic", "keyword"):
        raise typer.BadParameter("--mode 仅支持 hybrid / semantic / keyword")
    if not (output / "docs").is_dir():
        raise typer.BadParameter(f"{output}/docs 不存在，请先初始化 Vault。")

    store = IndexStore(output)
    res = store.search_l1(
        query,
        mode=mode,
        prefix=prefix,
        top_k=top_k,
        threshold=threshold,
    )

    if json_out:
        _echo_json(res)
        return

    results = res.get("results") or []
    if not results:
        if res.get("total_indexed", 0) == 0:
            console.print("[yellow]当前索引为空，请先运行 `aiwiki index` 建立摘要索引。[/yellow]")
        else:
            console.print("[yellow]未检索到匹配文档，可尝试降低 --threshold 或换用 keyword/semantic 模式。[/yellow]")
        return

    table = Table(title=f"L1 文档检索 · 模式={mode}" + (f" · 目录={prefix}" if prefix else "") + f" · 查询：{query}")
    table.add_column("#", justify="center", style="dim")
    table.add_column("文档 / 路径", style="cyan")
    table.add_column("规模", justify="right")
    table.add_column("得分", justify="center")
    if explain:
        table.add_column("语义 / BM25", justify="center")
    table.add_column("L1 全文摘要")

    for rank, item in enumerate(results, start=1):
        loc = f"{item['title']}\n[dim]{item['path']}[/dim]"
        scale = f"{item['char_count']:,} 字"
        row = [str(rank), loc, scale, f"{item['score']:.3f}"]
        if explain:
            det = item.get("score_details") or {}
            row.append(f"{det.get('semantic_score', 0.0):.3f} / {det.get('bm25_score', 0.0):.3f}")
        row.append(str(item.get("summary") or ""))
        table.add_row(*row)
    console.print(table)
    console.print("[dim]下一步：运行 `aiwiki outline <路径>` 查看 L2 文档骨架与 H3 小节摘要。[/dim]")


@app.command()
def outline(
    path: str = typer.Argument(..., help="文档相对路径（相对 docs/，如 papers/flash-attention.md）"),
    auto_index: bool = typer.Option(False, "--auto-index", help="若尚未建索引则自动对该文档生成摘要"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """【L2 披露】展示文档完整标题结构树，并将 H3 及以下（与超长无 H3 章节）折叠为摘要与寻址标注。"""
    try:
        res = build_document_outline(output, path, auto_index=auto_index)
    except (FileNotFoundError, ValueError) as exc:
        if json_out:
            _echo_json({"ok": False, "error": str(exc)})
        else:
            console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    if json_out:
        _echo_json(res)
        return
    typer.echo(res["outline_markdown"])


@app.command()
def read(
    path: str = typer.Argument(..., help="文档相对路径（相对 docs/）"),
    section: Optional[str] = typer.Option(
        None, "--section", "-s", help='按章节路径读取原文（如 "Forward计算 > 内层计算"）'
    ),
    lines: Optional[str] = typer.Option(
        None, "--lines", "-l", help="按 1-based 行号区间读取原文（如 42-108）"
    ),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """【L3 精读】按章节层级路径、行号区间或整篇读取原始 Markdown。"""
    try:
        res = read_document(output, path, section=section, lines=lines)
    except AmbiguousSectionError as exc:
        if json_out:
            _echo_json({"ok": False, "error": str(exc), "candidates": exc.candidates})
        else:
            console.print(f"[yellow]章节名存在重名歧义：[/yellow]{exc.query}")
            for cand in exc.candidates:
                console.print(f'  - --section "{cand}"')
        raise typer.Exit(code=1) from exc
    except (FileNotFoundError, KeyError, ValueError) as exc:
        if json_out:
            _echo_json({"ok": False, "error": str(exc)})
        else:
            console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    if json_out:
        _echo_json(res)
        return

    header = f"[bold cyan]{res['title']}[/bold cyan] ({res['path']} · L{res['start_line']}-L{res['end_line']})"
    console.print(header)
    if res.get("section"):
        console.print(f"[dim]Section: {res['section']}[/dim]")
    typer.echo(res["content"])


@app.command()
def write(
    target_path: Optional[str] = typer.Argument(
        None, help="目标文档相对 docs/ 的路径（如 papers/flashattention.md 或 triton-guide）"
    ),
    slug: Optional[str] = typer.Option(None, "--slug", "-s", help="目标路径或文件名（兼容脚本调用）"),
    directory: Optional[str] = typer.Option(None, "--dir", "-d", help="可选父目录前缀（如 sources 或 papers）"),
    file: Optional[Path] = typer.Option(None, "--file", "-f", help="从本地文件读取 Markdown 内容"),
    content: Optional[str] = typer.Option(None, "--content", help="直接传入 Markdown 正文"),
    title: Optional[str] = typer.Option(None, "--title", help="写入/覆盖 frontmatter.title"),
    frontmatter_json: Optional[str] = typer.Option(None, "--frontmatter-json", help="额外 frontmatter JSON 对象"),
    patch: bool = typer.Option(False, "--patch", help="局部 Patch 模式（保留已有 frontmatter 与未修改 H2 章节）"),
    no_index: bool = typer.Option(False, "--no-index", help="仅写文件，暂不更新摘要索引与 catalog.md（适合批量并行导入）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """按统一规范写入/更新任意路径下的 Markdown，并默认增量刷新该篇摘要与 docs/catalog.md。"""
    resolved_target = target_path or slug
    if not resolved_target:
        raise typer.BadParameter("请提供文档相对路径参数（或 --slug）。")

    if file is not None:
        if not file.is_file():
            raise typer.BadParameter(f"文件不存在：{file}")
        body = file.read_text(encoding="utf-8")
    elif content is not None:
        body = content
    else:
        body = sys.stdin.read()

    fm: dict[str, Any] = {}
    if frontmatter_json:
        try:
            parsed = json.loads(frontmatter_json)
            if not isinstance(parsed, dict):
                raise ValueError("must be JSON object")
            fm.update(parsed)
        except Exception as exc:
            raise typer.BadParameter(f"--frontmatter-json 解析失败：{exc}") from exc
    if title is not None:
        fm["title"] = title

    try:
        res = write_markdown(
            output,
            resolved_target,
            body,
            directory=directory,
            frontmatter=fm or None,
            patch=patch,
            auto_index=not no_index,
        )
    except ValueError as exc:
        if json_out:
            _echo_json({"ok": False, "error": str(exc)})
        else:
            console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    if json_out:
        _echo_json(res)
        return
    idx_note = "，已增量更新索引" if res.get("indexed") else ""
    console.print(
        f"[green]已写入：[/green]{res['path']} (sha256={str(res['sha256'])[:12]}{idx_note})"
    )
    if res.get("index_warning"):
        console.print(f"[yellow]索引更新提示：[/yellow]{res['index_warning']}")


@media_app.command("put")
def media_put(
    path_or_url: str = typer.Argument(..., help="本地文件路径或 HTTP(S) URL"),
    bucket: str = typer.Option(..., "--bucket", "-b", help="附件归档子目录名（docs/attachments/<bucket>/）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """本地化下载/归档图片或 PDF，按 SHA-256 去重并返回相对 docs/ 的路径。"""
    res = put_media(output, path_or_url, bucket)
    if json_out:
        _echo_json(res)
        return
    dedup_tag = " (去重复用)" if res.get("deduplicated") else ""
    console.print(f"[green]已归档{dedup_tag}：[/green]{res['rel_path']}")


@app.command()
def lint(
    fix_links: bool = typer.Option(False, "--fix-links", help="自动修复可唯一解析的失效相对链接"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """执行轻量级 Markdown 确定性检查（断链、缺失附件、非法表格图片语法）。"""
    res = run_lint(output, fix_links=fix_links)
    if json_out:
        _echo_json(res)
        return

    summary = res["summary"]
    color = "green" if res["ok"] else "yellow"
    console.print(
        f"[{color}]Lint 完成：[/{color}]docs={summary['total_docs']}, "
        f"errors={summary['errors']}, broken_links={summary['broken_links']}, "
        f"missing_attachments={summary['missing_attachments']}, fixed={summary['fixed_links']}"
    )
    if res["issues"]:
        table = Table(title="Lint 问题清单")
        table.add_column("级别", justify="center")
        table.add_column("类型", style="cyan")
        table.add_column("路径")
        table.add_column("说明")
        for issue in res["issues"]:
            table.add_row(
                str(issue.get("severity", "")),
                str(issue.get("code", "")),
                str(issue.get("path", "")),
                str(issue.get("message", "")),
            )
        console.print(table)


@app.command("session-start")
def session_start_cmd(
    fmt: str = typer.Option(
        "agy",
        "--format",
        "-f",
        help="输出契约格式：agy（Antigravity hooks.json）/ claude（Claude Code）/ plain（纯文本/AGENTS.md）",
    ),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """在 Agent 会话启动（SessionStart）时从 SQLite 毫秒级输出知识库馆藏雷达与渐进式披露指令。"""
    # Drain stdin non-blockingly if invoked by a lifecycle hook runner passing JSON metadata
    if not sys.stdin.isatty():
        try:
            sys.stdin.read()
        except Exception:
            pass

    mode = fmt.strip().lower()
    if mode not in ("agy", "antigravity", "claude", "claude-code", "plain", "markdown", "md", "text"):
        raise typer.BadParameter("--format 仅支持 agy / claude / plain")

    try:
        ctx_text = build_session_start_context(output)
        rendered = format_session_start_payload(ctx_text, fmt=mode)
    except Exception:
        # Fail-open cleanly for JSON hook consumers so session startup never breaks
        if mode in ("plain", "markdown", "md", "text"):
            return
        typer.echo("{}")
        return

    typer.echo(rendered)


@hooks_app.command("install-agent")
def hooks_install_agent_cmd(
    target: str = typer.Option(
        "agy-global",
        "--target",
        "-t",
        help="安装目标：agy-global (~/.gemini/config/hooks.json) / agy-workspace (.agents/hooks.json) / claude-global (~/.claude/settings.json) / claude-workspace",
    ),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="绑定的知识库 Vault 根目录",
    ),
) -> None:
    """一键为 Antigravity 或 Claude Code 安装 SessionStart 自动提醒钩子（每次新会话自动注入知识库雷达与用法）。"""
    try:
        res = install_agent_session_hook(output, target=target)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if json_out:
        _echo_json(res)
        return
    console.print(f"[green]已安装 Agent SessionStart 钩子 ({res['target']})：[/green]{res['config_path']}")
    console.print(f"  [dim]绑定知识库：{res['vault_root']}[/dim]")


@hooks_app.command("uninstall-agent")
def hooks_uninstall_agent_cmd(
    target: str = typer.Option(
        "agy-global",
        "--target",
        "-t",
        help="卸载目标：agy-global / agy-workspace / claude-global / claude-workspace",
    ),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """从 Antigravity 或 Claude Code 配置中移除 AIWiki SessionStart 钩子。"""
    try:
        res = uninstall_agent_session_hook(target=target)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if json_out:
        _echo_json(res)
        return
    if res.get("removed"):
        console.print(f"[green]已移除 Agent SessionStart 钩子 ({target})：[/green]{res['config_path']}")
    else:
        console.print(f"[yellow]未在 {res['config_path']} 中发现已安装的钩子。[/yellow]")


@hooks_app.command("install")
def hooks_install_cmd(
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """安装 Git pre-commit / post-merge / post-checkout 自动索引钩子。"""
    res = install_hooks(output)
    if json_out:
        _echo_json(res)
        return
    if res.get("installed"):
        console.print(
            f"[green]已安装 Git Hooks ({res['hooks_dir']})：[/green]{', '.join(res['hooks'])}"
        )
    else:
        console.print(f"[yellow]未能安装 Git Hooks：[/yellow]{res.get('reason')}")


@hooks_app.command("uninstall")
def hooks_uninstall_cmd(
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """卸载由 AIWiki 管理的 Git 钩子片段。"""
    res = uninstall_hooks(output)
    if json_out:
        _echo_json(res)
        return
    removed = res.get("removed") or []
    if removed:
        console.print(f"[green]已卸载 Git Hooks：[/green]{', '.join(removed)}")
    else:
        console.print("[yellow]未发现已安装的 AIWiki Git Hooks。[/yellow]")


@hooks_app.command("status")
def hooks_status_cmd(
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """查看当前 Vault 的 Git 自动触发钩子状态。"""
    res = hooks_status(output)
    if json_out:
        _echo_json(res)
        return
    if not res.get("is_git_repo"):
        console.print(f"[yellow]{output} 不在 Git 仓库内。[/yellow]")
        return
    for name, ok in (res.get("hooks") or {}).items():
        badge = "[green]已安装[/green]" if ok else "[yellow]未安装[/yellow]"
        console.print(f"  {name}: {badge}")


@app.command()
def vault(
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """在 Obsidian 中打开 docs 目录。"""
    docs_dir = (output / "docs").resolve()
    if not docs_dir.is_dir():
        raise typer.BadParameter(f"{docs_dir} 不存在，请先运行 aiwiki init。")

    try:
        subprocess.run(["open", "-a", "Obsidian", str(docs_dir)], check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        uri = "obsidian://open?path=" + quote(str(docs_dir))
        try:
            subprocess.run(["open", uri], check=True)
        except subprocess.CalledProcessError as exc:
            raise typer.BadParameter(
                f"未能唤起 Obsidian，请手动选择 'Open folder as vault'：{docs_dir}"
            ) from exc
    console.print(f"[green]已在 Obsidian 中打开 vault：[/green]{docs_dir}")


if __name__ == "__main__":
    app()
