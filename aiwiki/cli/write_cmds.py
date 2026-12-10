"""Vault mutation, indexing, media archival, linting, and Obsidian launcher CLI commands."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional
from urllib.parse import quote

import typer

from aiwiki.cli.common import VaultOption, console, echo_json, fail_cli
from aiwiki.cli.completion import (
    complete_media_bucket,
    complete_vault_dir_path,
    complete_vault_doc_path,
    complete_write_doc_path,
)
from aiwiki.errors import AiwikiError, DocumentConflictError, VaultNotInitializedError

DEFAULT_INDEX_WORKERS = 12
media_app = typer.Typer(help="本地或远程媒体附件去重归档工具。")


def write_markdown(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Lazily delegate write_markdown to keep CLI startup light."""
    from aiwiki.vault import write_markdown as _write_markdown

    return _write_markdown(*args, **kwargs)


def run_lint(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Lazily delegate run_lint to keep CLI startup light."""
    from aiwiki.vault import run_lint as _run_lint

    return _run_lint(*args, **kwargs)


def _read_write_input(
    file: Path | None,
    content: str | None,
    *,
    patch: bool = False,
    has_frontmatter: bool = False,
) -> str:
    if file is not None:
        if not file.is_file():
            raise typer.BadParameter(f"文件不存在：{file}")
        return file.read_text(encoding="utf-8")
    if content is not None:
        return content
    if sys.stdin.isatty():
        if patch and has_frontmatter:
            return ""
        raise typer.BadParameter("请通过 --file、--content 或标准输入提供 Markdown 内容。")
    return sys.stdin.read()


def _parse_frontmatter_arg(frontmatter_json: str | None, title: str | None) -> dict[str, Any]:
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
    return fm


def _render_index_output(res: dict[str, Any], *, full: bool, dry_run: bool) -> None:
    from aiwiki.indexing.pipeline import render_index_output

    if render_index_output(res, full=full, dry_run=dry_run, console=console):
        raise typer.Exit(code=1)


def _render_lint_output(res: dict[str, Any]) -> None:
    from aiwiki.vault.linter import render_lint_output

    render_lint_output(res, console=console)


@media_app.command("put")
def media_put(
    output: VaultOption,
    path_or_url: str = typer.Argument(..., help="本地文件路径或 HTTP(S) URL"),
    bucket: str = typer.Option(
        ...,
        "--bucket",
        "-b",
        autocompletion=complete_media_bucket,
        help="附件归档子目录名（docs/attachments/<bucket>/）",
    ),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """本地化下载/归档图片或 PDF，按 SHA-256 去重并返回相对 docs/ 的路径。"""
    from aiwiki.vault import put_media

    try:
        res = put_media(output, path_or_url, bucket)
    except (AiwikiError, FileNotFoundError, ValueError) as exc:
        fail_cli(exc, json_out=json_out)
    if json_out:
        echo_json(res)
        return
    dedup_tag = " (去重复用)" if res.get("deduplicated") else ""
    console.print(f"[green]已归档{dedup_tag}：[/green]{res['rel_path']}")


def init(
    output: VaultOption,
    no_hooks: bool = typer.Option(False, "--no-hooks", help="跳过自动安装 Git 自动触发钩子"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """初始化极简 Obsidian Vault（docs/、attachments/、SQLite 摘要库、Git/.gitignore 与 Git Hooks）。"""
    from aiwiki.vault import install_hooks, scaffold

    vault_path = scaffold(output)
    hook_res = None if no_hooks else install_hooks(vault_path)
    if json_out:
        echo_json({"vault": str(vault_path), "hooks": hook_res})
        return
    console.print(f"[green]已初始化 Vault：[/green]{vault_path}")
    if hook_res and hook_res.get("installed"):
        console.print(f"[green]已安装 Git 自动触发钩子：[/green]{', '.join(hook_res.get('hooks', []))}")


def index(
    output: VaultOption,
    paths: Optional[list[str]] = typer.Option(
        None,
        "--path",
        "-p",
        autocompletion=complete_vault_doc_path,
        help="仅增量索引指定相对路径文档（可重复传入）",
    ),
    workers: int = typer.Option(DEFAULT_INDEX_WORKERS, "--workers", "-w", min=1, max=32, help="多文档并行更新线程数"),
    full: bool = typer.Option(False, "--full", help="强制全量重算所有小节摘要与全文摘要"),
    dry_run: bool = typer.Option(False, "--dry-run", help="仅诊断需要重算的文档与小节，不落盘"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="静默模式（供 Git Hooks 调用）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """并行执行单文档 L3 -> (smart 防抖) -> L2 -> L1 级联更新，摘要与向量全部存入 SQLite。"""
    from aiwiki.indexing import index_vault

    try:
        if not (output / "docs").is_dir():
            raise VaultNotInitializedError(f"{output}/docs 不存在，请先运行 aiwk init。")
        if not quiet and not json_out and not dry_run and sys.stderr.isatty():
            from rich.console import Console
            from rich.progress import (
                BarColumn,
                MofNCompleteColumn,
                Progress,
                SpinnerColumn,
                TextColumn,
                TimeElapsedColumn,
            )

            err_console = Console(stderr=True)
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                console=err_console,
                transient=True,
            ) as progress:
                task_id = progress.add_task("索引中...", total=None)

                def _on_progress(rel_path: str, done: int, total: int, status: str) -> None:
                    mark = "✓" if status == "ok" else "✗"
                    progress.update(
                        task_id,
                        total=total,
                        completed=done,
                        description=f"索引中 {mark} {rel_path}",
                    )

                res = index_vault(
                    output,
                    paths=paths or None,
                    full=full,
                    dry_run=dry_run,
                    workers=workers,
                    on_progress=_on_progress,
                )
        else:
            res = index_vault(output, paths=paths or None, full=full, dry_run=dry_run, workers=workers)
    except (AiwikiError, FileNotFoundError, ValueError, TimeoutError) as exc:
        fail_cli(exc, json_out=json_out)

    failed = res.get("failed") or []
    if json_out:
        echo_json(res)
        if failed:
            raise typer.Exit(code=1)
        return
    if quiet:
        if failed and os.getenv("AIWIKI_HOOK_STRICT") == "1":
            raise typer.Exit(code=1)
        return
    _render_index_output(res, full=full, dry_run=dry_run)


def write(
    output: VaultOption,
    target_path: Optional[str] = typer.Argument(
        None,
        autocompletion=complete_write_doc_path,
        help="目标文档相对 docs/ 的路径（如 papers/flashattention.md 或 triton-guide）",
    ),
    slug: Optional[str] = typer.Option(
        None,
        "--slug",
        "-s",
        autocompletion=complete_write_doc_path,
        help="目标路径或文件名（兼容脚本调用）",
    ),
    directory: Optional[str] = typer.Option(
        None,
        "--dir",
        "-d",
        autocompletion=complete_vault_dir_path,
        help="可选父目录前缀（如 sources 或 papers）",
    ),
    file: Optional[Path] = typer.Option(None, "--file", "-f", help="从本地文件读取 Markdown 内容"),
    content: Optional[str] = typer.Option(None, "--content", help="直接传入 Markdown 正文"),
    title: Optional[str] = typer.Option(None, "--title", help="写入/覆盖 frontmatter.title"),
    frontmatter_json: Optional[str] = typer.Option(None, "--frontmatter-json", help="额外 frontmatter JSON 对象"),
    patch: bool = typer.Option(False, "--patch", help="局部 Patch 模式（保留已有 frontmatter 与未修改 H2 章节）"),
    if_match: Optional[str] = typer.Option(
        None,
        "--if-match",
        help="乐观锁校验：仅当目标文档当前 SHA-256 匹配（完整或 >=8 位前缀）时写入；传入 none 表示仅允许新建",
    ),
    no_index: bool = typer.Option(False, "--no-index", help="仅写文件，暂不更新摘要索引（适合批量并行导入）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """按统一规范写入/更新任意路径下的 Markdown，并默认增量刷新该篇摘要索引。"""
    resolved_target = target_path or slug
    if not resolved_target:
        raise typer.BadParameter("请提供文档相对路径参数（或 --slug）。")
    fm = _parse_frontmatter_arg(frontmatter_json, title)
    body = _read_write_input(file, content, patch=patch, has_frontmatter=bool(fm))
    try:
        res = write_markdown(
            output, resolved_target, body, directory=directory,
            frontmatter=fm or None, patch=patch, auto_index=not no_index,
            if_match=if_match,
        )
    except DocumentConflictError as exc:
        fail_cli(
            exc,
            json_out=json_out,
            extra={
                "conflict": True,
                "doc_path": exc.doc_path,
                "expected_sha": exc.expected_sha,
                "actual_sha": exc.actual_sha,
            },
        )
    except (AiwikiError, FileNotFoundError, ValueError, TimeoutError) as exc:
        fail_cli(exc, json_out=json_out)
    if json_out:
        echo_json(res)
        return
    idx_note = "，已增量更新索引" if res.get("indexed") else ""
    console.print(f"[green]已写入：[/green]{res['path']} (sha256={str(res['sha256'])[:12]}{idx_note})")
    if res.get("index_warning"):
        console.print(f"[yellow]索引更新提示：[/yellow]{res['index_warning']}")


def lint(
    output: VaultOption,
    fix_links: bool = typer.Option(False, "--fix-links", help="自动修复可唯一解析的失效相对链接"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """执行轻量级 Markdown 确定性检查（断链、缺失附件、非法表格图片语法）。"""
    try:
        res = run_lint(output, fix_links=fix_links)
    except (AiwikiError, FileNotFoundError, ValueError) as exc:
        fail_cli(exc, json_out=json_out)
    if json_out:
        echo_json(res)
        return
    _render_lint_output(res)


def vault(output: VaultOption) -> None:
    """在 Obsidian 中打开 docs 目录。"""
    docs_dir = (output / "docs").resolve()
    if not docs_dir.is_dir():
        raise typer.BadParameter(f"{docs_dir} 不存在，请先运行 aiwk init。")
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


def register_write_commands(app: typer.Typer) -> None:
    """Register `init`, `index`, `write`, `lint`, `vault`, and `media` commands on `app`."""
    app.add_typer(media_app, name="media")
    app.command()(init)
    app.command()(index)
    app.command()(write)
    app.command()(lint)
    app.command()(vault)
