"""SessionStart context output and Git / Agent lifecycle hook CLI commands."""

from __future__ import annotations

import sys

import typer
from rich.table import Table

from aiwiki.cli.common import VaultOption, console, echo_json
from aiwiki.vault import (
    SESSION_FORMATTERS,
    build_session_start_context,
    diagnose_vault_hooks,
    format_session_start_payload,
    hooks_status,
    install_agent_session_hook,
    install_hooks,
    uninstall_agent_session_hook,
    uninstall_hooks,
)

hooks_app = typer.Typer(
    help="管理 Git 自动触发钩子（post-commit / post-merge / post-checkout）及 Agent SessionStart 钩子。"
)


@hooks_app.command("install-agent")
def hooks_install_agent_cmd(
    output: VaultOption,
    target: str = typer.Option(
        "agy-global",
        "--target",
        "-t",
        help="安装目标：agy-global (~/.gemini/config/hooks.json) / agy-workspace (.agents/hooks.json) / claude-global (~/.claude/settings.json) / claude-workspace",
    ),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """一键为 Antigravity 或 Claude Code 安装 SessionStart 自动提醒钩子。"""
    try:
        res = install_agent_session_hook(output, target=target)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if json_out:
        echo_json(res)
        return
    console.print(
        f"[green]已安装 Agent SessionStart 钩子 ({res['target']})：[/green]{res['config_path']}"
    )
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
        echo_json(res)
        return
    if res.get("removed"):
        console.print(
            f"[green]已移除 Agent SessionStart 钩子 ({target})：[/green]{res['config_path']}"
        )
    else:
        console.print(f"[yellow]未在 {res['config_path']} 中发现已安装的钩子。[/yellow]")


@hooks_app.command("install")
def hooks_install_cmd(
    output: VaultOption,
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """安装 Git post-commit / post-merge / post-checkout 自动索引钩子。"""
    res = install_hooks(output)
    if json_out:
        echo_json(res)
        return
    if res.get("installed"):
        console.print(
            f"[green]已安装 Git Hooks ({res['hooks_dir']})：[/green]{', '.join(res['hooks'])}"
        )
    else:
        console.print(f"[yellow]未能安装 Git Hooks：[/yellow]{res.get('reason')}")


@hooks_app.command("uninstall")
def hooks_uninstall_cmd(
    output: VaultOption,
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """卸载由 AIWiki 管理的 Git 钩子片段。"""
    res = uninstall_hooks(output)
    if json_out:
        echo_json(res)
        return
    removed = res.get("removed") or []
    if removed:
        console.print(f"[green]已卸载 Git Hooks：[/green]{', '.join(removed)}")
    else:
        console.print("[yellow]未发现已安装的 AIWiki Git Hooks。[/yellow]")


@hooks_app.command("status")
def hooks_status_cmd(
    output: VaultOption,
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """查看当前 Vault 的 Git 自动触发钩子状态。"""
    res = hooks_status(output)
    if json_out:
        echo_json(res)
        return
    if not res.get("is_git_repo"):
        console.print(f"[yellow]{output} 不在 Git 仓库内。[/yellow]")
        return
    if res.get("custom_hooks_path"):
        console.print(f"[dim]hooks_dir (core.hooksPath): {res['hooks_dir']}[/dim]")
    for name, ok in (res.get("hooks") or {}).items():
        badge = "[green]已安装[/green]" if ok else "[yellow]未安装[/yellow]"
        console.print(f"  {name}: {badge}")


@hooks_app.command("doctor")
def hooks_doctor_cmd(
    output: VaultOption,
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """诊断 Vault、SQLite 索引、Git 钩子、解释器可用性与最近日志。"""
    res = diagnose_vault_hooks(output)
    if json_out:
        echo_json(res)
        return
    status_badge = "[green]健康[/green]" if res["ok"] else "[yellow]存在异常[/yellow]"
    console.print(f"AIWiki Hooks Doctor ({res['vault_root']}): {status_badge}")
    table = Table(show_header=True, header_style="bold")
    table.add_column("状态", width=6)
    table.add_column("检查项", style="cyan")
    table.add_column("详情")
    for chk in res["checks"]:
        badge = "[green]OK[/green]" if chk["ok"] else "[red]FAIL[/red]"
        table.add_row(badge, str(chk["name"]), str(chk["detail"]))
    console.print(table)
    log_tail = res.get("log_tail") or []
    if log_tail:
        console.print(f"[dim]最近日志 ({res['log_path']}):[/dim]")
        for line in log_tail:
            console.print(f"  [dim]{line}[/dim]")


def session_start_cmd(
    output: VaultOption,
    fmt: str = typer.Option(
        "agy",
        "--format",
        "-f",
        help="输出契约格式：agy（Antigravity hooks.json）/ claude（Claude Code）/ plain（纯文本/AGENTS.md）",
    ),
) -> None:
    """在 Agent 会话启动（SessionStart）时从 SQLite 毫秒级输出知识库馆藏雷达与渐进式披露指令。"""
    if not sys.stdin.isatty():
        try:
            sys.stdin.read()
        except Exception:
            pass

    mode = fmt.strip().lower()
    if mode not in SESSION_FORMATTERS:
        raise typer.BadParameter("--format 仅支持 agy / claude / plain")

    try:
        ctx_text = build_session_start_context(output)
        rendered = format_session_start_payload(ctx_text, fmt=mode)
    except Exception:
        if mode in ("plain", "markdown", "md", "text"):
            return
        typer.echo("{}")
        return

    typer.echo(rendered)


def register_hook_commands(app: typer.Typer) -> None:
    """Register `session-start` and `hooks` subcommands on `app`."""
    app.add_typer(hooks_app, name="hooks")
    app.command("session-start")(session_start_cmd)
