"""SessionStart context output and Git / Agent lifecycle hook CLI commands."""

from __future__ import annotations

import sys
from typing import Any

import typer

from aiwiki.cli.common import VaultOption, console, echo_json, fail_cli
from aiwiki.cli.completion import complete_agent_target, complete_session_format
from aiwiki.errors import VaultNotInitializedError

hooks_app = typer.Typer(
    help="管理 Git 自动触发钩子（post-commit / post-merge / post-checkout / post-rewrite）及 Agent SessionStart 钩子。"
)


def build_session_start_context(*args: Any, **kwargs: Any) -> str:
    """Lazily delegate build_session_start_context to keep CLI startup light."""
    from aiwiki.vault import build_session_start_context as _build_session_start_context

    return _build_session_start_context(*args, **kwargs)


@hooks_app.command("install-agent")
def hooks_install_agent_cmd(
    output: VaultOption,
    target: str = typer.Option(
        "agy-global",
        "--target",
        "-t",
        autocompletion=complete_agent_target,
        help="安装目标：agy-global (~/.gemini/config/hooks.json) / agy-workspace (.agents/hooks.json) / claude-global (~/.claude/settings.json) / claude-workspace",
    ),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """一键为 Antigravity 或 Claude Code 安装 SessionStart 自动提醒钩子。"""
    from aiwiki.vault import install_agent_session_hook

    try:
        res = install_agent_session_hook(output, target=target)
    except VaultNotInitializedError as exc:
        fail_cli(exc, json_out=json_out)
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
        autocompletion=complete_agent_target,
        help="卸载目标：agy-global / agy-workspace / claude-global / claude-workspace",
    ),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """从 Antigravity 或 Claude Code 配置中移除 AIWiki SessionStart 钩子。"""
    from aiwiki.vault import uninstall_agent_session_hook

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
    """安装 Git post-commit / post-merge / post-checkout / post-rewrite 自动索引钩子。"""
    from aiwiki.vault import install_hooks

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
    from aiwiki.vault import uninstall_hooks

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
    from aiwiki.vault import hooks_status, render_hooks_status

    res = hooks_status(output)
    if json_out:
        echo_json(res)
        return
    render_hooks_status(output, res, console=console)


@hooks_app.command("doctor")
def hooks_doctor_cmd(
    output: VaultOption,
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """诊断 Vault、SQLite 索引、Git 钩子、解释器可用性与最近日志。"""
    from aiwiki.vault import diagnose_vault_hooks, render_hooks_doctor

    res = diagnose_vault_hooks(output)
    if json_out:
        echo_json(res)
        return
    render_hooks_doctor(res, console=console)


def session_start_cmd(
    output: VaultOption,
    fmt: str = typer.Option(
        "agy",
        "--format",
        "-f",
        autocompletion=complete_session_format,
        help="输出契约格式：agy（Antigravity hooks.json）/ claude（Claude Code）/ plain（纯文本/AGENTS.md）",
    ),
) -> None:
    """在 Agent 会话启动（SessionStart）时从 SQLite 毫秒级输出知识库馆藏雷达与渐进式披露指令。"""
    if not sys.stdin.isatty():
        try:
            sys.stdin.read()
        except Exception:
            pass

    from aiwiki.vault import SESSION_FORMATTERS, format_session_start_payload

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
