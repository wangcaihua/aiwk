"""Stateless AIWiki CLI package."""

from __future__ import annotations

import typer

from aiwiki.cli.completion import completion_app, register_completion_commands
from aiwiki.cli.hook_cmds import hooks_app, register_hook_commands
from aiwiki.cli.read_cmds import register_read_commands
from aiwiki.cli.write_cmds import media_app, register_write_commands

app = typer.Typer(
    name="aiwk",
    help="AIWiki：以 Obsidian Markdown 为唯一数据源的三级渐进式披露（L1 SQLite 摘要目录与检索 / L2 文档骨架 / L3 按需原文）工具。",
)

register_read_commands(app)
register_write_commands(app)
register_hook_commands(app)
register_completion_commands(app)

__all__ = [
    "app",
    "completion_app",
    "hooks_app",
    "media_app",
]
