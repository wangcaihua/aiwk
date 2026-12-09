"""Shared CLI options, console output, JSON printing, and error handling helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from aiwiki.fs_utils import default_vault


class _LazyConsole:
    def __init__(self) -> None:
        self._instance: Any = None

    def _get(self) -> Any:
        if self._instance is None:
            from rich.console import Console

            self._instance = Console()
        return self._instance

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get(), name)


console: Any = _LazyConsole()


VaultOption = Annotated[
    Path,
    typer.Option(
        "--vault",
        "-V",
        "--output",
        "-o",
        default_factory=default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
]


def echo_json(data: Any) -> None:
    """Print JSON payload formatted with UTF-8 preservation."""
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def fail_cli(
    exc: Exception,
    *,
    json_out: bool,
    extra: dict[str, Any] | None = None,
    exit_code: int = 1,
) -> NoReturn:
    """Emit structured JSON or Rich error output and exit with `exit_code`."""
    if json_out:
        payload: dict[str, Any] = {"ok": False, "error": str(exc)}
        if extra:
            payload.update(extra)
        echo_json(payload)
    else:
        console.print(f"[red]{exc}[/red]")
    raise typer.Exit(code=exit_code) from exc
