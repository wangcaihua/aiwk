"""Shared CLI options, console output, JSON printing, and error handling helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Any, NoReturn

from rich.console import Console
import typer

console = Console()


def default_vault() -> Path:
    """Resolve default vault root: $AIWIKI_VAULT / $AIWIKI_VAULT_ROOT > upward .aiwiki/ > ./wiki_out."""
    for env_key in ("AIWIKI_VAULT", "AIWIKI_VAULT_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return Path(val).expanduser()
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if (parent / ".aiwiki").is_dir():
            return parent
    return Path("wiki_out")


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
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2))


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
