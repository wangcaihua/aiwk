"""Lightweight CLI entry point avoiding heavy imports for fast-path commands."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import json
import os
from pathlib import Path
import sys
from typing import Any

from aiwiki.fs_utils import default_vault

_VAULT_OPTS: dict[str, str] = {
    "--vault": "vault",
    "-V": "vault",
    "--output": "vault",
    "-o": "vault",
}


def _parse_fast_args(
    argv: list[str],
    *,
    value_opts: dict[str, str],
    flag_opts: dict[str, str] | None = None,
    list_opts: Iterable[str] = (),
    min_pos: int = 0,
    max_pos: int = 0,
) -> tuple[list[str], dict[str, Any]] | None:
    flags = flag_opts or {}
    list_keys = frozenset(list_opts)
    opts: dict[str, Any] = {}
    positionals: list[str] = []
    i = 0
    n = len(argv)
    while i < n:
        arg = argv[i]
        if arg == "--":
            positionals.extend(argv[i + 1 :])
            break
        if arg.startswith("--") and "=" in arg:
            opt_name, opt_val = arg.split("=", 1)
            dest = value_opts.get(opt_name)
            if dest is None:
                return None
            if dest in list_keys:
                opts.setdefault(dest, []).append(opt_val)
            else:
                opts[dest] = opt_val
            i += 1
        elif arg in value_opts:
            if i + 1 >= n:
                return None
            dest = value_opts[arg]
            if dest in list_keys:
                opts.setdefault(dest, []).append(argv[i + 1])
            else:
                opts[dest] = argv[i + 1]
            i += 2
        elif arg in flags:
            opts[flags[arg]] = True
            i += 1
        elif arg.startswith("-"):
            return None
        else:
            positionals.append(arg)
            i += 1
    if not (min_pos <= len(positionals) <= max_pos):
        return None
    return positionals, opts


def _vault_from(opts: dict[str, Any]) -> Path:
    raw = opts.get("vault")
    return Path(raw).expanduser() if raw is not None else default_vault()


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def _print_error(exc: Exception, *, json_out: bool, extra: dict[str, Any] | None = None) -> int:
    if json_out:
        payload: dict[str, Any] = {"ok": False, "error": str(exc)}
        if extra:
            payload.update(extra)
        _print_json(payload)
    else:
        from rich.console import Console

        Console().print(f"[red]{exc}[/red]")
    return 1


def _run_catalog_fast(argv: list[str]) -> int | None:
    parsed = _parse_fast_args(
        argv,
        value_opts={**_VAULT_OPTS, "--prefix": "prefix", "-p": "prefix"},
        flag_opts={"--markdown": "markdown", "--md": "markdown", "--json": "json"},
    )
    if parsed is None:
        return None
    _, opts = parsed
    vault = _vault_from(opts)
    prefix: str | None = opts.get("prefix")
    json_out = bool(opts.get("json"))
    from aiwiki.errors import AiwikiError
    from aiwiki.views.catalog import build_catalog_view, render_catalog_table

    try:
        res = build_catalog_view(vault, prefix=prefix)
    except (AiwikiError, FileNotFoundError, ValueError) as exc:
        return _print_error(exc, json_out=json_out)
    if json_out:
        _print_json(res)
        return 0
    if opts.get("markdown"):
        print(res["catalog_markdown"])
        return 0
    render_catalog_table(res, prefix)
    return 0


def _run_read_fast(argv: list[str]) -> int | None:
    parsed = _parse_fast_args(
        argv,
        value_opts={**_VAULT_OPTS, "--section": "section", "-s": "section", "--lines": "lines", "-l": "lines"},
        flag_opts={"--json": "json"},
        min_pos=1,
        max_pos=1,
    )
    if parsed is None:
        return None
    pos, opts = parsed
    json_out = bool(opts.get("json"))
    from aiwiki.errors import AiwikiError, AmbiguousSectionError
    from aiwiki.views.reader import read_document

    try:
        res = read_document(_vault_from(opts), pos[0], section=opts.get("section"), lines=opts.get("lines"))
    except AmbiguousSectionError as exc:
        if json_out:
            return _print_error(exc, json_out=True, extra={"candidates": exc.candidates})
        from rich.console import Console

        c = Console()
        c.print(f"[yellow]章节名存在重名歧义：[/yellow]{exc.query}")
        for cand in exc.candidates:
            c.print(f'  - --section "{cand}"')
        return 1
    except (AiwikiError, FileNotFoundError, KeyError, ValueError) as exc:
        return _print_error(exc, json_out=json_out)

    if json_out:
        _print_json(res)
        return 0
    from rich.console import Console

    c = Console()
    c.print(f"[bold cyan]{res['title']}[/bold cyan] ({res['path']} · L{res['start_line']}-L{res['end_line']})")
    if res.get("section"):
        c.print(f"[dim]Section: {res['section']}[/dim]")
    print(res["content"])
    return 0


def _run_outline_fast(argv: list[str]) -> int | None:
    parsed = _parse_fast_args(
        argv,
        value_opts=_VAULT_OPTS,
        flag_opts={"--auto-index": "auto_index", "--raw": "raw", "--json": "json"},
        min_pos=1,
        max_pos=1,
    )
    if parsed is None:
        return None
    pos, opts = parsed
    json_out = bool(opts.get("json"))
    from aiwiki.errors import AiwikiError
    from aiwiki.views.outline import build_document_outline

    try:
        res = build_document_outline(_vault_from(opts), pos[0], auto_index=bool(opts.get("auto_index")))
    except (AiwikiError, FileNotFoundError, ValueError) as exc:
        return _print_error(exc, json_out=json_out)
    if json_out:
        _print_json(res)
        return 0
    if opts.get("raw"):
        print(res["outline_markdown"])
        return 0
    from rich.console import Console
    from rich.markdown import Markdown

    Console().print(Markdown(res["outline_markdown"]))
    return 0


def _run_search_fast(argv: list[str]) -> int | None:
    parsed = _parse_fast_args(
        argv,
        value_opts={
            **_VAULT_OPTS,
            "--mode": "mode",
            "-m": "mode",
            "--prefix": "prefix",
            "-p": "prefix",
            "--top-k": "top_k",
            "-k": "top_k",
            "--threshold": "threshold",
        },
        flag_opts={"--explain": "explain", "--json": "json"},
        min_pos=1,
        max_pos=1,
    )
    if parsed is None:
        return None
    pos, opts = parsed
    mode = str(opts.get("mode", "hybrid"))
    if mode not in ("hybrid", "semantic", "keyword"):
        return None
    try:
        top_k = int(opts.get("top_k", 5))
        threshold = float(opts.get("threshold", 0.25))
    except (TypeError, ValueError):
        return None
    if not (1 <= top_k <= 50) or not (0.0 <= threshold <= 1.0):
        return None

    vault = _vault_from(opts)
    prefix: str | None = opts.get("prefix")
    json_out = bool(opts.get("json"))
    from aiwiki.errors import AiwikiError, VaultNotInitializedError
    from aiwiki.search.hybrid import render_search_table, search_l1
    from aiwiki.settings import Settings
    from aiwiki.storage import IndexStore

    try:
        if not (vault / "docs").is_dir():
            raise VaultNotInitializedError(f"{vault}/docs 不存在，请先初始化 Vault。")
        settings = Settings.load(vault)
        with IndexStore(vault, create_if_missing=False) as store:
            res = search_l1(
                store, pos[0], mode=mode, prefix=prefix, top_k=top_k,
                threshold=threshold, settings=settings,
            )
    except (AiwikiError, FileNotFoundError, ValueError) as exc:
        return _print_error(exc, json_out=json_out)

    if json_out:
        _print_json(res)
        return 0
    render_search_table(res, mode=mode, prefix=prefix, query=pos[0], explain=bool(opts.get("explain")))
    return 0


def _run_session_start_fast(argv: list[str]) -> int | None:
    parsed = _parse_fast_args(argv, value_opts={**_VAULT_OPTS, "--format": "fmt", "-f": "fmt"})
    if parsed is None:
        return None
    _, opts = parsed
    mode = str(opts.get("fmt", "agy")).strip().lower()
    from aiwiki.vault.session_hook import (
        SESSION_FORMATTERS,
        build_session_start_context,
        format_session_start_payload,
    )

    if mode not in SESSION_FORMATTERS:
        return None
    if not sys.stdin.isatty():
        try:
            sys.stdin.read()
        except Exception:  # pragma: no cover
            pass
    try:
        rendered = format_session_start_payload(build_session_start_context(_vault_from(opts)), fmt=mode)
    except Exception:
        if mode not in ("plain", "markdown", "md", "text"):
            print("{}")
        return 0
    print(rendered)
    return 0


def _run_lint_fast(argv: list[str]) -> int | None:
    parsed = _parse_fast_args(
        argv, value_opts=_VAULT_OPTS, flag_opts={"--fix-links": "fix_links", "--json": "json"}
    )
    if parsed is None:
        return None
    _, opts = parsed
    json_out = bool(opts.get("json"))
    from aiwiki.errors import AiwikiError
    from aiwiki.vault.linter import render_lint_output, run_lint

    try:
        res = run_lint(_vault_from(opts), fix_links=bool(opts.get("fix_links")))
    except (AiwikiError, FileNotFoundError, ValueError) as exc:
        return _print_error(exc, json_out=json_out)
    if json_out:
        _print_json(res)
        return 0
    render_lint_output(res)
    return 0


def _run_hooks_fast(argv: list[str]) -> int | None:
    if not argv or argv[0] not in ("status", "doctor"):
        return None
    sub = argv[0]
    parsed = _parse_fast_args(argv[1:], value_opts=_VAULT_OPTS, flag_opts={"--json": "json"})
    if parsed is None:
        return None
    _, opts = parsed
    vault = _vault_from(opts)
    json_out = bool(opts.get("json"))
    from aiwiki.vault.git_hooks import (
        diagnose_vault_hooks,
        hooks_status,
        render_hooks_doctor,
        render_hooks_status,
    )

    if sub == "status":
        res = hooks_status(vault)
        if json_out:
            _print_json(res)
        else:
            render_hooks_status(vault, res)
    else:
        res = diagnose_vault_hooks(vault)
        if json_out:
            _print_json(res)
        else:
            render_hooks_doctor(res)
    return 0


def _run_index_fast(argv: list[str]) -> int | None:
    parsed = _parse_fast_args(
        argv,
        value_opts={**_VAULT_OPTS, "--path": "paths", "-p": "paths", "--workers": "workers", "-w": "workers"},
        flag_opts={"--full": "full", "--dry-run": "dry_run", "--quiet": "quiet", "-q": "quiet", "--json": "json"},
        list_opts=("paths",),
    )
    if parsed is None:
        return None
    _, opts = parsed
    try:
        workers = int(opts.get("workers", 12))
    except (TypeError, ValueError):
        return None
    if not (1 <= workers <= 32):
        return None
    full = bool(opts.get("full"))
    dry_run = bool(opts.get("dry_run"))
    quiet = bool(opts.get("quiet"))
    json_out = bool(opts.get("json"))
    if not quiet and not json_out and not dry_run and sys.stderr.isatty():  # pragma: no cover
        return None

    vault = _vault_from(opts)
    from aiwiki.errors import AiwikiError, VaultNotInitializedError
    from aiwiki.indexing.pipeline import index_vault, render_index_output

    try:
        if not (vault / "docs").is_dir():
            raise VaultNotInitializedError(f"{vault}/docs 不存在，请先运行 aiwiki init。")
        res = index_vault(
            vault, paths=opts.get("paths") or None, full=full, dry_run=dry_run, workers=workers
        )
    except (AiwikiError, FileNotFoundError, ValueError, TimeoutError) as exc:
        return _print_error(exc, json_out=json_out)

    failed = bool(res.get("failed"))
    if json_out:
        _print_json(res)
        return 1 if failed else 0
    if quiet:
        return 1 if (failed and os.getenv("AIWIKI_HOOK_STRICT") == "1") else 0
    return 1 if render_index_output(res, full=full, dry_run=dry_run) else 0


_FAST_HANDLERS: dict[str, Callable[[list[str]], int | None]] = {
    "catalog": _run_catalog_fast,
    "read": _run_read_fast,
    "outline": _run_outline_fast,
    "search": _run_search_fast,
    "session-start": _run_session_start_fast,
    "lint": _run_lint_fast,
    "hooks": _run_hooks_fast,
    "index": _run_index_fast,
}


def main(argv: list[str] | None = None) -> int:
    """Fast-path CLI entry point dispatching read/query/hook commands without Typer/Pydantic."""
    args = sys.argv[1:] if argv is None else list(argv)
    if args and not any(k.endswith("_COMPLETE") for k in os.environ):
        handler = _FAST_HANDLERS.get(args[0])
        if handler is not None:
            rc = handler(args[1:])
            if rc is not None:
                return rc
    from aiwiki.cli import app

    app()
    return 0
