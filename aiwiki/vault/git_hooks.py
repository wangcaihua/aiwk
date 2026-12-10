"""Idempotent Git hooks manager for zero-intrusion incremental SQLite summary indexing."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import sys
from typing import Any

from aiwiki.fs_utils import atomic_write_text, git_stdout, iter_indexable_docs
from aiwiki.storage import IndexStore

MANAGED_HOOKS: tuple[str, ...] = ("post-commit", "post-merge", "post-checkout", "post-rewrite")
LEGACY_HOOKS: tuple[str, ...] = ("pre-commit",)
MAX_DOCTOR_LOG_LINES = 10


def _resolve_git_context(vault_root: Path) -> dict[str, Any] | None:
    top_str = git_stdout(vault_root, ["rev-parse", "--show-toplevel"])
    common_dir_str = git_stdout(vault_root, ["rev-parse", "--git-common-dir"])
    if not top_str or not common_dir_str:
        return None

    git_top = Path(top_str).resolve()
    common_dir_raw = Path(common_dir_str)
    if not common_dir_raw.is_absolute():
        common_dir = (vault_root / common_dir_raw).resolve()
    else:
        common_dir = common_dir_raw.resolve()

    hooks_path_str = git_stdout(vault_root, ["config", "--local", "--get", "core.hooksPath"])
    custom_hooks_path = bool(hooks_path_str and hooks_path_str.strip())
    if custom_hooks_path:
        assert hooks_path_str is not None
        cand = Path(hooks_path_str.strip()).expanduser()
        hooks_dir = cand.resolve() if cand.is_absolute() else (git_top / cand).resolve()
    else:
        hooks_dir = common_dir / "hooks"

    docs_abs = (vault_root / "docs").resolve()
    try:
        docs_rel_git = docs_abs.relative_to(git_top).as_posix()
    except ValueError:
        return None

    tag_hash = hashlib.sha1(str(vault_root).encode("utf-8")).hexdigest()[:8]
    return {
        "git_top": git_top,
        "common_dir": common_dir,
        "hooks_dir": hooks_dir,
        "custom_hooks_path": custom_hooks_path,
        "core_hooks_path": hooks_path_str.strip() if custom_hooks_path and hooks_path_str else None,
        "docs_rel_git": docs_rel_git,
        "marker_id": tag_hash,
    }


def _markers(marker_id: str) -> tuple[str, str]:
    return (
        f"# >>> aiwiki-hook-start [{marker_id}] >>>",
        f"# <<< aiwiki-hook-end [{marker_id}] <<<",
    )


def _run_index_lines(py_exe: str, vault_root: Path, hook_name: str, indent: str) -> list[str]:
    py_q = shlex.quote(py_exe)
    vault_q = shlex.quote(str(vault_root))
    log_dir_q = shlex.quote(str(vault_root / ".aiwiki" / "logs"))
    log_file = vault_root / ".aiwiki" / "logs" / "index.log"
    log_file_q = shlex.quote(str(log_file))
    hook_q = shlex.quote(hook_name)
    err_msg_q = shlex.quote(f"[aiwk] ERROR: neither {py_exe} nor aiwk CLI found")
    warn_msg_q = shlex.quote(
        f"[aiwk] warning: {hook_name} incremental index failed (see {log_file}; set AIWIKI_HOOK_STRICT=1 to fail)."
    )

    def _emit_exec(cmd_prefix: str, label: str) -> list[str]:
        return [
            f'{indent}  if [ "${{AIWIKI_HOOK_ASYNC:-1}}" != "0" ] && [ "${{AIWIKI_HOOK_STRICT:-0}}" != "1" ]; then',
            f'{indent}    printf \'[%s] [%s] async start ({label})\\n\' "$_aiwiki_ts" {hook_q} >> {log_file_q}',
            f"{indent}    nohup {cmd_prefix} index -o {vault_q} --quiet </dev/null >> {log_file_q} 2>&1 &",
            f"{indent}  else",
            f'{indent}    printf \'[%s] [%s] sync start ({label})\\n\' "$_aiwiki_ts" {hook_q} >> {log_file_q}',
            f"{indent}    if ! {cmd_prefix} index -o {vault_q} --quiet </dev/null >> {log_file_q} 2>&1; then",
            f"{indent}      echo {warn_msg_q} >&2",
            f'{indent}      printf \'[%s] [%s] ERROR: incremental index failed\\n\' "$_aiwiki_ts" {hook_q} >> {log_file_q}',
            f'{indent}      if [ "${{AIWIKI_HOOK_STRICT:-0}}" = "1" ]; then',
            f"{indent}        exit 1",
            f"{indent}      fi",
            f"{indent}    fi",
            f"{indent}  fi",
        ]

    return [
        f"{indent}mkdir -p {log_dir_q}",
        f'{indent}_aiwiki_ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")',
        f"{indent}if [ -x {py_q} ]; then",
        *_emit_exec(f"{py_q} -m aiwiki", "python"),
        f"{indent}elif command -v aiwk >/dev/null 2>&1; then",
        *_emit_exec("aiwk", "aiwk"),
        f"{indent}else",
        f'{indent}  printf \'[%s] %s\\n\' "$_aiwiki_ts" {err_msg_q} >> {log_file_q}',
        f"{indent}  echo {err_msg_q} >&2",
        f'{indent}  if [ "${{AIWIKI_HOOK_STRICT:-0}}" = "1" ]; then',
        f"{indent}    exit 1",
        f"{indent}  fi",
        f"{indent}fi",
    ]


def _build_hook_block(
    hook_name: str,
    *,
    vault_root: Path,
    docs_rel_git: str,
    marker_id: str,
) -> str:
    start_m, end_m = _markers(marker_id)
    docs_q = shlex.quote(f"{docs_rel_git}/")
    run_lines = _run_index_lines(sys.executable, vault_root, hook_name, indent="    ")

    if hook_name == "post-commit":
        guard_lines = [
            f'  _aiwiki_changed=$(git -c core.quotePath=false diff-tree -m --no-commit-id --name-only -r --root HEAD -- {docs_q} | grep -E \'\\.md$\' || true)',
            '  if [ -n "$_aiwiki_changed" ]; then',
            *run_lines,
            "  fi",
        ]
        cond_open = 'if [ "${AIWIKI_SKIP_HOOKS:-0}" != "1" ]; then'
    elif hook_name == "post-merge":
        guard_lines = [
            "  if git rev-parse --verify -q ORIG_HEAD >/dev/null 2>&1; then",
            f'    _aiwiki_changed=$(git -c core.quotePath=false diff-tree -r --name-only --no-commit-id ORIG_HEAD HEAD -- {docs_q} | grep -E \'\\.md$\' || true)',
            "  else",
            '    _aiwiki_changed="1"',
            "  fi",
            '  if [ -n "$_aiwiki_changed" ]; then',
            *run_lines,
            "  fi",
        ]
        cond_open = 'if [ "${AIWIKI_SKIP_HOOKS:-0}" != "1" ]; then'
    elif hook_name == "post-rewrite":
        guard_lines = [
            "  if git rev-parse --verify -q ORIG_HEAD >/dev/null 2>&1; then",
            f'    _aiwiki_changed=$(git -c core.quotePath=false diff-tree -r --name-only --no-commit-id ORIG_HEAD HEAD -- {docs_q} | grep -E \'\\.md$\' || true)',
            "  else",
            '    _aiwiki_changed="1"',
            "  fi",
            '  if [ -n "$_aiwiki_changed" ]; then',
            *run_lines,
            "  fi",
        ]
        cond_open = 'if [ "${AIWIKI_SKIP_HOOKS:-0}" != "1" ] && [ "${1:-}" != "amend" ]; then'
    else:
        guard_lines = [
            '  if git rev-parse --verify -q "${1:-}^{commit}" >/dev/null 2>&1 && git rev-parse --verify -q "${2:-}^{commit}" >/dev/null 2>&1; then',
            f'    _aiwiki_changed=$(git -c core.quotePath=false diff --name-only "$1" "$2" -- {docs_q} | grep -E \'\\.md$\' || true)',
            '  elif git rev-parse --verify -q "${2:-}^{commit}" >/dev/null 2>&1; then',
            f'    _aiwiki_changed=$(git -c core.quotePath=false ls-tree -r --name-only "$2" -- {docs_q} | grep -E \'\\.md$\' || true)',
            "  else",
            '    _aiwiki_changed="1"',
            "  fi",
            '  if [ -n "$_aiwiki_changed" ]; then',
            *run_lines,
            "  fi",
        ]
        cond_open = 'if [ "${AIWIKI_SKIP_HOOKS:-0}" != "1" ] && [ "${3:-0}" = "1" ]; then'

    return "\n".join([start_m, cond_open, *guard_lines, "fi", end_m])


def _upsert_block(existing: str, start_m: str, end_m: str, block: str) -> str:
    pattern = re.compile(
        re.escape(start_m) + r".*?" + re.escape(end_m),
        flags=re.DOTALL,
    )
    if pattern.search(existing):
        updated = pattern.sub(lambda _m: block, existing)
        return updated if updated.endswith("\n") else updated + "\n"

    if not existing.strip():
        return f"#!/bin/sh\n\n{block}\n"

    lines = existing.splitlines()
    if lines and lines[0].startswith("#!"):
        rest = "\n".join(lines[1:]).lstrip("\n")
        if rest:
            return f"{lines[0]}\n\n{block}\n\n{rest}\n"
        return f"{lines[0]}\n\n{block}\n"

    return f"#!/bin/sh\n\n{block}\n\n{existing.rstrip()}\n"


def _remove_block_from_file(hook_path: Path, start_m: str, end_m: str) -> bool:
    if not hook_path.is_file():
        return False
    existing = hook_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"\n?" + re.escape(start_m) + r".*?" + re.escape(end_m) + r"\n?",
        flags=re.DOTALL,
    )
    if not pattern.search(existing):
        return False
    cleaned = pattern.sub("\n", existing)
    non_shebang_lines = [
        ln.strip()
        for ln in cleaned.splitlines()
        if ln.strip() and not ln.strip().startswith("#!")
    ]
    if not non_shebang_lines:
        try:
            hook_path.unlink()
        except OSError:
            atomic_write_text(hook_path, "#!/bin/sh\n")
    else:
        atomic_write_text(hook_path, cleaned.rstrip() + "\n")
    return True


def _ensure_git_info_exclude(common_dir: Path, git_top: Path, vault: Path) -> None:
    """Keep `.aiwiki/logs/` and `.aiwiki/.env` untracked in local git exclude without mutating `.gitignore`."""
    if not common_dir.is_dir():
        return
    try:
        vault_rel = vault.relative_to(git_top).as_posix()
    except ValueError:
        return
    prefix_rel = "" if vault_rel in ("", ".") else f"/{vault_rel}"
    patterns = (
        f"{prefix_rel}/.aiwiki/logs/",
        f"{prefix_rel}/.aiwiki/.env",
    )
    exclude_path = common_dir / "info" / "exclude"
    try:
        existing = exclude_path.read_text(encoding="utf-8") if exclude_path.is_file() else ""
        lines = {ln.strip() for ln in existing.splitlines() if ln.strip()}
        missing = [pat for pat in patterns if pat not in lines]
        if not missing:
            return
        prefix = existing
        if prefix and not prefix.endswith("\n"):
            prefix += "\n"
        atomic_write_text(exclude_path, f"{prefix}" + "\n".join(missing) + "\n")
    except OSError:
        pass


def install_hooks(vault_root: Path | str) -> dict[str, Any]:
    """Install idempotent `post-commit`, `post-merge`, `post-checkout`, and `post-rewrite` Git hooks for `vault_root`."""
    vault = Path(vault_root).expanduser().resolve()
    if not (vault / "docs").is_dir():
        return {
            "installed": False,
            "reason": "vault_not_initialized",
            "vault_root": str(vault),
            "hooks": [],
        }
    ctx = _resolve_git_context(vault)
    if ctx is None:
        return {
            "installed": False,
            "reason": "not_a_git_repo",
            "vault_root": str(vault),
            "hooks": [],
        }

    hooks_dir: Path = ctx["hooks_dir"]
    hooks_dir.mkdir(parents=True, exist_ok=True)
    _ensure_git_info_exclude(ctx["common_dir"], ctx["git_top"], vault)
    start_m, end_m = _markers(ctx["marker_id"])

    for legacy_name in LEGACY_HOOKS:
        _remove_block_from_file(hooks_dir / legacy_name, start_m, end_m)

    installed_list: list[str] = []
    for hook_name in MANAGED_HOOKS:
        hook_path = hooks_dir / hook_name
        existing = hook_path.read_text(encoding="utf-8") if hook_path.is_file() else ""
        block = _build_hook_block(
            hook_name,
            vault_root=vault,
            docs_rel_git=ctx["docs_rel_git"],
            marker_id=ctx["marker_id"],
        )
        new_content = _upsert_block(existing, start_m, end_m, block)
        atomic_write_text(hook_path, new_content)
        mode = hook_path.stat().st_mode
        hook_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        installed_list.append(hook_name)

    return {
        "installed": True,
        "vault_root": str(vault),
        "git_top": str(ctx["git_top"]),
        "hooks_dir": str(hooks_dir),
        "custom_hooks_path": ctx["custom_hooks_path"],
        "docs_rel_git": ctx["docs_rel_git"],
        "hooks": installed_list,
    }


def uninstall_hooks(vault_root: Path | str) -> dict[str, Any]:
    """Remove AIWiki-managed blocks from Git hooks."""
    vault = Path(vault_root).expanduser().resolve()
    ctx = _resolve_git_context(vault)
    if ctx is None:
        return {"removed": [], "vault_root": str(vault), "reason": "not_a_git_repo"}

    hooks_dir: Path = ctx["hooks_dir"]
    start_m, end_m = _markers(ctx["marker_id"])
    removed: list[str] = []

    for hook_name in (*MANAGED_HOOKS, *LEGACY_HOOKS):
        if _remove_block_from_file(hooks_dir / hook_name, start_m, end_m):
            removed.append(hook_name)

    return {
        "removed": removed,
        "vault_root": str(vault),
        "hooks_dir": str(hooks_dir),
        "custom_hooks_path": ctx["custom_hooks_path"],
    }


def hooks_status(vault_root: Path | str) -> dict[str, Any]:
    """Check installation status of AIWiki Git hooks for `vault_root`."""
    vault = Path(vault_root).expanduser().resolve()
    ctx = _resolve_git_context(vault)
    if ctx is None:
        return {
            "is_git_repo": False,
            "vault_root": str(vault),
            "hooks": {h: False for h in MANAGED_HOOKS},
        }

    hooks_dir: Path = ctx["hooks_dir"]
    start_m, _ = _markers(ctx["marker_id"])
    status_map: dict[str, bool] = {}
    for hook_name in MANAGED_HOOKS:
        hook_path = hooks_dir / hook_name
        if not hook_path.is_file():
            status_map[hook_name] = False
            continue
        text = hook_path.read_text(encoding="utf-8")
        is_exec = os.access(hook_path, os.X_OK)
        status_map[hook_name] = (start_m in text) and is_exec

    return {
        "is_git_repo": True,
        "vault_root": str(vault),
        "git_top": str(ctx["git_top"]),
        "hooks_dir": str(hooks_dir),
        "custom_hooks_path": ctx["custom_hooks_path"],
        "core_hooks_path": ctx["core_hooks_path"],
        "all_installed": all(status_map.values()),
        "hooks": status_map,
    }


def _extract_managed_block(text: str, start_m: str, end_m: str) -> str | None:
    pattern = re.compile(re.escape(start_m) + r"(.*?)" + re.escape(end_m), flags=re.DOTALL)
    m = pattern.search(text)
    return m.group(1) if m else None


def _extract_hook_python(block_text: str) -> str | None:
    patterns = (
        r"if\s+\[\s+-x\s+(.+?)\s+\];\s+then",
        r"(?:nohup|!)\s+(.+?)\s+-m\s+aiwiki\s+index\b",
    )
    for pat in patterns:
        match = re.search(pat, block_text)
        if not match:
            continue
        try:
            tokens = shlex.split(match.group(1))
        except ValueError:
            continue
        if tokens:
            return tokens[0]
    return None


def _is_executable_file(path_str: str | None) -> bool:
    if not path_str:
        return False
    p = Path(path_str)
    return p.is_file() and os.access(p, os.X_OK)


def diagnose_vault_hooks(vault_root: Path | str) -> dict[str, Any]:
    """Run structured health diagnostics for Vault docs, SQLite index, Git hooks, interpreter, and logs."""
    vault = Path(vault_root).expanduser().resolve()

    docs_dir = vault / "docs"
    docs_exists = docs_dir.is_dir()

    db_path = vault / ".aiwiki" / "index.db"
    db_exists = db_path.is_file()
    disk_docs = iter_indexable_docs(vault)
    disk_paths = {rel for _, rel in disk_docs}
    on_disk_count = len(disk_docs)

    indexed_paths: set[str] = set()
    indexed_count = 0
    db_readable = False
    db_error: str | None = None
    if db_exists:
        try:
            with IndexStore(vault, create_if_missing=False) as store:
                items = store.list_catalog_items()
            indexed_paths = {item.doc_path for item in items}
            indexed_count = len(items)
            db_readable = True
        except Exception as exc:
            db_error = str(exc)
    else:
        db_error = "missing"

    unindexed_count = len(disk_paths - indexed_paths)
    sqlite_ok = db_exists and db_readable and unindexed_count == 0

    ctx = _resolve_git_context(vault)
    st = hooks_status(vault)
    is_git_repo = bool(st.get("is_git_repo"))
    hooks_dir_str: str | None = st.get("hooks_dir")
    custom_hooks_path = bool(st.get("custom_hooks_path", False))
    core_hooks_path_val: str | None = st.get("core_hooks_path")
    hooks_map: dict[str, bool] = dict(st.get("hooks") or {h: False for h in MANAGED_HOOKS})
    all_installed = bool(st.get("all_installed", False))

    interp_details: dict[str, dict[str, Any]] = {}
    if ctx is not None:
        hooks_dir = Path(ctx["hooks_dir"])
        start_m, end_m = _markers(ctx["marker_id"])
        for hook_name in MANAGED_HOOKS:
            hook_path = hooks_dir / hook_name
            if not hook_path.is_file():
                continue
            text = hook_path.read_text(encoding="utf-8", errors="replace")
            block = _extract_managed_block(text, start_m, end_m)
            if block is None:
                continue
            py_path = _extract_hook_python(block)
            interp_details[hook_name] = {
                "python": py_path,
                "executable": _is_executable_file(py_path),
            }

    aiwk_cli = shutil.which("aiwk")
    if not is_git_repo or not interp_details:
        interp_ok = False
        interp_detail = (
            "not a git repository" if not is_git_repo else "no installed AIWiki hook blocks found"
        )
    else:
        invalid_hooks = [
            f"{h} ({info['python'] or 'unknown'})"
            for h, info in interp_details.items()
            if not info["executable"]
        ]
        interp_ok = len(invalid_hooks) == 0
        if interp_ok:
            sample_py = next(iter(interp_details.values()))["python"]
            interp_detail = f"valid interpreter: {sample_py}"
        else:
            interp_detail = "missing/non-executable python in: " + ", ".join(invalid_hooks)

    log_file = vault / ".aiwiki" / "logs" / "index.log"
    log_exists = log_file.is_file()
    log_tail: list[str] = []
    if log_exists:
        try:
            raw_lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
            log_tail = raw_lines[-MAX_DOCTOR_LOG_LINES:]
        except OSError:
            log_tail = []

    if sqlite_ok:
        sqlite_detail = f"index.db ok ({indexed_count}/{on_disk_count} docs indexed)"
    elif not db_exists:
        sqlite_detail = f"index.db missing (on-disk docs: {on_disk_count}, unindexed: {unindexed_count})"
    elif not db_readable:
        sqlite_detail = f"index.db unreadable ({db_error})"
    else:
        sqlite_detail = (
            f"unindexed docs detected: {unindexed_count} "
            f"(indexed={indexed_count}, on_disk={on_disk_count})"
        )

    global_hooks_path: str | None = None
    if is_git_repo:
        eff_hp = git_stdout(vault, ["config", "--get", "core.hooksPath"])
        if eff_hp and eff_hp.strip() and not custom_hooks_path:
            global_hooks_path = eff_hp.strip()

    if not is_git_repo:
        git_repo_detail = "not inside a git repository"
        hooks_detail = "git repository required"
    else:
        hp_note = f" (core.hooksPath={core_hooks_path_val})" if custom_hooks_path else ""
        warn_note = (
            f" [warning: non-local core.hooksPath={global_hooks_path} overrides repo hooks during git runs]"
            if global_hooks_path
            else ""
        )
        git_repo_detail = f"git repo ok, hooks_dir={hooks_dir_str}{hp_note}{warn_note}"
        missing_hooks = [h for h, ok in hooks_map.items() if not ok]
        hooks_detail = (
            f"all {len(MANAGED_HOOKS)} hooks installed and executable"
            if all_installed
            else f"missing or non-executable hooks: {', '.join(missing_hooks)}"
        )

    checks: list[dict[str, Any]] = [
        {
            "name": "vault_docs",
            "ok": docs_exists,
            "path": str(docs_dir),
            "detail": f"docs/ {'exists' if docs_exists else 'missing'} ({docs_dir})",
        },
        {
            "name": "sqlite_index",
            "ok": sqlite_ok,
            "db_exists": db_exists,
            "db_readable": db_readable,
            "on_disk_docs": on_disk_count,
            "indexed_docs": indexed_count,
            "unindexed_docs": unindexed_count,
            "detail": sqlite_detail,
        },
        {
            "name": "git_repo",
            "ok": is_git_repo,
            "is_git_repo": is_git_repo,
            "hooks_dir": hooks_dir_str,
            "custom_hooks_path": custom_hooks_path,
            "core_hooks_path": core_hooks_path_val,
            "non_local_hooks_path": global_hooks_path,
            "detail": git_repo_detail,
        },
        {
            "name": "git_hooks",
            "ok": is_git_repo and all_installed,
            "hooks": hooks_map,
            "all_installed": all_installed,
            "detail": hooks_detail,
        },
        {
            "name": "hook_interpreter",
            "ok": interp_ok,
            "interpreters": interp_details,
            "aiwk_cli": aiwk_cli,
            "detail": interp_detail,
        },
        {
            "name": "hook_logs",
            "ok": True,
            "log_exists": log_exists,
            "log_path": str(log_file),
            "tail": log_tail,
            "detail": (
                f"{len(log_tail)} recent log line(s) in {log_file}"
                if log_exists
                else f"no log file yet ({log_file})"
            ),
        },
    ]

    return {
        "ok": all(bool(c["ok"]) for c in checks),
        "vault_root": str(vault),
        "docs_exists": docs_exists,
        "db_exists": db_exists,
        "db_readable": db_readable,
        "on_disk_docs": on_disk_count,
        "indexed_docs": indexed_count,
        "unindexed_docs": unindexed_count,
        "is_git_repo": is_git_repo,
        "hooks_dir": hooks_dir_str,
        "custom_hooks_path": custom_hooks_path,
        "core_hooks_path": core_hooks_path_val,
        "non_local_hooks_path": global_hooks_path,
        "hooks": hooks_map,
        "all_hooks_installed": all_installed,
        "interpreter_ok": interp_ok,
        "interpreters": interp_details,
        "aiwk_cli": aiwk_cli,
        "log_path": str(log_file),
        "log_exists": log_exists,
        "log_tail": log_tail,
        "checks": checks,
    }


def render_hooks_status(output: Path | str, res: dict[str, Any], *, console: Any | None = None) -> None:
    """Render Git hooks status output to a Rich console."""
    if console is None:
        from rich.console import Console

        console = Console()
    if not res.get("is_git_repo"):
        console.print(f"[yellow]{output} 不在 Git 仓库内。[/yellow]")
        return
    if res.get("custom_hooks_path"):
        console.print(f"[dim]hooks_dir (core.hooksPath): {res['hooks_dir']}[/dim]")
    for name, ok in (res.get("hooks") or {}).items():
        badge = "[green]已安装[/green]" if ok else "[yellow]未安装[/yellow]"
        console.print(f"  {name}: {badge}")


def render_hooks_doctor(res: dict[str, Any], *, console: Any | None = None) -> None:
    """Render Git hooks diagnostic table to a Rich console."""
    if console is None:
        from rich.console import Console

        console = Console()
    from rich.table import Table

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
