"""Tests for Git core.hooksPath, resilient hook execution/logging, hooks doctor, and SessionStart radar."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

import pytest
from typer.testing import CliRunner

from aiwiki.cli import app
from aiwiki.indexing import index_vault
from aiwiki.storage import DocRecord, IndexStore
from aiwiki.vault import (
    MANAGED_HOOKS,
    build_session_start_context,
    diagnose_vault_hooks,
    hooks_status,
    install_hooks,
    scaffold,
    uninstall_hooks,
    write_markdown,
)
import aiwiki.vault.git_hooks as gh

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _git_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("AIWIKI_HOOK_ASYNC", None)
    env.pop("AIWIKI_HOOK_STRICT", None)
    env["AIWIKI_LLM_PROVIDER"] = "echo"
    env["AIWIKI_EMBED_PROVIDER"] = "hash"
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_CONFIG_SYSTEM"] = "/dev/null"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    if overrides:
        env.update(overrides)
    return env


def _run_git(cwd: Path, args: list[str], *, env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if check and proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc


def _configure_git_user(repo: Path, env: dict[str, str]) -> None:
    _run_git(repo, ["config", "user.name", "AIWiki Test"], env=env)
    _run_git(repo, ["config", "user.email", "test@example.com"], env=env)


def _wait_until(predicate, *, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.1)
    raise AssertionError("Timed out waiting for async hook condition")


# ---------------------------------------------------------------------------
# 1. core.hooksPath (relative & absolute)
# ---------------------------------------------------------------------------


def test_core_hooks_path_relative_and_absolute(temp_vault: Path) -> None:
    env = _git_env()

    # Relative core.hooksPath (resolved relative to git_top)
    _run_git(temp_vault, ["config", "core.hooksPath", ".githooks"], env=env)
    ctx_rel = gh._resolve_git_context(temp_vault)
    assert ctx_rel is not None
    assert ctx_rel["custom_hooks_path"] is True
    expected_rel_dir = (temp_vault / ".githooks").resolve()
    assert ctx_rel["hooks_dir"] == expected_rel_dir

    inst_rel = install_hooks(temp_vault)
    assert inst_rel["installed"] is True
    assert inst_rel["custom_hooks_path"] is True
    assert Path(inst_rel["hooks_dir"]) == expected_rel_dir
    for h in MANAGED_HOOKS:
        assert (expected_rel_dir / h).is_file()
        assert not (temp_vault / ".git" / "hooks" / h).exists()

    st_rel = hooks_status(temp_vault)
    assert st_rel["custom_hooks_path"] is True
    assert st_rel["all_installed"] is True

    un_rel = uninstall_hooks(temp_vault)
    assert set(un_rel["removed"]) == set(MANAGED_HOOKS)
    assert un_rel["custom_hooks_path"] is True

    # Absolute core.hooksPath
    abs_hooks = (temp_vault.parent / "shared-abs-hooks").resolve()
    _run_git(temp_vault, ["config", "core.hooksPath", str(abs_hooks)], env=env)
    ctx_abs = gh._resolve_git_context(temp_vault)
    assert ctx_abs is not None
    assert ctx_abs["custom_hooks_path"] is True
    assert ctx_abs["hooks_dir"] == abs_hooks

    inst_abs = install_hooks(temp_vault)
    assert inst_abs["installed"] is True
    assert Path(inst_abs["hooks_dir"]) == abs_hooks
    assert hooks_status(temp_vault)["all_installed"] is True

    # Rich status output notes core.hooksPath
    cli_st = runner.invoke(app, ["hooks", "status", "-o", str(temp_vault)])
    assert cli_st.exit_code == 0
    assert "core.hooksPath" in cli_st.output


# ---------------------------------------------------------------------------
# 2. Async default, sync override, persistent logging, fallback & missing CLI
# ---------------------------------------------------------------------------


def test_hook_default_async_and_sync_override_with_logs(temp_vault: Path) -> None:
    env_async = _git_env()
    _configure_git_user(temp_vault, env_async)
    install_hooks(temp_vault)

    post_commit = (temp_vault / ".git" / "hooks" / "post-commit").read_text(encoding="utf-8")
    assert "AIWIKI_HOOK_ASYNC:-1" in post_commit
    assert not any("index -o" in ln and ">/dev/null 2>&1" in ln for ln in post_commit.splitlines())

    # Default async commit creates log file and eventually updates SQLite without dirtying git status
    doc1 = temp_vault / "docs" / "async_note.md"
    doc1.write_text("# Async Note\n\nTriggered via default async hook.\n", encoding="utf-8")
    _run_git(temp_vault, ["add", "-A"], env=env_async)
    _run_git(temp_vault, ["commit", "-m", "Add async note"], env=env_async)

    log_file = temp_vault / ".aiwiki" / "logs" / "index.log"
    assert log_file.is_file()
    assert "async start" in log_file.read_text(encoding="utf-8")

    def _has_async_doc() -> bool:
        with IndexStore(temp_vault, create_if_missing=False) as store:
            return any(d.doc_path == "async_note.md" for d in store.list_catalog_items())

    _wait_until(_has_async_doc)
    assert _run_git(temp_vault, ["status", "--porcelain"], env=env_async).stdout.strip() == ""

    # AIWIKI_HOOK_ASYNC=0 forces deterministic synchronous execution
    env_sync = _git_env({"AIWIKI_HOOK_ASYNC": "0"})
    doc2 = temp_vault / "docs" / "sync_note.md"
    doc2.write_text("# Sync Note\n\nTriggered synchronously.\n", encoding="utf-8")
    _run_git(temp_vault, ["add", "docs/sync_note.md"], env=env_sync)
    _run_git(temp_vault, ["commit", "-m", "Add sync note"], env=env_sync)

    assert "sync start" in log_file.read_text(encoding="utf-8")
    with IndexStore(temp_vault, create_if_missing=False) as store:
        paths = {d.doc_path for d in store.list_catalog_items()}
    assert {"async_note.md", "sync_note.md"}.issubset(paths)


def test_hook_fallback_to_aiwiki_cli_and_missing_interpreter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vault = tmp_path / "vault_fallback"
    scaffold(vault)
    env = _git_env({"AIWIKI_HOOK_ASYNC": "0"})
    _configure_git_user(vault, env)

    # Install hooks with a nonexistent python executable path
    fake_py = tmp_path / "missing_venv" / "bin" / "python"
    monkeypatch.setattr(sys, "executable", str(fake_py))
    install_hooks(vault)
    monkeypatch.undo()

    # 1. With executable `aiwk` on PATH -> falls back to `aiwk index -o <vault> --quiet`
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker_out = tmp_path / "fallback_ran.txt"
    fake_cli = bin_dir / "aiwk"
    fake_cli.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"Path({str(marker_out)!r}).write_text(' '.join(sys.argv[1:]), encoding='utf-8')\n"
        "print('fallback ok')\n",
        encoding="utf-8",
    )
    fake_cli.chmod(0o755)

    doc = vault / "docs" / "fallback.md"
    doc.write_text("# Fallback\n\nBody.\n", encoding="utf-8")
    _run_git(vault, ["add", "docs/fallback.md"], env=env)
    fallback_env = {**env, "PATH": f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"}
    _run_git(vault, ["commit", "-m", "Commit with aiwk CLI fallback"], env=fallback_env)

    assert marker_out.is_file()
    assert f"index -o {vault.resolve()} --quiet" in marker_out.read_text(encoding="utf-8")
    log_text = (vault / ".aiwiki" / "logs" / "index.log").read_text(encoding="utf-8")
    assert "sync start (aiwk)" in log_text
    assert "fallback ok" in log_text

    # 2. Without executable python OR `aiwk` on PATH -> logs UTC timestamp error + warns stderr
    doc2 = vault / "docs" / "missing_both.md"
    doc2.write_text("# Missing\n\nBody.\n", encoding="utf-8")
    _run_git(vault, ["add", "docs/missing_both.md"], env=env)
    # Minimal PATH with standard POSIX tools (mkdir, date, grep, git) but no aiwk
    minimal_path = "/usr/bin:/bin"
    missing_env = {**env, "PATH": minimal_path}
    proc = _run_git(vault, ["commit", "-m", "Commit with neither python nor aiwk"], env=missing_env)
    expected_err = f"[aiwk] ERROR: neither {fake_py} nor aiwk CLI found"
    assert expected_err in proc.stderr

    log_lines = (vault / ".aiwiki" / "logs" / "index.log").read_text(encoding="utf-8").splitlines()
    assert any(
        re.match(r"^\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\] ", ln) and expected_err in ln
        for ln in log_lines
    )

    # 3. Strict mode exits non-zero when neither interpreter nor aiwk CLI is found
    doc3 = vault / "docs" / "strict_fail.md"
    doc3.write_text("# Strict\n\nBody.\n", encoding="utf-8")
    _run_git(vault, ["add", "docs/strict_fail.md"], env=env)
    strict_env = {**missing_env, "AIWIKI_HOOK_STRICT": "1"}
    proc_strict = _run_git(vault, ["commit", "-m", "Commit strict fail"], env=strict_env)
    # Note: git commit exits 0 even if post-commit exits 1, so invoke post-commit directly to verify exit 1
    pc_hook = vault / ".git" / "hooks" / "post-commit"
    direct_strict = subprocess.run(
        [str(pc_hook)],
        cwd=str(vault),
        env=strict_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert direct_strict.returncode == 1
    assert expected_err in proc_strict.stderr


# ---------------------------------------------------------------------------
# 3. `aiwk hooks doctor` / `diagnose_vault_hooks`
# ---------------------------------------------------------------------------


def test_hooks_doctor_healthy_and_unhealthy(
    temp_vault: Path, tmp_path: Path, offline_providers: None
) -> None:
    # Healthy vault with 1 indexed doc, hooks installed, and 15 log lines (tail capped at 10)
    write_markdown(temp_vault, "notes/one.md", "# One\n\nBody.\n", auto_index=True)
    install_hooks(temp_vault)
    log_file = temp_vault / ".aiwiki" / "logs" / "index.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text("\n".join(f"line-{i}" for i in range(15)) + "\n", encoding="utf-8")

    healthy = diagnose_vault_hooks(temp_vault)
    assert healthy["ok"] is True
    assert healthy["docs_exists"] is True
    assert healthy["db_exists"] is True
    assert healthy["on_disk_docs"] == 1
    assert healthy["indexed_docs"] == 1
    assert healthy["unindexed_docs"] == 0
    assert healthy["all_hooks_installed"] is True
    assert healthy["interpreter_ok"] is True
    assert healthy["log_tail"] == [f"line-{i}" for i in range(5, 15)]

    cli_json = runner.invoke(app, ["hooks", "doctor", "-o", str(temp_vault), "--json"])
    assert cli_json.exit_code == 0
    assert json.loads(cli_json.output)["ok"] is True

    cli_rich = runner.invoke(app, ["hooks", "doctor", "-o", str(temp_vault)])
    assert cli_rich.exit_code == 0
    assert "健康" in cli_rich.output
    assert "line-14" in cli_rich.output

    # Unhealthy 1: unindexed doc on disk
    write_markdown(temp_vault, "notes/two.md", "# Two\n\nBody.\n", auto_index=False)
    unindexed_diag = diagnose_vault_hooks(temp_vault)
    assert unindexed_diag["ok"] is False
    assert unindexed_diag["unindexed_docs"] == 1
    sqlite_chk = next(c for c in unindexed_diag["checks"] if c["name"] == "sqlite_index")
    assert sqlite_chk["ok"] is False

    # Unhealthy 2: non-executable hook + broken python path inside hook
    pc = temp_vault / ".git" / "hooks" / "post-commit"
    pc_text = pc.read_text(encoding="utf-8").replace(sys.executable, "/nonexistent/python3.99")
    pc.write_text(pc_text, encoding="utf-8")
    pm = temp_vault / ".git" / "hooks" / "post-merge"
    pm.chmod(pm.stat().st_mode & ~(stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH))

    broken_diag = diagnose_vault_hooks(temp_vault)
    assert broken_diag["ok"] is False
    assert broken_diag["all_hooks_installed"] is False
    assert broken_diag["interpreter_ok"] is False

    cli_bad_rich = runner.invoke(app, ["hooks", "doctor", "-o", str(temp_vault)])
    assert cli_bad_rich.exit_code == 0
    assert "存在异常" in cli_bad_rich.output

    # Unhealthy 3: corrupt DB, missing hook file, hook without marker, legacy hook block
    (temp_vault / ".aiwiki" / "index.db").write_bytes(b"corrupt-sqlite")
    (temp_vault / ".git" / "hooks" / "post-checkout").unlink()
    pm.write_text("#!/bin/sh\necho user-only\n", encoding="utf-8")
    ctx = gh._resolve_git_context(temp_vault)
    assert ctx is not None
    start_m, end_m = gh._markers(ctx["marker_id"])
    pc.write_text(f"#!/bin/sh\n{start_m}\nnohup {sys.executable} -m aiwiki index -o .\n{end_m}\n", encoding="utf-8")

    corrupt_diag = diagnose_vault_hooks(temp_vault)
    assert corrupt_diag["ok"] is False
    assert corrupt_diag["db_readable"] is False
    assert corrupt_diag["interpreter_ok"] is True

    # Unhealthy 4: non-git, missing docs, missing DB
    empty_dir = tmp_path / "not_a_vault"
    empty_dir.mkdir()
    missing_diag = diagnose_vault_hooks(empty_dir)
    assert missing_diag["ok"] is False
    assert missing_diag["docs_exists"] is False
    assert missing_diag["db_exists"] is False
    assert missing_diag["is_git_repo"] is False


def test_hooks_doctor_reports_non_local_hooks_path_warning(
    temp_vault: Path, tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pre-seed .git/info/exclude without trailing newline to cover append branch
    exclude_path = temp_vault / ".git" / "info" / "exclude"
    exclude_path.write_text("*.tmp", encoding="utf-8")
    install_hooks(temp_vault)
    assert "/.aiwiki/logs/" in exclude_path.read_text(encoding="utf-8")

    global_cfg = tmp_path / "global.gitconfig"
    global_cfg.write_text("[core]\n\thooksPath = /opt/global-hooks\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_cfg))

    diag = diagnose_vault_hooks(temp_vault)
    assert diag["ok"] is True
    assert diag["custom_hooks_path"] is False
    assert diag["non_local_hooks_path"] == "/opt/global-hooks"
    git_chk = next(c for c in diag["checks"] if c["name"] == "git_repo")
    assert "/opt/global-hooks" in git_chk["detail"]

    # Local core.hooksPath suppresses non-local warning
    _run_git(temp_vault, ["config", "core.hooksPath", ".githooks"], env=_git_env())
    install_hooks(temp_vault)
    diag_local = diagnose_vault_hooks(temp_vault)
    assert diag_local["ok"] is True
    assert diag_local["custom_hooks_path"] is True
    assert diag_local["non_local_hooks_path"] is None


# ---------------------------------------------------------------------------
# 4. SessionStart recency + directory diversity & unindexed hint
# ---------------------------------------------------------------------------


def test_session_start_recency_diversity_and_unindexed_hint(
    temp_vault: Path, offline_providers: None
) -> None:
    # Seed docs in SQLite directly with controlled updated_at timestamps across 3 directories:
    # alpha/ has 14 older docs (would dominate alphabetical first-12 selection)
    # zeta/ has 2 mid-recent docs
    # notes/ has 2 newest docs
    items: list[tuple[DocRecord, str]] = []
    for i in range(14):
        p = f"alpha/old-{i:02d}.md"
        (temp_vault / "docs" / p).parent.mkdir(parents=True, exist_ok=True)
        (temp_vault / "docs" / p).write_text(f"# Alpha {i:02d}\n", encoding="utf-8")
        items.append((
            DocRecord(
                doc_path=p, top_dir="alpha", title=f"Alpha {i:02d}",
                frontmatter={}, h2_titles=[], file_sha256="x", structure_sig="s",
                char_count=10, doc_summary="sum", embedding_blob=None, bm25_profile={},
                updated_at=f"2026-01-{i + 1:02d}T00:00:00Z",
            ),
            p,
        ))
    for i, ts in enumerate(["2026-06-01T00:00:00Z", "2026-06-02T00:00:00Z"]):
        p = f"zeta/z-{i}.md"
        (temp_vault / "docs" / p).parent.mkdir(parents=True, exist_ok=True)
        (temp_vault / "docs" / p).write_text(f"# Zeta {i}\n", encoding="utf-8")
        items.append((
            DocRecord(
                doc_path=p, top_dir="zeta", title=f"Zeta {i}",
                frontmatter={}, h2_titles=[], file_sha256="x", structure_sig="s",
                char_count=10, doc_summary="sum", embedding_blob=None, bm25_profile={},
                updated_at=ts,
            ),
            p,
        ))
    for i, ts in enumerate(["2026-12-01T00:00:00Z", "2026-12-02T00:00:00Z"]):
        p = f"notes/n-{i}.md"
        (temp_vault / "docs" / p).parent.mkdir(parents=True, exist_ok=True)
        (temp_vault / "docs" / p).write_text(f"# Note {i}\n", encoding="utf-8")
        items.append((
            DocRecord(
                doc_path=p, top_dir="notes", title=f"Note {i}",
                frontmatter={}, h2_titles=[], file_sha256="x", structure_sig="s",
                char_count=10, doc_summary="sum", embedding_blob=None, bm25_profile={},
                updated_at=ts,
            ),
            p,
        ))

    with IndexStore(temp_vault, create_if_missing=True) as store:
        for doc_rec, _ in items:
            store.upsert_doc(doc_rec, [])

    ctx_synced = build_session_start_context(temp_vault)
    assert "未索引" not in ctx_synced
    # Round-robin newest across buckets: notes (Note 1), zeta (Zeta 1), alpha (Alpha 13), then Note 0, Zeta 0, Alpha 12...
    assert "《Note 1》" in ctx_synced
    assert "《Zeta 1》" in ctx_synced
    assert "《Alpha 13》" in ctx_synced
    assert "《Alpha 00》" not in ctx_synced

    # Add 2 unindexed docs on disk -> shows unindexed count hint
    write_markdown(temp_vault, "notes/unindexed1.md", "# U1\n\nBody.\n", auto_index=False)
    write_markdown(temp_vault, "notes/unindexed2.md", "# U2\n\nBody.\n", auto_index=False)
    ctx_unindexed = build_session_start_context(temp_vault)
    assert "未索引: 2 篇" in ctx_unindexed

    # Indexing clears the hint
    index_vault(temp_vault)
    assert "未索引" not in build_session_start_context(temp_vault)

    # Missing DB with on-disk docs also shows unindexed count
    (temp_vault / ".aiwiki" / "index.db").unlink()
    ctx_missing_db = build_session_start_context(temp_vault)
    assert "已索引文档: 0 篇" in ctx_missing_db
    assert "未索引: 20 篇" in ctx_missing_db


def test_git_hooks_chinese_filename_merge_commit_null_oid_and_post_rewrite(
    temp_vault: Path, tmp_path: Path
) -> None:
    env = _git_env({"AIWIKI_HOOK_ASYNC": "0"})
    _configure_git_user(temp_vault, env)
    install_hooks(temp_vault)

    # 1. .git/info/exclude contains both logs/ and .env
    exclude_text = (temp_vault / ".git" / "info" / "exclude").read_text(encoding="utf-8")
    assert "/.aiwiki/logs/" in exclude_text
    assert "/.aiwiki/.env" in exclude_text

    # 2. Chinese filename commit triggers post-commit (core.quotePath=false)
    zh_doc = temp_vault / "docs" / "中文笔记.md"
    zh_doc.write_text("# 中文笔记\n\n测试非 ASCII 文件名自动索引。\n", encoding="utf-8")
    _run_git(temp_vault, ["add", "docs/中文笔记.md"], env=env)
    _run_git(temp_vault, ["commit", "-m", "Add Chinese note"], env=env)

    with IndexStore(temp_vault, create_if_missing=False) as store:
        paths = {d.doc_path for d in store.list_catalog_items()}
    assert "中文笔记.md" in paths

    # 3. 2-parent merge commit via git merge --no-commit + git commit triggers post-commit (-m)
    _run_git(temp_vault, ["checkout", "-b", "feat-merge"], env=env)
    feat_doc = temp_vault / "docs" / "merge_feat.md"
    feat_doc.write_text("# Merge Feat\n\nFeature content.\n", encoding="utf-8")
    _run_git(temp_vault, ["add", "docs/merge_feat.md"], env=env)
    _run_git(temp_vault, ["commit", "-m", "Feature doc"], env=env)

    _run_git(temp_vault, ["checkout", "-"], env=env)
    main_doc = temp_vault / "docs" / "merge_main.md"
    main_doc.write_text("# Merge Main\n\nMain content.\n", encoding="utf-8")
    _run_git(temp_vault, ["add", "docs/merge_main.md"], env=env)
    _run_git(temp_vault, ["commit", "-m", "Main doc"], env=env)

    # Remove feat doc from index first so we verify post-commit merge actually indexes it
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert all(d.doc_path != "merge_feat.md" for d in store.list_catalog_items())

    _run_git(temp_vault, ["merge", "--no-ff", "--no-commit", "feat-merge"], env=env)
    _run_git(temp_vault, ["commit", "-m", "Merge feat-merge"], env=env)

    with IndexStore(temp_vault, create_if_missing=False) as store:
        paths_after_merge = {d.doc_path for d in store.list_catalog_items()}
    assert {"merge_feat.md", "merge_main.md"}.issubset(paths_after_merge)

    # 4. post-checkout with null old OID (0000... -> HEAD) exits 0 with no fatal: bad object
    null_oid = "0" * 40
    head_oid = _run_git(temp_vault, ["rev-parse", "HEAD"], env=env).stdout.strip()
    pc_hook = temp_vault / ".git" / "hooks" / "post-checkout"
    pc_res = subprocess.run(
        [str(pc_hook), null_oid, head_oid, "1"],
        cwd=str(temp_vault),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pc_res.returncode == 0
    assert "bad object" not in pc_res.stderr

    # 5. post-rewrite triggers on git rebase and skips on amend
    _run_git(temp_vault, ["checkout", "-b", "rebase-branch"], env=env)
    rb_doc = temp_vault / "docs" / "rebase_note.md"
    rb_doc.write_text("# Rebase Note\n\nBranch doc.\n", encoding="utf-8")
    _run_git(temp_vault, ["add", "docs/rebase_note.md"], env=env)
    _run_git(temp_vault, ["commit", "-m", "Branch doc"], env=env)

    _run_git(temp_vault, ["checkout", "-"], env=env)
    upstream_doc = temp_vault / "docs" / "upstream_note.md"
    upstream_doc.write_text("# Upstream Note\n\nUpstream doc.\n", encoding="utf-8")
    _run_git(temp_vault, ["add", "docs/upstream_note.md"], env=env)
    _run_git(temp_vault, ["commit", "-m", "Upstream doc"], env=env)
    upstream_branch = _run_git(temp_vault, ["rev-parse", "--abbrev-ref", "HEAD"], env=env).stdout.strip()

    _run_git(temp_vault, ["checkout", "rebase-branch"], env=env)
    _run_git(temp_vault, ["rebase", upstream_branch], env=env)

    with IndexStore(temp_vault, create_if_missing=False) as store:
        paths_after_rebase = {d.doc_path for d in store.list_catalog_items()}
    assert "upstream_note.md" in paths_after_rebase
    assert "rebase_note.md" in paths_after_rebase

    # amend invocation of post-rewrite must skip without appending another log entry
    log_file = temp_vault / ".aiwiki" / "logs" / "index.log"
    before_lines = len(log_file.read_text(encoding="utf-8").splitlines())
    pr_hook = temp_vault / ".git" / "hooks" / "post-rewrite"
    pr_amend = subprocess.run(
        [str(pr_hook), "amend"],
        cwd=str(temp_vault),
        env=env,
        input=f"{head_oid} {head_oid}\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert pr_amend.returncode == 0
    after_lines = len(log_file.read_text(encoding="utf-8").splitlines())
    assert after_lines == before_lines

    # 6. install_hooks returns vault_not_initialized on git repo missing docs/
    plain_git = tmp_path / "plain_git_no_docs"
    plain_git.mkdir()
    _run_git(plain_git, ["init"], env=env)
    res_no_docs = install_hooks(plain_git)
    assert res_no_docs["installed"] is False
    assert res_no_docs["reason"] == "vault_not_initialized"
