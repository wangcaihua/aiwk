"""TDD tests for CLI ergonomics: AIWIKI_VAULT env default, auto-discovery, init auto-daemon, and core command surface."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from aiwiki import cli as cli_mod

runner = CliRunner()


def test_default_vault_precedence_env_and_upward_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault_env = tmp_path / "env_vault"
    vault_local = tmp_path / "local_vault"
    nested = vault_local / "docs" / "notes"
    (vault_local / ".aiwiki").mkdir(parents=True)
    nested.mkdir(parents=True)

    # 1. AIWIKI_VAULT wins over cwd discovery
    monkeypatch.setenv("AIWIKI_VAULT", str(vault_env))
    monkeypatch.delenv("AIWIKI_VAULT_ROOT", raising=False)
    monkeypatch.chdir(nested)
    assert cli_mod._default_vault() == vault_env

    # 2. Without AIWIKI_VAULT, upward .aiwiki/ discovery finds vault_local
    monkeypatch.delenv("AIWIKI_VAULT", raising=False)
    assert cli_mod._default_vault() == vault_local.resolve()

    # 3. Outside any vault, falls back to wiki_out
    outside = tmp_path / "plain_dir"
    outside.mkdir()
    monkeypatch.chdir(outside)
    assert cli_mod._default_vault() == Path("wiki_out")


def test_init_auto_starts_daemon_and_respects_no_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = tmp_path / "v1"
    started: list[Path] = []

    def fake_ensure(root: Path) -> dict[str, Any]:
        started.append(root)
        return {"pid": 12345, "watcher_backend": "watchdog"}

    monkeypatch.setattr(cli_mod, "ensure_daemon", fake_ensure)

    # Default init: scaffolds AND starts daemon, using AIWIKI_VAULT without -o
    monkeypatch.setenv("AIWIKI_VAULT", str(vault))
    res = runner.invoke(cli_mod.app, ["init", "--json"])
    assert res.exit_code == 0, res.stdout
    data = json.loads(res.stdout)
    assert Path(data["vault"]) == vault
    assert data["daemon"]["pid"] == 12345
    assert started == [vault]
    assert (vault / ".aiwiki" / "config.yaml").is_file()
    assert (vault / "docs" / "index.md").is_file()

    # --no-daemon skips ensure_daemon
    vault2 = tmp_path / "v2"
    res2 = runner.invoke(cli_mod.app, ["init", "-o", str(vault2), "--no-daemon"])
    assert res2.exit_code == 0
    assert len(started) == 1


def test_core_cli_exposes_only_core_primitives_without_import_export_or_parse_pdf() -> None:
    """Core CLI exposes pure primitives + video/media/daemon; import, export, and parse-pdf are removed."""
    help_res = runner.invoke(cli_mod.app, ["--help"])
    assert help_res.exit_code == 0, help_res.stdout
    for core_cmd in ("init", "search", "read", "links", "write", "sync", "fuse", "weave", "lint", "vault", "serve", "media", "daemon", "video"):
        assert core_cmd in help_res.stdout

    for removed in ("import", "export", "parse-pdf"):
        res = runner.invoke(cli_mod.app, [removed])
        assert res.exit_code != 0


def test_installed_aiwiki_console_script_help() -> None:
    res = subprocess.run(
        ["/Users/bytedance/miniconda3/bin/aiwiki", "--help"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode == 0
    assert "search" in res.stdout
    assert "write" in res.stdout
    assert "video" in res.stdout
    assert "parse-pdf" not in res.stdout


def test_mcp_resolve_vault_matches_cli_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aiwiki import mcp_server as mcp_mod

    vault_explicit = tmp_path / "explicit_vault"
    vault_env = tmp_path / "env_vault"
    vault_root_env = tmp_path / "root_env_vault"
    vault_local = tmp_path / "local_vault"
    nested = vault_local / "docs" / "notes"
    (vault_local / ".aiwiki").mkdir(parents=True)
    nested.mkdir(parents=True)

    # 1. Explicit vault_root wins over everything
    monkeypatch.setenv("AIWIKI_VAULT", str(vault_env))
    monkeypatch.setenv("AIWIKI_VAULT_ROOT", str(vault_root_env))
    monkeypatch.chdir(nested)
    assert mcp_mod._resolve_vault(str(vault_explicit)) == vault_explicit.resolve()

    # 2. AIWIKI_VAULT wins over AIWIKI_VAULT_ROOT and cwd discovery
    assert mcp_mod._resolve_vault(None) == vault_env.resolve()

    # 3. AIWIKI_VAULT_ROOT fallback
    monkeypatch.delenv("AIWIKI_VAULT", raising=False)
    assert mcp_mod._resolve_vault(None) == vault_root_env.resolve()

    # 4. Upward .aiwiki/ discovery
    monkeypatch.delenv("AIWIKI_VAULT_ROOT", raising=False)
    assert mcp_mod._resolve_vault(None) == vault_local.resolve()

    # 5. Outside any vault, falls back to ./wiki_out
    outside = tmp_path / "plain_dir"
    outside.mkdir()
    monkeypatch.chdir(outside)
    assert mcp_mod._resolve_vault(None) == (outside / "wiki_out").resolve()

