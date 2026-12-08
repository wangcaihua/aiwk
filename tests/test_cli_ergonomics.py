"""TDD tests for CLI ergonomics: AIWIKI_VAULT env default, auto-discovery, init auto-daemon, unified import & export ref."""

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


def test_unified_import_and_export_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = tmp_path / "v_imp"
    monkeypatch.setenv("AIWIKI_VAULT", str(vault))

    # --show-ref prints portable reference without calling daemon
    ref_res = runner.invoke(cli_mod.app, ["import", "-t", "pdf", "--show-ref", "--json"])
    assert ref_res.exit_code == 0, ref_res.stdout
    ref_data = json.loads(ref_res.stdout)
    assert ref_data["type"] == "pdf"
    assert "import-pdf.md" in ref_data["reference_path"]
    assert len(ref_data["content"]) > 20

    # export ref prints portable export reference
    exp_ref = runner.invoke(cli_mod.app, ["export", "ref", "feishu", "--json"])
    assert exp_ref.exit_code == 0, exp_ref.stdout
    assert "export-feishu.md" in json.loads(exp_ref.stdout)["reference_path"]

    # import -t pdf routes through /parse-pdf then /write
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_daemon_call(out, method, endpoint, payload=None, *, auto_start=True):
        calls.append((endpoint, payload or {}))
        if endpoint == "/parse-pdf":
            return {"pdf_path": "./attachments/p/a.pdf", "markdown": "# Paper\n", "images": []}
        if endpoint == "/write":
            return {"path": "sources/a.md"}
        return {}

    monkeypatch.setattr(cli_mod, "_daemon_call", fake_daemon_call)

    pdf_res = runner.invoke(cli_mod.app, ["import", "-t", "pdf", "https://arxiv.org/pdf/2205.14135.pdf", "--json"])
    assert pdf_res.exit_code == 0, pdf_res.stdout
    assert [c[0] for c in calls] == ["/parse-pdf", "/write"]
    assert calls[1][1]["zone"] == "sources"
    assert calls[1][1]["frontmatter"]["kind"] == "paper"

    # import -t md writes local markdown file
    md_file = tmp_path / "sample.md"
    md_file.write_text("# Sample Note\n\nBody.\n", encoding="utf-8")
    calls.clear()
    md_res = runner.invoke(cli_mod.app, ["import", "-t", "md", str(md_file), "--zone", "notes", "--json"])
    assert md_res.exit_code == 0, md_res.stdout
    assert calls[0][0] == "/write"
    assert calls[0][1]["zone"] == "notes"

    # import -t mem0 returns Agent-agnostic reference pointer without calling daemon
    calls.clear()
    mem_res = runner.invoke(cli_mod.app, ["import", "-t", "mem0", "--dry-run", "--json"])
    assert mem_res.exit_code == 0, mem_res.stdout
    assert calls == []
    assert "import-mem0.md" in json.loads(mem_res.stdout)["reference_path"]

    mem_show = runner.invoke(cli_mod.app, ["import", "-t", "mem0", "--show-ref", "--json"])
    assert mem_show.exit_code == 0, mem_show.stdout
    assert "import-mem0.md" in json.loads(mem_show.stdout)["reference_path"]
    assert len(json.loads(mem_show.stdout)["content"]) > 20

    # export feishu acts as Agent-agnostic reference entrypoint without calling daemon
    feishu_exp = runner.invoke(cli_mod.app, ["export", "feishu", "--file", "docs/a.md", "--json"])
    assert feishu_exp.exit_code == 0, feishu_exp.stdout
    assert calls == []
    assert "export-feishu.md" in json.loads(feishu_exp.stdout)["reference_path"]

    feishu_show = runner.invoke(cli_mod.app, ["export", "feishu", "--show-ref", "--json"])
    assert feishu_show.exit_code == 0, feishu_show.stdout
    assert len(json.loads(feishu_show.stdout)["content"]) > 20

    # import -t web returns Agent-agnostic reference pointer
    web_res = runner.invoke(cli_mod.app, ["import", "-t", "web", "https://example.com", "--json"])
    assert web_res.exit_code == 0, web_res.stdout
    assert "import-web.md" in json.loads(web_res.stdout)["reference_path"]


def test_installed_aiwiki_console_script_help() -> None:
    res = subprocess.run(
        ["/Users/bytedance/miniconda3/bin/aiwiki", "--help"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode == 0
    assert "import" in res.stdout
    assert "export" in res.stdout
    assert "search" in res.stdout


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

