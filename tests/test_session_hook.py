"""Tests for SessionStart dynamic knowledge radar and Antigravity / Claude Code hook installation."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from aiwiki.cli import app
from aiwiki.progressive import index_vault
from aiwiki.session_hook import (
    HOOK_KEY_NAME,
    install_agent_session_hook,
    uninstall_agent_session_hook,
)

runner = CliRunner()


def test_session_start_formats_and_dynamic_radar(
    temp_vault: Path, offline_providers: None
) -> None:
    docs_dir = temp_vault / "docs"
    (docs_dir / "papers").mkdir(parents=True, exist_ok=True)
    (docs_dir / "feishu").mkdir(parents=True, exist_ok=True)

    (docs_dir / "papers" / "mla.md").write_text(
        "---\ntitle: DeepSeek MLA 低秩压缩\ntags: [mla, kv-cache]\n---\n\n# DeepSeek MLA 低秩压缩\n\n正文。\n",
        encoding="utf-8",
    )
    (docs_dir / "feishu" / "triton.md").write_text(
        "---\ntitle: Triton Block Pointer 指南\ntags: [triton, gpu]\n---\n\n# Triton Block Pointer 指南\n\n正文。\n",
        encoding="utf-8",
    )
    index_vault(temp_vault)

    # 1. Antigravity strict protojson SessionStart contract
    r_agy = runner.invoke(
        app,
        ["session-start", "-o", str(temp_vault), "--format", "agy"],
        input='{"conversationId":"conv-1","hookEventName":"SessionStart"}',
    )
    assert r_agy.exit_code == 0, r_agy.output
    agy_obj = json.loads(r_agy.output)
    assert set(agy_obj.keys()) == {"injectSteps"}
    sys_msg = agy_obj["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "已索引文档: 2 篇" in sys_msg
    assert "papers/ (1)" in sys_msg
    assert "feishu/ (1)" in sys_msg
    assert "mla" in sys_msg and "triton" in sys_msg
    assert "《DeepSeek MLA 低秩压缩》" in sys_msg
    assert "aiwiki search" in sys_msg
    assert "aiwiki outline" in sys_msg
    assert "aiwiki read" in sys_msg
    assert str(temp_vault.resolve()) in sys_msg

    # 2. Claude Code SessionStart contract
    r_claude = runner.invoke(
        app, ["session-start", "-o", str(temp_vault), "--format", "claude"]
    )
    assert r_claude.exit_code == 0
    cl_obj = json.loads(r_claude.output)
    assert cl_obj["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert "DeepSeek MLA 低秩压缩" in cl_obj["hookSpecificOutput"]["additionalContext"]

    # 3. Plain Markdown mode (for AGENTS.md / GEMINI.md)
    r_plain = runner.invoke(
        app, ["session-start", "-o", str(temp_vault), "--format", "plain"]
    )
    assert r_plain.exit_code == 0
    assert r_plain.output.startswith("[AIWiki 本地个人知识库已挂载")


def test_install_and_uninstall_agent_hooks_preserves_existing_configs(
    temp_vault: Path, tmp_path: Path
) -> None:
    fake_home = tmp_path / "home"
    fake_ws = tmp_path / "workspace"

    # Pre-seed existing Antigravity hook to verify non-destructive merge
    agy_cfg = fake_home / ".gemini" / "config" / "hooks.json"
    agy_cfg.parent.mkdir(parents=True, exist_ok=True)
    agy_cfg.write_text(
        json.dumps({"my-linter": {"PostToolUse": []}}, indent=2),
        encoding="utf-8",
    )

    res_agy = install_agent_session_hook(
        temp_vault, target="agy-global", home_dir=fake_home, workspace_dir=fake_ws
    )
    assert res_agy["installed"] is True
    merged_agy = json.loads(agy_cfg.read_text(encoding="utf-8"))
    assert "my-linter" in merged_agy
    assert HOOK_KEY_NAME in merged_agy
    handler = merged_agy[HOOK_KEY_NAME]["SessionStart"][0]
    assert handler["type"] == "command"
    assert "session-start" in handler["command"]
    assert "--format agy" in handler["command"]

    un_agy = uninstall_agent_session_hook(
        target="agy-global", home_dir=fake_home, workspace_dir=fake_ws
    )
    assert un_agy["removed"] is True
    after_agy = json.loads(agy_cfg.read_text(encoding="utf-8"))
    assert "my-linter" in after_agy
    assert HOOK_KEY_NAME not in after_agy

    # Claude Code settings.json merge & idempotency
    claude_cfg = fake_home / ".claude" / "settings.json"
    claude_cfg.parent.mkdir(parents=True, exist_ok=True)
    claude_cfg.write_text(
        json.dumps(
            {
                "theme": "dark",
                "hooks": {
                    "SessionStart": [
                        {"hooks": [{"type": "command", "command": "echo other"}]}
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    install_agent_session_hook(
        temp_vault, target="claude-global", home_dir=fake_home, workspace_dir=fake_ws
    )
    # Re-run to verify idempotency (no duplicate entries)
    install_agent_session_hook(
        temp_vault, target="claude-global", home_dir=fake_home, workspace_dir=fake_ws
    )
    merged_cl = json.loads(claude_cfg.read_text(encoding="utf-8"))
    assert merged_cl["theme"] == "dark"
    assert len(merged_cl["hooks"]["SessionStart"]) == 2

    un_cl = uninstall_agent_session_hook(
        target="claude-global", home_dir=fake_home, workspace_dir=fake_ws
    )
    assert un_cl["removed"] is True
    after_cl = json.loads(claude_cfg.read_text(encoding="utf-8"))
    assert len(after_cl["hooks"]["SessionStart"]) == 1
