"""End-to-end tests for stateless AIWiki CLI (`catalog`, `search`, `outline`, `read`, `write`, `lint`) and Git `post-commit` hook."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from typer.testing import CliRunner

from aiwiki.cli import app

runner = CliRunner()


def test_cli_progressive_disclosure_catalog_and_lint(
    tmp_path: Path, offline_providers: None
) -> None:
    vault = tmp_path / "my_vault"

    # 1. init creates lean zone-free vault + SQLite DB + post-commit git hooks (NO docs/catalog.md clutter!)
    r_init = runner.invoke(app, ["init", "-o", str(vault), "--json"])
    assert r_init.exit_code == 0, r_init.output
    init_data = json.loads(r_init.output)
    assert init_data["hooks"]["installed"] is True
    assert "post-commit" in init_data["hooks"]["hooks"]
    assert not (vault / "docs" / "catalog.md").exists()
    assert not (vault / "docs" / "wiki").exists()

    # 2. media put deduplicates by SHA-256
    img_src = tmp_path / "diagram.png"
    img_src.write_bytes(b"\x89PNG\r\n\x1a\nfake-image-payload")
    r_media1 = runner.invoke(
        app, ["media", "put", str(img_src), "--bucket", "attn", "-o", str(vault), "--json"]
    )
    assert r_media1.exit_code == 0
    m1 = json.loads(r_media1.output)
    assert m1["deduplicated"] is False
    rel_att = m1["rel_path"]

    # 3. write free-form Markdown document (auto-indexes into SQLite without polluting docs/)
    doc_a_md = (
        "# DeepSeek MLA 解析\n\n"
        "## 核心原理\n\n"
        "### 低秩 KV 联合压缩\n"
        + ("通过将 Key 和 Value 联合投影到低维潜在向量 c_KV 显著降低推理缓存。" * 10)
        + f"\n\n![示意图](../{rel_att})\n\n"
        "### 解耦 RoPE 与矩阵吸收\n"
        + ("将旋转位置编码拆分为独立小头 k_R，从而在解码时将 W_UK 吸收到 W_Q 中。" * 10)
        + "\n"
    )
    r_write_a = runner.invoke(
        app,
        [
            "write",
            "papers/deepseek-mla.md",
            "--content",
            doc_a_md,
            "--frontmatter-json",
            '{"tags":["mla","kv-cache"]}',
            "-o",
            str(vault),
            "--json",
        ],
    )
    assert r_write_a.exit_code == 0, r_write_a.output
    wa = json.loads(r_write_a.output)
    assert wa["path"] == "papers/deepseek-mla.md"
    assert wa["indexed"] is True
    assert not (vault / "docs" / "catalog.md").exists()

    # 4. L1 catalog command (JSON, Markdown, and Rich table modes)
    r_cat_json = runner.invoke(app, ["catalog", "-o", str(vault), "--json"])
    assert r_cat_json.exit_code == 0
    cat_data = json.loads(r_cat_json.output)
    assert cat_data["total_docs"] == 1
    assert cat_data["documents"][0]["path"] == "papers/deepseek-mla.md"

    r_cat_md = runner.invoke(app, ["catalog", "--markdown", "-o", str(vault)])
    assert r_cat_md.exit_code == 0
    assert "papers/deepseek-mla.md" in r_cat_md.output

    # 5. L1 search -> L2 outline -> L3 section read
    r_search = runner.invoke(
        app, ["search", "MLA 矩阵吸收", "-o", str(vault), "--json"]
    )
    assert r_search.exit_code == 0
    assert json.loads(r_search.output)["results"][0]["path"] == "papers/deepseek-mla.md"

    r_outline = runner.invoke(
        app, ["outline", "papers/deepseek-mla.md", "-o", str(vault), "--json"]
    )
    assert r_outline.exit_code == 0
    assert 'section: "核心原理 > 解耦 RoPE 与矩阵吸收"' in json.loads(r_outline.output)["outline_markdown"]

    r_read = runner.invoke(
        app,
        [
            "read",
            "papers/deepseek-mla.md",
            "--section",
            "核心原理 > 解耦 RoPE 与矩阵吸收",
            "-o",
            str(vault),
            "--json",
        ],
    )
    assert r_read.exit_code == 0
    rd = json.loads(r_read.output)
    assert "W_UK 吸收到 W_Q" in rd["content"]
    assert "c_KV" not in rd["content"]

    # 6. lint detects broken relative link and --fix-links repairs it
    runner.invoke(
        app,
        [
            "write",
            "notes/my-note.md",
            "--content",
            "# 学习笔记\n\n参考了 [MLA 论文](./wrong-folder/deepseek-mla.md)。\n",
            "-o",
            str(vault),
        ],
    )
    assert json.loads(runner.invoke(app, ["lint", "-o", str(vault), "--json"]).output)["ok"] is False
    fix_res = json.loads(
        runner.invoke(app, ["lint", "--fix-links", "-o", str(vault), "--json"]).output
    )
    assert fix_res["summary"]["fixed_links"] == 1
    assert json.loads(runner.invoke(app, ["lint", "-o", str(vault), "--json"]).output)["ok"] is True


def test_git_post_commit_hook_auto_updates_sqlite_without_touching_docs(tmp_path: Path) -> None:
    vault = tmp_path / "git_vault"
    r_init = runner.invoke(app, ["init", "-o", str(vault)])
    assert r_init.exit_code == 0

    env = dict(os.environ)
    env["AIWIKI_LLM_PROVIDER"] = "echo"
    env["AIWIKI_EMBED_PROVIDER"] = "hash"
    env["AIWIKI_HOOK_STRICT"] = "1"
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    repo_root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")

    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=vault, env=env, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=vault, env=env, check=True)

    note_path = vault / "docs" / "triton" / "block-ptr.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(
        "---\ntitle: Triton Block Pointer\n---\n\n"
        "# Triton Block Pointer\n\n"
        "## 边界检查与步长\n\n"
        "### make_block_ptr 参数说明\n"
        + ("通过 shape、strides、offsets 与 block_shape 硬件感知计算访存地址。" * 10)
        + "\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "add", "."], cwd=vault, env=env, check=True)
    commit_proc = subprocess.run(
        ["git", "commit", "-m", "docs: add triton block pointer note"],
        cwd=vault,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert commit_proc.returncode == 0, commit_proc.stderr

    # Zero generated files in docs/, working tree 100% clean
    assert not (vault / "docs" / "catalog.md").exists()
    status_proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=vault,
        capture_output=True,
        text=True,
        check=True,
    )
    assert status_proc.stdout.strip() == ""

    # SQLite index was automatically populated by post-commit hook and is viewable via `aiwiki catalog`
    r_cat = runner.invoke(app, ["catalog", "-o", str(vault), "--json"])
    assert r_cat.exit_code == 0
    cat_json = json.loads(r_cat.output)
    assert cat_json["total_docs"] == 1
    assert cat_json["documents"][0]["path"] == "triton/block-ptr.md"
    assert cat_json["documents"][0]["title"] == "Triton Block Pointer"

    # Hooks status & uninstall CLI commands
    r_status = runner.invoke(app, ["hooks", "status", "-o", str(vault), "--json"])
    assert json.loads(r_status.output)["all_installed"] is True

    r_uninst = runner.invoke(app, ["hooks", "uninstall", "-o", str(vault), "--json"])
    assert set(json.loads(r_uninst.output)["removed"]) == {
        "post-commit",
        "post-merge",
        "post-checkout",
    }
