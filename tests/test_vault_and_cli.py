"""Comprehensive offline unit and CLI tests for aiwiki.vault.*, aiwiki.cli.*, and aiwiki.__main__."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
from typing import Any

import pytest
from typer.testing import CliRunner

from aiwiki.cli import app
from aiwiki.cli.common import default_vault, fail_cli
from aiwiki.errors import (
    AmbiguousSectionError,
    EmbeddingMismatchError,
    InvalidDocPathError,
    VaultNotInitializedError,
)
from aiwiki.fs_utils import git_stdout, run_git
from aiwiki.vault import (
    MANAGED_HOOKS,
    build_session_start_context,
    format_session_start_payload,
    hooks_status,
    install_agent_session_hook,
    install_hooks,
    put_media,
    resolve_aiwiki_cli_prefix,
    run_lint,
    scaffold,
    uninstall_agent_session_hook,
    uninstall_hooks,
    write_markdown,
)
from aiwiki.vault.linter import find_illegal_table_images

runner = CliRunner()


# ---------------------------------------------------------------------------
# 1. scaffold.py
# ---------------------------------------------------------------------------


def test_scaffold_repairs_corrupt_obsidian_and_partial_gitignore(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    obsidian_dir = vault / "docs" / ".obsidian"
    obsidian_dir.mkdir(parents=True)

    # Pre-seed corrupt JSONs & non-list enabledCssSnippets & partial .gitignore without trailing newline
    (obsidian_dir / "appearance.json").write_text("{broken json", encoding="utf-8")
    (obsidian_dir / "graph.json").write_text("{broken graph", encoding="utf-8")
    (vault / ".gitignore").write_text(".DS_Store", encoding="utf-8")

    out = scaffold(vault)
    assert out == vault.resolve()
    assert (vault / ".git").exists()
    assert (vault / ".aiwiki" / "index.db").is_file()
    assert (obsidian_dir / "snippets" / "image-layout.css").is_file()

    appearance = json.loads((obsidian_dir / "appearance.json").read_text(encoding="utf-8"))
    assert appearance["enabledCssSnippets"] == ["image-layout"]
    graph = json.loads((obsidian_dir / "graph.json").read_text(encoding="utf-8"))
    assert graph["showAttachments"] is False

    gitignore = (vault / ".gitignore").read_text(encoding="utf-8")
    expected_gitignore = (
        ".DS_Store\n.aiwiki/.env\n.aiwiki/index.db*\n.aiwiki/index.lock\n.aiwiki/locks/\n.aiwiki/tmp/\n"
    )
    assert gitignore == expected_gitignore

    # Non-list enabledCssSnippets + custom theme + custom graph setting preserved on re-scaffold
    (obsidian_dir / "appearance.json").write_text(
        json.dumps({"enabledCssSnippets": "not-a-list", "theme": "obsidian"}),
        encoding="utf-8",
    )
    (obsidian_dir / "graph.json").write_text(
        json.dumps({"showAttachments": True}),
        encoding="utf-8",
    )
    scaffold(vault)
    appearance2 = json.loads((obsidian_dir / "appearance.json").read_text(encoding="utf-8"))
    assert appearance2["enabledCssSnippets"] == ["image-layout"]
    assert appearance2["theme"] == "obsidian"
    graph2 = json.loads((obsidian_dir / "graph.json").read_text(encoding="utf-8"))
    assert graph2["showAttachments"] is True

    # Idempotent third scaffold when snippet is already enabled and gitignore already complete
    scaffold(vault)
    assert (vault / ".gitignore").read_text(encoding="utf-8") == (
        ".DS_Store\n.aiwiki/.env\n.aiwiki/index.db*\n.aiwiki/index.lock\n.aiwiki/locks/\n.aiwiki/tmp/\n"
    )


def test_scaffold_when_css_src_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    scaffold_mod = importlib.import_module("aiwiki.vault.scaffold")
    monkeypatch.setattr(scaffold_mod, "IMAGE_LAYOUT_CSS_SRC", "nonexistent_css_file.css")
    vault = tmp_path / "vault_no_css"
    scaffold(vault)
    assert not (vault / "docs" / ".obsidian" / "snippets" / "image-layout.css").exists()
    assert (vault / "docs" / ".obsidian" / "appearance.json").is_file()


# ---------------------------------------------------------------------------
# 2. media.py
# ---------------------------------------------------------------------------


def test_put_media_local_missing_url_and_dedup(
    temp_vault: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_img = tmp_path / "diagram.png"
    payload = b"\x89PNG\r\n\x1a\nfake-png-content"
    local_img.write_bytes(payload)

    res1 = put_media(temp_vault, str(local_img), "papers/test!")
    assert res1["deduplicated"] is False
    assert res1["bucket"] == "papers-test"
    assert res1["rel_path"].startswith("attachments/papers-test/diagram-")
    assert Path(res1["abs_path"]).is_file()

    # Duplicate content via another filename deduplicates
    local_copy = tmp_path / "copy.png"
    local_copy.write_bytes(payload)
    res2 = put_media(temp_vault, str(local_copy), "papers/test!")
    assert res2["deduplicated"] is True
    assert res2["abs_path"] == res1["abs_path"]

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Media source not found"):
        put_media(temp_vault, str(tmp_path / "does_not_exist.png"), "assets")

    # Mocked HTTP URL download
    monkeypatch.setattr(
        "aiwiki.vault.media.download_url_bytes",
        lambda url: (b"remote-pdf-bytes", "spec.pdf"),
    )
    res_url = put_media(temp_vault, "https://example.com/files/spec.pdf", "web")
    assert res_url["deduplicated"] is False
    assert res_url["rel_path"].startswith("attachments/web/spec-")
    assert res_url["source"] == "https://example.com/files/spec.pdf"


# ---------------------------------------------------------------------------
# 3. writer.py
# ---------------------------------------------------------------------------


def test_writer_paths_validation_and_table_image_guard(
    temp_vault: Path, offline_providers: None
) -> None:
    # Invalid paths and reserved directories
    for bad_path in ("", "../escape.md", "attachments/secret.md", ".obsidian/app.md"):
        with pytest.raises(InvalidDocPathError):
            write_markdown(temp_vault, bad_path, "# Bad", auto_index=False)

    with pytest.raises(InvalidDocPathError):
        write_markdown(temp_vault, "note.md", "# Bad", directory="../outside", auto_index=False)

    # Illegal table |width and <img> outside code fence
    with pytest.raises(ValueError, match="Markdown table image convention violation"):
        write_markdown(
            temp_vault,
            "bad-table.md",
            "| Col |\n| --- |\n| ![pic|200](attachments/a.png) |",
            auto_index=False,
        )

    with pytest.raises(ValueError, match="Markdown table image convention violation"):
        write_markdown(
            temp_vault,
            "bad-table-img.md",
            '| Col |\n| --- |\n| <img src="a.png" width="100"/> |',
            auto_index=False,
        )

    # Same syntax inside fenced code block is allowed
    ok_res = write_markdown(
        temp_vault,
        "code-example",
        "```markdown\n| ![pic|200](attachments/a.png) | <img src=\"a.png\"/> |\n```\n",
        directory="notes",
        auto_index=False,
    )
    assert ok_res["path"] == "notes/code-example.md"
    assert ok_res["indexed"] is False
    assert ok_res["frontmatter"]["title"] == "code-example"

    # Directory already prefixed on path should not double-prefix
    prefixed = write_markdown(
        temp_vault,
        "notes/prefixed-doc",
        "# Heading Title\n\nBody.",
        directory="notes",
        auto_index=False,
    )
    assert prefixed["path"] == "notes/prefixed-doc.md"
    assert prefixed["frontmatter"]["title"] == "Heading Title"


def test_writer_patch_h2_preamble_and_code_fence_headings(
    temp_vault: Path, offline_providers: None
) -> None:
    # Patch on non-existent file creates it cleanly
    res_new = write_markdown(
        temp_vault,
        "topics/patchable.md",
        "# Patchable\n\nIntro\n\n## Alpha\n\nAlpha v1\n\n## Beta\n\nBeta v1\n",
        frontmatter={"tags": ["init"]},
        patch=True,
        auto_index=True,
    )
    assert res_new["indexed"] is True
    assert res_new["patched"] is True

    # Patch replacing Alpha, appending Gamma, and ignoring '## Fake' inside code fence
    patch_body = (
        "## Alpha\n\n"
        "Alpha v2\n\n"
        "```python\n"
        "# comment\n"
        "## FakeHeadingInsideFence\n"
        "```\n\n"
        "## Gamma\n\n"
        "Gamma v1\n"
    )
    res_p1 = write_markdown(
        temp_vault,
        "topics/patchable.md",
        patch_body,
        frontmatter={"aliases": ["P"]},
        patch=True,
        auto_index=False,
    )
    text1 = Path(res_p1["abs_path"]).read_text(encoding="utf-8")
    assert "Alpha v2" in text1
    assert "Alpha v1" not in text1
    assert "Beta v1" in text1
    assert "Gamma v1" in text1
    assert "## FakeHeadingInsideFence" in text1
    assert "tags:\n- init" in text1 or "tags:" in text1
    assert "aliases:" in text1

    # Preamble-only patch (no H2 in patch_body) appends to existing body
    res_p2 = write_markdown(
        temp_vault,
        "topics/patchable.md",
        "Trailing addendum without H2.",
        patch=True,
        auto_index=False,
    )
    text2 = Path(res_p2["abs_path"]).read_text(encoding="utf-8")
    assert "Trailing addendum without H2." in text2

    # Existing doc with no H2 patched with H2 sections
    write_markdown(temp_vault, "topics/no-h2.md", "Just preamble.", auto_index=False)
    res_p3 = write_markdown(
        temp_vault,
        "topics/no-h2.md",
        "## NewSec\n\nAdded section.",
        patch=True,
        auto_index=False,
    )
    text3 = Path(res_p3["abs_path"]).read_text(encoding="utf-8")
    assert "Just preamble." in text3
    assert "## NewSec" in text3

    # Existing doc with NO preamble (starts directly with H2) and NO H1 heading
    write_markdown(temp_vault, "topics/no-preamble.md", "## First\n\nBody1\n", auto_index=False)
    res_p4 = write_markdown(
        temp_vault,
        "topics/no-preamble.md",
        "## First\n\nBody2\n",
        patch=True,
        auto_index=False,
    )
    assert res_p4["frontmatter"]["title"] == "no-preamble"
    assert "Body2" in Path(res_p4["abs_path"]).read_text(encoding="utf-8")


def test_writer_auto_index_warnings(
    temp_vault: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aiwiki.indexing as idx_pkg

    monkeypatch.setattr(
        idx_pkg,
        "index_vault",
        lambda *a, **kw: {"failed": [{"path": "x.md", "error": "provider down"}]},
    )
    res1 = write_markdown(temp_vault, "warn1.md", "# Warn 1\n\nText.", auto_index=True)
    assert res1["indexed"] is False
    assert res1["index_warning"] == "provider down"

    monkeypatch.setattr(idx_pkg, "index_vault", lambda *a, **kw: {"failed": ["raw-err"]})
    res2 = write_markdown(temp_vault, "warn2.md", "# Warn 2\n\nText.", auto_index=True)
    assert res2["index_warning"] == "raw-err"

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("index exploded")

    monkeypatch.setattr(idx_pkg, "index_vault", _boom)
    res3 = write_markdown(temp_vault, "warn3.md", "# Warn 3\n\nText.", auto_index=True)
    assert res3["indexed"] is False
    assert "index exploded" in res3["index_warning"]


# ---------------------------------------------------------------------------
# 4. linter.py
# ---------------------------------------------------------------------------


def test_find_illegal_table_images() -> None:
    md = (
        "Not a table ![x|100](a.png)\n"
        "| Col1 | Col2 |\n"
        "| --- | --- |\n"
        "| ![bad|120](a.png) | <img src='b.png'> |\n"
        "```markdown\n"
        "| ![ignored|120](a.png) | <img src='ignored.png'> |\n"
        "```\n"
    )
    issues = find_illegal_table_images(md)
    assert len(issues) == 2
    assert issues[0][0] == 4
    assert "Illegal Obsidian |width" in issues[0][1]
    assert "Illegal inline <img>" in issues[1][1]


def test_linter_checks_and_fix_links_preserves_code(temp_vault: Path) -> None:
    # Create target documents
    write_markdown(
        temp_vault,
        "papers/flash-attention.md",
        "---\ntitle: Flash Attention\naliases:\n  - FlashAttn\n---\n\n# Flash Attention\n\nContent.\n",
        auto_index=False,
    )
    write_markdown(
        temp_vault,
        "notes/ambig-one.md",
        "---\ntitle: Shared Title\n---\n\n# Shared Title\n",
        auto_index=False,
    )
    write_markdown(
        temp_vault,
        "notes/ambig-two.md",
        "---\ntitle: Shared Title\n---\n\n# Shared Title\n",
        auto_index=False,
    )
    # Doc with no frontmatter title (triggers _first_h1) + doc with punctuation-only title/alias
    (temp_vault / "docs" / "notes" / "h1-only.md").parent.mkdir(parents=True, exist_ok=True)
    (temp_vault / "docs" / "notes" / "h1-only.md").write_text(
        "# H1 Fallback Title\n\nBody.\n", encoding="utf-8"
    )
    (temp_vault / "docs" / "notes" / "punct-only.md").write_text(
        "---\ntitle: '---'\naliases:\n  - '...'\n---\n\nBody without H1.\n", encoding="utf-8"
    )
    (temp_vault / "docs" / "notes" / "noop-fix.md").write_text(
        "---\ntitle: Noop\n---\n\n[TitleLink](wrong/dir/h1-only.md \"kept\")\n",
        encoding="utf-8",
    )
    att_file = temp_vault / "docs" / "attachments" / "fig.png"
    att_file.write_bytes(b"pngdata")

    # Document with valid links, invalid frontmatter, table img, missing attachment,
    # broken md links (resolvable & unresolvable), wikilinks, and code blocks/inline spans
    bad_doc = temp_vault / "docs" / "notes" / "review.md"
    bad_doc.parent.mkdir(parents=True, exist_ok=True)
    bad_doc.write_text(
        "---\n"
        "title: Review\n"
        "aliases: 123\n"
        "tags:\n"
        "  bad: dict\n"
        "---\n\n"
        "# Review\n\n"
        "Valid md link: [FA](../papers/flash-attention.md#sec)\n"
        "Valid external: [Site](https://example.com) and [Anchor](#top) and [Q](?q=1)\n"
        "Valid attachment: ![fig](../attachments/fig.png)\n"
        "Missing attachment: ![missing](../attachments/nope.png)\n"
        "Broken resolvable by stem: [FA](wrong/dir/flash-attention.md#impl)\n"
        "Broken resolvable by alias: [FA2](FlashAttn.md)\n"
        "Ambiguous unfixable: [Amb](Shared-Title.md)\n"
        "Completely broken: [Gone](no-such-doc.md)\n"
        "Valid wikilinks: [[flash-attention]] and [[FlashAttn#sec|FA]] and [[   ]] and [[]]\n"
        "Broken wikilink: [[TotallyMissingWiki]]\n"
        "Inline code preserved: `[FA](wrong/dir/flash-attention.md#impl)` and `` `[[TotallyMissingWiki]]` [x](FlashAttn.md) ``\n\n"
        "```markdown\n"
        "[FA](wrong/dir/flash-attention.md#impl)\n"
        "[FA2](FlashAttn.md)\n"
        "```\n\n"
        "| A | B |\n| --- | --- |\n| ![x|100](../attachments/fig.png) | ok |\n",
        encoding="utf-8",
    )

    res1 = run_lint(temp_vault, fix_links=False)
    assert res1["ok"] is False
    codes = {i["code"] for i in res1["issues"]}
    assert codes == {"invalid_frontmatter", "illegal_table_image", "missing_attachment", "broken_link"}
    assert res1["summary"]["missing_attachments"] == 1
    assert res1["summary"]["broken_links"] == 6  # 5 broken md + 1 broken wiki

    # Run with fix_links=True: fixes the 2 unambiguously resolvable md links only in prose
    res2 = run_lint(temp_vault, fix_links=True)
    assert res2["summary"]["fixed_links"] == 3
    fixed_targets = {f["old_target"]: f["new_target"] for f in res2["fixed"]}
    assert fixed_targets["wrong/dir/flash-attention.md#impl"] == "../papers/flash-attention.md#impl"
    assert fixed_targets["FlashAttn.md"] == "../papers/flash-attention.md"

    rewritten = bad_doc.read_text(encoding="utf-8")
    # Prose updated
    assert "Broken resolvable by stem: [FA](../papers/flash-attention.md#impl)" in rewritten
    assert "Broken resolvable by alias: [FA2](../papers/flash-attention.md)" in rewritten
    # Inline code spans & fenced code block untouched
    assert "`[FA](wrong/dir/flash-attention.md#impl)`" in rewritten
    assert "`` `[[TotallyMissingWiki]]` [x](FlashAttn.md) ``" in rewritten
    assert "```markdown\n[FA](wrong/dir/flash-attention.md#impl)\n[FA2](FlashAttn.md)\n```" in rewritten


# ---------------------------------------------------------------------------
# 5. git_hooks.py
# ---------------------------------------------------------------------------


def test_git_hooks_non_git_and_outside_git_top(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    non_git = tmp_path / "plain_dir"
    (non_git / "docs").mkdir(parents=True)

    inst = install_hooks(non_git)
    assert inst["installed"] is False
    assert inst["reason"] == "not_a_git_repo"

    uninst = uninstall_hooks(non_git)
    assert uninst["removed"] == []
    assert uninst["reason"] == "not_a_git_repo"

    st = hooks_status(non_git)
    assert st["is_git_repo"] is False
    assert st["hooks"] == {h: False for h in MANAGED_HOOKS}

    # Test _resolve_git_context when git_top does not contain vault/docs (ValueError)
    import aiwiki.vault.git_hooks as gh

    monkeypatch.setattr(gh, "git_stdout", lambda _p, args: "/some/other/repo" if "--show-toplevel" in args else "/tmp/abs/.git")
    assert gh._resolve_git_context(non_git) is None


def test_git_hooks_install_upsert_status_and_uninstall(
    temp_vault: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_dir_str = git_stdout(temp_vault, ["rev-parse", "--git-common-dir"])
    assert git_dir_str is not None
    hooks_dir = (temp_vault / git_dir_str / "hooks").resolve()
    hooks_dir.mkdir(parents=True, exist_ok=True)

    # Pre-seed various existing hooks:
    # 1. post-commit with #!/bin/sh and custom command
    (hooks_dir / "post-commit").write_text("#!/bin/sh\necho custom-commit\n", encoding="utf-8")
    # 2. post-merge without shebang
    (hooks_dir / "post-merge").write_text("echo custom-merge\n", encoding="utf-8")
    # 3. post-checkout with only shebang
    (hooks_dir / "post-checkout").write_text("#!/bin/sh\n", encoding="utf-8")
    # 4. legacy pre-commit with marker block for this vault
    import aiwiki.vault.git_hooks as gh
    ctx = gh._resolve_git_context(temp_vault)
    assert ctx is not None
    start_m, end_m = gh._markers(ctx["marker_id"])
    (hooks_dir / "pre-commit").write_text(f"#!/bin/sh\n{start_m}\necho legacy\n{end_m}\n", encoding="utf-8")

    res = install_hooks(temp_vault)
    assert res["installed"] is True
    assert set(res["hooks"]) == set(MANAGED_HOOKS)
    assert not (hooks_dir / "pre-commit").exists()

    post_commit = (hooks_dir / "post-commit").read_text(encoding="utf-8")
    assert "echo custom-commit" in post_commit
    assert start_m in post_commit

    post_merge = (hooks_dir / "post-merge").read_text(encoding="utf-8")
    assert post_merge.startswith("#!/bin/sh\n")
    assert "echo custom-merge" in post_merge

    # Idempotent re-install does not duplicate markers
    install_hooks(temp_vault)
    assert (hooks_dir / "post-commit").read_text(encoding="utf-8").count(start_m) == 1

    # Status check: all installed
    st1 = hooks_status(temp_vault)
    assert st1["is_git_repo"] is True
    assert st1["all_installed"] is True

    # Make post-merge non-executable -> status reports False
    pm_path = hooks_dir / "post-merge"
    pm_path.chmod(pm_path.stat().st_mode & ~(stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH))
    st2 = hooks_status(temp_vault)
    assert st2["hooks"]["post-merge"] is False
    assert st2["all_installed"] is False

    # Uninstall: simulate OSError on unlink for post-checkout fallback
    orig_unlink = Path.unlink
    pc_path = hooks_dir / "post-checkout"

    def flaky_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == pc_path:
            raise OSError("cannot unlink")
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    uninst = uninstall_hooks(temp_vault)
    assert set(uninst["removed"]) == set(MANAGED_HOOKS)
    # post-commit still has custom-commit without marker
    assert "echo custom-commit" in (hooks_dir / "post-commit").read_text(encoding="utf-8")
    assert start_m not in (hooks_dir / "post-commit").read_text(encoding="utf-8")
    # post-checkout hit OSError fallback -> wrote #!/bin/sh\n
    assert pc_path.read_text(encoding="utf-8") == "#!/bin/sh\n"

    monkeypatch.undo()
    # Second uninstall removes nothing, and status reports False for missing hooks
    (hooks_dir / "post-checkout").unlink()
    assert uninstall_hooks(temp_vault)["removed"] == []
    st3 = hooks_status(temp_vault)
    assert st3["all_installed"] is False


# ---------------------------------------------------------------------------
# 6. session_hook.py
# ---------------------------------------------------------------------------


def test_session_hook_context_and_payload_formats(
    tmp_path: Path, temp_vault: Path, offline_providers: None
) -> None:
    # Uninitialized vault
    uninit = tmp_path / "uninit"
    uninit.mkdir()
    ctx_uninit = build_session_start_context(uninit)
    assert "已索引文档: 0 篇" in ctx_uninit
    assert "当前摘要索引为空" in ctx_uninit
    assert "init -o " in ctx_uninit and " --json" in ctx_uninit

    # Empty initialized vault
    ctx_empty = build_session_start_context(temp_vault)
    assert "当前摘要索引为空" in ctx_empty
    assert "index -o " in ctx_empty and " --json" in ctx_empty

    # Single doc with no tags and empty title
    write_markdown(
        temp_vault,
        "no-tags.md",
        "---\ntitle: ''\n---\n\nBody only.\n",
        auto_index=True,
    )
    ctx_notags = build_session_start_context(temp_vault)
    assert "已索引文档: 1 篇" in ctx_notags
    assert "覆盖主题标签" not in ctx_notags

    # >12 docs across root and subdirs, with list tags and string tags
    write_markdown(
        temp_vault,
        "root-note.md",
        "---\ntitle: Root Note\ntags: alpha, beta\n---\n\n# Root Note\n\nBody.\n",
        auto_index=False,
    )
    for idx in range(13):
        write_markdown(
            temp_vault,
            f"papers/p-{idx:02d}.md",
            f"---\ntitle: Paper {idx:02d}\ntags:\n  - tag-{idx % 3}\n---\n\n# Paper {idx:02d}\n\nBody.\n",
            auto_index=False,
        )
    from aiwiki.indexing import index_vault

    index_vault(temp_vault)
    ctx_many = build_session_start_context(temp_vault)
    assert "已索引文档: 15 篇" in ctx_many
    assert "(root) (2)" in ctx_many
    assert "papers/ (13)" in ctx_many
    assert "覆盖主题标签:" in ctx_many
    assert "等共 15 篇" in ctx_many
    for snippet in (
        'search "<关键词或问题>" -o ',
        "catalog -o ",
        "outline <文档相对路径> -o ",
        'read <文档相对路径> --section "<H2 > H3>" -o ',
        "write <相对路径> -o ",
    ):
        assert snippet in ctx_many
        assert re.search(re.escape(snippet) + r"[^\n`]*--json`", ctx_many)
    assert "申请审批" in ctx_many

    # Corrupt DB resilience
    (temp_vault / ".aiwiki" / "index.db").write_bytes(b"not-a-sqlite-db")
    ctx_corrupt = build_session_start_context(temp_vault)
    assert "已索引文档: 0 篇" in ctx_corrupt

    # Payload formatting
    agy = json.loads(format_session_start_payload("hello", "agy"))
    assert agy["injectSteps"][0]["systemMessage"]["systemMessage"] == "hello"

    claude = json.loads(format_session_start_payload("claude-ctx", "claude"))
    assert claude["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert claude["hookSpecificOutput"]["additionalContext"] == "claude-ctx"

    assert format_session_start_payload("plain-ctx", "plain") == "plain-ctx"

    with pytest.raises(ValueError, match="Unsupported format"):
        format_session_start_payload("x", "invalid-fmt")


def test_install_and_uninstall_agent_session_hooks(
    temp_vault: Path, tmp_path: Path
) -> None:
    home_dir = tmp_path / "home"
    ws_dir = tmp_path / "ws"
    home_dir.mkdir()
    ws_dir.mkdir()

    # Invalid target
    with pytest.raises(ValueError, match="Invalid target"):
        install_agent_session_hook(temp_vault, target="bad-target")
    with pytest.raises(ValueError, match="Invalid target"):
        uninstall_agent_session_hook(target="bad-target")

    # Uninstall when file missing
    res_missing = uninstall_agent_session_hook(
        target="agy-workspace", workspace_dir=ws_dir, home_dir=home_dir
    )
    assert res_missing["removed"] is False

    # Install agy-global with existing empty file (prev_raw == "")
    agy_global_cfg = home_dir / ".gemini" / "config" / "hooks.json"
    agy_global_cfg.parent.mkdir(parents=True)
    agy_global_cfg.write_text("   ", encoding="utf-8")
    res_ag = install_agent_session_hook(
        temp_vault, target="agy-global", workspace_dir=ws_dir, home_dir=home_dir
    )
    assert res_ag["installed"] is True
    assert agy_global_cfg.with_suffix(".json.bak").is_file()
    assert "aiwiki-session-start" in json.loads(agy_global_cfg.read_text(encoding="utf-8"))

    # agy-workspace install & uninstall
    install_agent_session_hook(
        temp_vault, target="agy-workspace", workspace_dir=ws_dir, home_dir=home_dir
    )
    assert uninstall_agent_session_hook(
        target="agy-workspace", workspace_dir=ws_dir, home_dir=home_dir
    )["removed"] is True
    assert uninstall_agent_session_hook(
        target="agy-workspace", workspace_dir=ws_dir, home_dir=home_dir
    )["removed"] is False

    # claude-global with existing unrelated hook -> preserves unrelated hook
    claude_cfg = home_dir / ".claude" / "settings.json"
    claude_cfg.parent.mkdir(parents=True)
    claude_cfg.write_text(
        json.dumps({"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "echo other"}]}]}}),
        encoding="utf-8",
    )
    install_agent_session_hook(
        temp_vault, target="claude-global", workspace_dir=ws_dir, home_dir=home_dir
    )
    # Re-install idempotent
    install_agent_session_hook(
        temp_vault, target="claude-global", workspace_dir=ws_dir, home_dir=home_dir
    )
    c_data = json.loads(claude_cfg.read_text(encoding="utf-8"))
    assert len(c_data["hooks"]["SessionStart"]) == 2

    # Uninstall removes only AIWiki entry, leaving 'echo other'
    assert uninstall_agent_session_hook(
        target="claude-global", workspace_dir=ws_dir, home_dir=home_dir
    )["removed"] is True
    c_after = json.loads(claude_cfg.read_text(encoding="utf-8"))
    assert len(c_after["hooks"]["SessionStart"]) == 1
    assert "echo other" in json.dumps(c_after)

    # Uninstall again when AIWiki entry is gone -> False
    assert uninstall_agent_session_hook(
        target="claude-global", workspace_dir=ws_dir, home_dir=home_dir
    )["removed"] is False

    # claude-workspace with only AIWiki entry -> pops SessionStart key on uninstall
    install_agent_session_hook(
        temp_vault, target="claude-workspace", workspace_dir=ws_dir, home_dir=home_dir
    )
    assert uninstall_agent_session_hook(
        target="claude-workspace", workspace_dir=ws_dir, home_dir=home_dir
    )["removed"] is True
    cw_data = json.loads((ws_dir / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert "SessionStart" not in cw_data["hooks"]

    # Uninstall when SessionStart is not a list -> False
    (ws_dir / ".claude" / "settings.json").write_text(json.dumps({"hooks": {}}), encoding="utf-8")
    assert uninstall_agent_session_hook(
        target="claude-workspace", workspace_dir=ws_dir, home_dir=home_dir
    )["removed"] is False

    # Uninstall when file is empty/whitespace
    (ws_dir / ".claude" / "settings.json").write_text("   ", encoding="utf-8")
    assert uninstall_agent_session_hook(
        target="claude-workspace", workspace_dir=ws_dir, home_dir=home_dir
    )["removed"] is False

    # Corrupt JSON & non-dict JSON raise ValueError
    agy_global_cfg.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to load JSON"):
        install_agent_session_hook(temp_vault, target="agy-global", home_dir=home_dir)

    agy_global_cfg.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected JSON object"):
        install_agent_session_hook(temp_vault, target="agy-global", home_dir=home_dir)


# ---------------------------------------------------------------------------
# 7. CLI common, read_cmds, write_cmds, hook_cmds, __main__
# ---------------------------------------------------------------------------


def test_cli_common_default_vault_and_fail_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIWIKI_VAULT", str(tmp_path / "env_vault"))
    assert default_vault() == (tmp_path / "env_vault")

    monkeypatch.delenv("AIWIKI_VAULT", raising=False)
    monkeypatch.setenv("AIWIKI_VAULT_ROOT", str(tmp_path / "root_vault"))
    assert default_vault() == (tmp_path / "root_vault")

    monkeypatch.delenv("AIWIKI_VAULT_ROOT", raising=False)
    v_up = tmp_path / "upward"
    (v_up / ".aiwiki").mkdir(parents=True)
    sub = v_up / "docs" / "sub"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    assert default_vault() == v_up.resolve()

    plain = tmp_path / "plain_cwd"
    plain.mkdir()
    monkeypatch.chdir(plain)
    assert default_vault() == Path("wiki_out")

    import typer

    with pytest.raises(typer.Exit) as exc_info:
        fail_cli(RuntimeError("boom"), json_out=True, extra={"hint": "x"}, exit_code=2)
    assert exc_info.value.exit_code == 2

    with pytest.raises(typer.Exit) as exc_info2:
        fail_cli(RuntimeError("boom_plain"), json_out=False, exit_code=1)
    assert exc_info2.value.exit_code == 1


def test_cli_init_write_index_read_search_catalog_lint_media(
    tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1 = tmp_path / "cli_v1"
    v2 = tmp_path / "cli_v2"
    uninit = tmp_path / "uninit_v"
    uninit.mkdir()

    # init: normal, --no-hooks, --json
    r_init = runner.invoke(app, ["init", "-o", str(v1)])
    assert r_init.exit_code == 0
    assert "已初始化" in r_init.output and "Vault" in r_init.output

    r_init2 = runner.invoke(app, ["init", "-o", str(v2), "--no-hooks", "--json"])
    assert r_init2.exit_code == 0
    assert json.loads(r_init2.output)["hooks"] is None

    # Uninitialized errors for index, catalog, search
    assert runner.invoke(app, ["index", "-o", str(uninit)]).exit_code == 1
    assert json.loads(runner.invoke(app, ["index", "-o", str(uninit), "--json"]).output)["ok"] is False
    assert runner.invoke(app, ["catalog", "-o", str(uninit)]).exit_code == 1
    assert runner.invoke(app, ["search", "-o", str(uninit), "q"]).exit_code == 1

    # Empty catalog & empty search
    r_cat_empty = runner.invoke(app, ["catalog", "-o", str(v1)])
    assert r_cat_empty.exit_code == 0
    assert "摘要库为空" in r_cat_empty.output

    r_srch_empty = runner.invoke(app, ["search", "-o", str(v1), "attention"])
    assert r_srch_empty.exit_code == 0
    assert "当前索引为空" in r_srch_empty.output

    # write: missing path error, missing --file error, bad --frontmatter-json
    assert runner.invoke(app, ["write", "-o", str(v1)]).exit_code != 0
    assert runner.invoke(app, ["write", "-o", str(v1), "a.md", "--file", str(tmp_path / "no.md")]).exit_code != 0
    assert runner.invoke(
        app, ["write", "-o", str(v1), "a.md", "--content", "x", "--frontmatter-json", "{bad"]
    ).exit_code != 0
    assert runner.invoke(
        app, ["write", "-o", str(v1), "a.md", "--content", "x", "--frontmatter-json", "[1]"]
    ).exit_code != 0

    # write via --file, --content, stdin, --patch, --no-index, --json
    src_md = tmp_path / "src.md"
    src_md.write_text("# Flash Attention\n\n## Overview\n\nTiled SRAM attention.\n\n## Method\n\nOnline softmax.\n", encoding="utf-8")
    r_w1 = runner.invoke(
        app,
        [
            "write", "-o", str(v1), "papers/flash.md",
            "--file", str(src_md),
            "--title", "Flash Attention Title",
            "--frontmatter-json", '{"tags": ["cuda", "attention"]}',
        ],
    )
    assert r_w1.exit_code == 0
    assert "已写入" in r_w1.output

    # write via stdin + --slug + --dir + --no-index + --json
    r_w2 = runner.invoke(
        app,
        ["write", "-o", str(v1), "--slug", "dup-sec", "--dir", "notes", "--no-index", "--json"],
        input="# DupSec\n\n## Alpha\n\n### Same\n\nFirst.\n\n## Beta\n\n### Same\n\nSecond.\n",
    )
    assert r_w2.exit_code == 0
    assert json.loads(r_w2.output)["path"] == "notes/dup-sec.md"

    # write reserved path error (normal & json)
    assert runner.invoke(app, ["write", "-o", str(v1), "attachments/bad.md", "--content", "x"]).exit_code == 1
    r_w_err = runner.invoke(app, ["write", "-o", str(v1), "attachments/bad.md", "--content", "x", "--json"])
    assert r_w_err.exit_code == 1
    assert json.loads(r_w_err.output)["ok"] is False

    # write with index_warning printed in normal mode
    import aiwiki.cli.write_cmds as write_cmds

    with monkeypatch.context() as mp:
        mp.setattr(
            write_cmds,
            "write_markdown",
            lambda *a, **kw: {
                "path": "notes/warn.md",
                "sha256": "abcdef1234567890",
                "indexed": False,
                "index_warning": "warn msg",
            },
        )
        r_w_warn = runner.invoke(app, ["write", "-o", str(v1), "notes/warn.md", "--content", "hi"])
        assert r_w_warn.exit_code == 0
        assert "warn msg" in r_w_warn.output

    # index: dry-run, normal, full, quiet, json
    assert runner.invoke(app, ["index", "-o", str(v1), "--dry-run"]).exit_code == 0
    assert runner.invoke(app, ["index", "-o", str(v1), "--full"]).exit_code == 0
    assert runner.invoke(app, ["index", "-o", str(v1), "--quiet"]).exit_code == 0
    r_idx_json = runner.invoke(app, ["index", "-o", str(v1), "--json"])
    assert r_idx_json.exit_code == 0
    assert "stats" in json.loads(r_idx_json.output)

    # index partial failures (normal, json, quiet, quiet+strict)
    import aiwiki.indexing as idx_pkg

    with monkeypatch.context() as mp:
        mp.setattr(
            idx_pkg,
            "index_vault",
            lambda *a, **kw: {
                "workers": 1,
                "created": [],
                "updated": [],
                "deleted": [],
                "skipped": [],
                "failed": [{"path": "broken.md", "error": "parse error"}],
                "stats": {
                    "sections_summarized": 0,
                    "sections_reused_exact": 0,
                    "sections_reused_minor": 0,
                    "sections_inline_short": 0,
                    "l1_summaries_generated": 0,
                },
            },
        )
        assert runner.invoke(app, ["index", "-o", str(v1)]).exit_code == 1
        assert runner.invoke(app, ["index", "-o", str(v1), "--json"]).exit_code == 1
        assert runner.invoke(app, ["index", "-o", str(v1), "--quiet"]).exit_code == 0
        mp.setenv("AIWIKI_HOOK_STRICT", "1")
        assert runner.invoke(app, ["index", "-o", str(v1), "--quiet"]).exit_code == 1

    # catalog: Rich table, --prefix, --markdown, --json
    assert runner.invoke(app, ["catalog", "-o", str(v1), "--prefix", "papers"]).exit_code == 0
    r_cat_md = runner.invoke(app, ["catalog", "-o", str(v1), "--markdown"])
    assert r_cat_md.exit_code == 0
    assert "papers/flash.md" in r_cat_md.output
    r_cat_json = runner.invoke(app, ["catalog", "-o", str(v1), "--json"])
    assert json.loads(r_cat_json.output)["total_docs"] >= 2

    # search: invalid mode, match with --explain, no matches, --json, EmbeddingMismatchError
    assert runner.invoke(app, ["search", "-o", str(v1), "flash", "--mode", "bad"]).exit_code != 0
    r_srch_exp = runner.invoke(
        app, ["search", "-o", str(v1), "Flash", "--mode", "keyword", "--explain", "--prefix", "papers"]
    )
    assert r_srch_exp.exit_code == 0
    assert "语义 / BM25" in r_srch_exp.output

    r_srch_none = runner.invoke(
        app, ["search", "-o", str(v1), "zzzzUnmatchedToken999", "--mode", "keyword"]
    )
    assert r_srch_none.exit_code == 0
    assert "未检索到匹配文档" in r_srch_none.output

    r_srch_json = runner.invoke(app, ["search", "-o", str(v1), "Flash", "--mode", "keyword", "--json"])
    assert r_srch_json.exit_code == 0
    assert json.loads(r_srch_json.output)["results"]

    import aiwiki.cli.read_cmds as read_cmds

    with monkeypatch.context() as mp:
        mp.setattr(
            read_cmds,
            "search_l1",
            lambda *a, **kw: (_ for _ in ()).throw(EmbeddingMismatchError("dim mismatch")),
        )
        assert runner.invoke(app, ["search", "-o", str(v1), "Flash"]).exit_code == 1
        assert runner.invoke(app, ["search", "-o", str(v1), "Flash", "--json"]).exit_code == 1

    # outline: markdown, --auto-index, --raw, --json, missing file error
    r_out = runner.invoke(app, ["outline", "-o", str(v1), "papers/flash.md", "--auto-index"])
    assert r_out.exit_code == 0
    assert "Flash Attention" in r_out.output
    assert not r_out.output.lstrip().startswith("# Flash Attention")
    r_out_raw = runner.invoke(app, ["outline", "-o", str(v1), "papers/flash.md", "--raw"])
    assert r_out_raw.exit_code == 0
    assert r_out_raw.output.lstrip().startswith("# Flash Attention")
    r_out_json = runner.invoke(app, ["outline", "-o", str(v1), "papers/flash.md", "--json"])
    assert json.loads(r_out_json.output)["path"] == "papers/flash.md"
    assert runner.invoke(app, ["outline", "-o", str(v1), "missing.md"]).exit_code == 1
    assert runner.invoke(app, ["outline", "-o", str(v1), "missing.md", "--json"]).exit_code == 1

    # read: full, --section, --lines, AmbiguousSectionError, missing section/file
    r_rd_full = runner.invoke(app, ["read", "-o", str(v1), "papers/flash.md"])
    assert r_rd_full.exit_code == 0
    r_rd_sec = runner.invoke(app, ["read", "-o", str(v1), "papers/flash.md", "--section", "Method"])
    assert r_rd_sec.exit_code == 0
    assert "Online softmax." in r_rd_sec.output
    r_rd_ln = runner.invoke(app, ["read", "-o", str(v1), "papers/flash.md", "--lines", "1-10", "--json"])
    assert r_rd_ln.exit_code == 0
    assert json.loads(r_rd_ln.output)["start_line"] == 1

    # Ambiguous section in normal and --json modes
    r_amb1 = runner.invoke(app, ["read", "-o", str(v1), "notes/dup-sec.md", "--section", "Same"])
    assert r_amb1.exit_code == 1
    assert "重名歧义" in r_amb1.output
    r_amb2 = runner.invoke(app, ["read", "-o", str(v1), "notes/dup-sec.md", "--section", "Same", "--json"])
    assert r_amb2.exit_code == 1
    assert len(json.loads(r_amb2.output)["candidates"]) == 2

    # Missing section / file
    assert runner.invoke(app, ["read", "-o", str(v1), "papers/flash.md", "--section", "NoSuch"]).exit_code == 1
    assert runner.invoke(app, ["read", "-o", str(v1), "missing.md", "--json"]).exit_code == 1

    # media put: normal, dedup, --json, missing file
    sample_png = tmp_path / "pic.png"
    sample_png.write_bytes(b"png-bytes-123")
    r_m1 = runner.invoke(app, ["media", "put", "-o", str(v1), str(sample_png), "--bucket", "imgs"])
    assert r_m1.exit_code == 0
    assert "已归档：" in r_m1.output
    r_m2 = runner.invoke(app, ["media", "put", "-o", str(v1), str(sample_png), "--bucket", "imgs"])
    assert r_m2.exit_code == 0
    assert "去重复用" in r_m2.output
    r_m3 = runner.invoke(app, ["media", "put", "-o", str(v1), str(sample_png), "--bucket", "imgs", "--json"])
    assert json.loads(r_m3.output)["deduplicated"] is True
    assert runner.invoke(app, ["media", "put", "-o", str(v1), str(tmp_path / "nope.png"), "--bucket", "imgs"]).exit_code == 1

    # lint: clean, issues Rich table, --fix-links, --json, error
    assert runner.invoke(app, ["lint", "-o", str(v1)]).exit_code == 0
    (v1 / "docs" / "notes" / "bad.md").write_text(
        "---\ntitle: Bad\n---\n\n[broken](wrong/flash.md)\n", encoding="utf-8"
    )
    r_lint_bad = runner.invoke(app, ["lint", "-o", str(v1)])
    assert r_lint_bad.exit_code == 0
    assert "Lint 问题清单" in r_lint_bad.output
    r_lint_fix = runner.invoke(app, ["lint", "-o", str(v1), "--fix-links", "--json"])
    assert r_lint_fix.exit_code == 0
    assert json.loads(r_lint_fix.output)["summary"]["fixed_links"] == 1

    monkeypatch.setattr(write_cmds, "run_lint", lambda *a, **kw: (_ for _ in ()).throw(ValueError("lint err")))
    assert runner.invoke(app, ["lint", "-o", str(v1)]).exit_code == 1
    monkeypatch.undo()


def test_cli_hooks_session_start_vault_and_main(
    temp_vault: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    non_git = tmp_path / "non_git"
    (non_git / "docs").mkdir(parents=True)

    # hooks install / uninstall / status on git vault and non-git vault
    assert "未能安装" in runner.invoke(app, ["hooks", "install", "-o", str(non_git)]).output
    assert "不在 Git 仓库内" in runner.invoke(app, ["hooks", "status", "-o", str(non_git)]).output

    r_hi = runner.invoke(app, ["hooks", "install", "-o", str(temp_vault)])
    assert r_hi.exit_code == 0
    assert "已安装 Git Hooks" in r_hi.output
    assert json.loads(runner.invoke(app, ["hooks", "install", "-o", str(temp_vault), "--json"]).output)["installed"]

    r_hs = runner.invoke(app, ["hooks", "status", "-o", str(temp_vault)])
    assert r_hs.exit_code == 0
    assert "已安装" in r_hs.output
    assert json.loads(runner.invoke(app, ["hooks", "status", "-o", str(temp_vault), "--json"]).output)["all_installed"]

    r_hu = runner.invoke(app, ["hooks", "uninstall", "-o", str(temp_vault)])
    assert r_hu.exit_code == 0
    assert "已卸载 Git Hooks" in r_hu.output
    assert "未发现" in runner.invoke(app, ["hooks", "uninstall", "-o", str(temp_vault)]).output
    assert runner.invoke(app, ["hooks", "uninstall", "-o", str(temp_vault), "--json"]).exit_code == 0

    # install-agent / uninstall-agent
    ws = tmp_path / "agent_ws"
    ws.mkdir()
    monkeypatch.chdir(ws)

    assert runner.invoke(app, ["hooks", "install-agent", "-o", str(temp_vault), "-t", "bad"]).exit_code != 0
    assert runner.invoke(app, ["hooks", "uninstall-agent", "-t", "bad"]).exit_code != 0

    r_ia = runner.invoke(app, ["hooks", "install-agent", "-o", str(temp_vault), "-t", "agy-workspace"])
    assert r_ia.exit_code == 0
    assert "已安装 Agent SessionStart 钩子" in r_ia.output
    r_ia_j = runner.invoke(app, ["hooks", "install-agent", "-o", str(temp_vault), "-t", "agy-workspace", "--json"])
    assert json.loads(r_ia_j.output)["installed"] is True

    r_ua = runner.invoke(app, ["hooks", "uninstall-agent", "-t", "agy-workspace"])
    assert r_ua.exit_code == 0
    assert "已移除 Agent SessionStart 钩子" in r_ua.output
    r_ua2 = runner.invoke(app, ["hooks", "uninstall-agent", "-t", "agy-workspace"])
    assert "未在" in r_ua2.output
    r_ua_j = runner.invoke(app, ["hooks", "uninstall-agent", "-t", "agy-workspace", "--json"])
    assert json.loads(r_ua_j.output)["removed"] is False

    # session-start: stdin JSON, agy/claude/plain, invalid format, exception fail-open
    r_ss_agy = runner.invoke(app, ["session-start", "-o", str(temp_vault), "--format", "agy"], input='{"k":1}')
    assert r_ss_agy.exit_code == 0
    assert "injectSteps" in json.loads(r_ss_agy.output)

    r_ss_claude = runner.invoke(app, ["session-start", "-o", str(temp_vault), "--format", "claude"], input="{}")
    assert "hookSpecificOutput" in json.loads(r_ss_claude.output)

    r_ss_plain = runner.invoke(app, ["session-start", "-o", str(temp_vault), "--format", "plain"], input="")
    assert "AIWiki 本地个人知识库已挂载" in r_ss_plain.output

    # When stdin.isatty() is True
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    r_ss_tty = runner.invoke(app, ["session-start", "-o", str(temp_vault), "--format", "plain"])
    assert r_ss_tty.exit_code == 0
    monkeypatch.undo()

    assert runner.invoke(app, ["session-start", "-o", str(temp_vault), "--format", "xml"]).exit_code != 0

    import aiwiki.cli.hook_cmds as hook_cmds

    monkeypatch.setattr(
        hook_cmds,
        "build_session_start_context",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("fail")),
    )
    r_fail_json = runner.invoke(app, ["session-start", "-o", str(temp_vault), "--format", "agy"])
    assert r_fail_json.exit_code == 0
    assert r_fail_json.output.strip() == "{}"

    r_fail_plain = runner.invoke(app, ["session-start", "-o", str(temp_vault), "--format", "plain"])
    assert r_fail_plain.exit_code == 0
    assert r_fail_plain.output == ""
    monkeypatch.undo()

    # vault command: missing docs dir, open -a Obsidian success, fallback obsidian://open, both fail
    no_docs = tmp_path / "no_docs"
    no_docs.mkdir()
    assert runner.invoke(app, ["vault", "-o", str(no_docs)]).exit_code != 0

    calls: list[list[str]] = []

    def ok_run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("aiwiki.cli.write_cmds.subprocess.run", ok_run)
    r_v1 = runner.invoke(app, ["vault", "-o", str(temp_vault)])
    assert r_v1.exit_code == 0
    assert calls[0][:3] == ["open", "-a", "Obsidian"]

    calls.clear()

    def fallback_run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "-a" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("aiwiki.cli.write_cmds.subprocess.run", fallback_run)
    r_v2 = runner.invoke(app, ["vault", "-o", str(temp_vault)])
    assert r_v2.exit_code == 0
    assert len(calls) == 2
    assert calls[1][1].startswith("obsidian://open?path=")

    def both_fail_run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr("aiwiki.cli.write_cmds.subprocess.run", both_fail_run)
    assert runner.invoke(app, ["vault", "-o", str(temp_vault)]).exit_code != 0

    # aiwiki/__main__.py coverage
    monkeypatch.setattr(sys, "argv", ["aiwk", "--help"])
    with pytest.raises(SystemExit) as sys_exit:
        runpy.run_module("aiwiki", run_name="__main__")
    assert sys_exit.value.code == 0


def test_session_hook_cli_prefix_and_uninitialized_vault_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. resolve_aiwiki_cli_prefix prefers PATH binary, then sibling executable, then python -m aiwiki
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/local/bin/aiwk")
    assert resolve_aiwiki_cli_prefix() == "aiwk"

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    fake_bin = tmp_path / "venv" / "bin"
    fake_bin.mkdir(parents=True)
    fake_py = fake_bin / "python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_py.chmod(0o755)
    sibling_aiwk = fake_bin / "aiwk"
    sibling_aiwk.write_text("#!/bin/sh\n", encoding="utf-8")
    sibling_aiwk.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(fake_py))
    assert resolve_aiwiki_cli_prefix() == str(sibling_aiwk)

    sibling_aiwk.unlink()
    assert resolve_aiwiki_cli_prefix() == f"{shlex.quote(str(fake_py))} -m aiwiki"
    monkeypatch.undo()

    # 2. Missing vault dir raises VaultNotInitializedError in build_session_start_context and fails open in CLI
    missing_vault = tmp_path / "does_not_exist"
    with pytest.raises(VaultNotInitializedError):
        build_session_start_context(missing_vault)

    r_ss_missing_agy = runner.invoke(
        app, ["session-start", "-o", str(missing_vault), "--format", "agy"]
    )
    assert r_ss_missing_agy.exit_code == 0
    assert r_ss_missing_agy.output.strip() == "{}"

    r_ss_missing_plain = runner.invoke(
        app, ["session-start", "-o", str(missing_vault), "--format", "plain"]
    )
    assert r_ss_missing_plain.exit_code == 0
    assert r_ss_missing_plain.output == ""

    # 3. install-agent rejects nonexistent or uninitialized vaults (API + CLI text/json)
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    uninit_vault = tmp_path / "uninit_vault"
    uninit_vault.mkdir()

    for bad_vault in (missing_vault, uninit_vault):
        with pytest.raises(VaultNotInitializedError):
            install_agent_session_hook(bad_vault, target="agy-global", home_dir=home_dir)

        r_cli_text = runner.invoke(
            app, ["hooks", "install-agent", "-o", str(bad_vault), "-t", "agy-global"]
        )
        assert r_cli_text.exit_code == 1
        assert "不存在" in r_cli_text.output

        r_cli_json = runner.invoke(
            app, ["hooks", "install-agent", "-o", str(bad_vault), "-t", "agy-global", "--json"]
        )
        assert r_cli_json.exit_code == 1
        assert json.loads(r_cli_json.output)["ok"] is False
