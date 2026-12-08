"""Unit tests for shared vault utilities in aiwiki/vault_ops.py."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from aiwiki.state_db import StateDB
from aiwiki.vault_ops import (
    HumanEditGuard,
    atomic_write_text,
    git_commit_scoped,
    git_file_is_dirty,
    git_run,
    is_git_repo,
    is_human_edited,
    load_vault_config,
    make_slug,
    parse_llm_json,
    relative_md_link,
    resolve_vault_doc_path,
    set_last_ai_sha,
    snapshot_if_human_edited,
)


def _git(vault: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(vault), capture_output=True, text=True, check=True
    ).stdout.strip()


def test_make_slug_and_relative_md_link():
    assert make_slug("Flash Attention V2!") == "flash-attention-v2"
    assert make_slug("大模型 推理优化") == "大模型-推理优化"
    assert make_slug("!!!") == "topic"
    assert make_slug("", default="fallback") == "fallback"

    assert relative_md_link("wiki/topics/a.md", "notes/b.md") == "../../notes/b.md"
    assert relative_md_link("wiki/entities/e.md", "wiki/topics/t.md") == "../topics/t.md"
    assert relative_md_link("index.md", "wiki/topics/t.md") == "wiki/topics/t.md"


def test_load_vault_config(tmp_path: Path):
    assert load_vault_config(tmp_path) == {}

    cfg_dir = tmp_path / ".aiwiki"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "config.yaml"
    cfg_file.write_text("fast_debounce_seconds: 5\nfeishu_folder_token: fld_1\n", encoding="utf-8")
    assert load_vault_config(tmp_path) == {
        "fast_debounce_seconds": 5,
        "feishu_folder_token": "fld_1",
    }

    # Non-dict YAML or broken YAML safely returns {}
    cfg_file.write_text("- item1\n- item2\n", encoding="utf-8")
    assert load_vault_config(tmp_path) == {}

    cfg_file.write_text("a: [unclosed\n", encoding="utf-8")
    assert load_vault_config(tmp_path) == {}


def test_parse_llm_json():
    assert parse_llm_json(None, default={"entities": []}) == {"entities": []}
    assert parse_llm_json({"a": 1}) == {"a": 1}
    assert parse_llm_json([1, 2], list_key="entities") == {"entities": [1, 2]}
    assert parse_llm_json("") == {}
    assert parse_llm_json('{"ok": true}') == {"ok": True}
    assert parse_llm_json('```json\n{"entities": [{"slug": "x"}]}\n```') == {
        "entities": [{"slug": "x"}]
    }
    assert parse_llm_json('["a", "b"]', list_key="items") == {"items": ["a", "b"]}
    assert parse_llm_json("not json", default={"x": 0}) == {"x": 0}
    assert parse_llm_json("42", default={"x": 0}) == {"x": 0}


def test_git_ops_and_human_edit_guard(tmp_path: Path):
    # Non-git directory
    assert is_git_repo(tmp_path) is False
    assert git_commit_scoped(tmp_path, ["docs/wiki/a.md"], "msg") is None
    assert git_run(tmp_path / "does-not-exist", ["status"]) is None

    # Initialize git vault
    vault = tmp_path / "vault"
    (vault / "docs" / "wiki" / "topics").mkdir(parents=True)
    (vault / "docs" / "notes").mkdir(parents=True)
    _git(vault, "init")
    _git(vault, "config", "user.email", "test@aiwiki.local")
    _git(vault, "config", "user.name", "Test")

    wiki_doc = vault / "docs" / "wiki" / "topics" / "a.md"
    wiki_doc.write_text("# A\n\ninitial\n", encoding="utf-8")
    _git(vault, "add", "docs/wiki/topics/a.md")
    _git(vault, "commit", "-m", "init")

    assert is_git_repo(vault) is True
    assert git_file_is_dirty(vault, "docs/wiki/topics/a.md") is False

    # Rejected paths (outside docs/wiki/ and docs/index.md) or clean paths return None
    assert git_commit_scoped(vault, ["docs/notes/x.md"], "skip") is None
    assert git_commit_scoped(vault, ["docs/wiki/topics/a.md"], "clean") is None
    assert git_commit_scoped(vault, [], "empty") is None

    # HumanEditGuard lifecycle
    db = StateDB(vault)
    try:
        guard = HumanEditGuard(vault, db)
        assert is_human_edited(db, "wiki/topics/a.md", "# A\n\ninitial\n") is False

        db.upsert_document(
            path="wiki/topics/a.md",
            zone="wiki",
            title="A",
            aliases=[],
            file_sha256="abc",
            frontmatter={},
            status="active",
        )
        assert guard.is_human_edited("wiki/topics/a.md", "# A\n\ninitial\n") is False

        sha1 = guard.record_ai_write("wiki/topics/a.md", "# A\n\ninitial\n")
        assert guard.is_human_edited("wiki/topics/a.md", "# A\n\ninitial\n") is False
        assert guard.is_human_edited("wiki/topics/a.md", "# A\n\nhuman edit\n") is True

        # Stage an unrelated notes/ draft to prove pathspec commit ignores it
        note_draft = vault / "docs" / "notes" / "draft.md"
        note_draft.write_text("# Draft\n", encoding="utf-8")
        _git(vault, "add", "docs/notes/draft.md")

        # Human edits wiki_doc -> snapshot_if_human_edited commits ONLY wiki_doc
        wiki_doc.write_text("# A\n\nhuman edit\n", encoding="utf-8")
        commits: list[str] = []
        assert guard.snapshot_if_human_edited(
            "wiki/topics/a.md", "# A\n\nhuman edit\n", commits=commits
        ) is True
        assert len(commits) == 1
        committed_files = _git(vault, "show", "--name-only", "--pretty=format:", "HEAD")
        assert "docs/wiki/topics/a.md" in committed_files
        assert "docs/notes/draft.md" not in committed_files

        # Standalone helper aliases
        set_last_ai_sha(db, "wiki/topics/a.md", sha1)
        assert snapshot_if_human_edited(vault, db, "wiki/topics/a.md", "# A\n\nhuman edit\n") is True
    finally:
        db.close()


def test_atomic_write_text_and_cleanup_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    target = tmp_path / "nested" / "dir" / "page.md"
    atomic_write_text(target, "# Version 1\n\nHello UTF-8 中文\n")
    assert target.read_text(encoding="utf-8") == "# Version 1\n\nHello UTF-8 中文\n"
    assert list(target.parent.glob("*.tmp")) == []
    assert list(target.parent.glob(".*.tmp")) == []

    # Overwrite existing file atomically
    atomic_write_text(target, "# Version 2\n")
    assert target.read_text(encoding="utf-8") == "# Version 2\n"
    assert list(target.parent.iterdir()) == [target]

    # Simulated failure in os.replace cleans up sibling .tmp and leaves target intact
    def boom_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", boom_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        atomic_write_text(target, "# Partial Version 3\n")

    assert target.read_text(encoding="utf-8") == "# Version 2\n"
    assert list(target.parent.iterdir()) == [target]


def test_resolve_vault_doc_path_normalization_and_traversal_guard(tmp_path: Path):
    vault = tmp_path / "vault"
    doc_abs = vault / "docs" / "wiki" / "topics" / "kv-cache.md"
    doc_abs.parent.mkdir(parents=True)
    doc_abs.write_text("# KV Cache\n", encoding="utf-8")

    # Docs-relative, vault-relative, ./docs-relative, and absolute paths all normalize identically
    for raw in (
        "wiki/topics/kv-cache.md",
        "./wiki/topics/kv-cache.md",
        "docs/wiki/topics/kv-cache.md",
        "./docs/wiki/topics/kv-cache.md",
        str(doc_abs.resolve()),
    ):
        resolved_abs, rel_path = resolve_vault_doc_path(vault, raw)
        assert resolved_abs == doc_abs.resolve()
        assert rel_path == "wiki/topics/kv-cache.md"

    # Empty, docs root directory itself, or path traversal outside docs/ must raise ValueError
    for bad in (
        "",
        "   ",
        ".",
        "docs",
        "docs/",
        "../outside.md",
        "docs/../../outside.md",
        "wiki/../../../outside.md",
        str((tmp_path / "outside.md").resolve()),
    ):
        with pytest.raises(ValueError):
            resolve_vault_doc_path(vault, bad)

