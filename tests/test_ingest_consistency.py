"""Tests for ingest_tools <-> StateDB/HumanEditGuard consistency, atomic writes, and parser deduplication."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from aiwiki.ingest_tools import read_markdown, run_lint, write_markdown
from aiwiki.search_index import WikiSearchIndex
from aiwiki.state_db import StateDB
from aiwiki.sync_engine import SyncEngine
from aiwiki.vault_ops import is_human_edited


def _make_sync_env(tmp_path: Path):
    vault = tmp_path / "vault"
    for sub in ("wiki/topics", "wiki/entities", "notes", "sources", "attachments"):
        (vault / "docs" / sub).mkdir(parents=True, exist_ok=True)

    def embed_one(text: str) -> list[float]:
        vec = [0.0] * 16
        for tok in text.lower().split():
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % 16] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    db = StateDB(vault)
    idx = WikiSearchIndex(
        qdrant_path=vault / ".aiwiki" / "qdrant",
        embed_fn=embed_one,
        embed_batch_fn=lambda texts: [embed_one(t) for t in texts],
    )
    engine = SyncEngine(vault_root=vault, state_db=db, search_index=idx)
    return vault, db, idx, engine


def test_write_markdown_updates_last_ai_sha256_on_create_and_patch(tmp_path: Path):
    """write_markdown(..., state_db=db) keeps last_ai_sha256 in sync on wiki/ pages so is_human_edited stays False."""
    vault, db, idx, engine = _make_sync_env(tmp_path)
    try:
        # 1. Initial AI write before sync() records pending AI sha -> sync() persists last_ai_sha256
        res_create = write_markdown(
            vault,
            zone="wiki/topics",
            slug="flash-attention",
            content="# FlashAttention\n\n## Overview\n\nIO-aware exact attention.\n",
            frontmatter={"kind": "topic"},
            state_db=db,
        )
        assert res_create["ai_sha256"] == res_create["sha256"]
        target_path = Path(res_create["abs_path"])
        assert list(target_path.parent.glob(".*.tmp")) == []

        engine.sync()
        doc_row = db.get_document("wiki/topics/flash-attention.md")
        assert doc_row is not None
        assert doc_row["last_ai_sha256"] == res_create["sha256"]
        assert is_human_edited(db, "wiki/topics/flash-attention.md", target_path.read_text(encoding="utf-8")) is False

        # 2. Subsequent AI patch updates last_ai_sha256 directly -> is_human_edited stays False both before & after sync()
        res_patch = write_markdown(
            vault,
            zone="wiki/topics",
            slug="flash-attention",
            content="## Benchmarks\n\n2.0x speedup on H100.\n",
            patch=True,
            state_db=db,
        )
        assert res_patch["patched"] is True
        assert res_patch["ai_sha256"] == res_patch["sha256"]
        patched_text = target_path.read_text(encoding="utf-8")
        assert is_human_edited(db, "wiki/topics/flash-attention.md", patched_text) is False

        engine.sync()
        assert is_human_edited(db, "wiki/topics/flash-attention.md", patched_text) is False

        # 3. Direct manual human edit on disk diverges from last_ai_sha256 -> is_human_edited becomes True!
        human_text = patched_text + "\nHuman annotation added in Obsidian.\n"
        target_path.write_text(human_text, encoding="utf-8")
        assert is_human_edited(db, "wiki/topics/flash-attention.md", human_text) is True

        # 4. Non-wiki writes (notes/) do not set ai_sha256 and keep exact return dict compatibility
        res_note = write_markdown(
            vault,
            zone="notes",
            slug="daily",
            content="# Daily Note\n\n## Log\n\nExperiment log.\n",
            state_db=db,
        )
        assert "ai_sha256" not in res_note
        assert res_note["zone"] == "notes"
    finally:
        idx.close()
        db.close()


def test_run_lint_fix_links_updates_last_ai_sha256_on_wiki_pages(tmp_path: Path):
    """run_lint(..., state_db=db, fix_links=True) atomically rewrites wiki/ links and updates last_ai_sha256."""
    vault, db, idx, engine = _make_sync_env(tmp_path)
    try:
        write_markdown(
            vault,
            zone="wiki/entities",
            slug="kv-cache",
            content="# KV Cache\n\n## Definition\n\nKey-value tensor cache.\n",
            frontmatter={"kind": "entity", "entity_type": "concept"},
            state_db=db,
        )
        res_topic = write_markdown(
            vault,
            zone="wiki/topics",
            slug="decoding",
            content="# Decoding\n\n## Memory\n\nUses [KV Cache](../old-dir/kv-cache.md#definition) during generation.\n",
            frontmatter={"kind": "topic"},
            state_db=db,
        )
        engine.sync()

        topic_file = Path(res_topic["abs_path"])
        assert is_human_edited(db, "wiki/topics/decoding.md", topic_file.read_text(encoding="utf-8")) is False

        # Auto-fix broken link in wiki/topics/decoding.md via run_lint
        report = run_lint(vault, state_db=db, fix_links=True)
        assert report["summary"]["fixed_links"] == 1
        assert report["fixed"][0]["new_target"] == "../entities/kv-cache.md#definition"
        assert list(topic_file.parent.glob(".*.tmp")) == []

        rewritten_text = topic_file.read_text(encoding="utf-8")
        assert "../entities/kv-cache.md#definition" in rewritten_text
        # last_ai_sha256 was updated alongside atomic_write_text, so HumanEditGuard sees no human edit!
        assert is_human_edited(db, "wiki/topics/decoding.md", rewritten_text) is False
    finally:
        idx.close()
        db.close()


def test_read_markdown_and_lint_path_deduplication_guards(tmp_path: Path):
    """read_markdown enforces resolve_vault_doc_path traversal checks and run_lint handles external/escaping links."""
    vault = tmp_path / "vault"
    (vault / "docs" / "notes").mkdir(parents=True)
    (vault / "docs" / "wiki" / "topics").mkdir(parents=True)

    outside = tmp_path / "secret.md"
    outside.write_text("# Secret\n", encoding="utf-8")

    write_markdown(
        vault,
        zone="wiki/topics",
        slug="target-doc",
        content="# Target Doc\n\n## Details\n\nTarget content.\n",
    )
    write_markdown(
        vault,
        zone="notes",
        slug="links-check",
        content=(
            "# Links Check\n\n"
            "## Refs\n\n"
            "- External schemes ignored: [Tel](tel:+123), [Data](data:text/plain;base64,SGVsbG8=), [Web](https://example.com)\n"
            "- Escaping relative doc link caught & fixable: [Target](../../../../outside/target-doc.md)\n"
        ),
    )

    with pytest.raises(ValueError, match="escapes docs/"):
        read_markdown(vault, "../secret.md")
    with pytest.raises(ValueError, match="escapes docs/"):
        read_markdown(vault, str(outside.resolve()))

    doc = read_markdown(vault, "docs/wiki/topics/target-doc.md", section="Details")
    assert doc["path"] == "wiki/topics/target-doc.md"
    assert "Target content." in doc["content"]

    lint_before = run_lint(vault, fix_links=False)
    broken = [i for i in lint_before["issues"] if i["code"] == "broken_link"]
    assert len(broken) == 1
    assert broken[0]["target"] == "../../../../outside/target-doc.md"

    lint_fixed = run_lint(vault, fix_links=True)
    assert lint_fixed["summary"]["fixed_links"] == 1
    assert lint_fixed["fixed"][0]["new_target"] == "../wiki/topics/target-doc.md"
