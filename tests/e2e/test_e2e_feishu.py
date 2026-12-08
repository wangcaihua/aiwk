"""Scenario 7 — Feishu export through the fake lark-cli: `--file` create then in-place update with the
same token (frontmatter binding), and `--topic` create then update via cursor binding."""

from __future__ import annotations

import base64

import pytest

pytestmark = pytest.mark.e2e

# 1x1 transparent PNG
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)

PAGE = """---
title: Attention Visualized
zone: wiki
kind: topic
tags: [attention]
---

# Attention Visualized

## Overview
Side-by-side heatmaps of SoftmaxHeatmapToken attention patterns before and after tiling.

| ![before](../../attachments/attn-viz/before.png) | ![after](../../attachments/attn-viz/after.png) |
| :---: | :---: |
| Naive kernel | Tiled kernel |

## Notes
Tiling keeps the attention working set in SRAM.
"""


def _calls(vault, sub):
    return [c for c in vault.lark_calls() if len(c) >= 2 and c[0] == "docs" and c[1] == sub]


def _opt(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def test_feishu_export_file_create_update_and_topic(vault):
    att = vault.docs / "attachments" / "attn-viz"
    att.mkdir(parents=True, exist_ok=True)
    (att / "before.png").write_bytes(PNG)
    (att / "after.png").write_bytes(PNG)
    rel = "wiki/topics/attention-visualized.md"
    vault.write(rel, PAGE)
    vault.write(
        "wiki/topics/attention-tiling.md",
        "---\ntitle: Attention Tiling\nzone: wiki\nkind: topic\n---\n\n# Attention Tiling\n\n"
        "## Overview\nSoftmaxHeatmapToken tiling splits queries and keys into blocks that fit in SRAM.\n",
    )
    vault.sync()

    # ------------------------------------------------------------ dry-run: no lark-cli call, no mutation
    dry = vault.cli("export", "feishu", "--file", f"docs/{rel}", "--dry-run")
    assert dry["dry_run"] is True and dry["action"] == "create" and dry["mode"] == "file"
    assert dry["grid_tables_converted"] == 1
    assert sorted(dry["uploaded_images"]) == ["attachments/attn-viz/after.png", "attachments/attn-viz/before.png"]
    assert vault.lark_calls() == []
    assert "feishu_doc_token" not in vault.read(rel)

    # ------------------------------------------------------------ first export: +create, images, token binding
    first = vault.cli("export", "feishu", "--file", f"docs/{rel}")
    assert first["action"] == "create" and first["dry_run"] is False
    token = first["doc_token"]
    assert token and token.startswith("doxcnE2E")
    assert first["url"] == f"https://e2e.feishu.cn/docx/{token}"
    assert first["grid_tables_converted"] == 1
    creates = _calls(vault, "+create")
    assert len(creates) == 1
    create_argv = creates[0]
    assert "--as" in create_argv and _opt(create_argv, "--as") == "user"
    assert _opt(create_argv, "--title") == "Attention Visualized"
    content = _opt(create_argv, "--content")
    assert "<grid" in content and "SoftmaxHeatmapToken" in content
    assert "--folder-token" not in create_argv
    media = _calls(vault, "+media-insert")
    assert len(media) == 2
    assert {_opt(m, "--doc") for m in media} == {token}
    assert {_opt(m, "--file").rsplit("/", 1)[-1] for m in media} == {"before.png", "after.png"}

    page = vault.cli("read", rel)
    assert page["frontmatter"]["feishu_doc_token"] == token
    assert page["frontmatter"]["title"] == "Attention Visualized", "existing frontmatter preserved"
    assert page["frontmatter"]["tags"] == ["attention"]
    assert "| :---: | :---: |" in page["content"], "body preserved byte-for-byte"

    # ------------------------------------------------------------ second export: in-place +update, same token
    vault.write(rel, vault.read(rel).replace("SRAM.", "SRAM and avoids HBM round trips."))
    second = vault.cli("export", "feishu", "--file", rel)  # docs-relative path also accepted
    assert second["action"] == "update"
    assert second["doc_token"] == token
    assert len(_calls(vault, "+create")) == 1, "no duplicate Feishu doc"
    updates = _calls(vault, "+update")
    assert len(updates) == 1
    assert _opt(updates[0], "--doc") == token
    assert _opt(updates[0], "--command") == "overwrite"
    assert "avoids HBM round trips" in _opt(updates[0], "--content")
    assert vault.read(rel).count("feishu_doc_token") == 1

    # the token write-back is just an M0-ish metadata edit for the index; still searchable
    resync = vault.sync()
    assert [u["path"] for u in resync["updated"]] == [rel]

    # ------------------------------------------------------------ folder token from config.yaml
    vault.write_config({"feishu_folder_token": "fldcnE2EConfig"})
    vault.write(
        "wiki/topics/other.md",
        "---\ntitle: Other Page\nzone: wiki\nkind: topic\n---\n\n# Other Page\n\n## Body\nUnrelated content.\n",
    )
    other = vault.cli("export", "feishu", "--file", "docs/wiki/topics/other.md")
    assert other["action"] == "create" and other["folder_token"] == "fldcnE2EConfig"
    assert _opt(_calls(vault, "+create")[-1], "--folder-token") == "fldcnE2EConfig"
    explicit = vault.cli(
        "export", "feishu", "--file", "docs/wiki/topics/other.md", "--folder-token", "fldcnExplicit", "--dry-run"
    )
    assert explicit["folder_token"] == "fldcnExplicit" and explicit["action"] == "update"

    # ------------------------------------------------------------ --topic: synthesize from wiki, bind via cursor
    n_creates = len(_calls(vault, "+create"))
    topic1 = vault.cli("export", "feishu", "--topic", "SoftmaxHeatmapToken attention tiling", "--top-k", "3")
    assert topic1["mode"] == "topic" and topic1["action"] == "create"
    assert set(topic1["source_pages"]) >= {rel, "wiki/topics/attention-tiling.md"}
    assert all(p.startswith("wiki/") for p in topic1["source_pages"])
    topic_token = topic1["doc_token"]
    assert topic_token and topic_token != token
    assert len(_calls(vault, "+create")) == n_creates + 1
    topic_create = _calls(vault, "+create")[-1]
    assert _opt(topic_create, "--title") == "SoftmaxHeatmapToken attention tiling"
    assert "SoftmaxHeatmapToken" in _opt(topic_create, "--content")

    topic2 = vault.cli("export", "feishu", "--topic", "SoftmaxHeatmapToken attention tiling", "--top-k", "3")
    assert topic2["action"] == "update" and topic2["doc_token"] == topic_token
    assert len(_calls(vault, "+create")) == n_creates + 1, "topic re-export updates in place"
    assert _opt(_calls(vault, "+update")[-1], "--doc") == topic_token
    cursor = vault.query_db("SELECT key, value FROM sync_cursors WHERE key LIKE 'feishu_topic:%'")
    assert [c["value"] for c in cursor] == [topic_token]

    # exactly-one-of validation surfaces as a CLI error
    bad = vault.run(*vault.cli_args("export", "feishu"))
    assert bad.returncode != 0
