"""TDD test suite for AIWiki Phase 3 Feishu Export (multi-image grid, media upload, feishu_doc_token binding)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from aiwiki.feishu_export import FeishuExporter, convert_markdown_for_feishu
from aiwiki.parser import parse_document
from aiwiki.state_db import StateDB


class FakeLarkRunner:
    """Offline mock for `lark-cli` capturing all invocations."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self._create_seq = 0

    def __call__(self, args: list[str]) -> dict[str, Any]:
        self.calls.append(list(args))
        if len(args) >= 2 and args[0] == "docs" and args[1] == "+create":
            self._create_seq += 1
            tok = f"doxcnCreated{self._create_seq:04d}"
            return {"doc_token": tok, "url": f"https://feishu.cn/docx/{tok}"}
        if len(args) >= 2 and args[0] == "docs" and args[1] == "+update":
            doc_idx = args.index("--doc") + 1
            tok = args[doc_idx]
            return {"doc_token": tok, "url": f"https://feishu.cn/docx/{tok}"}
        if len(args) >= 2 and args[0] == "docs" and args[1] == "+media-insert":
            return {"ok": True, "file_token": "img_tok_123"}
        raise AssertionError(f"Unexpected lark-cli args: {args}")


class FakeSearchIndex:
    """Offline mock for WikiSearchIndex.search()."""

    def __init__(self, hits: list[dict[str, Any]]) -> None:
        self._hits = hits
        self.queries: list[dict[str, Any]] = []

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        scope: str = "all",
        top_k: int = 5,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        self.queries.append({"query": query, "mode": mode, "scope": scope, "top_k": top_k})
        return self._hits[:top_k]


def _make_sample_vault(tmp_path: Path) -> tuple[Path, Path]:
    docs = tmp_path / "docs"
    (docs / "wiki" / "topics").mkdir(parents=True)
    (docs / "attachments" / "fa2").mkdir(parents=True)
    (tmp_path / ".aiwiki").mkdir(parents=True)

    # Create two dummy local images
    (docs / "attachments" / "fa2" / "arch.png").write_bytes(b"\x89PNG\r\n\x1a\narch")
    (docs / "attachments" / "fa2" / "bench.png").write_bytes(b"\x89PNG\r\n\x1a\nbench")

    md_file = docs / "wiki" / "topics" / "flash-attention.md"
    md_file.write_text(
        """---
title: FlashAttention 架构解析
zone: wiki
kind: topic
aliases:
  - FA2
status: active
---

# FlashAttention 架构解析

## 多图对比

| ![架构图](../../attachments/fa2/arch.png) | ![性能图](../../attachments/fa2/bench.png) |
| :---: | :---: |
| 图1：SRAM 分块架构 | 图2：H100 吞吐对比 |

## 结论

显存访问复杂度降低至线性级别。
""",
        encoding="utf-8",
    )
    return tmp_path, md_file


class TestFeishuExport:
    def test_file_first_export_creates_converts_grid_uploads_images_and_writes_token(
        self, tmp_path: Path
    ):
        vault, md_file = _make_sample_vault(tmp_path)
        runner = FakeLarkRunner()
        exporter = FeishuExporter(vault, lark_runner=runner)

        res = exporter.export_file(md_file)

        assert res["dry_run"] is False
        assert res["mode"] == "file"
        assert res["action"] == "create"
        assert res["doc_token"] == "doxcnCreated0001"
        assert res["url"] == "https://feishu.cn/docx/doxcnCreated0001"
        assert res["grid_tables_converted"] == 1
        assert len(res["uploaded_images"]) == 2

        # Verify +create was called once with <grid> converted content
        create_calls = [c for c in runner.calls if "+create" in c]
        assert len(create_calls) == 1
        content_arg = create_calls[0][create_calls[0].index("--content") + 1]
        assert "<grid" in content_arg
        assert "<column>" in content_arg
        assert "图1：SRAM 分块架构" in content_arg
        assert "图2：H100 吞吐对比" in content_arg

        # Verify +media-insert called for both local images
        media_calls = [c for c in runner.calls if "+media-insert" in c]
        assert len(media_calls) == 2
        assert all("--doc" in c and "doxcnCreated0001" in c for c in media_calls)

        # Verify feishu_doc_token written back to frontmatter while preserving body & existing fields
        updated_raw = md_file.read_text(encoding="utf-8")
        parsed = parse_document("wiki/topics/flash-attention.md", updated_raw)
        assert parsed.frontmatter["feishu_doc_token"] == "doxcnCreated0001"
        assert parsed.frontmatter["title"] == "FlashAttention 架构解析"
        assert parsed.frontmatter["aliases"] == ["FA2"]
        assert "显存访问复杂度降低至线性级别。" in parsed.body

    def test_file_second_export_updates_in_place_without_duplicate_create(
        self, tmp_path: Path
    ):
        vault, md_file = _make_sample_vault(tmp_path)
        runner = FakeLarkRunner()
        exporter = FeishuExporter(vault, lark_runner=runner)

        res1 = exporter.export_file(md_file)
        assert res1["action"] == "create"
        tok = res1["doc_token"]

        # Second export must call +update on the exact same token and NEVER call +create again
        res2 = exporter.export_file(md_file)
        assert res2["action"] == "update"
        assert res2["doc_token"] == tok

        create_calls = [c for c in runner.calls if "+create" in c]
        update_calls = [c for c in runner.calls if "+update" in c]
        assert len(create_calls) == 1
        assert len(update_calls) == 1
        assert "--command" in update_calls[0]
        assert "overwrite" in update_calls[0]
        assert tok in update_calls[0]

    def test_folder_token_precedence_arg_over_config_over_none(self, tmp_path: Path):
        vault, md_file = _make_sample_vault(tmp_path)
        runner = FakeLarkRunner()
        exporter = FeishuExporter(vault, lark_runner=runner)

        # 1. Neither arg nor config -> None (no --folder-token passed)
        res_none = exporter.export_file(md_file, dry_run=True)
        assert res_none["folder_token"] is None

        # 2. config.yaml sets feishu_folder_token
        (vault / ".aiwiki" / "config.yaml").write_text(
            yaml.safe_dump({"feishu_folder_token": "fld_from_config"}),
            encoding="utf-8",
        )
        res_cfg = exporter.export_file(md_file, dry_run=True)
        assert res_cfg["folder_token"] == "fld_from_config"

        # 3. Explicit arg overrides config.yaml
        res_arg = exporter.export_file(md_file, folder_token="fld_from_arg", dry_run=False)
        assert res_arg["folder_token"] == "fld_from_arg"
        create_call = [c for c in runner.calls if "+create" in c][0]
        assert "--folder-token" in create_call
        assert create_call[create_call.index("--folder-token") + 1] == "fld_from_arg"

    def test_topic_export_retrieval_synthesis_and_cursor_binding(self, tmp_path: Path):
        vault, md_file = _make_sample_vault(tmp_path)
        # Add a second wiki page
        p2 = vault / "docs" / "wiki" / "topics" / "kv-cache.md"
        p2.write_text("# KV Cache 优化\n\n## 概述\n\n分页管理显存。\n", encoding="utf-8")

        db = StateDB(vault)
        fake_index = FakeSearchIndex(
            hits=[
                {"doc_path": "wiki/topics/flash-attention.md", "title": "FlashAttention", "score": 0.9},
                {"doc_path": "wiki/topics/kv-cache.md", "title": "KV Cache 优化", "score": 0.8},
            ]
        )
        runner = FakeLarkRunner()
        synth_calls: list[dict[str, Any]] = []

        def fake_llm(ctx: dict[str, Any]) -> str:
            synth_calls.append(ctx)
            return f"# {ctx['topic']} 专题汇总\n\n综合自 {len(ctx['pages'])} 篇文档。\n"

        exporter = FeishuExporter(
            vault,
            state_db=db,
            search_index=fake_index,
            lark_runner=runner,
            llm_fn=fake_llm,
        )

        # First topic export -> create + bind cursor
        res1 = exporter.export_topic("LLM 推理优化", top_k=5)
        assert res1["dry_run"] is False
        assert res1["mode"] == "topic"
        assert res1["action"] == "create"
        assert res1["doc_token"] == "doxcnCreated0001"
        assert res1["source_pages"] == [
            "wiki/topics/flash-attention.md",
            "wiki/topics/kv-cache.md",
        ]
        assert len(synth_calls) == 1
        assert fake_index.queries[0]["scope"] == "wiki"

        # Second export for the same topic -> in-place update using bound cursor!
        res2 = exporter.export_topic("LLM 推理优化", top_k=5)
        assert res2["action"] == "update"
        assert res2["doc_token"] == "doxcnCreated0001"
        assert len([c for c in runner.calls if "+create" in c]) == 1
        assert len([c for c in runner.calls if "+update" in c]) == 1
        db.close()

    def test_dry_run_makes_zero_lark_calls_and_no_file_mutation(self, tmp_path: Path):
        vault, md_file = _make_sample_vault(tmp_path)
        before_text = md_file.read_text(encoding="utf-8")
        runner = FakeLarkRunner()
        db = StateDB(vault)
        fake_index = FakeSearchIndex(
            hits=[{"doc_path": "wiki/topics/flash-attention.md", "title": "FA", "score": 0.9}]
        )
        exporter = FeishuExporter(vault, state_db=db, search_index=fake_index, lark_runner=runner)

        res_file = exporter.export_file("docs/wiki/topics/flash-attention.md", dry_run=True)
        res_topic = exporter.export_topic("FlashAttention", dry_run=True)

        assert res_file["dry_run"] is True
        assert res_file["action"] == "create"
        assert res_file["grid_tables_converted"] == 1
        assert res_topic["dry_run"] is True
        assert res_topic["action"] == "create"
        assert len(runner.calls) == 0
        assert md_file.read_text(encoding="utf-8") == before_text
        db.close()

    def test_topic_export_unwraps_qdrant_payload_hits(self, tmp_path: Path):
        """Regression test: real WikiSearchIndex.search() nests doc_path/title/text inside hit['payload']."""
        vault, _ = _make_sample_vault(tmp_path)
        db = StateDB(vault)
        fake_index = FakeSearchIndex(
            hits=[
                {
                    "id": "pt-1",
                    "score": 0.92,
                    "payload": {
                        "doc_path": "wiki/topics/flash-attention.md",
                        "title": "FlashAttention 架构解析",
                        "text": "显存优化",
                        "zone": "wiki",
                    },
                },
                {
                    "id": "pt-2",
                    "score": 0.78,
                    "payload": {
                        "doc_path": "wiki/topics/virtual-page.md",
                        "title": "虚拟页面",
                        "text": "来自 payload.text 的回退正文",
                        "zone": "wiki",
                    },
                },
            ]
        )
        runner = FakeLarkRunner()
        exporter = FeishuExporter(vault, state_db=db, search_index=fake_index, lark_runner=runner)

        res = exporter.export_topic("Attention 优化", top_k=5)
        assert res["action"] == "create"
        assert res["source_pages"] == [
            "wiki/topics/flash-attention.md",
            "wiki/topics/virtual-page.md",
        ]
        create_call = [c for c in runner.calls if "+create" in c][0]
        content_arg = create_call[create_call.index("--content") + 1]
        assert "来自 payload.text 的回退正文" in content_arg
        db.close()

    def test_conversion_frontmatter_and_error_edge_cases(self, tmp_path: Path, monkeypatch):
        from aiwiki.feishu_export import _default_lark_runner, update_frontmatter_token

        vault, md_file = _make_sample_vault(tmp_path)
        docs = vault / "docs"

        # Fenced code block table should NOT be converted; Obsidian embed ![[arch.png]] & external URL & <angle> image & no-caption grid
        body = """```markdown
| ![a](x.png) | ![b](y.png) |
| --- | --- |
```

| 文本A | 文本B |
| --- | --- |
| 1 | 2 |

| ![图1](<../../attachments/fa2/arch.png>) | ![外链](https://example.com/x.png) |
| :---: | :---: |

![[bench.png]]
![缺失](../../attachments/fa2/missing.png)
"""
        conv = convert_markdown_for_feishu(body, "wiki/topics/flash-attention.md", docs)
        assert conv.grid_tables_converted == 1
        assert "<grid cols=\"2\">" in conv.content
        assert len(conv.local_images) == 2  # arch.png + bench.png

        # update_frontmatter_token on a file WITHOUT existing frontmatter
        no_fm = docs / "wiki" / "topics" / "plain.md"
        no_fm.write_text("# Plain Doc\n\nBody text.\n", encoding="utf-8")
        update_frontmatter_token(no_fm, "doxcnPlain1")
        assert no_fm.read_text(encoding="utf-8").startswith("---\nfeishu_doc_token: doxcnPlain1\n---\n\n# Plain Doc")

        # AIWIKI_LARK_CLI subprocess hook tests (valid JSON, prefixed JSON, empty stdout, non-JSON, non-zero exit)
        fake_bin = tmp_path / "fake_lark.py"
        fake_bin.write_text(
            """#!/usr/bin/env python3
import sys, time
mode = sys.argv[1] if len(sys.argv) > 1 else "json"
if mode == "json":
    print('{"doc_token": "tok_ok", "url": "https://feishu.cn/docx/tok_ok"}')
elif mode == "prefix":
    print('INFO starting...\\n{"doc_token": "tok_pref"}')
elif mode == "empty":
    pass
elif mode == "raw":
    print("plain text output")
elif mode == "sleep":
    time.sleep(2)
elif mode == "fail":
    sys.stderr.write("auth failed")
    sys.exit(1)
""",
            encoding="utf-8",
        )
        fake_bin.chmod(0o755)
        monkeypatch.setenv("AIWIKI_LARK_CLI", str(fake_bin))

        assert _default_lark_runner(["json"])["doc_token"] == "tok_ok"
        assert _default_lark_runner(["prefix"])["doc_token"] == "tok_pref"
        assert _default_lark_runner(["empty"]) == {}
        assert _default_lark_runner(["raw"]) == {"raw_output": "plain text output"}
        with pytest.raises(RuntimeError, match="timed out"):
            _default_lark_runner(["sleep"], timeout=0.05)
        with pytest.raises(RuntimeError, match="auth failed"):
            _default_lark_runner(["fail"])

        # Partial failure during +media-insert must still persist feishu_doc_token so retry updates in place
        partial_md = docs / "wiki" / "topics" / "partial.md"
        partial_md.write_text("# Partial\n\n![img](../../attachments/fa2/arch.png)\n", encoding="utf-8")

        def partial_fail_runner(args: list[str]) -> dict[str, Any]:
            if "+create" in args:
                return {"doc_token": "doxcnPartial1"}
            if "+media-insert" in args:
                raise RuntimeError("upload boom")
            return {}

        exp_partial = FeishuExporter(vault, lark_runner=partial_fail_runner)
        with pytest.raises(RuntimeError, match="upload boom"):
            exp_partial.export_file(partial_md)
        assert "feishu_doc_token: doxcnPartial1" in partial_md.read_text(encoding="utf-8")

        # Literal bracket filename in attachments/ (glob.escape regression)
        (docs / "attachments" / "fa2" / "fig[1].png").write_bytes(b"\x89PNG")
        conv_br = convert_markdown_for_feishu("![[fig[1].png]]", "wiki/topics/x.md", docs)
        assert len(conv_br.local_images) == 1

        # File not found, missing search_index, missing doc_token in +create response, docs-relative path, dry_run with existing token
        bad_runner = lambda args: {}
        exp_bad = FeishuExporter(vault, lark_runner=bad_runner)
        with pytest.raises(FileNotFoundError):
            exp_bad.export_file("wiki/topics/does-not-exist.md")
        with pytest.raises(ValueError, match="search_index"):
            exp_bad.export_topic("Anything")
        with pytest.raises(RuntimeError, match="did not return a doc_token"):
            exp_bad.export_file("wiki/topics/flash-attention.md")

        # dry_run when token already exists in frontmatter
        res_dry_upd = exp_bad.export_file("wiki/topics/plain.md", dry_run=True)
        assert res_dry_upd["action"] == "update"
        assert res_dry_upd["doc_token"] == "doxcnPlain1"

        # export_topic missing doc_token + folder_token passed + fallback when file outside docs_dir
        outside_md = tmp_path / "outside.md"
        outside_md.write_text("# Outside\n\nText.\n", encoding="utf-8")
        res_outside = exp_bad.export_file(outside_md, dry_run=True)
        assert res_outside["source_path"] == "outside.md"

        fake_idx = FakeSearchIndex([{"payload": {"doc_path": "wiki/topics/plain.md"}}])
        exp_topic_bad = FeishuExporter(vault, search_index=fake_idx, lark_runner=bad_runner)
        with pytest.raises(RuntimeError, match="did not return a doc_token"):
            exp_topic_bad.export_topic("Topic", folder_token="fld_1")
