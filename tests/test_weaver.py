"""TDD tests for aiwiki.weaver (fine-grained entity entry builder + deterministic auto-linking)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from aiwiki.builder import scaffold
from aiwiki.parser import parse_document, sha256_text
from aiwiki.state_db import StateDB
from aiwiki.weaver import WikiWeaver, auto_link_markdown


def _git(vault: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args], cwd=str(vault), capture_output=True, text=True, check=True
    )
    return res.stdout.strip()


def _init_git_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    scaffold(vault)
    _git(vault, "config", "user.email", "test@example.com")
    _git(vault, "config", "user.name", "Test")
    _git(vault, "add", ".")
    _git(vault, "commit", "-m", "init")
    return vault


def test_auto_link_markdown_protects_code_math_links_and_headings() -> None:
    term_map = {
        "FlashAttention-2": "wiki/entities/flashattention-2.md",
        "FlashAttention": "wiki/entities/flashattention.md",
        "MLA": "wiki/entities/mla.md",
        "DP": "wiki/entities/dp.md",
    }
    md = """---
title: Attention 综述
zone: wiki
---

# FlashAttention 与 MLA

## 第一节 FlashAttention

FlashAttention-2 改进了 FlashAttention，同时 MLA 压缩了 KV Cache。
同一节再次出现 FlashAttention 不应重复加链。
注意 DDP 和 UDP 不应误命中 DP，但独立的 DP 应该命中。
行内代码 `FlashAttention` 和公式 $MLA + DP$ 以及 [已有链接](./other.md) 与 ![FlashAttention](./a.png) 都不应改写。

```python
# 代码块里的 FlashAttention 和 MLA 绝对不能改
x = FlashAttention(MLA)
```

$$
MLA = FlashAttention(Q, K, V)
$$

## 第二节 再次提及

新的一节首次出现 FlashAttention 应该加链，且 [[MLA]] 保持原样。
"""
    linked, count = auto_link_markdown(md, "wiki/topics/attention.md", term_map)
    assert count == 5  # FlashAttention-2, FlashAttention, MLA, DP, FlashAttention(sec2)
    assert "[FlashAttention-2](../entities/flashattention-2.md)" in linked
    assert "[FlashAttention](../entities/flashattention.md)" in linked
    assert "[MLA](../entities/mla.md)" in linked
    assert "DDP 和 UDP 不应误命中 [DP](../entities/dp.md)" in linked
    # Protected regions untouched
    assert "# FlashAttention 与 MLA" in linked
    assert "## 第一节 FlashAttention" in linked
    assert "`FlashAttention`" in linked
    assert "$MLA + DP$" in linked
    assert "x = FlashAttention(MLA)" in linked
    assert "MLA = FlashAttention(Q, K, V)" in linked
    assert "[[MLA]]" in linked
    # Idempotent on second pass
    linked2, count2 = auto_link_markdown(linked, "wiki/topics/attention.md", term_map)
    assert count2 == 0
    assert linked2 == linked


def test_auto_link_markdown_never_self_links() -> None:
    term_map = {"MLA": "wiki/entities/mla.md", "RoPE": "wiki/entities/rope.md"}
    md = "# MLA\n\nMLA 使用了解耦 RoPE。\n"
    linked, count = auto_link_markdown(md, "wiki/entities/mla.md", term_map)
    assert count == 1
    assert "[MLA]" not in linked
    assert "[RoPE](rope.md)" in linked or "[RoPE](./rope.md)" in linked


def test_weaver_extract_dedup_autolink_and_scoped_commit(tmp_path: Path) -> None:
    vault = _init_git_vault(tmp_path)
    docs = vault / "docs"

    # Existing entity with alias "Flash Attention"
    fa_file = docs / "wiki" / "entities" / "flashattention.md"
    fa_content = """---
title: FlashAttention
zone: wiki
kind: entity
entity_type: method
aliases:
  - Flash Attention
status: active
updated_at: '2026-12-01'
---

# FlashAttention

IO 感知的精确融合注意力算法。

## 核心要点

- 避免将 $N^2$ 注意力矩阵物化到 HBM。

## 来源

- [旧来源](../topics/old.md)
"""
    fa_file.write_text(fa_content, encoding="utf-8")

    # Topic page mentioning FlashAttention and MLA
    topic_file = docs / "wiki" / "topics" / "attention.md"
    topic_file.write_text(
        """---
title: 注意力优化
zone: wiki
kind: topic
status: active
---

# 注意力优化

## 核心方法

FlashAttention 通过 SRAM 分块加速，而 MLA 通过低秩投影压缩 KV Cache。
""",
        encoding="utf-8",
    )

    # Uncommitted human note — must NEVER be modified or committed by weaver
    note_file = docs / "notes" / "draft.md"
    note_original = "# 草稿\n\nFlashAttention 和 MLA 还在整理中。\n"
    note_file.write_text(note_original, encoding="utf-8")

    _git(vault, "add", "docs/wiki")
    _git(vault, "commit", "-m", "add initial wiki")

    db = StateDB(vault)
    # Mark wiki files as AI-owned so guard knows they weren't human-edited
    for rel, path in [
        ("wiki/entities/flashattention.md", fa_file),
        ("wiki/topics/attention.md", topic_file),
    ]:
        parsed = parse_document(rel, path.read_text(encoding="utf-8"))
        db.upsert_document(
            path=parsed.path,
            zone=parsed.zone,
            title=parsed.title,
            aliases=parsed.aliases,
            file_sha256=parsed.file_sha256,
            frontmatter=parsed.frontmatter,
            status=parsed.status,
            last_ai_sha256=parsed.file_sha256,
        )

    def fake_llm(task: dict[str, Any]) -> dict[str, Any]:
        assert task["mode"] == "extract_entries"
        return {
            "entries": [
                {
                    # Duplicate via alias ("Flash Attention" -> merges into flashattention.md)
                    "title": "Flash Attention",
                    "entity_type": "method",
                    "aliases": ["FA1"],
                    "summary": "IO 感知融合注意力。",
                    "key_points": ["通过 SRAM 分块降低 HBM 访存。"],
                    "related": ["MLA"],
                },
                {
                    # Brand-new entity -> creates docs/wiki/entities/mla.md
                    "title": "MLA",
                    "entity_type": "method",
                    "aliases": ["Multi-Head Latent Attention"],
                    "summary": "DeepSeek 提出的低秩潜在 KV 压缩注意力。",
                    "key_points": ["将 K/V 联合压缩到低秩 latent 向量。"],
                    "related": ["FlashAttention"],
                },
            ]
        }

    weaver = WikiWeaver(vault, db, llm_fn=fake_llm)

    # Dry-run must not write anything
    dry = weaver.weave(source_paths=["wiki/topics/attention.md"], dry_run=True)
    assert dry["dry_run"] is True
    assert not (docs / "wiki" / "entities" / "mla.md").exists()

    # Real run
    res = weaver.weave(source_paths=["wiki/topics/attention.md"], dry_run=False)
    assert res["dry_run"] is False
    assert "wiki/entities/mla.md" in res["created_entities"]
    assert "wiki/entities/flashattention.md" in res["updated_entities"]
    assert res["autolinked_files"]

    # Check merged FlashAttention entity kept old content + added alias/point/source
    fa_after = fa_file.read_text(encoding="utf-8")
    assert "FA1" in fa_after
    assert "通过 SRAM 分块降低 HBM 访存" in fa_after
    assert "attention.md" in fa_after

    # Check new MLA entity exists and cross-links FlashAttention
    mla_file = docs / "wiki" / "entities" / "mla.md"
    assert mla_file.exists()
    mla_after = mla_file.read_text(encoding="utf-8")
    assert "Multi-Head Latent Attention" in mla_after
    assert "[FlashAttention](flashattention.md)" in mla_after or "[FlashAttention](./flashattention.md)" in mla_after

    # Check topic page was auto-linked
    topic_after = topic_file.read_text(encoding="utf-8")
    assert "[FlashAttention](../entities/flashattention.md)" in topic_after
    assert "[MLA](../entities/mla.md)" in topic_after

    # Check notes/ was NEVER modified and NEVER committed
    assert note_file.read_text(encoding="utf-8") == note_original
    last_commit_files = _git(vault, "show", "--name-only", "--pretty=format:", "HEAD").splitlines()
    assert all(f.startswith("docs/wiki/") for f in last_commit_files if f)
    assert "docs/notes/draft.md" not in last_commit_files
    db.close()


def test_weaver_respects_human_edit_snapshot(tmp_path: Path) -> None:
    vault = _init_git_vault(tmp_path)
    docs = vault / "docs"
    ent = docs / "wiki" / "entities" / "rope.md"
    ent.write_text("---\ntitle: RoPE\nzone: wiki\nkind: entity\n---\n\n# RoPE\n\n旋转位置编码。\n", encoding="utf-8")
    topic = docs / "wiki" / "topics" / "pos.md"
    topic.write_text("---\ntitle: 位置编码\nzone: wiki\nkind: topic\n---\n\n# 位置编码\n\n## 概述\n\nRoPE 是主流位置编码。\n", encoding="utf-8")
    _git(vault, "add", "docs/wiki")
    _git(vault, "commit", "-m", "add rope and pos")

    db = StateDB(vault)
    # Record OLD sha as last_ai_sha256, then simulate human edit on topic
    parsed_old = parse_document("wiki/topics/pos.md", topic.read_text(encoding="utf-8"))
    db.upsert_document(
        path=parsed_old.path,
        zone=parsed_old.zone,
        title=parsed_old.title,
        aliases=parsed_old.aliases,
        file_sha256=parsed_old.file_sha256,
        frontmatter=parsed_old.frontmatter,
        status=parsed_old.status,
        last_ai_sha256=parsed_old.file_sha256,
    )
    topic.write_text(
        "---\ntitle: 位置编码\nzone: wiki\nkind: topic\n---\n\n# 位置编码\n\n## 概述\n\nRoPE 是主流位置编码。人工补充观点。\n",
        encoding="utf-8",
    )

    weaver = WikiWeaver(vault, db)
    res = weaver.weave(extract=False, autolink=True)
    assert "wiki/topics/pos.md" in res["autolinked_files"]
    assert "人工补充观点。" in topic.read_text(encoding="utf-8")
    assert "[RoPE](../entities/rope.md)" in topic.read_text(encoding="utf-8")
    # Pre-AI snapshot commit + AI weave commit = 2 commits
    assert len(res["commits"]) == 2
    db.close()


def test_core_search_index_and_weaver_have_zero_mem0_dependency() -> None:
    """Guardrail: aiwiki core modules (search_index, weaver) must NOT import mem0."""
    root = Path("/Users/bytedance/code/mem0/aiwiki")
    for name in ("search_index.py", "weaver.py"):
        src = (root / name).read_text(encoding="utf-8")
        assert "from mem0" not in src
        assert "import mem0" not in src


def test_weaver_edge_cases_autodiscovery_cli_and_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover auto-discovery, empty entity dir, default LLM echo, CLI weave, and MCP wiki_weave."""
    from typer.testing import CliRunner

    from aiwiki import cli as cli_mod
    from aiwiki import mcp_server as mcp_mod

    vault = _init_git_vault(tmp_path)
    docs = vault / "docs"
    db = StateDB(vault)

    # Empty entities dir -> autolink no-op
    weaver_empty = WikiWeaver(vault, db, llm_fn=lambda _: {"entries": "invalid"})
    res_empty = weaver_empty.weave(extract=True, autolink=True)
    assert res_empty["entity_terms"] == 0
    assert res_empty["created_entities"] == []

    # Add a topic + note, run auto-discovery with offline echo LLM & sync callback
    (docs / "wiki" / "topics" / "kv.md").write_text(
        "---\ntitle: KV Cache\nzone: wiki\n---\n\n# KV Cache\n\n## 原理\n\nPagedAttention 优化显存。\n",
        encoding="utf-8",
    )
    (docs / "notes" / "my.md").write_text("# Note\n\nPagedAttention 很实用。\n", encoding="utf-8")

    synced = {"n": 0}

    class FakeSync:
        def sync(self, **kw: Any) -> dict[str, Any]:
            synced["n"] += 1
            return {}

    def rich_llm(task: dict[str, Any]) -> dict[str, Any]:
        return {
            "entries": [
                "not-a-dict",
                {"title": "x"},  # too short -> skipped
                {
                    "title": "PagedAttention",
                    "entity_type": "unknown_type",  # falls back to concept
                    "aliases": ["vLLM PagedAttention"],
                    "summary": "分页管理 KV Cache 的注意力内存机制。",
                    "key_points": ["消除连续显存碎片。"],
                    "related": ["PagedAttention", "NonExistentTerm"],
                },
            ]
        }

    weaver = WikiWeaver(vault, db, sync_engine=FakeSync(), llm_fn=rich_llm)
    out = weaver.weave(extract=True, autolink=True)
    assert "wiki/entities/pagedattention.md" in out["created_entities"]
    assert "wiki/topics/kv.md" in out["autolinked_files"]
    assert synced["n"] == 1

    # Re-run extract only -> unchanged merge skipped
    out_noop = weaver.weave(source_paths=["wiki/topics/kv.md"], extract=True, autolink=False)
    assert out_noop["updated_entities"] == []

    # target_paths filtering ignores notes/sources
    link_only = weaver.auto_link_wiki(target_paths=["notes/my.md", "sources/x.md", "wiki/topics/missing.md"])
    assert link_only["autolinked_files"] == []

    # Default LLM with offline echo mode works without network
    monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "echo")
    weaver_default = WikiWeaver(vault, db)
    weaver_default.extract_and_upsert_entries(source_paths=["wiki/topics/kv.md"], dry_run=True)

    # CLI `weave` & MCP `wiki_weave`
    runner = CliRunner()
    monkeypatch.setattr(
        cli_mod,
        "_run_daemon_command",
        lambda *a, **kw: {
            "created_entities": ["wiki/entities/a.md"],
            "updated_entities": [],
            "autolinked_files": ["wiki/topics/kv.md"],
            "links_added": 2,
        },
    )
    cli_res = runner.invoke(cli_mod.app, ["weave", "-o", str(vault), "--dry-run"])
    assert cli_res.exit_code == 0
    assert "links_added=2" in cli_res.stdout

    mcp_calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        mcp_mod,
        "_call_daemon",
        lambda vr, ep, pl: (mcp_calls.append((ep, pl)), {"ok": True})[1],
    )
    assert mcp_mod.wiki_weave(extract=False, autolink=True, dry_run=True) == {"ok": True}
    assert mcp_calls == [("/weave", {"source_paths": None, "extract": False, "autolink": True, "dry_run": True})]
    db.close()


def test_weaver_records_exact_last_ai_sha_and_passes_lint_entity_types(tmp_path: Path) -> None:
    from aiwiki.ingest_tools import run_lint
    from aiwiki.vault_ops import HumanEditGuard

    vault = _init_git_vault(tmp_path)
    docs = vault / "docs"
    topic_file = docs / "wiki" / "topics" / "attention.md"
    topic_file.write_text(
        "---\ntitle: Attention\nzone: wiki\nkind: topic\nstatus: active\nupdated_at: '2026-12-08'\n---\n\n"
        "# Attention\n\n## Core\n\nFlashAttention and DeepSeek-V3 paper.\n",
        encoding="utf-8",
    )

    db = StateDB(vault / ".aiwiki" / "state.db")

    def _sync_docs_into_db() -> None:
        for md in sorted(docs.rglob("*.md")):
            rel = md.relative_to(docs).as_posix()
            text = md.read_text(encoding="utf-8")
            p = parse_document(rel, text)
            db.upsert_document(
                path=p.path,
                zone=p.zone,
                title=p.title,
                aliases=p.aliases,
                file_sha256=p.file_sha256,
                frontmatter=p.frontmatter,
                status=p.status,
            )

    _sync_docs_into_db()

    class StubSync:
        def sync(self, **kw: Any) -> dict[str, Any]:
            _sync_docs_into_db()
            return {}

    def fake_llm(task: dict[str, Any]) -> dict[str, Any]:
        return {
            "entries": [
                {
                    "title": "FlashAttention",
                    "entity_type": "method",
                    "aliases": [],
                    "summary": "IO-aware exact attention.",
                    "key_points": ["SRAM tiling."],
                },
                {
                    "title": "DeepSeek-V3",
                    "entity_type": "model",
                    "aliases": [],
                    "summary": "MoE LLM with MLA.",
                    "key_points": ["671B total parameters."],
                },
                {
                    "title": "Attention Is All You Need",
                    "entity_type": "paper",
                    "aliases": [],
                    "summary": "Original Transformer paper.",
                    "key_points": ["Introduced self-attention."],
                },
            ]
        }

    weaver = WikiWeaver(vault, db, sync_engine=StubSync(), llm_fn=fake_llm)
    out = weaver.weave(source_paths=["wiki/topics/attention.md"], extract=True, autolink=True)
    assert "wiki/entities/flashattention.md" in out["created_entities"]
    assert "wiki/topics/attention.md" in out["autolinked_files"]

    guard = HumanEditGuard(vault, db)
    for rel in ("wiki/entities/flashattention.md", "wiki/entities/deepseek-v3.md", "wiki/topics/attention.md"):
        content = (docs / rel).read_text(encoding="utf-8")
        doc_row = db.get_document(rel)
        assert doc_row is not None
        assert doc_row["last_ai_sha256"] == sha256_text(content)
        assert guard.is_human_edited(rel, content) is False

    lint_res = run_lint(vault, state_db=db)
    schema_errors = [
        issue for issue in lint_res.get("schema_issues", [])
        if "entity_type" in str(issue)
    ]
    assert schema_errors == []
    db.close()


def test_weaver_incremental_cursor_skips_unchanged_reextracts_changed_and_prunes_deleted(
    tmp_path: Path,
) -> None:
    """Second weave() makes 0 extra llm_fn calls on unchanged vault; re-extracts on SHA change or explicit source_paths; prunes deleted files."""
    import json

    vault = _init_git_vault(tmp_path)
    docs = vault / "docs"
    topic_a = docs / "wiki" / "topics" / "kv.md"
    note_b = docs / "notes" / "bench.md"
    topic_a.write_text(
        "---\ntitle: KV Cache\nzone: wiki\nkind: topic\n---\n\n"
        "# KV Cache\n\n## Paging\n\nPagedAttention manages KV blocks efficiently.\n",
        encoding="utf-8",
    )
    note_b.write_text(
        "# Bench Note\n\n## Throughput\n\nRadixAttention reuses prefix KV blocks across requests.\n",
        encoding="utf-8",
    )

    db = StateDB(vault)
    llm_calls: list[str] = []

    def tracking_llm(task: dict[str, Any]) -> dict[str, Any]:
        src = str(task["source_path"])
        llm_calls.append(src)
        body = str(task["content"])
        out: list[dict[str, Any]] = []
        if "PagedAttention" in body:
            out.append(
                {
                    "title": "PagedAttention",
                    "entity_type": "method",
                    "summary": "Block-paged KV cache manager.",
                    "key_points": ["Eliminates external fragmentation."],
                    "evidence_quote": "PagedAttention manages KV blocks efficiently.",
                }
            )
        if "RadixAttention" in body:
            out.append(
                {
                    "title": "RadixAttention",
                    "entity_type": "method",
                    "summary": "Radix-tree KV prefix reuse.",
                    "key_points": ["Shares prefix blocks across requests."],
                    "evidence_quote": "RadixAttention reuses prefix KV blocks",
                }
            )
        if "ChunkedPrefill" in body:
            out.append(
                {
                    "title": "ChunkedPrefill",
                    "entity_type": "method",
                    "summary": "Splits long prefill into bounded token chunks.",
                    "key_points": ["Reduces decode ITL spikes."],
                    "evidence_quote": "ChunkedPrefill splits long prompts",
                }
            )
        return {"entries": out}

    weaver = WikiWeaver(vault, db, llm_fn=tracking_llm)

    # dry_run=True must NOT persist cursor
    weaver.weave(dry_run=True)
    assert db.get_cursor("weaver_extracted_shas") is None
    llm_calls.clear()

    # 1st real weave(): extracts both docs (and auto-links wiki/topics/kv.md, updating its cursor SHA!)
    res1 = weaver.weave()
    assert set(llm_calls) == {"wiki/topics/kv.md", "notes/bench.md"}
    assert len(llm_calls) == 2
    assert "wiki/entities/pagedattention.md" in res1["created_entities"]
    assert "wiki/entities/radixattention.md" in res1["created_entities"]
    assert "wiki/topics/kv.md" in res1["autolinked_files"]

    # 2nd weave() with NO edits: 0 extra llm_fn calls!
    llm_calls.clear()
    res2 = weaver.weave()
    assert llm_calls == []
    assert res2["skipped_sources"] == 2

    # Edit ONLY notes/bench.md -> 3rd weave() calls llm_fn ONLY on notes/bench.md (1 call)
    note_b.write_text(
        note_b.read_text(encoding="utf-8")
        + "\n## Scheduling\n\nChunkedPrefill splits long prompts to stabilize decode latency.\n",
        encoding="utf-8",
    )
    llm_calls.clear()
    res3 = weaver.weave()
    assert llm_calls == ["notes/bench.md"]
    assert "wiki/entities/chunkedprefill.md" in res3["created_entities"]

    # Explicit source_paths=[...] forces re-extraction even when file SHA matches cursor
    llm_calls.clear()
    weaver.weave(source_paths=["wiki/topics/kv.md"])
    assert llm_calls == ["wiki/topics/kv.md"]

    # Deleting notes/bench.md prunes it from weaver_extracted_shas on next weave()
    note_b.unlink()
    llm_calls.clear()
    weaver.weave()
    assert llm_calls == []
    cursor_map = json.loads(db.get_cursor("weaver_extracted_shas") or "{}")
    assert "notes/bench.md" not in cursor_map
    assert "wiki/topics/kv.md" in cursor_map
    db.close()


def test_weaver_drops_hallucinated_quotes_blacklisted_terms_and_windows_long_h2_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WikiWeaver rejects generic blacklisted titles and hallucinated evidence_quote, and windows >6000-char multi-H2 docs without losing trailing sections."""
    import aiwiki.llm as aiwiki_llm

    vault = _init_git_vault(tmp_path)
    docs = vault / "docs"

    # Build a >8500-char multi-H2 document where EagleSpeculator lives ONLY in the trailing H2 section (>7000 chars in)
    sec1_body = "FlashAttention-3 uses warp-specialization and ping-pong scheduling on Hopper GPUs. " * 38
    sec2_body = "DeepEP provides high-throughput MoE all-to-all dispatch and combine kernels over NVLink. " * 38
    sec3_body = (
        "EagleSpeculator predicts draft tokens from penultimate hidden states with tree verification. "
        + ("Tree attention verifies multiple speculative branches in a single forward pass. " * 25)
    )
    long_md = (
        "---\ntitle: Long Inference Report\nzone: wiki\nkind: topic\n---\n\n"
        "# Long Inference Report\n\n"
        f"## Section 1 Attention Kernels\n\n{sec1_body}\n\n"
        f"## Section 2 Expert Parallelism\n\n{sec2_body}\n\n"
        f"## Section 3 Speculative Decoding\n\n{sec3_body}\n"
    )
    assert len(long_md) > 8500
    assert long_md.index("EagleSpeculator") > 6200

    long_doc = docs / "wiki" / "topics" / "long-report.md"
    long_doc.write_text(long_md, encoding="utf-8")

    db = StateDB(vault)
    seen_prompts: list[tuple[str, str]] = []

    def fake_chat_json(system: str, user: str, temperature: float = 0.1) -> dict[str, Any]:
        seen_prompts.append((system, user))
        assert "evidence_quote" in system
        # Extract the content portion sent to chat_json and verify each window respects <=6000 budget
        excerpt = user.split("正文节选：\n", 1)[1]
        assert len(excerpt) <= 6000

        batch: list[dict[str, Any]] = []
        if "FlashAttention-3" in excerpt:
            batch.extend(
                [
                    # Generic blacklisted terms (Chinese & English, mixed case) -> MUST be dropped
                    {
                        "title": "方法",
                        "entity_type": "method",
                        "summary": "泛化章节词。",
                        "evidence_quote": "FlashAttention-3 uses warp-specialization",
                    },
                    {
                        "title": "Overview",
                        "entity_type": "concept",
                        "summary": "Generic overview heading.",
                        "evidence_quote": "FlashAttention-3 uses warp-specialization",
                    },
                    {
                        "title": "Experiments",
                        "entity_type": "concept",
                        "summary": "Generic experiments heading.",
                        "evidence_quote": "FlashAttention-3 uses warp-specialization",
                    },
                    # Hallucinated quote NOT present in source body -> MUST be dropped
                    {
                        "title": "QuantumAttentionX",
                        "entity_type": "method",
                        "summary": "Hallucinated model.",
                        "evidence_quote": "QuantumAttentionX runs on superconducting qubits at 4K.",
                    },
                    # Valid entity with verbatim evidence_quote (with extra whitespace to test normalization)
                    {
                        "title": "FlashAttention-3",
                        "entity_type": "method",
                        "aliases": ["FA3", "模型"],  # blacklisted alias "模型" must also be stripped
                        "summary": "Hopper asynchronous FlashAttention kernel.",
                        "key_points": ["Uses warp-specialization on Hopper GPUs."],
                        "evidence_quote": "FlashAttention-3   uses warp-specialization\nand ping-pong scheduling",
                    },
                ]
            )
        if "EagleSpeculator" in excerpt:
            batch.append(
                {
                    "title": "EagleSpeculator",
                    "entity_type": "model",
                    "aliases": ["EAGLE"],
                    "summary": "Feature-level autoregressive speculative drafter.",
                    "key_points": ["Predicts draft tokens from penultimate hidden states."],
                    "evidence_quote": "EagleSpeculator predicts draft tokens from penultimate hidden states",
                }
            )
        return {"entries": batch}

    monkeypatch.setattr(aiwiki_llm, "chat_json", fake_chat_json)

    # Use default _default_extract_llm (llm_fn=None) to exercise full H2 windowing + prompt + quality gates
    weaver = WikiWeaver(vault, db)
    res = weaver.weave()

    # Multiple H2 windows were processed without dropping Section 3 (>6200 chars in)
    assert len(seen_prompts) >= 2
    assert "wiki/entities/flashattention-3.md" in res["created_entities"]
    assert "wiki/entities/eaglespeculator.md" in res["created_entities"]

    # Blacklisted generic terms and hallucinated evidence_quote entries were all discarded
    created_set = set(res["created_entities"])
    assert not any(
        bad in p
        for p in created_set
        for bad in ("方法", "overview", "experiments", "quantumattentionx")
    )
    assert not (docs / "wiki" / "entities" / "quantumattentionx.md").exists()
    assert not (docs / "wiki" / "entities" / "overview.md").exists()

    # Blacklisted alias "模型" was stripped from FlashAttention-3 aliases
    fa3_md = (docs / "wiki" / "entities" / "flashattention-3.md").read_text(encoding="utf-8")
    assert "FA3" in fa3_md
    assert "- 模型" not in fa3_md

    # Direct _default_extract_llm call with >6000-char content also windows cleanly
    from aiwiki.weaver import _default_extract_llm

    seen_prompts.clear()
    direct_out = _default_extract_llm(
        {"source_path": "wiki/topics/long-report.md", "title": "Long", "content": long_md}
    )
    assert len(seen_prompts) >= 2
    extracted_titles = {e["title"] for e in direct_out["entries"]}
    assert {"FlashAttention-3", "EagleSpeculator"} <= extracted_titles
    db.close()



