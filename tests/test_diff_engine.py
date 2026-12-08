"""Comprehensive TDD test suite for AIWiki Core Parser, SQLite State DB & Semantic Diff Engine.

Covers:
1. Parser: zone inference, frontmatter/H1/aliases, H2 chunking (max_chars=800), links (md_link, wikilink, attachment),
   L0 normalization, and 4-category structural/entity signature extraction.
2. StateDB: WAL mode, schema tables, CRUD, chunk metadata updates, link resolution/healing, broken inlinks,
   rename inlink rewriting, 1-hop/2-hop neighbors, known entities, orphans, cursors, pending_impacts.
3. Diff Engine: 3-step chunk alignment (exact h2, norm_sha256 move/rename, 2-gram match),
   sentence-level delta (eliminating length dilution), anchor_text cumulative drift detection,
   and all blind spots (T0 formatting/move, M0 metadata/links, T1a typo, T1b semantic paraphrase,
   T2 numeric flip 50%->20%, negation flip, code/operator flip, Pre-Norm <-> Post-Norm order swap,
   Vault entity trigger, T3 outline reorganization).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from aiwiki.parser import (
    ParsedChunk,
    ParsedDoc,
    ParsedLink,
    extract_struct_sig,
    normalize_chunk_text,
    parse_document,
)
from aiwiki.state_db import StateDB
from aiwiki.diff_engine import (
    AlignedChunkPair,
    ChangeDecision,
    DocChangePlan,
    align_chunks,
    classify_chunk_change,
    classify_document_change,
    extract_sentence_delta,
)


# =============================================================================
# 1. Parser Tests
# =============================================================================


class TestParser:
    def test_zone_inference(self):
        doc_wiki = parse_document("wiki/topics/attention.md", "# Attention\n\nBody.")
        doc_entities = parse_document("wiki/entities/flashattn.md", "# FlashAttention\n\nBody.")
        doc_notes = parse_document("notes/daily.md", "# Daily\n\nBody.")
        doc_sources = parse_document("sources/paper-1.md", "# Paper 1\n\nBody.")
        doc_root = parse_document("legacy-page.md", "# Legacy\n\nBody.")

        assert doc_wiki.zone == "wiki"
        assert doc_entities.zone == "wiki"
        assert doc_notes.zone == "notes"
        assert doc_sources.zone == "sources"
        assert doc_root.zone == "wiki"  # backward compat for root *.md

    def test_frontmatter_title_aliases_and_links(self):
        md = """---
title: FlashAttention 原理
zone: wiki
kind: entity
aliases:
  - FlashAttention
  - FA-2
status: active
tags: [llm-infra, attention]
---

# FlashAttention 深度解析

本文参考 [KV Cache 优化](../wiki/topics/kv-cache.md) 和 [[PagedAttention|分页注意力]]。
外链 [OpenAI](https://openai.com) 不应计入内部图谱。
图示见 ![架构图](../attachments/fa2/arch.png) 以及 ![[diagram.pdf]]。

```markdown
代码块里的 [假链接](./fake.md) 和 [[FakeEntity]] 不应被解析。
```

## 核心思想

利用 SRAM 分块计算减少 HBM 读写。
"""
        doc = parse_document("wiki/entities/flash-attention.md", md)
        assert doc.zone == "wiki"
        assert doc.title == "FlashAttention 深度解析"
        assert doc.aliases == ["FlashAttention", "FA-2"]
        assert doc.status == "active"
        assert doc.frontmatter["kind"] == "entity"
        assert len(doc.chunks) == 2
        assert doc.chunks[0].h2_title == "概述"
        assert doc.chunks[1].h2_title == "核心思想"

        link_tuples = {(l.raw_target, l.link_type) for l in doc.links}
        assert ("../wiki/topics/kv-cache.md", "md_link") in link_tuples
        assert ("PagedAttention", "wikilink") in link_tuples
        assert ("../attachments/fa2/arch.png", "attachment") in link_tuples
        assert ("diagram.pdf", "attachment") in link_tuples
        # External URLs and links inside code blocks must be excluded
        assert all("openai.com" not in l.raw_target for l in doc.links)
        assert all("fake.md" not in l.raw_target for l in doc.links)
        assert all("FakeEntity" not in l.raw_target for l in doc.links)

    def test_h2_chunking_splits_long_section_at_800_chars(self):
        para1 = "第一段内容。" + "长文本填充" * 90  # ~456 chars
        para2 = "第二段内容。" + "更多技术细节" * 80  # ~486 chars
        para3 = "第三段内容。" + "收尾总结" * 30  # ~126 chars
        md = f"# Long Doc\n\n## 超长章节\n\n{para1}\n\n{para2}\n\n{para3}\n"
        doc = parse_document("wiki/topics/long.md", md)
        assert len(doc.chunks) >= 2
        assert all(c.h2_title == "超长章节" for c in doc.chunks)
        assert [c.seq for c in doc.chunks] == list(range(len(doc.chunks)))

    def test_normalize_chunk_text_l0_invariance(self):
        a = """<!-- 注释内容 -->
- 项目一，包含中文标点：测试（说明）
* 项目二   

| 列A   |   列B |
| :---  | ---:  |
| 值1   |   值2 |
"""
        b = """+ 项目一, 包含中文标点: 测试(说明)
- 项目二


| 列A | 列B |
| --- | --- |
| 值1 | 值2 |
"""
        assert normalize_chunk_text(a) == normalize_chunk_text(b)

    def test_extract_struct_sig_four_hard_triggers(self):
        # 1. Numbers / percentages / complexity / versions
        assert extract_struct_sig("吞吐提升 50%") != extract_struct_sig("吞吐提升 20%")
        assert extract_struct_sig("复杂度为 O(N^2)") != extract_struct_sig("复杂度为 O(N log N)")
        assert extract_struct_sig("升级至 V1 协议") != extract_struct_sig("升级至 V2 协议")
        assert extract_struct_sig("公式 $x + y$") != extract_struct_sig("公式 $x - y$")

        # 2. Code blocks / inline code / comparison arrows
        assert extract_struct_sig("调用 `foo_bar()`") != extract_struct_sig("调用 `foo_baz()`")
        assert extract_struct_sig("A > B") != extract_struct_sig("A < B")
        assert extract_struct_sig("A → B") != extract_struct_sig("A ← B")

        # 3. Negation & modality words
        assert extract_struct_sig("默认开启缓存") != extract_struct_sig("禁止开启缓存")
        assert extract_struct_sig("支持异步写入") != extract_struct_sig("不再支持异步写入")
        assert extract_struct_sig("该参数可选") != extract_struct_sig("该参数必须")

        # 4. Vault known entities & order
        entities = {"Pre-Norm", "Post-Norm", "FlashAttention"}
        sig1 = extract_struct_sig("Pre-Norm 优于 Post-Norm", known_entities=entities)
        sig2 = extract_struct_sig("Post-Norm 优于 Pre-Norm", known_entities=entities)
        assert sig1 != sig2

        sig3 = extract_struct_sig("使用 FlashAttention 加速", known_entities=entities)
        sig4 = extract_struct_sig("使用普通注意力加速", known_entities=entities)
        assert sig3 != sig4


# =============================================================================
# 2. SQLite StateDB Tests
# =============================================================================


class TestStateDB:
    def test_wal_mode_and_schema_tables(self, tmp_path: Path):
        db = StateDB(tmp_path)
        conn = sqlite3.connect(tmp_path / ".aiwiki" / "state.db")
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        conn.close()
        db.close()

        assert mode.lower() == "wal"
        assert {"documents", "chunks", "links", "sync_cursors", "pending_impacts"}.issubset(tables)

    def test_document_chunk_crud_and_metadata(self, tmp_path: Path):
        db = StateDB(tmp_path)
        db.upsert_document(
            path="wiki/topics/kv-cache.md",
            zone="wiki",
            title="KV Cache",
            aliases=["键值缓存"],
            file_sha256="sha1",
            frontmatter={"title": "KV Cache", "zone": "wiki"},
            status="active",
        )
        doc = db.get_document("wiki/topics/kv-cache.md")
        assert doc is not None
        assert doc["title"] == "KV Cache"
        assert doc["aliases"] == ["键值缓存"]
        assert len(db.list_documents(zone="wiki")) == 1
        assert "KV Cache" in db.get_known_entities()
        assert "键值缓存" in db.get_known_entities()

        db.replace_chunks(
            "wiki/topics/kv-cache.md",
            [
                {
                    "h2_title": "原理",
                    "seq": 0,
                    "norm_sha256": "n1",
                    "anchor_text": "原始锚点文本",
                    "struct_sig": "s1",
                    "qdrant_point_id": "pt-1",
                }
            ],
        )
        chunks = db.get_chunks("wiki/topics/kv-cache.md")
        assert len(chunks) == 1
        cid = chunks[0]["chunk_id"]
        assert cid  # stable UUID generated

        db.update_chunk_metadata(cid, h2_title="核心原理", norm_sha256="n2")
        updated = db.get_chunks("wiki/topics/kv-cache.md")
        assert updated[0]["chunk_id"] == cid
        assert updated[0]["h2_title"] == "核心原理"
        assert updated[0]["norm_sha256"] == "n2"
        assert updated[0]["anchor_text"] == "原始锚点文本"  # unchanged
        db.close()

    def test_link_healing_broken_inlinks_rename_and_neighbors(self, tmp_path: Path):
        db = StateDB(tmp_path)
        db.upsert_document(
            path="notes/reading.md",
            zone="notes",
            title="阅读笔记",
            aliases=[],
            file_sha256="sha-notes",
            frontmatter={},
        )
        # Insert a broken wikilink pointing to a not-yet-created entity
        db.replace_doc_links(
            "notes/reading.md",
            [
                {
                    "raw_target": "FA-2",
                    "dst_path": None,
                    "link_type": "wikilink",
                    "is_broken": 1,
                }
            ],
        )
        assert len(db.list_broken_links()) == 1

        # Create the target document with alias "FA-2" -> heal_broken_links must self-heal
        db.upsert_document(
            path="wiki/entities/flash-attention.md",
            zone="wiki",
            title="FlashAttention",
            aliases=["FA-2"],
            file_sha256="sha-fa",
            frontmatter={},
        )
        healed = db.heal_broken_links("wiki/entities/flash-attention.md")
        assert healed == 1
        assert len(db.list_broken_links()) == 0

        # Neighbors check (1-hop out from notes/reading.md, 1-hop in to flash-attention.md)
        out_nbrs = db.get_neighbors("notes/reading.md", hops=1, direction="out")
        assert [n["path"] for n in out_nbrs["neighbors"]] == ["wiki/entities/flash-attention.md"]

        in_nbrs = db.get_neighbors("wiki/entities/flash-attention.md", hops=1, direction="in")
        assert [n["path"] for n in in_nbrs["neighbors"]] == ["notes/reading.md"]

        # Orphans: notes/reading.md has no incoming links, flash-attention.md has 1
        orphan_paths = {o["path"] for o in db.list_orphans()}
        assert "notes/reading.md" in orphan_paths
        assert "wiki/entities/flash-attention.md" not in orphan_paths

        # Rename flash-attention.md -> wiki/topics/flash-attention-v2.md
        db.rename_document(
            "wiki/entities/flash-attention.md",
            "wiki/topics/flash-attention-v2.md",
        )
        assert db.get_document("wiki/entities/flash-attention.md") is None
        assert db.get_document("wiki/topics/flash-attention-v2.md") is not None
        out_after_rename = db.get_neighbors("notes/reading.md", hops=1, direction="out")
        assert [n["path"] for n in out_after_rename["neighbors"]] == [
            "wiki/topics/flash-attention-v2.md"
        ]

        # Delete target -> incoming link marked broken
        db.delete_document("wiki/topics/flash-attention-v2.md")
        broken = db.list_broken_links()
        assert len(broken) == 1
        assert broken[0]["src_path"] == "notes/reading.md"
        assert broken[0]["dst_path"] is None
        assert broken[0]["is_broken"] == 1
        db.close()

    def test_cursors_and_pending_impacts(self, tmp_path: Path):
        db = StateDB(tmp_path)
        assert db.get_cursor("last_git_commit") is None
        db.set_cursor("last_git_commit", "abc123")
        assert db.get_cursor("last_git_commit") == "abc123"

        impact_id = db.add_pending_impact(
            event_type="update_t2",
            source_path="notes/reading.md",
            detail={"changed_h2": ["原理"]},
        )
        assert impact_id > 0
        pending = db.list_pending_impacts(status="pending")
        assert len(pending) == 1
        assert pending[0]["source_path"] == "notes/reading.md"
        db.close()


# =============================================================================
# 3. Diff Engine & Blind-Spot Protection Tests
# =============================================================================


def _make_old_chunk(h2_title: str, text: str, seq: int = 0, chunk_id: str = "cid-1") -> dict:
    norm = normalize_chunk_text(text)
    import hashlib

    return {
        "chunk_id": chunk_id,
        "doc_path": "wiki/topics/demo.md",
        "h2_title": h2_title,
        "seq": seq,
        "norm_sha256": hashlib.sha256(norm.encode("utf-8")).hexdigest(),
        "anchor_text": text,
        "struct_sig": extract_struct_sig(text),
        "qdrant_point_id": f"pt-{chunk_id}",
    }


def _make_new_chunk(h2_title: str, text: str, seq: int = 0) -> ParsedChunk:
    norm = normalize_chunk_text(text)
    import hashlib

    return ParsedChunk(
        h2_title=h2_title,
        seq=seq,
        text=text,
        norm_text=norm,
        norm_sha256=hashlib.sha256(norm.encode("utf-8")).hexdigest(),
        struct_sig=extract_struct_sig(text),
    )


class TestDiffEngine:
    def test_three_step_alignment_heading_rename_and_reorder(self):
        old_chunks = [
            _make_old_chunk("背景介绍", "这是背景章节的完整内容，讨论大语言模型推理瓶颈。", seq=0, chunk_id="c1"),
            _make_old_chunk("实现细节", "这是实现细节章节，描述分块矩阵乘法与显存访问优化策略。", seq=1, chunk_id="c2"),
            _make_old_chunk("实验结论", "实验表明该方法在长上下文场景下稳定有效，显存占用显著降低。", seq=2, chunk_id="c3"),
        ]
        # Reorder c1 and c2, rename c1 heading without changing body (step 2 norm_sha256),
        # rename c3 heading AND tweak a word (step 3 bigram match)
        new_chunks = [
            _make_new_chunk("实现细节", "这是实现细节章节，描述分块矩阵乘法与显存访问优化策略。", seq=0),
            _make_new_chunk("问题背景", "这是背景章节的完整内容，讨论大语言模型推理瓶颈。", seq=1),
            _make_new_chunk("总结与结论", "实验表明该方法在长上下文场景下十分稳定有效，显存占用显著降低。", seq=2),
        ]
        pairs = align_chunks(old_chunks, new_chunks)
        by_old = {p.old_chunk["chunk_id"]: p for p in pairs if p.old_chunk is not None}

        assert by_old["c2"].match_type == "exact_h2"
        assert by_old["c2"].new_chunk.h2_title == "实现细节"

        assert by_old["c1"].match_type == "exact_norm_hash"
        assert by_old["c1"].new_chunk.h2_title == "问题背景"

        assert by_old["c3"].match_type == "bigram_match"
        assert by_old["c3"].new_chunk.h2_title == "总结与结论"

    def test_t0_formatting_whitespace_punctuation_and_section_move(self):
        old_text = "- 列表项一，中文标点：测试\n\n| A | B |\n|---|---|\n| 1 | 2 |"
        new_text = "* 列表项一, 中文标点: 测试\n\n\n<!-- 注释 -->\n| A   |   B |\n| :--- | ---: |\n| 1   |   2 |"
        decision = classify_chunk_change(
            _make_old_chunk("概述", old_text),
            _make_new_chunk("概述", new_text),
        )
        assert decision.level == "T0"
        assert decision.jaccard == 1.0

    def test_t1a_minor_typo_fix(self):
        old_text = (
            "本文系统梳理了大规模语言模型推理引擎中的内存管理架构设计思路，"
            "涵盖连续批处理调度、分页键值缓存分配以及多卡张量并行通信优化等关键技术环节。"
            "在工程落地过程中，合理的显存预分配策略能够有效减少内存碎片并提升服务稳定行。"
        )
        new_text = (
            "本文系统梳理了大规模语言模型推理引擎中的内存管理架构设计思路，"
            "涵盖连续批处理调度、分页键值缓存分配以及多卡张量并行通信优化等关键技术环节。"
            "在工程落地过程中，合理的显存预分配策略能够有效减少内存碎片并提升服务稳定性。"
        )
        decision = classify_chunk_change(
            _make_old_chunk("概述", old_text),
            _make_new_chunk("概述", new_text),
        )
        assert decision.level == "T1a"
        assert decision.jaccard >= 0.90

    def test_t1b_semantic_paraphrase_with_optional_scorer(self):
        old_text = "系统采用增量索引策略来降低计算开销。"
        new_text = "引擎通过局部更新机制以减少算力消耗。"
        # Without semantic scorer -> conservative T2
        d_default = classify_chunk_change(
            _make_old_chunk("概述", old_text),
            _make_new_chunk("概述", new_text),
        )
        assert d_default.level == "T2"

        # With semantic scorer returning >= 0.92 in gray zone -> T1b
        d_sem = classify_chunk_change(
            _make_old_chunk("概述", old_text),
            _make_new_chunk("概述", new_text),
            semantic_sim_fn=lambda a, b: 0.95,
        )
        assert d_sem.level in ("T1b", "T2")
        # If jaccard is in gray zone (0.45..0.90) or semantic_sim_fn is invoked for non-hard-trigger edits:
        # Let's also test an explicit gray-zone paraphrase:
        old_gz = "该推理框架通过分页机制高效管理键值缓存并降低显存碎片。"
        new_gz = "该推理框架利用分页策略高效管理键值缓存并减少显存碎片。"
        d_gz = classify_chunk_change(
            _make_old_chunk("概述", old_gz),
            _make_new_chunk("概述", new_gz),
            semantic_sim_fn=lambda a, b: 0.96,
        )
        assert d_gz.level == "T1b"

    def test_blind_spot_length_dilution_single_sentence_flip_in_long_chunk(self):
        filler = (
            "大语言模型在现代分布式推理集群中面临显著的访存带宽限制。"
            "通过算子融合和流水线并行可以缓解部分计算单元空闲问题。"
            "在实际生产环境中还需要综合考虑首字延迟与吞吐量之间的权衡。"
        ) * 5
        old_text = filler + "最终结论是当前场景推荐采用同步阻塞写入方案。"
        new_text = filler + "最终结论是当前场景禁止采用同步阻塞写入方案。"

        old_delta, new_delta = extract_sentence_delta(old_text, new_text)
        assert "推荐采用同步阻塞写入方案" in old_delta
        assert "禁止采用同步阻塞写入方案" in new_delta
        assert len(old_delta) < 100  # Not diluted by the 5x filler!

        decision = classify_chunk_change(
            _make_old_chunk("长章节", old_text),
            _make_new_chunk("长章节", new_text),
        )
        assert decision.level == "T2"

    def test_blind_spot_numeric_flip_50_to_20_percent(self):
        old_text = "启用 FP8 量化后，推理显存占用下降了 50%，整体延迟保持稳定。"
        new_text = "启用 FP8 量化后，推理显存占用下降了 20%，整体延迟保持稳定。"
        decision = classify_chunk_change(
            _make_old_chunk("性能", old_text),
            _make_new_chunk("性能", new_text),
        )
        assert decision.level == "T2"
        assert "50%" in decision.reason or "20%" in decision.reason or "数字" in decision.reason

    def test_blind_spot_negation_flip(self):
        old_text = "该模块支持在多进程环境下并发写入本地索引。"
        new_text = "该模块不支持在多进程环境下并发写入本地索引。"
        decision = classify_chunk_change(
            _make_old_chunk("并发", old_text),
            _make_new_chunk("并发", new_text),
        )
        assert decision.level == "T2"

    def test_blind_spot_word_order_swap_prenorm_vs_postnorm(self):
        old_text = "在深层 Transformer 训练中，Pre-Norm 优于 Post-Norm，梯度传播更稳定。"
        new_text = "在深层 Transformer 训练中，Post-Norm 优于 Pre-Norm，梯度传播更稳定。"

        # Even WITHOUT known_entities, 2-gram Jaccard must catch the word-order swap!
        d_no_entities = classify_chunk_change(
            _make_old_chunk("归一化", old_text),
            _make_new_chunk("归一化", new_text),
            known_entities=set(),
        )
        assert d_no_entities.level == "T2"

        # WITH known_entities, Stage 1 entity order trigger catches it immediately
        d_with_entities = classify_chunk_change(
            _make_old_chunk("归一化", old_text),
            _make_new_chunk("归一化", new_text),
            known_entities={"Pre-Norm", "Post-Norm"},
        )
        assert d_with_entities.level == "T2"
        assert "实体" in d_with_entities.reason

    def test_blind_spot_vault_entity_trigger(self):
        old_text = "在长上下文注意力计算中，我们选用了 FlashAttention 作为底层内核。"
        new_text = "在长上下文注意力计算中，我们选用了 PagedAttention 作为底层内核。"
        decision = classify_chunk_change(
            _make_old_chunk("选型", old_text),
            _make_new_chunk("选型", new_text),
            known_entities={"FlashAttention", "PagedAttention"},
        )
        assert decision.level == "T2"
        assert "实体" in decision.reason

    def test_blind_spot_anchor_text_cumulative_drift(self):
        anchor = (
            "本文档记录本地知识库系统的核心架构设计原则，"
            "包括单一真相源存储、后台守护进程、混合检索以及图谱维护等关键模块。"
        )
        old_chunk = _make_old_chunk("架构", anchor)

        # Simulate 5 consecutive small edits while anchor_text stays fixed
        ed1 = (
            "本文档阐述本地知识库系统的核心架构设计原则，"
            "包括单一真相源存储、后台守护进程、混合检索以及图谱维护等关键模块。"
        )
        ed5 = (
            "本指南系统阐述分布式文档引擎的整体研发架构范式，"
            "涵盖云端对象持久化、异步任务队列、语义召回以及知识网络治理等核心组件。"
        )
        # First tiny edit relative to anchor may be T1a/T2, but after 5 cumulative edits
        # relative to the SAME anchor_text, it MUST escalate to T2!
        decision = classify_chunk_change(old_chunk, _make_new_chunk("架构", ed5))
        assert decision.level == "T2"

    def test_document_classification_m0_t0_t2_t3(self):
        md_v1 = """---
title: Attention 综述
zone: wiki
aliases: [注意力]
status: active
---

# Attention 综述

## 概述

注意力机制是现代大语言模型的核心组件。

## 优化方案

常见优化包括算子融合与内存分块计算。

## 总结

后续将继续跟踪新架构演进。
"""
        doc_v1 = parse_document("wiki/topics/attn.md", md_v1)
        old_doc_row = {
            "path": doc_v1.path,
            "zone": doc_v1.zone,
            "title": doc_v1.title,
            "aliases": doc_v1.aliases,
            "frontmatter": doc_v1.frontmatter,
            "status": doc_v1.status,
        }
        old_chunks = [
            {
                "chunk_id": f"cid-{c.seq}",
                "doc_path": doc_v1.path,
                "h2_title": c.h2_title,
                "seq": c.seq,
                "norm_sha256": c.norm_sha256,
                "anchor_text": c.text,
                "struct_sig": c.struct_sig,
                "qdrant_point_id": f"pt-{c.seq}",
            }
            for c in doc_v1.chunks
        ]

        # 1. M0: only frontmatter aliases changed, body unchanged
        md_m0 = md_v1.replace("aliases: [注意力]", "aliases: [注意力, Self-Attention]")
        plan_m0 = classify_document_change(
            old_doc_row, old_chunks, parse_document("wiki/topics/attn.md", md_m0)
        )
        assert plan_m0.level == "M0"
        assert plan_m0.metadata_changed is True
        assert len(plan_m0.chunks_to_reembed) == 0

        # 2. T0: pure section reorder + blank lines
        md_t0 = """---
title: Attention 综述
zone: wiki
aliases: [注意力]
status: active
---

# Attention 综述

## 优化方案

常见优化包括算子融合与内存分块计算。


## 概述

注意力机制是现代大语言模型的核心组件。

## 总结

后续将继续跟踪新架构演进。
"""
        plan_t0 = classify_document_change(
            old_doc_row, old_chunks, parse_document("wiki/topics/attn.md", md_t0)
        )
        assert plan_t0.level == "T0"
        assert len(plan_t0.chunks_to_reembed) == 0

        # 3. T2: only 1 of 3 chunks changed substantively (33% <= 40%)
        md_t2 = md_v1.replace(
            "常见优化包括算子融合与内存分块计算。",
            "常见优化包括算子融合与内存分块计算，显存带宽降低 60%。",
        )
        plan_t2 = classify_document_change(
            old_doc_row, old_chunks, parse_document("wiki/topics/attn.md", md_t2)
        )
        assert plan_t2.level == "T2"
        assert len(plan_t2.chunks_to_reembed) == 1

        # 4. T3: outline reorganized / >40% chunks substantively changed
        md_t3 = """---
title: Attention 综述
zone: wiki
aliases: [注意力]
status: active
---

# Attention 综述

## 全新数学推导

引入精确的矩阵分块公式 $O(N^2 d)$ 与在线 Softmax 归一化推导过程。

## 硬件感知内核设计

在 GPU Shared Memory 中执行 Warp 级并行归约以消除全局显存往返。

## 基准测试与吞吐对比

在 H100 上实测吞吐提升 3.2x，延迟下降 45%。
"""
        plan_t3 = classify_document_change(
            old_doc_row, old_chunks, parse_document("wiki/topics/attn.md", md_t3)
        )
        assert plan_t3.level == "T3"
        assert len(plan_t3.chunks_to_reembed) >= 2


# =============================================================================
# 4. Edge-Case & Branch Coverage Tests (Parser, StateDB, DiffEngine)
# =============================================================================


class TestCoreEdgeCases:
    def test_parser_frontmatter_helpers_and_edge_cases(self):
        from aiwiki.parser import (
            infer_zone,
            normalize_rel_path,
            render_frontmatter,
            replace_frontmatter,
            resolve_relative_path,
            split_frontmatter,
        )

        # normalize_rel_path & infer_zone
        assert normalize_rel_path("./wiki/a.md") == "wiki/a.md"
        assert normalize_rel_path("") == ""
        assert infer_zone("root-note.md", {"zone": "notes"}) == "notes"

        # resolve_relative_path edge cases
        assert resolve_relative_path("wiki/a.md", "") is None
        assert resolve_relative_path("wiki/a.md", "#section") is None
        assert resolve_relative_path("wiki/a.md", "https://example.com") is None
        assert resolve_relative_path("wiki/a.md", "?q=1") is None
        assert resolve_relative_path("wiki/a.md", "/notes/b.md") == "notes/b.md"
        assert resolve_relative_path("wiki/a.md", "../../../escape.md") is None

        # split_frontmatter / render_frontmatter / replace_frontmatter
        assert split_frontmatter("# No FM\n\nBody") == ({}, "# No FM\n\nBody")
        bad_yaml = "---\n: [invalid yaml\n---\nBody"
        assert split_frontmatter(bad_yaml) == ({}, bad_yaml)
        non_dict_yaml = "---\n- list_not_dict\n---\nBody"
        assert split_frontmatter(non_dict_yaml) == ({}, non_dict_yaml)
        assert split_frontmatter("---\n---\nBody") == ({}, "Body")
        assert render_frontmatter({}) == ""
        assert "title: Demo" in render_frontmatter({"title": "Demo"})
        assert replace_frontmatter("# Body", {}) == "# Body"
        prepended = replace_frontmatter("# Body", {"feishu_doc_token": "tok1"})
        assert prepended.startswith("---\nfeishu_doc_token: tok1\n---\n\n# Body")
        merged = replace_frontmatter("---\ntitle: A\n---\n\nBody", {"status": "draft"})
        fm_m, body_m = split_frontmatter(merged)
        assert fm_m == {"title": "A", "status": "draft"}
        assert body_m == "\nBody"

        # Oversized single paragraph (> max_chars) splits cleanly (both long-line & multi-line), and second H1 is preserved
        giant = "A" * 950 + "\n" + "B" * 300
        multiline_giant = "\n".join([f"Line {i} " + ("x" * 120) for i in range(6)])
        doc_giant = parse_document(
            "wiki/giant.md",
            f"# First H1\n\n# Second H1\n\n{giant}\n\n{multiline_giant}\n",
            max_chars=400,
        )
        assert doc_giant.title == "First H1"
        assert any("# Second H1" in c.text for c in doc_giant.chunks)
        assert all(len(c.text) <= 400 for c in doc_giant.chunks)

        # aliases string, fenced code headings, empty/angle links, display math & EN negation
        md = """---
title: Edge
aliases: "Alpha, Beta"
---

```python
# not h1
## not h2
```

$$E = mc^2$$
This must never fail.
[angle](<./sub/file.md>) [frag](#top) [[ ]] [[#only-heading]]
"""
        doc = parse_document("wiki/edge.md", md, known_entities={"", "  ", "Edge"})
        assert doc.aliases == ["Alpha", "Beta"]
        assert doc.title == "Edge"
        assert any(l.raw_target == "./sub/file.md" for l in doc.links)
        sig = extract_struct_sig("$$E=mc^2$$\n```py\nx=1\n```\nmust never fail", {"Edge", "  "})
        assert "MATH:" in sig and "FENCE:" in sig and "never" in sig

    def test_state_db_edge_cases_and_link_resolution(self, tmp_path: Path):
        db_file = tmp_path / "custom.db"
        docs_dir = tmp_path / "docs"
        (docs_dir / "attachments" / "img").mkdir(parents=True)
        (docs_dir / "attachments" / "img" / "pic.png").write_bytes(b"png")

        with StateDB(db_file) as db:
            db.upsert_document(
                "wiki/a.md",
                "wiki",
                "Doc A",
                ["AliasA"],
                "sha-a",
                {"title": "Doc A"},
                last_ai_sha256="ai-sha-1",
            )
            # Updating without last_ai_sha256 preserves previous value; set_last_ai_sha256 updates it directly
            db.upsert_document("wiki/a.md", "wiki", "Doc A", ["AliasA"], "sha-a2", {"title": "Doc A"})
            assert db.get_document("wiki/a.md")["last_ai_sha256"] == "ai-sha-1"
            db.set_last_ai_sha256("wiki/a.md", "ai-sha-2")
            assert db.get_document("wiki/a.md")["last_ai_sha256"] == "ai-sha-2"
            assert len(db.list_documents(zone="wiki", status="active")) == 1

            # Rename no-op (same path & non-existent source)
            assert db.rename_document("wiki/a.md", "wiki/a.md") == 0
            assert db.rename_document("wiki/nonexistent.md", "wiki/b.md") == 0

            # update_chunk_metadata with no allowed fields
            assert db.update_chunk_metadata("cid-none", bogus="x") is False

            # resolve_and_store_links covering md_link (with/without .md), attachment (relative + embed + no docs_dir), wikilink (.md)
            db.upsert_document("wiki/b.md", "wiki", "Doc B", [], "sha-b", {})
            rows = db.resolve_and_store_links(
                "wiki/a.md",
                [
                    ParsedLink(raw_target="./b.md", link_type="md_link"),
                    ParsedLink(raw_target="./b", link_type="md_link"),
                    ParsedLink(raw_target="./missing.md", link_type="md_link"),
                    ParsedLink(raw_target="../attachments/img/pic.png", link_type="attachment"),
                    ParsedLink(raw_target="pic.png", link_type="attachment"),
                    ParsedLink(raw_target="Doc B.md", link_type="wikilink"),
                ],
                docs_dir=docs_dir,
            )
            by_raw = {(r["raw_target"], r["link_type"]): r for r in rows}
            assert by_raw[("./b.md", "md_link")]["is_broken"] == 0
            assert by_raw[("./b", "md_link")]["dst_path"] == "wiki/b.md"
            assert by_raw[("./missing.md", "md_link")]["is_broken"] == 1
            assert by_raw[("../attachments/img/pic.png", "attachment")]["is_broken"] == 0
            assert by_raw[("pic.png", "attachment")]["is_broken"] == 0
            assert by_raw[("Doc B.md", "wikilink")]["dst_path"] == "wiki/b.md"

            # Without docs_dir attachment defaults to not broken
            rows_no_dir = db.resolve_and_store_links(
                "wiki/a.md",
                [
                    ParsedLink(raw_target="../attachments/img/pic.png", link_type="attachment"),
                    ParsedLink(raw_target="./missing.md", link_type="md_link"),
                    ParsedLink(raw_target="future.md", link_type="wikilink"),
                ],
                docs_dir=None,
            )
            assert rows_no_dir[0]["is_broken"] == 0

            # heal_broken_links for md_link (exact relative path only; no false bare-basename healing)
            db.upsert_document("notes/foo.md", "notes", "Foo", [], "sha-foo", {})
            db.replace_doc_links(
                "notes/foo.md",
                [{"raw_target": "./index.md", "dst_path": None, "link_type": "md_link", "is_broken": 1}],
            )
            db.upsert_document("wiki/topics/index.md", "wiki", "Topic Index", [], "sha-ti", {})
            assert db.heal_broken_links("wiki/topics/index.md") == 0  # must NOT heal notes/index.md!

            db.upsert_document("wiki/missing.md", "wiki", "Missing", [], "sha-m", {})
            assert db.heal_broken_links("wiki/missing.md") == 1
            db.upsert_document("wiki/future.md", "wiki", "Future", [], "sha-f", {})
            assert db.heal_broken_links("wiki/future.md") == 1

            # mark_inlinks_broken, rewrite_inlinks, get_outlinks & get_inlinks directly
            assert len(db.get_outlinks("wiki/a.md")) >= 2
            assert len(db.get_inlinks("wiki/missing.md", only_valid=True)) == 1
            assert len(db.get_inlinks("wiki/missing.md", only_valid=False)) == 1
            assert db.rewrite_inlinks("wiki/missing.md", "wiki/missing2.md") == 1
            assert db.mark_inlinks_broken("wiki/missing2.md") == 1

            # 2-hop neighbors + direction="both" + invalid direction fallback + list_orphans(zone)
            db.replace_doc_links(
                "wiki/a.md",
                [{"raw_target": "./b.md", "dst_path": "wiki/b.md", "link_type": "md_link", "is_broken": 0}],
            )
            db.replace_doc_links(
                "wiki/b.md",
                [{"raw_target": "./future.md", "dst_path": "wiki/future.md", "link_type": "md_link", "is_broken": 0}],
            )
            nbrs2 = db.get_neighbors("wiki/a.md", hops=2, direction="invalid")
            assert {n["path"] for n in nbrs2["neighbors"]} == {"wiki/b.md", "wiki/future.md"}
            assert len(db.list_orphans(zone="wiki")) >= 1

            # list_pending_impacts(status=None) + corrupted JSON resilience
            imp = db.add_pending_impact("create", "wiki/a.md", "{bad-json")
            all_imps = db.list_pending_impacts(status=None)
            assert any(i["id"] == imp and i["detail"] == {} for i in all_imps)

            # Corrupt aliases_json & frontmatter_json in SQLite directly to exercise fallback branches
            db._conn.execute(
                "UPDATE documents SET aliases_json = '{bad', frontmatter_json = '{bad' WHERE path = 'wiki/a.md'"
            )
            db._conn.commit()
            corrupt_doc = db.get_document("wiki/a.md")
            assert corrupt_doc["aliases"] == []
            assert corrupt_doc["frontmatter"] == {}
            db.get_known_entities()

    def test_diff_engine_edge_cases(self):
        from aiwiki.diff_engine import _char_bigrams, _get_anchor_text, _get_norm_sha, _set_jaccard, hybrid_token_jaccard

        # Helper edge cases
        pc = _make_new_chunk("H", "hello")
        assert _get_anchor_text(pc) == "hello"
        assert _get_norm_sha({"text": "hello"}) != ""
        assert _char_bigrams("") == set()
        assert _char_bigrams("a") == {"a"}
        assert _set_jaccard(set(), set()) == 1.0
        assert _set_jaccard({"a"}, set()) == 0.0
        assert hybrid_token_jaccard("", "") == 1.0
        assert hybrid_token_jaccard("abc", "") == 0.0
        assert hybrid_token_jaccard("word", "word") == 1.0

        # align_chunks with added + deleted + duplicate h2_title
        old_c = [
            _make_old_chunk("节", "第一段内容相同", seq=0, chunk_id="c1"),
            _make_old_chunk("节", "第二段旧内容", seq=1, chunk_id="c2"),
            _make_old_chunk("待删节", "完全无关将被删除的章节内容", seq=2, chunk_id="c3"),
        ]
        new_c = [
            _make_new_chunk("节", "第一段内容相同", seq=0),
            _make_new_chunk("节", "第二段新内容", seq=1),
            _make_new_chunk("新增节", "全新加入的独立章节内容", seq=2),
        ]
        aligned = align_chunks(old_c, new_c)
        types = {p.match_type for p in aligned}
        assert {"exact_h2", "added", "deleted"}.issubset(types)

        # T0 heading rename & T0 section move reasons
        d_rename = classify_chunk_change(
            _make_old_chunk("旧标题", "相同正文", seq=0),
            _make_new_chunk("新标题", "相同正文", seq=0),
        )
        assert d_rename.level == "T0" and "标题" in d_rename.reason

        d_move = classify_chunk_change(
            _make_old_chunk("标题", "相同正文", seq=0),
            _make_new_chunk("标题", "相同正文", seq=2),
        )
        assert d_move.level == "T0" and "移动" in d_move.reason

        # Stage 1 code_ops trigger (including multi-line fenced code block & display math)
        d_code = classify_chunk_change(
            _make_old_chunk("代码", "调用 `alpha()` 执行同步。"),
            _make_new_chunk("代码", "调用 `beta()` 执行同步。"),
        )
        assert d_code.level == "T2" and "代码" in d_code.reason

        d_fence = classify_chunk_change(
            _make_old_chunk("代码块", "说明文字很长用来防止字数稀释。\n```python\nmode = 'fast'\n```\n结尾。"),
            _make_new_chunk("代码块", "说明文字很长用来防止字数稀释。\n```python\nmode = 'safe'\n```\n结尾。"),
        )
        assert d_fence.level == "T2" and "代码" in d_fence.reason

        d_math = classify_chunk_change(
            _make_old_chunk("公式", "推导过程如下：\n$$\nL = a + b\n$$\n结束。"),
            _make_new_chunk("公式", "推导过程如下：\n$$\nL = a - b\n$$\n结束。"),
        )
        assert d_math.level == "T2" and "公式" in d_math.reason

        d_vol = classify_chunk_change(
            _make_old_chunk("扩写", "简短原始内容。"),
            _make_new_chunk("扩写", "简短原始内容。" + "新增大量补充背景描述文字内容" * 12),
        )
        assert d_vol.level == "T2" and "幅度超阈" in d_vol.reason

        long_sent = (
            "本文系统梳理了大规模语言模型推理引擎中的内存管理架构设计思路与工程实践细节，"
            "涵盖连续批处理调度策略分页键值缓存分配机制以及多卡张量并行通信拓扑优化等核心环节，"
            "旨在帮助研发工程师深入理解高吞吐低延迟推理服务背后的系统设计权衡与性能调优方法论"
        )
        d_t1a_pure = classify_chunk_change(
            _make_old_chunk("长句", long_sent + "与实践。"),
            _make_new_chunk("长句", long_sent + "和实践。"),
        )
        assert d_t1a_pure.level == "T1a" and d_t1a_pure.jaccard >= 0.90

        d_gz_t2 = classify_chunk_change(
            _make_old_chunk("灰区", "该推理框架通过分页机制高效管理键值缓存并降低显存碎片。"),
            _make_new_chunk("灰区", "该推理框架利用分页策略高效管理键值缓存并减少显存碎片。"),
            semantic_sim_fn=lambda a, b: 0.70,
        )
        assert d_gz_t2.level == "T2" and "灰区语义异动" in d_gz_t2.reason

        # classify_document_change: old_doc=None, links_changed M0, T1a/T1b doc rollup, added/deleted chunks
        doc_base = parse_document("wiki/d.md", "# Title\n\n## A\n\n" + long_sent + "与实践。\n")
        old_row = {
            "path": "wiki/d.md",
            "zone": "wiki",
            "title": "Title",
            "aliases": [],
            "frontmatter": {},
            "status": "active",
        }
        old_ch = [_make_old_chunk("A", long_sent + "与实践。", seq=0, chunk_id="c1")]

        plan_links_m0 = classify_document_change(
            old_row,
            old_ch,
            doc_base,
            old_links=[{"raw_target": "./other.md", "link_type": "md_link"}],
        )
        assert plan_links_m0.level == "M0" and plan_links_m0.links_changed is True

        doc_t1a = parse_document("wiki/d.md", "# Title\n\n## A\n\n" + long_sent + "和实践。\n")
        plan_t1a = classify_document_change(old_row, old_ch, doc_t1a)
        assert plan_t1a.level == "T1a" and len(plan_t1a.chunks_to_update_bm25) == 1

        old_gz = [_make_old_chunk("A", "该推理框架通过分页机制高效管理键值缓存并降低显存碎片。", seq=0)]
        doc_t1b = parse_document("wiki/d.md", "# Title\n\n## A\n\n该推理框架利用分页策略高效管理键值缓存并减少显存碎片。\n")
        plan_t1b = classify_document_change(old_row, old_gz, doc_t1b, semantic_sim_fn=lambda a, b: 0.96)
        assert plan_t1b.level == "T1b"

        plan_none_doc = classify_document_change(None, [], doc_base)
        assert plan_none_doc.metadata_changed is True and len(plan_none_doc.chunks_to_reembed) == 1

        # Regression (#59-1): mid-sentence 1-char typo in English -> T1a (not T2)
        d_mid_typo = classify_chunk_change(
            _make_old_chunk(
                "Background",
                "Large language model decoding is typically memory bandwidth bound on modern accelerator hardware.",
            ),
            _make_new_chunk(
                "Background",
                "Large language model decoding is typicaly memory bandwidth bound on modern accelerator hardware.",
            ),
        )
        assert d_mid_typo.level == "T1a"

        # Regression (#59-2): link-target-only edit -> M0 (0 re-embed, links_changed=True)
        md_link_old = "# Reading\n\n## Links\n\nDeep dive in [KV Cache](../wiki/topics/kv-cache.md) and [[KV Cache]].\n"
        md_link_new = "# Reading\n\n## Links\n\nDeep dive in [KV Cache](../wiki/topics/kv-cache-management.md) and [[KV Cache]].\n"
        doc_link_old = parse_document("notes/reading.md", md_link_old)
        doc_link_new = parse_document("notes/reading.md", md_link_new)
        old_link_row = {
            "path": doc_link_old.path,
            "zone": doc_link_old.zone,
            "title": doc_link_old.title,
            "aliases": doc_link_old.aliases,
            "frontmatter": doc_link_old.frontmatter,
            "status": doc_link_old.status,
        }
        old_link_chunks = [
            {
                "chunk_id": "c-lk",
                "doc_path": doc_link_old.path,
                "h2_title": c.h2_title,
                "seq": c.seq,
                "norm_sha256": c.norm_sha256,
                "anchor_text": c.text,
                "struct_sig": c.struct_sig,
                "qdrant_point_id": "pt-lk",
            }
            for c in doc_link_old.chunks
        ]
        old_links_list = [{"raw_target": l.raw_target, "link_type": l.link_type} for l in doc_link_old.links]
        plan_link_only = classify_document_change(
            old_link_row, old_link_chunks, doc_link_new, old_links=old_links_list
        )
        assert plan_link_only.level == "M0"
        assert plan_link_only.links_changed is True
        assert len(plan_link_only.chunks_to_reembed) == 0

