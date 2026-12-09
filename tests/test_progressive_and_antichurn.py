"""Tests for parallel L3 -> (smart) -> L2 -> L1 cascading updates and pure-SQLite summaries."""

from __future__ import annotations

from pathlib import Path
import threading

from aiwiki.parser import FoldUnit, ParsedDocumentTree
from aiwiki.progressive import (
    build_catalog_view,
    build_document_outline,
    index_vault,
    read_document,
)


def _build_multi_section_doc(
    *,
    h3_a_body: str | None = None,
    h3_b_body: str | None = None,
    h3_c_body: str | None = None,
) -> str:
    sec_a = h3_a_body or (
        "MHA 中每个 Query 头都拥有独立的 Key 与 Value 投影权重矩阵，表达能力完整，但推理期 KV Cache 显存占用随头数线性增长。" * 6
    )
    sec_b = h3_b_body or (
        "GQA 将 Query 头划分为若干组，每组共享同一套 Key/Value 头，在保持接近 MHA 精度的同时成倍降低解码期 HBM 带宽读取。" * 6
    )
    sec_c = h3_c_body or (
        "MLA 利用低秩潜在向量压缩 KV Cache，并通过解耦 RoPE 位置编码实现推理期矩阵吸收优化，大幅降低长上下文推理显存。" * 6
    )
    return (
        "---\n"
        "title: 注意力与 KV 压缩机制\n"
        "tags: [attention, kv-cache]\n"
        "---\n\n"
        "# 注意力与 KV 压缩机制\n\n"
        "简短导语：梳理 MHA、GQA 与 MLA 的核心工程差异。\n\n"
        "## 一、头共享结构\n\n"
        f"### 1. MHA 标准多头\n{sec_a}\n\n"
        f"### 2. GQA 分组共享\n{sec_b}\n\n"
        "## 二、低秩压缩\n\n"
        f"### 1. MLA 潜在压缩\n{sec_c}\n"
    )


def test_cascading_l3_l2_l1_and_pure_sqlite_storage(temp_vault: Path) -> None:
    sec_calls: list[list[str]] = []
    doc_calls: list[str] = []
    embed_calls: list[str] = []

    def fake_sec_summarizer(doc_title: str, units: list[FoldUnit]) -> dict[str, str]:
        sec_calls.append([u.section_key for u in units])
        return {u.section_key: f"摘要[{u.title}]: len={u.char_count}" for u in units}

    def fake_doc_summarizer(tree: ParsedDocumentTree, sec_map: dict[str, str]) -> str:
        doc_calls.append(tree.path)
        return f"全文摘要[{tree.title}]: 共{len(tree.h2_titles)}章"

    def fake_embed(text: str) -> list[float]:
        embed_calls.append(text)
        return [1.0, 0.5, 0.25, 0.125]

    doc_file = temp_vault / "docs" / "papers" / "attention.md"
    doc_file.parent.mkdir(parents=True, exist_ok=True)
    doc_file.write_text(_build_multi_section_doc(), encoding="utf-8")

    # 1. Initial index: summarizes all 3 H3s + cascades to L1 summary & embedding in SQLite (zero catalog.md in docs/)
    res1 = index_vault(
        temp_vault,
        section_summarizer=fake_sec_summarizer,
        doc_summarizer=fake_doc_summarizer,
        embed_fn=fake_embed,
    )
    assert res1["created"] == ["papers/attention.md"]
    assert res1["stats"]["sections_summarized"] == 3
    assert len(doc_calls) == 1
    assert len(embed_calls) == 1
    assert not (temp_vault / "docs" / "catalog.md").exists()

    cat_view = build_catalog_view(temp_vault)
    assert cat_view["total_docs"] == 1
    assert "papers/attention.md" in cat_view["catalog_markdown"]
    assert "全文摘要[注意力与 KV 压缩机制]" in cat_view["catalog_markdown"]

    # 2. Unchanged file SHA-256 short-circuit -> 0 calls
    sec_calls.clear()
    doc_calls.clear()
    embed_calls.clear()
    res2 = index_vault(
        temp_vault,
        section_summarizer=fake_sec_summarizer,
        doc_summarizer=fake_doc_summarizer,
        embed_fn=fake_embed,
    )
    assert res2["skipped"] == ["papers/attention.md"]
    assert sec_calls == []
    assert doc_calls == []
    assert embed_calls == []

    # 3. Minor typo edit in L3 -> smart check does NOT update L2 -> L1 is NOT updated either (0 calls)
    tweaked_a = (
        "MHA 中每个 Query 头都拥有独立的 Key 与 Value 投影权重矩阵，表达能力完整，但推理期 KV Cache 显存占用随头数线性增加！"
        + ("MHA 中每个 Query 头都拥有独立的 Key 与 Value 投影权重矩阵，表达能力完整，但推理期 KV Cache 显存占用随头数线性增长。" * 5)
    )
    doc_file.write_text(_build_multi_section_doc(h3_a_body=tweaked_a), encoding="utf-8")
    res3 = index_vault(
        temp_vault,
        section_summarizer=fake_sec_summarizer,
        doc_summarizer=fake_doc_summarizer,
        embed_fn=fake_embed,
    )
    assert res3["stats"]["sections_summarized"] == 0
    assert res3["stats"]["sections_reused_minor"] == 1
    assert res3["stats"]["l1_summaries_generated"] == 0
    assert sec_calls == []
    assert doc_calls == []
    assert embed_calls == []

    # 4. Substantive edit to 1 H3 -> updates ONLY that 1 L2 section, AND unconditionally cascades to update L1!
    rewritten_a = (
        "完全重写第 1 小节：详细推导多头注意力在 Tensor Parallel 切分下的 AllReduce 通信开销与显存带宽瓶颈分析。" * 5
    )
    doc_file.write_text(_build_multi_section_doc(h3_a_body=rewritten_a), encoding="utf-8")
    res4 = index_vault(
        temp_vault,
        section_summarizer=fake_sec_summarizer,
        doc_summarizer=fake_doc_summarizer,
        embed_fn=fake_embed,
    )
    assert sec_calls == [["h3:一、头共享结构 > 1. MHA 标准多头"]]
    assert res4["stats"]["sections_summarized"] == 1
    assert res4["stats"]["l1_summaries_generated"] == 1
    assert len(doc_calls) == 1
    assert len(embed_calls) == 1

    # 5. Verify Level-2 outline and Level-3 targeted raw read
    outline = build_document_outline(temp_vault, "papers/attention.md")
    assert outline["indexed"] is True
    assert '### 1. MHA 标准多头 [section: "一、头共享结构 > 1. MHA 标准多头"' in outline["outline_markdown"]

    l3_sec = read_document(
        temp_vault,
        "papers/attention.md",
        section="一、头共享结构 > 1. MHA 标准多头",
    )
    assert "Tensor Parallel" in l3_sec["content"]
    assert "GQA" not in l3_sec["content"]

    # 6. Deleting file clears it from SQLite catalog
    doc_file.unlink()
    res5 = index_vault(
        temp_vault,
        section_summarizer=fake_sec_summarizer,
        doc_summarizer=fake_doc_summarizer,
        embed_fn=fake_embed,
    )
    assert res5["deleted"] == ["papers/attention.md"]
    assert build_catalog_view(temp_vault)["total_docs"] == 0


def test_parallel_multi_document_indexing_and_drift_guard(temp_vault: Path) -> None:
    lock = threading.Lock()
    seen_threads: set[int] = set()
    sec_calls: list[str] = []

    def thread_safe_sec_sum(doc_title: str, units: list[FoldUnit]) -> dict[str, str]:
        with lock:
            seen_threads.add(threading.get_ident())
            sec_calls.extend(f"{doc_title}:{u.section_key}" for u in units)
        return {u.section_key: f"Summary for {u.title}" for u in units}

    for i in range(6):
        p = temp_vault / "docs" / "notes" / f"doc-{i}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            f"# Doc {i}\n\n## Core\n\n### Detail {i}\n"
            + (f"Document {i} detailed technical mechanism explanation sentence. " * 10)
            + "\n",
            encoding="utf-8",
        )

    res = index_vault(
        temp_vault,
        workers=4,
        section_summarizer=thread_safe_sec_sum,
        doc_summarizer=lambda tree, _m: f"Doc summary {tree.title}",
        embed_fn=lambda _t: [1.0, 0.0],
    )
    assert len(res["created"]) == 6
    assert res["workers"] == 4
    assert build_catalog_view(temp_vault)["total_docs"] == 6

    # Cumulative minor-edit drift guard on tp.md
    sec_calls.clear()
    nums_cn = ("一", "二", "三", "四", "五", "六", "七", "八", "九", "十")
    sentences = [
        f"第{n}条核心结论：在分布式张量并行通信中通过重叠矩阵计算与集合通信隐藏全局同步延迟。"
        for n in nums_cn
    ]
    tp_path = temp_vault / "docs" / "tp.md"
    tp_path.write_text(
        "# 张量并行优化\n\n## 通信重叠\n\n### 原始小节\n" + "\n".join(sentences) + "\n",
        encoding="utf-8",
    )
    index_vault(
        temp_vault,
        section_summarizer=thread_safe_sec_sum,
        doc_summarizer=lambda tree, _m: "L1",
        embed_fn=lambda _t: [1.0, 0.0],
    )
    sec_calls.clear()

    # Pure H3 heading rename -> 0 L2 LLM calls (SHA reuse), claimed so sections_deleted=False -> 0 L1 calls!
    tp_path.write_text(
        "# 张量并行优化\n\n## 通信重叠\n\n### 重命名小节\n" + "\n".join(sentences) + "\n",
        encoding="utf-8",
    )
    res_rename = index_vault(
        temp_vault,
        section_summarizer=thread_safe_sec_sum,
        doc_summarizer=lambda tree, _m: "L1",
        embed_fn=lambda _t: [1.0, 0.0],
    )
    assert res_rename["stats"]["sections_reused_exact"] == 1
    assert res_rename["stats"]["l1_summaries_generated"] == 0
    assert sec_calls == []

    # 1 of 10 sentences prose-edited (~9%, no redline tokens) -> minor reuse (0 LLM calls);
    # 3 of 10 sentences edited -> crosses cumulative similarity threshold!
    cur = list(sentences)
    cur[0] = "第一条全新结论：采用环形点对点流水发送键值分块以彻底消除全局同步等待阻塞。"
    tp_path.write_text(
        "# 张量并行优化\n\n## 通信重叠\n\n### 重命名小节\n" + "\n".join(cur) + "\n",
        encoding="utf-8",
    )
    assert (
        index_vault(
            temp_vault,
            section_summarizer=thread_safe_sec_sum,
            doc_summarizer=lambda tree, _m: "L1",
            embed_fn=lambda _t: [1.0, 0.0],
        )["stats"]["sections_reused_minor"]
        == 1
    )
    assert sec_calls == []

    cur[1] = "第二条全新结论：在新一代硬件架构上结合异步张量拷贝与线程束特化流水线技术。"
    cur[2] = "第三条全新结论：引入低精度量化通信缓冲区将跨节点高速互联网络传输流量减半。"
    tp_path.write_text(
        "# 张量并行优化\n\n## 通信重叠\n\n### 重命名小节\n" + "\n".join(cur) + "\n",
        encoding="utf-8",
    )
    res_drift = index_vault(
        temp_vault,
        section_summarizer=thread_safe_sec_sum,
        doc_summarizer=lambda tree, _m: "L1",
        embed_fn=lambda _t: [1.0, 0.0],
    )
    assert res_drift["stats"]["sections_summarized"] == 1
    assert res_drift["stats"]["l1_summaries_generated"] == 1


def test_smart_l2_redline_guard_and_fuzzy_move_alignment(temp_vault: Path) -> None:
    sec_calls: list[list[str]] = []
    doc_calls: list[str] = []

    def fake_sec_sum(doc_title: str, units: list[FoldUnit]) -> dict[str, str]:
        sec_calls.append([u.section_key for u in units])
        return {u.section_key: f"摘要:{u.title}" for u in units}

    def fake_doc_sum(tree: ParsedDocumentTree, _m: dict[str, str]) -> str:
        doc_calls.append(tree.path)
        return "L1"

    def _render_doc(
        h3_title: str,
        *,
        neg_word: str = "不",
        speedup: str = "3.2x",
        formula: str = r"\frac{QK^T}{\sqrt{d}}",
        code_flag: str = "causal=True",
        code_comment: str = "# initial comment",
        idiom_phrase: str = "该内核在长序列场景下表现非常稳定，并在不少实际业务负载中经过验证。",
        img_url: str = "../attachments/fa/wb-11111111.png",
        bold_wrap: bool = False,
    ) -> str:
        core_term = "**分块在线重缩放**" if bold_wrap else "分块在线重缩放"
        body = (
            f"FlashAttention 利用片上高速缓存执行{core_term}，因此{neg_word}改变注意力机制原有的浮点运算复杂度，"
            f"在主流长上下文推理任务中端到端吞吐提升 {speedup}。\n"
            f"核心缩放点积定义为 ${formula}$，工程调用默认开启 `{code_flag}` 参数以保证自回归掩码语义正确。\n"
            f"{idiom_phrase}\n"
            + ("通过将外层循环绑定在查询分块上并延迟全局归一化写回，显著削减高带宽显存往返读写流量。" * 4)
            + f"\n![架构白板]({img_url})\n"
            f"```python\n{code_comment}\nout = flash_attn_func(q, k, v)\n```\n"
        )
        return f"# FlashAttention 笔记\n\n## 核心机制\n\n### {h3_title}\n{body}"

    doc_file = temp_vault / "docs" / "fa.md"
    doc_file.write_text(_render_doc("1. 访存与复杂度分析"), encoding="utf-8")

    index_vault(
        temp_vault,
        section_summarizer=fake_sec_sum,
        doc_summarizer=fake_doc_sum,
        embed_fn=lambda _t: [1.0, 0.0],
    )
    assert len(sec_calls) == 1 and len(doc_calls) == 1
    sec_calls.clear()
    doc_calls.clear()

    # --- 防误报 1: Bolding text in Obsidian + image hash rename -> L0 exact reuse (0 LLM) ---
    doc_file.write_text(
        _render_doc(
            "1. 访存与复杂度分析",
            bold_wrap=True,
            img_url="../attachments/fa/wb-99999999.png",
        ),
        encoding="utf-8",
    )
    r_fp1 = index_vault(
        temp_vault,
        section_summarizer=fake_sec_sum,
        doc_summarizer=fake_doc_sum,
        embed_fn=lambda _t: [1.0, 0.0],
    )
    assert r_fp1["stats"]["sections_reused_exact"] == 1
    assert sec_calls == [] and doc_calls == []

    # --- 防误报 2: Rename H3 heading + safe idiom edit ('非常/不少' -> '十分/许多') + code comment tweak ---
    # Must match via Pass 2 fuzzy move alignment with 0 L2 calls AND 0 L1 calls!
    doc_file.write_text(
        _render_doc(
            "1. HBM 访存与复杂度推导（已改标题）",
            idiom_phrase="该算子在长序列场景下表现十分稳定，并在许多实际线上负载中经过验证。",
            code_comment="# updated comment only, executable code unchanged",
        ),
        encoding="utf-8",
    )
    r_fp2 = index_vault(
        temp_vault,
        section_summarizer=fake_sec_sum,
        doc_summarizer=fake_doc_sum,
        embed_fn=lambda _t: [1.0, 0.0],
    )
    assert r_fp2["stats"]["sections_reused_fuzzy_move"] == 1
    assert r_fp2["stats"]["sections_summarized"] == 0
    assert r_fp2["stats"]["l1_summaries_generated"] == 0
    assert sec_calls == [] and doc_calls == []

    # --- 防漏报 1: Deleting single negation char '不' (99.8% similar!) MUST trigger Red-Line Veto ---
    doc_file.write_text(
        _render_doc("1. HBM 访存与复杂度推导（已改标题）", neg_word=""),
        encoding="utf-8",
    )
    r_fn1 = index_vault(
        temp_vault,
        section_summarizer=fake_sec_sum,
        doc_summarizer=fake_doc_sum,
        embed_fn=lambda _t: [1.0, 0.0],
    )
    assert r_fn1["stats"]["sections_redline_vetoed"] == 1
    assert r_fn1["stats"]["sections_summarized"] == 1
    assert r_fn1["stats"]["l1_summaries_generated"] == 1
    sec_calls.clear()
    doc_calls.clear()

    # --- 防漏报 2: Benchmark number change ('3.2x' -> '1.4x') MUST trigger Red-Line Veto ---
    doc_file.write_text(
        _render_doc("1. HBM 访存与复杂度推导（已改标题）", neg_word="", speedup="1.4x"),
        encoding="utf-8",
    )
    r_fn2 = index_vault(
        temp_vault,
        section_summarizer=fake_sec_sum,
        doc_summarizer=fake_doc_sum,
        embed_fn=lambda _t: [1.0, 0.0],
    )
    assert r_fn2["stats"]["sections_redline_vetoed"] == 1
    assert r_fn2["stats"]["sections_summarized"] == 1

    # --- 防漏报 3: Formula change ('\sqrt{d}' -> 'd') MUST trigger Red-Line Veto ---
    doc_file.write_text(
        _render_doc(
            "1. HBM 访存与复杂度推导（已改标题）",
            neg_word="",
            speedup="1.4x",
            formula=r"\frac{QK^T}{d}",
        ),
        encoding="utf-8",
    )
    r_fn3 = index_vault(
        temp_vault,
        section_summarizer=fake_sec_sum,
        doc_summarizer=fake_doc_sum,
        embed_fn=lambda _t: [1.0, 0.0],
    )
    assert r_fn3["stats"]["sections_redline_vetoed"] == 1

    # --- 防漏报 4: Code parameter flip ('causal=True' -> 'causal=False') MUST trigger Red-Line Veto ---
    doc_file.write_text(
        _render_doc(
            "1. HBM 访存与复杂度推导（已改标题）",
            neg_word="",
            speedup="1.4x",
            formula=r"\frac{QK^T}{d}",
            code_flag="causal=False",
        ),
        encoding="utf-8",
    )
    r_fn4 = index_vault(
        temp_vault,
        section_summarizer=fake_sec_sum,
        doc_summarizer=fake_doc_sum,
        embed_fn=lambda _t: [1.0, 0.0],
    )
    assert r_fn4["stats"]["sections_redline_vetoed"] == 1
