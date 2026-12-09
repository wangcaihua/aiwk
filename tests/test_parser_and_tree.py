"""Unit tests for code-fence-aware heading tree parsing, folding units, and ambiguous section resolution."""

from __future__ import annotations

import pytest

from aiwiki.parser import (
    AmbiguousSectionError,
    is_indexable_doc_rel_path,
    normalize_section_text,
    parse_document_tree,
    resolve_section_node,
)


def test_code_fences_and_duplicate_h3_disambiguation() -> None:
    md = (
        "---\n"
        "title: Flash Attention Triton\n"
        "tags: [triton, gpu]\n"
        "aliases: [FA-Triton]\n"
        "---\n\n"
        "# Flash Attention Triton\n\n"
        "简短导语说明。\n\n"
        "## Forward计算\n\n"
        "### CTA与数据划分\n"
        "短小节直接内联。\n\n"
        "### 内层计算\n"
        + ("Forward 内层循环使用在线 Softmax 流式维护 m_i 与 l_i 状态。" * 12)
        + "\n\n"
        "```python\n"
        "# write back O (this is a comment inside code, NOT an H1!)\n"
        "### also not an H3\n"
        "tl.store(o_ptrs, acc)\n"
        "```\n\n"
        "#### Mask with TS\n"
        "时间戳掩码逻辑。\n\n"
        "#### Skip Connection\n"
        "全掩码行跳过防 NaN。\n\n"
        "## Backward计算\n\n"
        "### 内层计算\n"
        + ("Backward 重计算阶段利用保存的 logsumexp 避免物化 N^2 矩阵并计算 dQ/dK/dV。" * 10)
        + "\n"
    )

    tree = parse_document_tree("sources/triton-fa.md", md)
    assert tree.title == "Flash Attention Triton"
    assert tree.top_dir == "sources"
    assert tree.tags == ["triton", "gpu"]
    assert tree.aliases == ["FA-Triton"]
    assert tree.h2_titles == ["Forward计算", "Backward计算"]

    heading_titles = [h.title for h in tree.headings]
    assert "write back O (this is a comment inside code, NOT an H1!)" not in heading_titles
    assert "also not an H3" not in heading_titles

    # Check H3 subtree folding and H4 subheading collection
    by_key = {u.section_key: u for u in tree.fold_units}
    short_h3 = by_key["h3:Forward计算 > CTA与数据划分"]
    assert short_h3.needs_summary is False

    long_fwd_h3 = by_key["h3:Forward计算 > 内层计算"]
    assert long_fwd_h3.needs_summary is True
    assert long_fwd_h3.subheadings == ["Mask with TS", "Skip Connection"]
    assert "tl.store(o_ptrs, acc)" in long_fwd_h3.raw_text

    # Ambiguous short query raises AmbiguousSectionError with candidate breadcrumb paths
    with pytest.raises(AmbiguousSectionError) as exc_info:
        resolve_section_node(tree, "内层计算")
    assert exc_info.value.candidates == [
        "Forward计算 > 内层计算",
        "Backward计算 > 内层计算",
    ]

    # Disambiguated breadcrumb queries resolve cleanly
    fwd_node = resolve_section_node(tree, "Forward计算 > 内层计算")
    assert fwd_node.heading_path == "Forward计算 > 内层计算"
    assert "#### Mask with TS" in fwd_node.subtree_text

    bwd_node = resolve_section_node(tree, "Backward > 内层计算")
    assert bwd_node.heading_path == "Backward计算 > 内层计算"
    assert "logsumexp" in bwd_node.subtree_text


def test_long_h2_without_h3_becomes_summarizable_fold_unit() -> None:
    md = (
        "# KV Cache 机制\n\n"
        "## 无 H3 的长章节\n\n"
        + ("自回归解码每步只输入 1 个新 token，缓存历史 K/V 张量以显存换计算开销。" * 16)
        + "\n"
    )
    tree = parse_document_tree("kv-cache.md", md)
    assert tree.top_dir == ""
    assert len(tree.h2_blocks) == 1
    direct_u = tree.h2_blocks[0].direct_unit
    assert direct_u is not None
    assert direct_u.needs_summary is True
    assert direct_u.heading_path == "无 H3 的长章节"


def test_indexable_path_filtering_and_normalization() -> None:
    assert is_indexable_doc_rel_path("attachments/foo/bar.md") is False
    assert is_indexable_doc_rel_path(".obsidian/workspace.md") is False
    assert is_indexable_doc_rel_path(".hidden.md") is False
    assert is_indexable_doc_rel_path("papers/flash-attention.md") is True
    assert is_indexable_doc_rel_path("root-note.md") is True

    a = "Hello，World！  [Link](https://example.com/a)  \n\n* item 1\n"
    b = "Hello, World! [Link](https://example.com/b)\n- item 1\n"
    assert normalize_section_text(a) == normalize_section_text(b)
