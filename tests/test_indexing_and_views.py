"""Comprehensive unit & integration tests for aiwiki.indexing and aiwiki.views."""

from __future__ import annotations

from pathlib import Path
import threading

import pytest

from aiwiki.errors import (
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    VaultNotInitializedError,
)
from aiwiki.indexing import (
    IndexStats,
    SectionMatcher,
    check_similarity_threshold,
    clean_one_line_summary,
    default_batch_section_summarizer,
    default_doc_summarizer,
    fallback_extractive_summary,
    index_vault,
    is_minor_text_edit,
    process_single_document,
    text_similarity,
)
import aiwiki.indexing.summarizers as summarizers_mod
from aiwiki.parsing import FoldKind, FoldUnit, parse_document_tree
from aiwiki.settings import IndexingSettings, Settings
from aiwiki.storage import IndexStore, SectionRecord
from aiwiki.views import (
    build_catalog_view,
    build_document_outline,
    read_document,
    render_catalog_markdown,
)


def _make_unit(
    section_key: str,
    raw_text: str,
    *,
    heading_path: str | None = None,
    kind: FoldKind = FoldKind.H3_SUBTREE,
    level: int = 3,
    title: str = "Sec",
    needs_summary: bool = True,
    subheadings: list[str] | None = None,
) -> FoldUnit:
    return FoldUnit(
        section_key=section_key,
        heading_path=heading_path or section_key,
        kind=kind,
        level=level,
        title=title,
        start_line=1,
        end_line=10,
        raw_text=raw_text,
        char_count=len(raw_text),
        needs_summary=needs_summary,
        subheadings=list(subheadings or []),
    )


def _make_cached_sec(
    unit: FoldUnit,
    summary: str = "Cached summary",
    *,
    is_summarized: bool = True,
) -> SectionRecord:
    return SectionRecord(
        section_key=unit.section_key,
        heading_path=unit.heading_path,
        level=unit.level,
        anchor_norm_sha=unit.norm_sha256,
        anchor_norm_text=unit.norm_text,
        char_count=unit.char_count,
        is_summarized=is_summarized,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# aiwiki.indexing.antichurn tests
# ---------------------------------------------------------------------------


def test_similarity_and_minor_edit_branches() -> None:
    assert text_similarity("abc", "abc") == 1.0
    assert text_similarity("", "abc") == 0.0
    assert text_similarity("abc", "") == 0.0
    assert 0.0 < text_similarity("prefix_mid1_suffix", "prefix_mid2_suffix") < 1.0

    # check_similarity_threshold branches:
    # 1) exact equal
    assert check_similarity_threshold("hello", "hello") == 1.0
    # 2) empty
    assert check_similarity_threshold("", "hello") is None
    assert check_similarity_threshold("hello", "") is None
    # 3) len_delta prune
    assert check_similarity_threshold("a" * 100, "a" * 70, max_len_delta=0.15) is None
    # 4) real_quick_ratio prune (len_delta passes, but real_quick_ub < min_similarity)
    assert (
        check_similarity_threshold("a" * 100, "a" * 85, min_similarity=0.95, max_len_delta=0.20)
        is None
    )
    # 5) quick_ratio prune (same lengths -> real_quick_ub=1.0, disjoint chars -> quick_ub=0.0)
    assert check_similarity_threshold("a" * 50, "b" * 50, min_similarity=0.88) is None
    # 6) quick_ratio passes (multiset identical -> quick_ub=1.0), exact sim < min_similarity
    assert (
        check_similarity_threshold(
            "abcdefghij" * 5, "jihgfedcba" * 5, min_similarity=0.88, max_len_delta=0.15
        )
        is None
    )
    # 7) exact match >= min_similarity
    sim = check_similarity_threshold("hello world test string", "hello world text string", min_similarity=0.85)
    assert sim is not None and sim >= 0.85

    # is_minor_text_edit with check_redlines=True vs False
    base = "The batch size is 32 and latency stays low across multiple runs in steady state."
    num_changed = "The batch size is 64 and latency stays low across multiple runs in steady state."
    assert is_minor_text_edit(base, num_changed, check_redlines=True) is False
    assert is_minor_text_edit(base, num_changed, check_redlines=False) is True
    assert is_minor_text_edit(base, "completely different text here", check_redlines=False) is False


def test_section_matcher_all_passes_and_stats() -> None:
    prose_a = (
        "Distributed tensor parallelism partitions attention heads across GPUs and overlaps "
        "all-reduce communication with downstream MLP matrix multiplications cleanly."
    )
    prose_b = (
        "Pipeline parallelism splits transformer layers across stages and schedules microbatches "
        "in a one-forward-one-backward order to keep activation memory bounded."
    )
    prose_dup = (
        "Checkpoint activation recomputation trades extra backward compute for lower peak VRAM "
        "footprint during long-sequence pretraining runs across clusters."
    )
    prose_redline = (
        "Mixed precision training uses bf16 weights with fp32 master parameters and achieves "
        "high throughput without gradient underflow across deep networks."
    )

    u_inline_keep = _make_unit("h3:InlineKeep", "Short inline note.", needs_summary=False)
    u_inline_chg = _make_unit("h3:InlineChg", "Initial short text.", needs_summary=False)
    u_inline_new = _make_unit("h3:InlineNew", "Brand new short note.", needs_summary=False)
    u_exact = _make_unit("h3:Exact", prose_a)
    u_moved_sha = _make_unit("h3:MovedExact", prose_b)
    u_dup1 = _make_unit("h3:DupA", prose_dup)
    u_dup2 = _make_unit("h3:DupB", prose_dup)
    u_minor = _make_unit("h3:Minor", prose_a + " Extra words.")
    u_rewrite = _make_unit("h3:Rewrite", "Completely rewritten section about compiler passes and IR lowering.")
    u_fuzzy_move = _make_unit("h3:FuzzyRenamed", prose_b + " Refined wording.")
    u_redline = _make_unit("h3:Redline", prose_redline.replace("bf16", "fp8"))

    old_sections = {
        "h3:InlineKeep": _make_cached_sec(u_inline_keep, "Short inline note.", is_summarized=False),
        "h3:InlineChg": _make_cached_sec(u_inline_chg, "Initial short text.", is_summarized=False),
        "h3:Exact": _make_cached_sec(u_exact, "Sum exact"),
        "h3:OldExactMoved": _make_cached_sec(u_moved_sha, "Sum moved sha"),
        "h3:OldDup1": _make_cached_sec(u_dup1, "Sum dup 1"),
        "h3:OldDup2": _make_cached_sec(u_dup2, "Sum dup 2"),
        "h3:Minor": _make_cached_sec(_make_unit("h3:Minor", prose_a), "Sum minor"),
        "h3:Rewrite": _make_cached_sec(_make_unit("h3:Rewrite", prose_a), "Sum rewrite"),
        "h3:OldFuzzy": _make_cached_sec(_make_unit("h3:OldFuzzy", prose_b), "Sum fuzzy"),
        "h3:Redline": _make_cached_sec(_make_unit("h3:Redline", prose_redline), "Sum redline"),
        "h3:Deleted": _make_cached_sec(_make_unit("h3:Deleted", prose_a), "Sum deleted"),
    }

    # Modify u_inline_chg substantively
    u_inline_chg_mod = _make_unit("h3:InlineChg", "Totally changed inline text!", needs_summary=False)
    u_new_long = _make_unit("h3:BrandNew", "Brand new long section body that was never indexed before.")

    matcher = SectionMatcher(old_sections, has_existing_doc=True, indexing=IndexingSettings())
    dirty = matcher.match(
        [
            u_inline_keep,
            u_inline_chg_mod,
            u_inline_new,
            u_exact,
            u_moved_sha,
            u_dup1,
            u_dup2,
            u_minor,
            u_rewrite,
            u_fuzzy_move,
            u_redline,
            u_new_long,
        ]
    )

    assert matcher.inline_substantive_changed is True
    assert matcher.stats.sections_inline_short == 3
    # exact same path (1) + exact sha move (1) + 2 duplicate sha moves (2) = 4
    assert matcher.stats.sections_reused_exact == 4
    assert matcher.stats.sections_reused_minor == 1
    assert matcher.stats.sections_reused_fuzzy_move == 1
    assert matcher.stats.sections_redline_vetoed == 1

    dirty_keys = {u.section_key for u in dirty}
    assert dirty_keys == {"h3:Rewrite", "h3:Redline", "h3:BrandNew"}
    # Rewrite was claimed (so not deleted); h3:Deleted remains unclaimed
    assert matcher.deleted_keys() == {"h3:Deleted"}

    # IndexStats add_inplace & to_dict
    extra = IndexStats(sections_summarized=2, l1_summaries_generated=1, l1_embeddings_generated=1)
    matcher.stats.add_inplace(extra)
    d = matcher.stats.to_dict()
    assert d["sections_summarized"] == 2
    assert d["l1_summaries_generated"] == 1


# ---------------------------------------------------------------------------
# aiwiki.indexing.summarizers tests
# ---------------------------------------------------------------------------


def test_summarizers_cleaning_fallback_and_batches(
    offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert clean_one_line_summary("  摘要：  Line 1\n  Line 2 ") == "Line 1 Line 2"
    assert clean_one_line_summary("Summary: Hello world") == "Hello world"

    raw_with_fence = "Header text\n```python\nx = 1\n```\nFooter text"
    assert fallback_extractive_summary(raw_with_fence, max_chars=200) == "Header text [代码段] Footer text"
    assert fallback_extractive_summary("x" * 50, max_chars=20).endswith("…")

    assert default_batch_section_summarizer("Title", []) == {}

    # Multi-batch chunking by max_items and max_chars + partial JSON fallback -> chat_text_sync -> extractive
    units = [
        _make_unit("s1", "A" * 100, heading_path="H2 > S1", subheadings=["Sub1"]),
        _make_unit("s2", "B" * 100, heading_path="H2 > S2"),
        _make_unit("s3", "C" * 250, heading_path="H2 > S3"),
    ]
    cfg = Settings(
        indexing=IndexingSettings(section_batch_max_items=2, section_batch_max_chars=220)
    )
    call_lock = threading.Lock()
    batch_calls = 0

    def fake_chat_json(system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None, settings=None):
        nonlocal batch_calls
        with call_lock:
            batch_calls += 1
        if "[SECTION s3]" in user:
            # Missing "summaries" dict -> triggers fallback for all units in batch 2
            return {}
        # Only return summary for s1; omit s2
        return {"summaries": {"s1": "摘要: S1 concise"}}

    single_calls: list[str] = []

    def fake_chat_text(system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None, settings=None):
        with call_lock:
            single_calls.append(user)
        if "H2 > S2" in user:
            return "总结：S2 single fallback"
        return "   "  # forces fallback_extractive_summary for s3

    monkeypatch.setattr(summarizers_mod, "chat_json", fake_chat_json)
    monkeypatch.setattr(summarizers_mod, "chat_text_sync", fake_chat_text)

    res = default_batch_section_summarizer("My Doc", units, settings=cfg)
    assert batch_calls == 2  # [s1, s2] then [s3]
    assert res["s1"] == "S1 concise"
    assert res["s2"] == "S2 single fallback"
    assert res["s3"].startswith("C" * 10)
    assert len(single_calls) == 2


def test_doc_summarizer_short_json_and_fallbacks(
    offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Short doc direct summary (and empty body falls back to tree.title)
    short_tree = parse_document_tree("short.md", "# Short Title\n\nBrief body.")
    assert default_doc_summarizer(short_tree, {}) == "# Short Title Brief body."
    empty_tree = parse_document_tree("empty.md", "---\ntitle: Only Title\n---\n")
    assert default_doc_summarizer(empty_tree, {}) == "Only Title"

    long_md = (
        "---\ntags: [llm, kv]\naliases: [KV]\n---\n"
        "# Long Doc\n\n## Alpha\n\n" + ("Detailed prose about attention kernels. " * 10)
        + "\n\n## Beta\n\n" + ("More prose about memory bandwidth. " * 10)
    )
    long_tree = parse_document_tree("long.md", long_md)

    # 1) JSON success
    monkeypatch.setattr(
        summarizers_mod,
        "chat_json",
        lambda *a, **kw: {"summary": "概述: Full doc summary"},
    )
    assert default_doc_summarizer(long_tree, {"h2:Alpha": "Alpha pt"}) == "Full doc summary"

    # 2) JSON missing summary -> chat_text_sync fallback
    monkeypatch.setattr(summarizers_mod, "chat_json", lambda *a, **kw: {"summaries": {}})
    monkeypatch.setattr(summarizers_mod, "chat_text_sync", lambda *a, **kw: "摘要: Text fallback")
    assert default_doc_summarizer(long_tree, {}) == "Text fallback"

    # 3) chat_text_sync blank -> extractive fallback
    monkeypatch.setattr(summarizers_mod, "chat_text_sync", lambda *a, **kw: "  ")
    extractive = default_doc_summarizer(long_tree, {})
    assert "Long Doc" in extractive or "Detailed prose" in extractive


def test_summarizers_graceful_degradation_and_error_propagation(
    offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Empty units passed directly to _build_section_batches
    assert summarizers_mod._build_section_batches([], 2, 100) == []

    units = [
        _make_unit("s1", "A" * 120, heading_path="H2 > S1"),
        _make_unit("s2", "B" * 120, heading_path="H2 > S2"),
    ]
    long_no_h2_tree = parse_document_tree(
        "no_h2.md",
        "# Long Without H2\n\n" + ("Detailed architecture notes without H2 headings. " * 8),
    )
    assert long_no_h2_tree.h2_titles == []

    # 1. ProviderResponseError (malformed JSON / truncated length) falls back to chat_text_sync
    for err in (
        ProviderResponseError("模型输出 JSON 解析失败", operation="LLM"),
        ProviderResponseError("模型输出达到长度上限，JSON 被截断。", operation="LLM"),
    ):
        call_lock = threading.Lock()
        text_calls: list[str] = []

        def raise_resp_err(*_a, _err=err, **_kw):
            raise _err

        def fake_text(_sys: str, user: str, *_a, **_kw) -> str:
            with call_lock:
                text_calls.append(user)
            if "H2 > S1" in user:
                return "摘要: Fallback text for s1"
            if "H2 > S2" in user:
                return "摘要: Fallback text for s2"
            return "摘要: Fallback text for doc"

        monkeypatch.setattr(summarizers_mod, "chat_json", raise_resp_err)
        monkeypatch.setattr(summarizers_mod, "chat_text_sync", fake_text)

        sec_res = default_batch_section_summarizer("Doc Title", units)
        assert sec_res == {
            "s1": "Fallback text for s1",
            "s2": "Fallback text for s2",
        }

        doc_res = default_doc_summarizer(long_no_h2_tree, {})
        assert doc_res == "Fallback text for doc"
        assert len(text_calls) == 3

    # 2. ProviderTimeoutError & ProviderRateLimitError propagate cleanly without calling chat_text_sync
    for fatal_err in (
        ProviderTimeoutError("timed out", operation="LLM", attempts=3, retryable=True),
        ProviderRateLimitError("rate limited", operation="LLM", status_code=429, attempts=4, retryable=True),
    ):
        def raise_fatal(*_a, _err=fatal_err, **_kw):
            raise _err

        monkeypatch.setattr(summarizers_mod, "chat_json", raise_fatal)
        monkeypatch.setattr(
            summarizers_mod,
            "chat_text_sync",
            lambda *_a, **_kw: pytest.fail("chat_text_sync must not run on timeout or rate limit"),
        )

        with pytest.raises(type(fatal_err)):
            default_batch_section_summarizer("Doc Title", units)

        with pytest.raises(type(fatal_err)):
            default_doc_summarizer(long_no_h2_tree, {})


# ---------------------------------------------------------------------------
# aiwiki.indexing.pipeline tests
# ---------------------------------------------------------------------------


def test_process_single_document_error_and_branches(offline_providers: None) -> None:
    with pytest.raises(ValueError, match="Either abs_path or normalized_raw"):
        process_single_document(
            rel_path="a.md",
            abs_path=None,
            normalized_raw=None,
            existing_doc=None,
            old_sections={},
            full=False,
            dry_run=False,
            sec_sum_fn=lambda t, u: {},
            doc_sum_fn=lambda tr, m: "sum",
            emb_fn=lambda s: [1.0, 0.0],
        )

    res = process_single_document(
        rel_path="a.md",
        normalized_raw="# Doc\n\n## Sec\n\n" + ("Long section content words. " * 20),
        existing_doc=None,
        old_sections={},
        full=False,
        dry_run=False,
        sec_sum_fn=lambda t, u: {},  # omits key -> triggers fallback_extractive_summary
        doc_sum_fn=lambda tr, m: "Doc sum",
        emb_fn=lambda s: [1.0, 0.0],
    )
    assert res.status == "created"
    assert res.l1_refreshed is True
    assert res.sections[0].summary  # extractive fallback populated

    # Calling again with identical content & full=False skips
    res_skip = process_single_document(
        rel_path="a.md",
        normalized_raw="# Doc\n\n## Sec\n\n" + ("Long section content words. " * 20),
        existing_doc=res.doc,
        old_sections={s.section_key: s for s in res.sections},
        full=False,
        dry_run=False,
        sec_sum_fn=lambda t, u: {},
        doc_sum_fn=lambda tr, m: "Doc sum",
        emb_fn=lambda s: [1.0, 0.0],
    )
    assert res_skip.status == "skipped"


def test_pipeline_full_cascading_antichurn_paths_dry_run_and_parallel(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    docs_dir = temp_vault / "docs"

    sec_one_base = (
        "Transformer attention computes scaled dot products between queries and keys across all "
        "sequence positions before multiplying normalized probabilities with value tensors cleanly. "
        "Multi-head projections split the hidden dimension into parallel subspaces so distinct "
        "attention heads can attend to syntactic and semantic dependencies simultaneously without interference."
    )
    sec_two_base = (
        "FlashAttention tiles query, key, and value blocks into fast on-chip SRAM so intermediate "
        "attention matrices never materialize in slower global high-bandwidth GPU memory. "
        "By fusing softmax rescaling with matrix multiplication inside a single CUDA kernel, "
        "memory traffic drops dramatically while exact numerical output remains preserved across "
        "long context windows during both forward and backward passes."
    )
    sec_three_base = (
        "Rotary position embeddings apply orthogonal rotation matrices to query and key pairs so "
        "relative token offsets emerge naturally inside inner products during training. "
        "Each pair of adjacent dimensions is rotated by a frequency-dependent angle that decays "
        "geometrically across channels to capture both local and long-range context reliably "
        "without adding extra learnable positional parameter tables."
    )

    doc_main = docs_dir / "ml" / "attention.md"
    doc_main.parent.mkdir(parents=True, exist_ok=True)
    doc_main.write_text(
        "# Attention Guide\n\n"
        f"## Core\n\n{sec_one_base}\n\n"
        f"## Tiling\n\n{sec_two_base}\n\n"
        f"## RoPE\n\n{sec_three_base}\n",
        encoding="utf-8",
    )
    doc_extra = docs_dir / "ml" / "extra.md"
    doc_extra.write_text("# Extra\n\nShort extra doc.\n", encoding="utf-8")
    doc_delete = docs_dir / "ml" / "to_delete.md"
    doc_delete.write_text("# Delete Me\n\nTemporary note.\n", encoding="utf-8")

    # Dry run on a vault without index.db yet leaves zero index.db on disk
    unindexed = temp_vault.parent / "unindexed_dry"
    (unindexed / "docs").mkdir(parents=True)
    (unindexed / "docs" / "note.md").write_text("# Note\n\nBody.\n", encoding="utf-8")
    dry_unindexed = index_vault(unindexed, dry_run=True)
    assert dry_unindexed["created"] == ["note.md"]
    assert not (unindexed / ".aiwiki" / "index.db").exists()

    # Dry run on temp_vault does not persist records
    dry_res = index_vault(temp_vault, dry_run=True)
    assert dry_res["dry_run"] is True
    assert set(dry_res["created"]) == {"ml/attention.md", "ml/extra.md", "ml/to_delete.md"}
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.list_catalog_items() == []

    # 1) Create all 3 docs with ThreadPoolExecutor (workers=3)
    res1 = index_vault(temp_vault, workers=3)
    assert set(res1["created"]) == {"ml/attention.md", "ml/extra.md", "ml/to_delete.md"}
    assert res1["stats"]["sections_summarized"] == 3

    # 2) SHA skip on unchanged re-run
    res2 = index_vault(temp_vault)
    assert set(res2["skipped"]) == {"ml/attention.md", "ml/extra.md", "ml/to_delete.md"}
    assert res2["stats"]["l1_summaries_generated"] == 0

    # 3) Minor edit reuse -> L2 reused, L1 reused!
    sec_one_minor = sec_one_base.replace("cleanly.", "very cleanly.")
    doc_main.write_text(
        "# Attention Guide\n\n"
        f"## Core\n\n{sec_one_minor}\n\n"
        f"## Tiling\n\n{sec_two_base}\n\n"
        f"## RoPE\n\n{sec_three_base}\n",
        encoding="utf-8",
    )
    res3 = index_vault(temp_vault)
    assert res3["updated"] == ["ml/attention.md"]
    assert res3["l1_reused"] == ["ml/attention.md"]
    assert res3["stats"]["sections_reused_minor"] == 1
    assert res3["stats"]["sections_reused_exact"] == 2
    assert res3["stats"]["l1_summaries_generated"] == 0

    # 4) Cumulative drift on Core + fuzzy move on Tiling + redline veto on RoPE
    sec_one_drifted = (
        sec_one_minor
        + " Furthermore, multi-query and grouped-query attention variants share key-value projections "
        "across multiple query heads to substantially reduce KV cache footprint during autoregressive decoding."
    )
    sec_two_moved = sec_two_base.replace("slower global", "off-chip global")
    sec_three_redline = sec_three_base + " Default base frequency is 10000."
    doc_main.write_text(
        "# Attention Guide\n\n"
        f"## Core\n\n{sec_one_drifted}\n\n"
        f"## SRAM Tiling\n\n{sec_two_moved}\n\n"
        f"## RoPE\n\n{sec_three_redline}\n",
        encoding="utf-8",
    )
    res4 = index_vault(temp_vault)
    assert res4["updated"] == ["ml/attention.md"]
    assert res4["l1_refreshed"] == ["ml/attention.md"]
    assert res4["stats"]["sections_reused_fuzzy_move"] == 1
    assert res4["stats"]["sections_redline_vetoed"] == 1
    assert res4["stats"]["sections_summarized"] == 2  # Core (drift) + RoPE (redline veto)

    # 5) Major rewrite of Core
    doc_main.write_text(
        "# Attention Guide\n\n"
        "## Core\n\n"
        + ("Linear attention replaces softmax with kernel feature maps for linear sequence scaling. " * 5)
        + f"\n\n## SRAM Tiling\n\n{sec_two_moved}\n\n"
        + f"## RoPE\n\n{sec_three_redline}\n",
        encoding="utf-8",
    )
    res5 = index_vault(temp_vault)
    assert res5["stats"]["sections_summarized"] == 1

    # 6) Delete doc_delete and target via paths=[...] including ignored & deleted paths
    doc_delete.unlink()
    ignored_file = docs_dir / ".obsidian" / "ignored.md"
    ignored_file.write_text("# Ignored\n", encoding="utf-8")
    res6 = index_vault(
        temp_vault,
        paths=["ml/to_delete.md", ".obsidian/ignored.md", "ml/extra.md", "ml/never_existed.md"],
    )
    assert res6["deleted"] == ["ml/to_delete.md"]
    assert res6["skipped"] == ["ml/extra.md"]

    # 7) Full re-index forces re-summarization even when SHAs match
    res7 = index_vault(temp_vault, full=True)
    assert set(res7["updated"]) == {"ml/attention.md", "ml/extra.md"}
    assert res7["stats"]["l1_summaries_generated"] == 2

    # 8) Discover deleted docs without explicit paths=[]
    doc_extra.unlink()
    res8 = index_vault(temp_vault)
    assert res8["deleted"] == ["ml/extra.md"]


def test_pipeline_failure_isolation_and_unreadable_file(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    docs_dir = temp_vault / "docs"
    long_body = "Long technical paragraph for failure isolation testing. " * 8

    (docs_dir / "ok1.md").write_text(f"# OK One\n\n## S\n\n{long_body}\n", encoding="utf-8")
    (docs_dir / "fail_doc.md").write_text(f"# Boom Doc\n\n## S\n\n{long_body}\n", encoding="utf-8")
    (docs_dir / "ok2.md").write_text(f"# OK Two\n\n## S\n\n{long_body}\n", encoding="utf-8")

    def flaky_sec_summarizer(title: str, units: list[FoldUnit]) -> dict[str, str]:
        if "Boom" in title:
            raise RuntimeError("Simulated LLM outage on Boom Doc")
        return {u.section_key: f"Summary for {u.section_key}" for u in units}

    res = index_vault(temp_vault, workers=3, section_summarizer=flaky_sec_summarizer)
    assert sorted(res["created"]) == ["ok1.md", "ok2.md"]
    assert len(res["failed"]) == 1
    assert res["failed"][0]["path"] == "fail_doc.md"
    assert "Simulated LLM outage" in res["failed"][0]["error"]

    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_doc("ok1.md") is not None
        assert store.get_doc("ok2.md") is not None
        assert store.get_doc("fail_doc.md") is None

    # Sequential single-item failure inside _map_isolated (len(items) <= 1 or max_w <= 1)
    res_seq_fail = index_vault(
        temp_vault, paths=["fail_doc.md"], workers=1, section_summarizer=flaky_sec_summarizer
    )
    assert len(res_seq_fail["failed"]) == 1
    assert res_seq_fail["failed"][0]["path"] == "fail_doc.md"

    # Test unreadable existing doc during _filter_work_items (bad UTF-8 bytes)
    (docs_dir / "ok1.md").write_bytes(b"\xff\xfe\xfd")
    res2 = index_vault(temp_vault, paths=["ok1.md", "ok2.md"])
    assert len(res2["failed"]) == 1
    assert res2["failed"][0]["path"] == "ok1.md"
    assert res2["skipped"] == ["ok2.md"]


def test_pipeline_embedding_drift_auto_heal_zero_llm_calls(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs_dir = temp_vault / "docs"
    (docs_dir / "a.md").write_text("# Doc A\n\nShort summary A.\n", encoding="utf-8")
    (docs_dir / "b.md").write_text("# Doc B\n\nShort summary B.\n", encoding="utf-8")

    monkeypatch.setenv("EMBED_DIMS", "64")
    res1 = index_vault(temp_vault)
    assert sorted(res1["created"]) == ["a.md", "b.md"]
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_meta()["embed_dims"] == "64"
        assert len(store.get_doc("a.md").embedding_blob or b"") == 64 * 4  # type: ignore[union-attr]

    # Drift to EMBED_DIMS=128 -> 0 LLM calls, auto-heals both skipped docs
    monkeypatch.setenv("EMBED_DIMS", "128")
    llm_calls = 0

    def forbid_sec_llm(title: str, units: list[FoldUnit]) -> dict[str, str]:
        nonlocal llm_calls
        llm_calls += 1
        raise AssertionError("Section LLM must not be called during embedding auto-heal")

    def forbid_doc_llm(tree, sec_map) -> str:
        nonlocal llm_calls
        llm_calls += 1
        raise AssertionError("Doc LLM must not be called during embedding auto-heal")

    res2 = index_vault(
        temp_vault,
        section_summarizer=forbid_sec_llm,
        doc_summarizer=forbid_doc_llm,
        embed_fn=None,
    )
    assert llm_calls == 0
    assert res2["skipped"] == ["a.md", "b.md"]
    assert res2["reembedded"] == ["a.md", "b.md"]
    assert res2["stats"]["l1_summaries_generated"] == 0
    assert res2["stats"]["l1_embeddings_generated"] == 2
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_meta()["embed_dims"] == "128"
        assert len(store.get_doc("a.md").embedding_blob or b"") == 128 * 4  # type: ignore[union-attr]
        # Corrupt one doc's blob dim without changing meta -> dim_mismatch branch heals only that doc
        store.update_embeddings_batch([("b.md", b"\x00\x00\x80\x3f" * 16)])

    res3 = index_vault(
        temp_vault,
        section_summarizer=forbid_sec_llm,
        doc_summarizer=forbid_doc_llm,
        embed_fn=None,
    )
    assert llm_calls == 0
    assert res3["reembedded"] == ["b.md"]

    # When meta_differs is True but skipped_docs is empty (only dirty/updated doc targeted), 0 reembedded
    monkeypatch.setenv("EMBED_DIMS", "256")
    (docs_dir / "a.md").write_text("# Doc A\n\nUpdated short summary A.\n", encoding="utf-8")
    res4 = index_vault(temp_vault, paths=["a.md"], embed_fn=None)
    assert res4["updated"] == ["a.md"]
    assert res4["reembedded"] == []


# ---------------------------------------------------------------------------
# aiwiki.views tests (catalog, outline, reader)
# ---------------------------------------------------------------------------


def test_views_catalog(temp_vault: Path, tmp_path: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch) -> None:
    uninit = tmp_path / "no_docs"
    uninit.mkdir()
    with pytest.raises(VaultNotInitializedError, match="does not exist"):
        build_catalog_view(uninit)

    # Empty index markdown
    empty_cat = build_catalog_view(temp_vault)
    assert empty_cat["total_docs"] == 0
    assert "当前索引为空" in empty_cat["catalog_markdown"]

    monkeypatch.setenv("EMBED_DIMS", "16")
    docs_dir = temp_vault / "docs"
    # Root doc with string tags and >8 H2 headings
    h2s = "\n\n".join(f"## H2_{i}\n\nBody {i}." for i in range(10))
    (docs_dir / "root_note.md").write_text(
        f"---\ntags: single_tag\n---\n# Root Note\n\n{h2s}\n", encoding="utf-8"
    )
    sub = docs_dir / "sub"
    sub.mkdir()
    (sub / "list_tags.md").write_text(
        "---\ntags: [t1, t2]\n---\n# Sub Note\n\n## Only H2\n\nBody.\n", encoding="utf-8"
    )
    (sub / "no_tags.md").write_text(
        "# No Tags\n\n## Alpha\n\nBody.\n", encoding="utf-8"
    )
    index_vault(temp_vault)

    cat = build_catalog_view(temp_vault)
    assert cat["total_docs"] == 3
    md = cat["catalog_markdown"]
    assert "## 根目录" in md
    assert "## `sub/`" in md
    assert "`single_tag`" in md
    assert "… (+2)" in md

    cat_sub = build_catalog_view(temp_vault, prefix="sub/")
    assert cat_sub["total_docs"] == 2
    assert {d["path"] for d in cat_sub["documents"]} == {"sub/list_tags.md", "sub/no_tags.md"}
    assert render_catalog_markdown([]) != ""


def test_views_outline_all_modes_and_auto_index(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    docs_dir = temp_vault / "docs"

    with pytest.raises(FileNotFoundError, match="Document not found"):
        build_document_outline(temp_vault, "missing.md")

    long_lead = "Lead paragraph introducing the architecture and tradeoffs in full detail. " * 8
    long_h2_direct = "Direct H2 body explaining memory layout and tiling factors in detail. " * 8
    long_h3 = "Detailed H3 content explaining warp scheduling and bank conflicts in SRAM. " * 8

    # Doc 1: long lead + long h2_direct + H3 with H4 subheadings + empty inline H3
    doc1 = docs_dir / "full_outline.md"
    doc1.write_text(
        "# Full Outline\n\n"
        f"{long_lead}\n\n"
        f"## Section One\n\n{long_h2_direct}\n\n"
        f"### Long Child\n\n{long_h3}\n\n"
        "#### Sub Detail\n\nShort sub detail.\n\n"
        "### Empty Child\n\n",
        encoding="utf-8",
    )

    # Unindexed preview mode for lead, h2_direct, and h3
    out_unindexed = build_document_outline(temp_vault, "full_outline.md", auto_index=False)
    assert out_unindexed["indexed"] is False
    md_u = out_unindexed["outline_markdown"]
    assert "导语预览 (未建摘要索引)" in md_u
    assert "> [预览·未索引]" in md_u
    assert "含子节: Sub Detail" in md_u

    # auto_index=True indexes and renders summary mode
    out_indexed = build_document_outline(temp_vault, "full_outline.md", auto_index=True)
    assert out_indexed["indexed"] is True
    assert out_indexed["doc_summary"]
    md_i = out_indexed["outline_markdown"]
    assert "> **[全文摘要]**" in md_i
    assert "导语摘要 |" in md_i
    assert "> [摘要]" in md_i

    # Doc 2: no lead unit, H2 without direct body, short inline h2_direct + orphan H3 (no H2)
    doc2 = docs_dir / "orphan_and_inline.md"
    doc2.write_text(
        "# Inline & Orphan\n\n"
        "### Orphan H3\n\nShort orphan body.\n\n"
        "## H2 Without Direct\n\n"
        "### Child Under Empty H2\n\nBody.\n\n"
        "## Normal H2\n\nShort direct body.\n\n"
        "### Inline H3\n\nShort H3 body.\n",
        encoding="utf-8",
    )
    out2 = build_document_outline(temp_vault, "orphan_and_inline.md", auto_index=False)
    assert "Short direct body." in out2["outline_markdown"]
    assert "Short H3 body." in out2["outline_markdown"]
    # First section entry is the synthetic orphan block (level 2, title "")
    assert out2["sections"][0]["title"] == ""
    assert out2["sections"][0]["children"][0]["title"] == "Orphan H3"

    # Doc 3: short inline lead
    doc3 = docs_dir / "short_lead.md"
    doc3.write_text("# Short Lead\n\nShort inline lead.\n\n## H2\n\nBody.\n", encoding="utf-8")
    out3 = build_document_outline(temp_vault, "short_lead.md", auto_index=False)
    assert "Short inline lead." in out3["outline_markdown"]


def test_views_reader_full_section_and_lines(temp_vault: Path) -> None:
    docs_dir = temp_vault / "docs"
    with pytest.raises(FileNotFoundError, match="Document not found"):
        read_document(temp_vault, "missing.md")

    doc = docs_dir / "sample.md"
    doc.write_text(
        "---\ntitle: Sample\n---\n"
        "# Sample\n\n"
        "Intro line\n\n"
        "## Part A\n\n"
        "Line A1\n"
        "### Sub A1\n\n"
        "Detail A1\n",
        encoding="utf-8",
    )

    # Full read
    full_res = read_document(temp_vault, "sample.md")
    assert full_res["section"] is None
    assert "Detail A1" in full_res["content"]
    assert "Part A > Sub A1" in full_res["sections"]

    # Section read
    sec_res = read_document(temp_vault, "sample.md", section="Part A > Sub A1")
    assert sec_res["section"] == "Part A > Sub A1"
    assert "Detail A1" in sec_res["content"]

    # Line range read (various valid specs + clamping)
    lines_res = read_document(temp_vault, "sample.md", lines="L4-L6")
    assert lines_res["start_line"] == 4
    assert lines_res["end_line"] == 6
    assert "# Sample" in lines_res["content"]

    single_line = read_document(temp_vault, "sample.md", lines="4")
    assert single_line["start_line"] == 4
    assert single_line["end_line"] == 4

    clamped = read_document(temp_vault, "sample.md", lines="1-999")
    assert clamped["end_line"] == 13

    # Invalid line formats
    with pytest.raises(ValueError, match="Invalid --lines format"):
        read_document(temp_vault, "sample.md", lines="bad-range")
    with pytest.raises(ValueError, match="end \\(2\\) < start \\(5\\)"):
        read_document(temp_vault, "sample.md", lines="5-2")
