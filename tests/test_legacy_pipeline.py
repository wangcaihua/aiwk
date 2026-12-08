"""Offline unit tests for aiwiki.outline, aiwiki.review, and aiwiki.generator."""

import asyncio
import json
from pathlib import Path

import pytest
import typer

from aiwiki import generator, outline, review
from aiwiki.sources import ContextBundle, SourceDoc


def _sample_bundle() -> ContextBundle:
    return ContextBundle(
        topic="Distributed Training",
        docs=[SourceDoc(name="notes.md", kind="text", content="Ring AllReduce")],
        memories=["Prefer NCCL"],
    )


# ---------------------------------------------------------------------------
# aiwiki.outline
# ---------------------------------------------------------------------------


def test_outline_normalize_dedup_and_index_collision() -> None:
    raw = {
        "audience": "Engineers",
        "pages": [
            {"title": "Home", "slug": "home"},
            {"title": "Duplicate Index", "slug": "index"},
            {"title": "Dup A", "slug": "Core Topic!"},
            {"title": "Pre-existing suffix", "slug": "core-topic-5"},
            {"title": "Dup B", "slug": "Core Topic!"},
            {"title": "Empty Slug", "slug": "!!!"},
        ],
    }
    norm = outline._normalize(raw)
    slugs = [p["slug"] for p in norm["pages"]]
    assert slugs[0] == "index"
    assert len(set(slugs)) == len(slugs)
    assert slugs[1] == "index-2"
    assert slugs[2] == "core-topic"
    assert slugs[3] == "core-topic-5"
    assert slugs[4] == "core-topic-6"
    assert slugs[5] == "page-6"


def test_outline_generate_revise_save_load_review(
    tmp_path: Path, offline_providers, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _sample_bundle()
    generated = outline.generate_outline(bundle)
    assert generated["pages"][0]["slug"] == "index"

    revised = outline.revise_outline(bundle, generated, "add more depth")
    assert revised["pages"][0]["slug"] == "index"

    path = tmp_path / outline.OUTLINE_FILENAME
    outline.save_outline(revised, path)
    loaded = outline.load_outline(path)
    assert loaded == revised

    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text("just_a_string\n", encoding="utf-8")
    with pytest.raises(typer.BadParameter):
        outline.load_outline(bad_path)

    # review_outline with simulated editor edit + confirm
    edited_yaml = "audience: Updated\npages:\n  - title: Home\n    slug: index\n"
    monkeypatch.setattr(outline.click, "edit", lambda filename: edited_yaml)
    monkeypatch.setattr(outline.typer, "confirm", lambda msg, default=True: True)
    assert outline.review_outline(path) is True
    assert outline.load_outline(path)["audience"] == "Updated"

    # review_outline with corrupted / empty YAML must NOT overwrite outline.yaml
    monkeypatch.setattr(outline.click, "edit", lambda filename: ": bad: [yaml")
    assert outline.review_outline(path) is True
    assert outline.load_outline(path)["audience"] == "Updated"


# ---------------------------------------------------------------------------
# aiwiki.review
# ---------------------------------------------------------------------------


def test_review_result_decision_and_reason_branches() -> None:
    # Empty verdicts -> human review
    empty = review.ReviewResult(stage="outline", round_index=0, verdicts=[])
    assert empty.decision(0.6) == review.HUMAN_REVIEW
    assert "无有效" in empty.reason(0.6)

    # Unanimous approve
    v_ok = review.Verdict(persona="p1", approve=True, confidence=0.9, evidence=["e1"])
    unanimous = review.ReviewResult("outline", 0, [v_ok, v_ok, v_ok])
    assert unanimous.decision(0.6) == review.AUTO_APPROVE
    assert "一致通过" in unanimous.reason(0.6)

    # 2 approve, 1 low-confidence reject -> auto approve
    v_low_rej = review.Verdict(persona="p3", approve=False, confidence=0.4, evidence=["minor"])
    low_dissent = review.ReviewResult("outline", 0, [v_ok, v_ok, v_low_rej])
    assert low_dissent.decision(0.6) == review.AUTO_APPROVE
    assert "低置信异议" in low_dissent.reason(0.6)

    # 2 approve, 1 high-confidence reject -> human review
    v_high_rej = review.Verdict(persona="p3", approve=False, confidence=0.8, evidence=["major"])
    high_dissent = review.ReviewResult("outline", 0, [v_ok, v_ok, v_high_rej])
    assert high_dissent.decision(0.6) == review.HUMAN_REVIEW
    assert "高置信分歧" in high_dissent.reason(0.6)

    # Single judge rejecting with low confidence MUST NOT auto-approve (bugfix)
    single_rej = review.ReviewResult("outline", 0, [v_low_rej])
    assert single_rej.decision(0.6) == review.HUMAN_REVIEW

    # Majority reject
    maj_rej = review.ReviewResult("outline", 0, [v_ok, v_low_rej, v_high_rej])
    assert maj_rej.decision(0.6) == review.HUMAN_REVIEW
    assert "多数否决" in maj_rej.reason(0.6)

    fb = maj_rej.feedback_text()
    assert "评审证据汇总" in fb
    assert "major" in fb
    assert maj_rej.to_dict()["approve_count"] == 1


def test_parse_verdict_clamping_and_invalid_confidence() -> None:
    v1 = review._parse_verdict("p", {"approve": True, "confidence": 2.5, "evidence": ["a", "b", "c", "d"]})
    assert v1.confidence == 1.0
    assert len(v1.evidence) == 3

    v2 = review._parse_verdict("p", {"approve": False, "confidence": "bad", "evidence": None})
    assert v2.confidence == 0.5
    assert v2.evidence == []

    v3 = review._parse_verdict("p", {"approve": True, "confidence": 0.8, "evidence": "single string"})
    assert v3.evidence == ["single string"]


def test_review_outline_sample_and_log(tmp_path: Path, offline_providers) -> None:
    bundle = _sample_bundle()
    out_data = outline.generate_outline(bundle)

    res_outline = asyncio.run(review.review_outline(bundle, out_data, round_index=0, judges=3))
    assert res_outline.decision(0.6) == review.AUTO_APPROVE

    res_sample = asyncio.run(
        review.review_sample(
            bundle,
            out_data["pages"][0],
            "# Overview\nBody",
            round_index=1,
            judges=2,
            link_map=generator.make_link_map(out_data),
        )
    )
    assert len(res_sample.verdicts) == 2

    log_path = review.append_review_log(tmp_path, res_outline, confidence_threshold=0.6)
    review.append_review_log(tmp_path, res_sample)
    lines = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["decision"] == review.AUTO_APPROVE
    assert "decision" not in lines[1]


# ---------------------------------------------------------------------------
# aiwiki.generator
# ---------------------------------------------------------------------------


def test_generator_sample_rest_and_resume(tmp_path: Path, offline_providers) -> None:
    bundle = _sample_bundle()
    out_data = {
        "audience": "Devs",
        "pages": [
            {"slug": "index", "title": "Home", "section": "概览", "summary": "Intro", "sources": ["notes.md"]},
            {"slug": "nccl", "title": "NCCL", "section": "通信", "summary": "AllReduce", "sources": []},
        ],
    }

    # Initial state
    st = generator.load_state(tmp_path)
    assert st == {"sample_approved": False, "pages": {}}

    # Generate sample with feedback
    sample_path = asyncio.run(generator.generate_sample(out_data, bundle, tmp_path, feedback="add details"))
    assert sample_path == tmp_path / "docs" / "index.md"
    assert sample_path.is_file()

    # Mark sample done and run generate_rest (should only generate nccl)
    st["sample_approved"] = True
    st["pages"]["index"] = "done"
    generator.save_state(tmp_path, st)

    asyncio.run(generator.generate_rest(out_data, bundle, tmp_path, concurrency=2))
    assert (tmp_path / "docs" / "nccl.md").is_file()
    assert generator.load_state(tmp_path)["pages"]["nccl"] == "done"

    # Re-running generate_rest when all pages are done returns early
    asyncio.run(generator.generate_rest(out_data, bundle, tmp_path, concurrency=2))


def test_generator_rest_cancels_inflight_tasks_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _sample_bundle()
    out_data = {
        "audience": "Devs",
        "pages": [
            {"slug": "fail-fast", "title": "Fail", "section": "A", "summary": "S"},
            {"slug": "slow-task", "title": "Slow", "section": "A", "summary": "S"},
        ],
    }
    cancelled = {"flag": False}
    slow_started: asyncio.Event | None = None

    async def fake_chat_text(system: str, user: str, temperature: float = 0.3, *, max_tokens=None):
        nonlocal slow_started
        if slow_started is None:
            slow_started = asyncio.Event()
        if "标题：Fail" in user:
            await slow_started.wait()
            raise RuntimeError("boom")
        slow_started.set()
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled["flag"] = True
            raise
        return "# Done"

    monkeypatch.setattr(generator, "chat_text", fake_chat_text)
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(generator.generate_rest(out_data, bundle, tmp_path, concurrency=2))
    assert cancelled["flag"] is True


def test_aiwiki_main_module_help(monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["aiwiki", "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("aiwiki", run_name="__main__")
    assert exc.value.code == 0
