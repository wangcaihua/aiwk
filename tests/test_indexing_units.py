"""Direct unit tests for the split indexing modules, import hygiene, and rarely hit branches."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from aiwiki.fs_utils import sha256_text
from aiwiki.indexing import index_vault, process_single_document
from aiwiki.indexing.antichurn import IndexStats
from aiwiki.indexing.commit import commit_doc_result, commit_index_meta_if_clean
from aiwiki.indexing.discovery import discover_targets, prepare_work_items, read_fresh_work_items
from aiwiki.indexing.healing import compute_auto_heal_updates
from aiwiki.indexing.models import DocWorkResult, map_isolated, read_live_doc_sha
from aiwiki.indexing.moves import match_moved_docs
import aiwiki.indexing.pipeline as pipeline_mod
from aiwiki.indexing.reconcile import _detect_sha_mismatches
from aiwiki.settings import Settings
from aiwiki.storage import IndexStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sec(tag: str) -> str:
    return f"Unique section body discussing topic {tag} in enough detail to count. " * 6


def _doc(title: str, *tags: str) -> str:
    return f"# {title}\n\n" + "".join(f"## {t}\n\n{_sec(t)}\n\n" for t in tags)


# ---------------------------------------------------------------------------
# Import hygiene (lazy-load guard)
# ---------------------------------------------------------------------------


def test_importing_indexing_pipeline_does_not_load_heavy_modules() -> None:
    forbidden = (
        "openai", "httpx", "rich", "typer", "pydantic", "numpy", "jieba",
        "aiwiki.providers", "aiwiki.cli",
    )
    probe = (
        "import sys; import aiwiki.indexing.pipeline; "
        f"bad = [m for m in {forbidden!r} if m in sys.modules]; "
        "print(','.join(bad))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", probe], env=env, cwd=REPO_ROOT,
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "", f"heavy modules imported: {proc.stdout.strip()}"


# ---------------------------------------------------------------------------
# map_isolated
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_w", [1, 4])
def test_map_isolated_collects_results_failures_and_progress(max_w: int) -> None:
    ok: list[int] = []
    failed: list[dict[str, str]] = []
    events: list[tuple[str, int, int, str]] = []

    def work(x: int) -> int:
        if x == 2:
            raise ValueError("bad two")
        return x * 10

    map_isolated(
        [1, 2, 3], lambda x: f"k{x}", work, max_w, ok.append, failed,
        on_progress=lambda k, d, t, s: events.append((k, d, t, s)),
    )
    assert sorted(ok) == [10, 30]
    assert failed == [{"path": "k2", "error": "bad two"}]
    assert sorted(e[3] for e in events) == ["failed", "ok", "ok"]
    assert [e[1] for e in events] == [1, 2, 3]
    assert all(e[2] == 3 for e in events)


def test_map_isolated_progress_callback_error_marks_item_failed() -> None:
    seen: list[str] = []

    def cb(_key: str, _done: int, _total: int, status: str) -> None:
        seen.append(status)
        if status == "ok":
            raise RuntimeError("cb boom")

    ok: list[str] = []
    failed: list[dict[str, str]] = []
    map_isolated(["a"], lambda x: x, lambda x: x, 1, ok.append, failed, on_progress=cb)
    assert ok == ["a"]
    assert failed == [{"path": "a", "error": "cb boom"}]
    assert seen == ["ok", "failed"]


# ---------------------------------------------------------------------------
# match_moved_docs (direct)
# ---------------------------------------------------------------------------


def _match(vault: Path, *, full: bool = False):  # noqa: ANN202
    cfg = Settings.load(vault)
    with IndexStore(vault, create_if_missing=False) as store:
        targets, deleted = discover_targets(vault, store, None)
        existing = store.get_docs_map([r for _, r in targets])
        items, _skipped, _failed, _shas = prepare_work_items(
            targets, existing, full=full, use_default_llm=False,
            prev_meta_summary_sig="", summary_sig="",
        )
        updated, claimed = match_moved_docs(
            items, deleted, store, idx_cfg=cfg.indexing, full=full,
            use_default_llm=False, prev_meta_summary_sig="", summary_sig="",
        )
    return {it.rel_path: it for it in updated}, claimed


def _write(vault: Path, rel: str, text: str) -> Path:
    p = vault / "docs" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def test_match_moved_docs_prefers_same_name_and_is_one_to_one(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    body = _doc("Same", "Alpha")
    p1 = _write(temp_vault, "d1/same.md", body)
    p2 = _write(temp_vault, "d2/other.md", body)
    assert sorted(index_vault(temp_vault)["created"]) == ["d1/same.md", "d2/other.md"]

    p1.unlink()
    p2.unlink()
    _write(temp_vault, "d3/same.md", body)
    _write(temp_vault, "d4/third.md", body)

    items, claimed = _match(temp_vault)
    assert items["d3/same.md"].moved_from == "d1/same.md"
    assert items["d4/third.md"].moved_from == "d2/other.md"
    assert claimed == {"d1/same.md", "d2/other.md"}


def test_match_moved_docs_single_source_binds_only_one_target(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    body = _doc("Dup", "Alpha")
    src = _write(temp_vault, "src.md", body)
    index_vault(temp_vault)
    src.unlink()
    _write(temp_vault, "copy_a.md", body)
    _write(temp_vault, "copy_b.md", body)

    items, claimed = _match(temp_vault)
    moved = [it for it in items.values() if it.moved_from is not None]
    assert len(moved) == 1 and claimed == {"src.md"}
    assert [it for it in items.values() if it.moved_from is None][0].existing_doc is None


def test_match_moved_docs_noop_for_full_or_nothing_deleted(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    body = _doc("Doc", "Alpha")
    src = _write(temp_vault, "a.md", body)
    index_vault(temp_vault)
    src.unlink()
    _write(temp_vault, "b.md", body)

    items, claimed = _match(temp_vault, full=True)
    assert claimed == set() and items["b.md"].moved_from is None

    _write(temp_vault, "a.md", body)
    items2, claimed2 = _match(temp_vault)
    assert claimed2 == set() and all(it.moved_from is None for it in items2.values())


def test_match_moved_docs_overwrite_binds_to_deleted_source(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    a = _write(temp_vault, "a.md", _doc("A", "One"))
    b = _write(temp_vault, "b.md", _doc("B", "Two"))
    index_vault(temp_vault)
    a_text = a.read_text(encoding="utf-8")
    a.unlink()
    b.write_text(a_text, encoding="utf-8")

    items, claimed = _match(temp_vault)
    assert claimed == {"a.md"}
    assert items["b.md"].moved_from == "a.md"
    assert items["b.md"].existing_doc is not None and items["b.md"].existing_doc.doc_path == "a.md"


def test_match_moved_docs_section_overlap_threshold(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    old = _write(temp_vault, "old.md", _doc("Old", "A", "B", "C"))
    index_vault(temp_vault)
    old.unlink()

    # 2 of 3 equal-size sections shared -> ratio 0.67 >= 0.6 -> move
    _write(temp_vault, "kept.md", _doc("Renamed", "A", "B", "D"))
    items, claimed = _match(temp_vault)
    assert items["kept.md"].moved_from == "old.md" and claimed == {"old.md"}

    # only 1 of 3 shared -> ratio 0.33 -> no move
    (temp_vault / "docs" / "kept.md").unlink()
    _write(temp_vault, "weak.md", _doc("Weak", "A", "X", "Y"))
    items2, claimed2 = _match(temp_vault)
    assert items2["weak.md"].moved_from is None and claimed2 == set()


def test_match_moved_docs_overlap_assigns_each_source_once(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    old = _write(temp_vault, "old.md", _doc("Old", "A", "B", "C"))
    index_vault(temp_vault)
    old.unlink()
    _write(temp_vault, "n1.md", _doc("N1", "A", "B", "D"))
    _write(temp_vault, "n2.md", _doc("N2", "A", "B", "E"))

    items, claimed = _match(temp_vault)
    assert claimed == {"old.md"}
    assert sorted(it.rel_path for it in items.values() if it.moved_from) == ["n1.md"]


def test_match_moved_docs_skips_empty_profiles_and_empty_new_docs(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    empty_old = _write(temp_vault, "empty_old.md", "---\ntitle: Empty Old\n---\n")
    full_old = _write(temp_vault, "full_old.md", _doc("Full", "A", "B"))
    index_vault(temp_vault)
    empty_old.unlink()
    full_old.unlink()
    _write(temp_vault, "new_full.md", _doc("Different", "X", "Y"))
    _write(temp_vault, "new_empty.md", "---\ntitle: Empty New\n---\n")

    items, claimed = _match(temp_vault)
    assert claimed == set()
    assert all(it.moved_from is None for it in items.values())


# ---------------------------------------------------------------------------
# discovery / models / commit helpers
# ---------------------------------------------------------------------------


def test_read_fresh_work_items_records_unreadable_files(temp_vault: Path) -> None:
    good = _write(temp_vault, "good.md", "# Good\n\nBody.\n")
    bad = temp_vault / "docs" / "bad.md"
    bad.write_bytes(b"\xff\xfe\xfd")
    failed: list[dict[str, str]] = []
    items = read_fresh_work_items(["good.md", "bad.md"], {"good.md": good, "bad.md": bad}, failed)
    assert [it.rel_path for it in items] == ["good.md"]
    assert items[0].existing_doc is None and items[0].moved_from is None
    assert [f["path"] for f in failed] == ["bad.md"]


def test_detect_sha_mismatches_ignores_unreadable_and_matching_files(temp_vault: Path) -> None:
    live = _write(temp_vault, "live.md", "# Live\n\nBody.\n")
    live_sha = sha256_text(live.read_text(encoding="utf-8"))
    disk_map = {"live.md": live, "gone.md": temp_vault / "docs" / "gone.md", "drift.md": live}
    db_shas = {"live.md": live_sha, "gone.md": "x", "drift.md": "stale"}
    paths = set(disk_map)
    got = _detect_sha_mismatches(disk_map, paths, db_shas, paths, set(), {"live.md": live_sha})
    assert got == ["drift.md"]
    assert _detect_sha_mismatches(disk_map, paths, db_shas, paths, {"drift.md"}, {}) == []


def test_read_live_doc_sha_handles_missing_case_and_os_errors(temp_vault: Path) -> None:
    p = _write(temp_vault, "Doc.md", "# Doc\n\nBody.\n")
    expected = sha256_text(p.read_text(encoding="utf-8"))
    assert read_live_doc_sha(temp_vault, p, "Doc.md") == expected
    assert read_live_doc_sha(temp_vault, p, "doc.md") is None

    class _Unreadable:
        def read_text(self, **_kw: Any) -> str:
            raise OSError("denied")

    assert read_live_doc_sha(temp_vault, _Unreadable(), "Doc.md") is None  # type: ignore[arg-type]


def test_commit_doc_result_without_doc_only_updates_buckets() -> None:
    buckets: dict[str, list[str]] = {"skipped": [], "l1_refreshed": [], "l1_reused": []}
    stats = IndexStats()
    moved: list[dict[str, str]] = []
    res = DocWorkResult("x.md", "skipped", False, IndexStats(), None, [])
    commit_doc_result(None, Path("."), res, buckets=buckets, stats=stats, moved_entries=moved)  # type: ignore[arg-type]
    assert buckets == {"skipped": ["x.md"], "l1_refreshed": [], "l1_reused": ["x.md"]}
    assert moved == []


def test_commit_index_meta_partial_run_requires_all_docs_on_new_summary_sig(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    _write(temp_vault, "a.md", _doc("A", "One"))
    index_vault(temp_vault)
    ctx = pipeline_mod._build_context(temp_vault, Settings.load(temp_vault), None, None, None, False)
    with IndexStore(temp_vault, create_if_missing=False) as store:
        store.set_meta({"summary_sig": "sentinel"})
        stale_ctx = replace(ctx, summary_sig="other-sig", prev_meta_summary_sig="old", use_default_embed=False)
        commit_index_meta_if_clean(store, stale_ctx, paths=["a.md"])
        assert store.get_meta()["summary_sig"] == "sentinel"
        ok_ctx = replace(ctx, prev_meta_summary_sig="old", use_default_embed=False)
        commit_index_meta_if_clean(store, ok_ctx, paths=["a.md"])
        assert store.get_meta()["summary_sig"] == ctx.summary_sig


# ---------------------------------------------------------------------------
# healing
# ---------------------------------------------------------------------------


def _heal_inputs(vault: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    with IndexStore(vault, create_if_missing=False) as store:
        docs = store.get_docs_map()
        return docs, store.get_sections_for_docs(sorted(docs)), store.get_meta()


def test_compute_auto_heal_updates_reembeds_on_drift_and_isolates_failures(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    _write(temp_vault, "good.md", _doc("Good Doc", "Alpha"))
    _write(temp_vault, "bad.md", _doc("Bad Doc", "Beta"))
    index_vault(temp_vault)
    docs, secs, meta = _heal_inputs(temp_vault)

    def build() -> Any:
        return pipeline_mod._build_context(temp_vault, Settings.load(temp_vault), None, None, None, False)

    kw = dict(skipped_docs=sorted(docs), existing_docs=docs, skipped_secs=secs, meta=meta, max_w=2)
    assert compute_auto_heal_updates(build(), **kw) == ([], [], [])  # no drift yet

    monkeypatch.setenv("EMBED_DIMS", "32")
    ctx = build()
    d_up, s_up, failed = compute_auto_heal_updates(ctx, **kw)
    assert failed == []
    assert sorted(p for p, _ in d_up) == ["bad.md", "good.md"]
    assert all(b is not None and len(b) == 32 * 4 for _, b in d_up)
    assert {(p, k) for p, k, _ in s_up} == {(p, k) for p, m in secs.items() for k in m}

    def flaky(text: str) -> list[float]:
        if "Bad Doc" in text:
            raise RuntimeError("embed outage")
        return ctx.emb_fn(text)

    d_up2, s_up2, failed2 = compute_auto_heal_updates(replace(ctx, emb_fn=flaky), **kw)
    assert [f["path"] for f in failed2] == ["bad.md"]
    assert [p for p, _ in d_up2] == ["good.md"]
    assert {p for p, _, _ in s_up2} == {"good.md"}


# ---------------------------------------------------------------------------
# process_single_document / custom summarizer / Phase 4 stale commit
# ---------------------------------------------------------------------------


def test_process_single_document_reads_abs_path_and_propagates_l1_failure(temp_vault: Path) -> None:
    p = _write(temp_vault, "x.md", "# X\n\n## Only\n\nShort inline.\n")
    common: dict[str, Any] = dict(
        rel_path="x.md", existing_doc=None, old_sections={}, full=False, dry_run=False,
        sec_sum_fn=lambda t, u: {}, emb_fn=lambda s: [1.0, 0.0],
    )
    res = process_single_document(abs_path=p, doc_sum_fn=lambda tr, m: "S", **common)
    assert res.status == "created" and res.doc is not None and res.doc.doc_summary == "S"

    def boom(_tree: Any, _m: dict[str, str]) -> str:
        raise RuntimeError("l1 boom")

    with pytest.raises(RuntimeError, match="l1 boom"):
        process_single_document(
            abs_path=p, doc_sum_fn=boom,
            batch_emb_fn=lambda txts: [[1.0, 0.0] for _ in txts], **common,
        )


def test_custom_summarizer_empty_body_title_edit_updates_summary_without_llm(temp_vault: Path) -> None:
    calls: list[str] = []

    def doc_sum(tree: Any, _m: dict[str, str]) -> str:
        calls.append(tree.title)
        return tree.title

    kw: dict[str, Any] = dict(
        section_summarizer=lambda t, u: {}, doc_summarizer=doc_sum,
        embed_fn=lambda s: [1.0, 0.0, 0.0, 0.0],
    )
    p = _write(temp_vault, "e.md", "---\ntitle: First Title\n---\n")
    assert index_vault(temp_vault, **kw)["created"] == ["e.md"]
    p.write_text("---\ntitle: Second Title\n---\n", encoding="utf-8")
    assert index_vault(temp_vault, **kw)["updated"] == ["e.md"]
    with IndexStore(temp_vault, create_if_missing=False) as store:
        doc = store.get_doc("e.md")
        assert doc is not None and doc.doc_summary == "Second Title"
    assert calls == ["First Title"]


def test_phase4_rebuild_not_committed_when_file_changes_during_reconciliation(
    temp_vault: Path, offline_providers: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_DIMS", "16")
    _write(temp_vault, "ok.md", _doc("OK", "Alpha"))
    index_vault(temp_vault)
    missed = _write(temp_vault, "missed.md", _doc("Missed", "Beta"))

    orig_prepare = pipeline_mod._prepare_work_items
    orig_sec = pipeline_mod.default_batch_section_summarizer

    def drop_missed(*a: Any, **kw: Any) -> Any:
        items, skipped, failed, shas = orig_prepare(*a, **kw)
        return [it for it in items if it.rel_path != "missed.md"], skipped, failed, shas

    def racing(title: str, units: Any, *, settings: Any = None) -> Any:
        missed.write_text(missed.read_text(encoding="utf-8") + "\nEdited mid-rebuild.\n", encoding="utf-8")
        return orig_sec(title, units, settings=settings)

    monkeypatch.setattr(pipeline_mod, "_prepare_work_items", drop_missed)
    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", racing)
    res = index_vault(temp_vault, workers=1)
    assert any("missed.md" in w and "during reconciliation" in w for w in res["warnings"])
    assert res["reconciled"]["created"] == []
    with IndexStore(temp_vault, create_if_missing=False) as store:
        assert store.get_doc("missed.md") is None

    monkeypatch.setattr(pipeline_mod, "_prepare_work_items", orig_prepare)
    monkeypatch.setattr(pipeline_mod, "default_batch_section_summarizer", orig_sec)
    assert index_vault(temp_vault)["created"] == ["missed.md"]
