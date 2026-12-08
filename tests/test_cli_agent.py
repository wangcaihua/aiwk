"""Integration tests for ingest_tools, Agent CLI (--json), and thin MCP server."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from typer.testing import CliRunner

from aiwiki.cli import app
from aiwiki.daemon import DaemonServer
from aiwiki.ingest_tools import parse_pdf, put_media, read_markdown, run_lint, write_markdown
from aiwiki.mcp_server import (
    wiki_links,
    wiki_lint,
    wiki_media_put,
    wiki_parse_pdf,
    wiki_read,
    wiki_search,
    wiki_sync,
    wiki_write,
)

runner = CliRunner()


def _create_sample_pdf(pdf_path: Path) -> Path:
    """Create a real 2-page PDF with text and an embedded PNG image using PyMuPDF."""
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "FlashAttention-3: Fast and Accurate Attention with Asynchrony",
        fontsize=14,
    )
    page1.insert_text(
        (72, 110),
        "We achieve 75% H100 utilization using warp-specialization and FP8 block quantization.",
        fontsize=11,
    )
    # Create a tiny valid PNG via Pixmap and insert it into page 1
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 24, 24), False)
    pix.clear_with(128)
    img_bytes = pix.tobytes("png")
    page1.insert_image(pymupdf.Rect(72, 150, 144, 222), stream=img_bytes)

    page2 = doc.new_page()
    page2.insert_text((72, 72), "Benchmarks show 1.5x to 2.0x speedup over FlashAttention-2.", fontsize=11)

    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


# ---------------------------------------------------------------------------
# 1. Unit tests for aiwiki.ingest_tools
# ---------------------------------------------------------------------------


def test_put_media_local_and_sha256_dedup(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "docs").mkdir(parents=True)

    src = tmp_path / "diagram.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\nFAKE_PNG_PAYLOAD_12345")

    r1 = put_media(vault, str(src), bucket="paper-fa3")
    assert r1["deduplicated"] is False
    assert r1["rel_path"].startswith("attachments/paper-fa3/diagram-")
    assert (vault / "docs" / r1["rel_path"]).is_file()

    # Second put with identical bytes (even different filename) deduplicates
    src2 = tmp_path / "diagram-copy.png"
    src2.write_bytes(b"\x89PNG\r\n\x1a\nFAKE_PNG_PAYLOAD_12345")
    r2 = put_media(vault, str(src2), bucket="paper-fa3")
    assert r2["deduplicated"] is True
    assert r2["rel_path"] == r1["rel_path"]
    assert r2["sha256"] == r1["sha256"]


def test_parse_pdf_archives_and_extracts_markdown_and_images(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "docs").mkdir(parents=True)
    pdf_file = _create_sample_pdf(tmp_path / "flashattn3.pdf")

    res = parse_pdf(vault, str(pdf_file), bucket="paper-fa3")
    assert res["page_count"] == 2
    assert res["pdf_rel_path"].startswith("attachments/paper-fa3/")
    assert (vault / "docs" / res["pdf_rel_path"]).is_file()
    assert "FlashAttention-3" in res["markdown"]
    assert len(res["images"]) >= 1
    assert (vault / "docs" / res["images"][0]["rel_path"]).is_file()


def test_write_markdown_math_frontmatter_patch_and_table_validation(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "docs").mkdir(parents=True)

    # Illegal table |width must be rejected
    bad_md = "| Fig 1 | Fig 2 |\n| :---: | :---: |\n| ![a|500](img1.png) | ![b](img2.png) |\n"
    with pytest.raises(ValueError, match="table image"):
        write_markdown(vault, zone="wiki/topics", slug="bad-table", content=bad_md)

    # Valid write normalizes inline/display math and populates frontmatter
    good_md = (
        "# Attention Kernels\n\n"
        "## Overview\n\n"
        "Inline math \\(O(N^2)\\) and display:\n"
        "\\[\\text{Attn}(Q,K,V) = \\text{softmax}(QK^T/\\sqrt{d})V\\]\n\n"
        "## Benchmarks\n\n"
        "Speedup is 1.5x on H100.\n"
    )
    res = write_markdown(
        vault,
        zone="wiki/topics",
        slug="attention-kernels",
        content=good_md,
        frontmatter={"kind": "topic", "tags": ["llm-infra", "attention"]},
    )
    assert res["path"] == "wiki/topics/attention-kernels.md"
    written_text = Path(res["abs_path"]).read_text(encoding="utf-8")
    assert "$O(N^2)$" in written_text
    assert "$$\n\\text{Attn}(Q,K,V)" in written_text
    assert "zone: wiki" in written_text

    # Patch mode updates only the matching H2 section while preserving Overview
    patch_res = write_markdown(
        vault,
        zone="wiki/topics",
        slug="attention-kernels",
        content="## Benchmarks\n\nSpeedup is 2.0x on H100 with FP8.\n",
        patch=True,
    )
    assert patch_res["patched"] is True
    sec = read_markdown(vault, "wiki/topics/attention-kernels.md", section="Benchmarks")
    assert "2.0x" in sec["content"]
    overview = read_markdown(vault, "wiki/topics/attention-kernels.md", section="Overview")
    assert "$O(N^2)$" in overview["content"]


def test_run_lint_detects_issues_and_fixes_links(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "docs" / "wiki" / "topics").mkdir(parents=True)
    (vault / "docs" / "notes").mkdir(parents=True)

    # Target doc lives in wiki/topics/kv-cache.md
    (vault / "docs" / "wiki" / "topics" / "kv-cache.md").write_text(
        "---\ntitle: KV Cache\nzone: wiki\nkind: topic\nstatus: active\n---\n\n# KV Cache\n\nDetails.\n",
        encoding="utf-8",
    )
    # Note has a broken relative link to old location + missing attachment + illegal table width
    note_path = vault / "docs" / "notes" / "study.md"
    note_path.write_text(
        "---\ntitle: Study Notes\nzone: notes\nstatus: active\n---\n\n"
        "# Study Notes\n\n"
        "See [KV Cache](../old/kv-cache.md) and ![missing](../attachments/missing.png).\n\n"
        "| A | B |\n| :---: | :---: |\n| ![x|300](../attachments/missing.png) | text |\n",
        encoding="utf-8",
    )

    report = run_lint(vault, fix_links=False)
    codes = {i["code"] for i in report["issues"]}
    assert "broken_link" in codes
    assert "missing_attachment" in codes
    assert "illegal_table_image" in codes
    assert report["ok"] is False

    # Now run with fix_links=True: broken relative link to kv-cache.md should be rewritten!
    fixed_report = run_lint(vault, fix_links=True)
    assert fixed_report["summary"]["fixed_links"] == 1
    assert fixed_report["fixed"][0]["new_target"] == "../wiki/topics/kv-cache.md"
    assert "../wiki/topics/kv-cache.md" in note_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Full Agent CLI (--json) & Thin MCP Server loop with in-process Daemon
# ---------------------------------------------------------------------------


def _make_full_service(vault_root: Path) -> Any:
    """Create a real DaemonService backed by StateDB + SyncEngine + WikiSearchIndex (mock embeddings)."""
    from aiwiki.daemon import DaemonService
    from aiwiki.search_index import WikiSearchIndex
    from aiwiki.state_db import StateDB
    from aiwiki.sync_engine import SyncEngine

    def fake_embed(text: str) -> list[float]:
        # Deterministic 16-dim bag-of-chars/hash vector for zero-API semantic/hybrid search
        vec = [0.0] * 16
        for idx, ch in enumerate(text.lower()):
            vec[(ord(ch) + idx) % 16] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def fake_embed_batch(texts: list[str]) -> list[list[float]]:
        return [fake_embed(t) for t in texts]

    svc = DaemonService(vault_root)
    db_path = vault_root / ".aiwiki" / "state.db"
    qdrant_path = vault_root / ".aiwiki" / "qdrant"
    svc._state_db = StateDB(db_path)
    svc._search_index = WikiSearchIndex(
        qdrant_path=qdrant_path,
        embed_fn=fake_embed,
        embed_batch_fn=fake_embed_batch,
    )
    svc._sync_engine = SyncEngine(
        vault_root=vault_root,
        state_db=svc._state_db,
        search_index=svc._search_index,
    )
    return svc


@pytest.fixture
def live_vault_with_daemon(tmp_path: Path) -> Path:
    """Start an in-process DaemonServer with real SyncEngine + mock embeddings."""
    vault = tmp_path / "agent_vault"
    for sub in ("wiki/topics", "wiki/entities", "notes", "sources", "attachments"):
        (vault / "docs" / sub).mkdir(parents=True)

    srv = DaemonServer(vault, service_factory=_make_full_service)
    srv.start()
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield vault
    finally:
        srv.shutdown()
        t.join(timeout=5.0)


def test_full_agent_cli_json_loop(live_vault_with_daemon: Path, tmp_path: Path) -> None:
    """End-to-end CLI --json loop: parse-pdf -> write -> sync -> search -> read -> links -> lint."""
    vault = live_vault_with_daemon
    pdf_file = _create_sample_pdf(tmp_path / "fa3.pdf")

    # 1. parse-pdf --json
    r_pdf = runner.invoke(
        app,
        ["parse-pdf", str(pdf_file), "--bucket", "paper-fa3", "--json", "-o", str(vault)],
    )
    assert r_pdf.exit_code == 0, r_pdf.output
    pdf_data = json.loads(r_pdf.output)
    assert pdf_data["page_count"] == 2
    assert "FlashAttention-3" in pdf_data["markdown"]

    # 2. write two linked docs via CLI --json
    target_md = "# FlashAttention-3\n\n## Core Idea\n\nWarp specialization and FP8 attention on H100.\n"
    r_w1 = runner.invoke(
        app,
        [
            "write",
            "--zone",
            "wiki/topics",
            "--slug",
            "flashattention-3",
            "--content",
            target_md,
            "--kind",
            "topic",
            "--json",
            "-o",
            str(vault),
        ],
    )
    assert r_w1.exit_code == 0, r_w1.output
    w1_data = json.loads(r_w1.output)
    assert w1_data["path"] == "wiki/topics/flashattention-3.md"

    source_md = (
        "# FA3 Paper Import\n\n"
        "## Summary\n\n"
        f"Archived PDF: [paper](../{pdf_data['pdf_rel_path']}).\n"
        "Related topic: [FlashAttention-3](../wiki/topics/flashattention-3.md).\n"
    )
    r_w2 = runner.invoke(
        app,
        [
            "write",
            "--zone",
            "sources",
            "--slug",
            "paper-fa3",
            "--content",
            source_md,
            "--kind",
            "paper",
            "--json",
            "-o",
            str(vault),
        ],
    )
    assert r_w2.exit_code == 0, r_w2.output

    # 3. sync --explain --json
    r_sync = runner.invoke(app, ["sync", "--explain", "--json", "-o", str(vault)])
    assert r_sync.exit_code == 0, r_sync.output
    sync_data = json.loads(r_sync.output)
    assert isinstance(sync_data, dict)

    # 4. search --scope all --json
    r_search = runner.invoke(
        app,
        ["search", "FlashAttention-3", "--scope", "all", "--mode", "keyword", "--json", "-o", str(vault)],
    )
    assert r_search.exit_code == 0, r_search.output
    search_data = json.loads(r_search.output)
    assert search_data["scope"] == "all"
    assert len(search_data["results"]) >= 1

    # 5. read --section --json
    r_read = runner.invoke(
        app,
        ["read", "wiki/topics/flashattention-3.md", "--section", "Core Idea", "--json", "-o", str(vault)],
    )
    assert r_read.exit_code == 0, r_read.output
    read_data = json.loads(r_read.output)
    assert read_data["section"] == "Core Idea"
    assert "Warp specialization" in read_data["content"]

    # 6. links --json
    r_links = runner.invoke(
        app,
        ["links", "sources/paper-fa3.md", "--hops", "1", "--direction", "out", "--json", "-o", str(vault)],
    )
    assert r_links.exit_code == 0, r_links.output
    links_data = json.loads(r_links.output)
    assert links_data["path"] == "sources/paper-fa3.md"
    neighbor_paths = [n["path"] for n in links_data["neighbors"]]
    assert "wiki/topics/flashattention-3.md" in neighbor_paths

    # 7. lint --json
    r_lint = runner.invoke(app, ["lint", "--json", "-o", str(vault)])
    assert r_lint.exit_code == 0, r_lint.output
    lint_data = json.loads(r_lint.output)
    assert lint_data["ok"] is True

    # 8. daemon status --json
    r_status = runner.invoke(app, ["daemon", "status", "--json", "-o", str(vault)])
    assert r_status.exit_code == 0, r_status.output
    status_data = json.loads(r_status.output)
    assert status_data["running"] is True


def test_thin_mcp_server_delegates_all_tools(live_vault_with_daemon: Path, tmp_path: Path) -> None:
    """All 8 FastMCP tools delegate cleanly through ensure_daemon + daemon_request."""
    vault_str = str(live_vault_with_daemon)
    pdf_file = _create_sample_pdf(tmp_path / "mcp_paper.pdf")
    img_file = tmp_path / "sample.bin"
    img_file.write_bytes(b"hello-media-bytes")

    m_put = wiki_media_put(str(img_file), bucket="mcp-test", vault_root=vault_str)
    assert m_put["rel_path"].startswith("attachments/mcp-test/")

    p_res = wiki_parse_pdf(str(pdf_file), bucket="mcp-pdf", vault_root=vault_str)
    assert p_res["page_count"] == 2

    w_res = wiki_write(
        zone="wiki/entities",
        slug="paged-attention",
        content="# PagedAttention\n\n## Mechanism\n\nVirtual memory blocks for KV cache.\n",
        frontmatter={"kind": "entity", "entity_type": "concept"},
        vault_root=vault_str,
    )
    assert w_res["written"] is True

    s_res = wiki_sync(dry_run=True, explain=True, vault_root=vault_str)
    assert isinstance(s_res, dict)

    q_res = wiki_search("PagedAttention", mode="keyword", scope="wiki", vault_root=vault_str)
    assert "hits" in q_res

    r_res = wiki_read("wiki/entities/paged-attention.md", section="Mechanism", vault_root=vault_str)
    assert "Virtual memory blocks" in r_res["content"]

    l_res = wiki_links("wiki/entities/paged-attention.md", vault_root=vault_str)
    assert "neighbors" in l_res

    lint_res = wiki_lint(vault_root=vault_str)
    assert "issues" in lint_res


def test_sync_dry_run_explain_human_output_regression(live_vault_with_daemon: Path) -> None:
    """Non-JSON `aiwiki sync --dry-run --explain` renders counts and create/update events cleanly."""
    vault = live_vault_with_daemon
    (vault / "docs" / "notes" / "fresh.md").write_text(
        "---\ntitle: Fresh Note\nzone: notes\nstatus: active\n---\n\n# Fresh Note\n\n## Details\n\nThroughput increased by 30%.\n",
        encoding="utf-8",
    )

    r_dry = runner.invoke(app, ["sync", "--dry-run", "--explain", "-o", str(vault)])
    assert r_dry.exit_code == 0, r_dry.output
    assert "create=1" in r_dry.output
    assert "DRY-RUN" in r_dry.output
    assert "notes/fresh.md" in r_dry.output

    # Perform real sync, then edit a number and verify update explain table renders cleanly
    r_sync = runner.invoke(app, ["sync", "-o", str(vault)])
    assert r_sync.exit_code == 0, r_sync.output

    (vault / "docs" / "notes" / "fresh.md").write_text(
        "---\ntitle: Fresh Note\nzone: notes\nstatus: active\n---\n\n# Fresh Note\n\n## Details\n\nThroughput increased by 55%.\n",
        encoding="utf-8",
    )
    r_upd = runner.invoke(app, ["sync", "--dry-run", "--explain", "-o", str(vault)])
    assert r_upd.exit_code == 0, r_upd.output
    assert "update=1" in r_upd.output
    assert "T2" in r_upd.output


def test_ingest_tools_edge_cases_and_auditor_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover URL download, PDF fallback, fenced headings, lint schema/wikilink/self-link/UTC/LLM."""
    from aiwiki import ingest_tools

    vault = tmp_path / "vault_ing"
    (vault / "docs" / "wiki" / "topics").mkdir(parents=True)
    (vault / "docs" / "notes").mkdir(parents=True)

    # put_media missing local file & invalid bucket
    with pytest.raises(FileNotFoundError):
        put_media(vault, str(tmp_path / "nope.png"), bucket="b")
    with pytest.raises(ValueError, match="Invalid path segment"):
        put_media(vault, str(tmp_path / "nope.png"), bucket="..")

    # put_media HTTP download with content-type extension inference
    class FakeResp:
        def __init__(self, body: bytes, ctype: str) -> None:
            self._body = body
            self.headers = {"Content-Type": ctype}

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    for ext_ctype, expected_ext in [
        ("application/pdf", ".pdf"),
        ("image/png", ".png"),
        ("image/jpeg", ".jpg"),
        ("image/webp", ".webp"),
    ]:
        monkeypatch.setattr(
            ingest_tools.urllib.request,
            "urlopen",
            lambda req, timeout=30.0, ct=ext_ctype: FakeResp(ct.encode(), ct),
        )
        r = put_media(vault, "https://example.com/asset", bucket="http-dl")
        assert r["rel_path"].endswith(expected_ext)

    # parse_pdf default bucket=None + pymupdf4llm fallback to pymupdf page text
    pdf_file = _create_sample_pdf(tmp_path / "fallback_paper.pdf")
    import pymupdf4llm

    monkeypatch.setattr(pymupdf4llm, "to_markdown", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    p_res = parse_pdf(vault, str(pdf_file), bucket=None)
    assert p_res["bucket"] == "fallback_paper"
    assert "Page 1" in p_res["markdown"]

    # write_markdown validation errors & fenced code heading exclusion (Auditor #4)
    with pytest.raises(ValueError, match="Invalid zone"):
        write_markdown(vault, zone="badzone", slug="x", content="hi")
    with pytest.raises(ValueError, match="Invalid slug"):
        write_markdown(vault, zone="notes", slug="../escape", content="hi")
    with pytest.raises(ValueError, match="table image"):
        write_markdown(
            vault,
            zone="notes",
            slug="htmlimg",
            content="| A | B |\n| :---: | :---: |\n| <img src='a.png'> | ok |\n",
        )

    fenced_md = (
        "```bash\n# not-an-h1\n## Fake Heading\n```\n\n"
        "# Real Title\n\n"
        "## Real Section\n\nBody text.\n"
    )
    w = write_markdown(vault, zone="notes", slug="fenced", content=fenced_md)
    assert w["frontmatter"]["title"] == "Real Title"

    # Patch without H2 appends; patch with new H2 appends new section
    write_markdown(vault, zone="notes", slug="fenced", content="Appended paragraph.", patch=True)
    write_markdown(vault, zone="notes", slug="fenced", content="## Second Section\n\nMore.", patch=True)
    full_read = read_markdown(vault, "./docs/notes/fenced.md")
    assert full_read["sections"] == ["Real Section", "Second Section"]
    sub_read = read_markdown(vault, str((vault / "docs" / "notes" / "fenced.md").resolve()), section="Second")
    assert sub_read["section"] == "Second Section"
    with pytest.raises(KeyError, match="not found"):
        read_markdown(vault, "notes/fenced.md", section="Fake Heading")
    with pytest.raises(FileNotFoundError):
        read_markdown(vault, "notes/does-not-exist.md")

    # run_lint invalid frontmatter, duplicate titles, wikilinks, self-links, state_db orphans (Auditor #5 & #6)
    (vault / "docs" / "wiki" / "topics" / "dup1.md").write_text(
        "---\ntitle: Same Title\nzone: bad\nkind: bad\nentity_type: bad\nstatus: bad\naliases: not-a-list\nupdated_at: 2026-11-01T00:00:00\n---\n\n"
        "# Same Title\n\nSelf [link](dup1.md), [[Same Title]], [[Missing Wiki]].\n",
        encoding="utf-8",
    )
    (vault / "docs" / "wiki" / "topics" / "dup2.md").write_text(
        "---\ntitle: Same-Title\nzone: wiki\nkind: topic\nstatus: active\n---\n\n# Same-Title\n\nBody.\n",
        encoding="utf-8",
    )

    class ZeroOrphanDB:
        def list_orphans(self):
            return []

    rep_db = run_lint(vault, state_db=ZeroOrphanDB(), fix_links=False)
    codes = {i["code"] for i in rep_db["issues"]}
    assert "invalid_frontmatter" in codes
    assert "duplicate_title" in codes
    assert "broken_link" in codes
    # used_db=True means 0 orphans from DB is respected instead of falling back
    assert rep_db["summary"]["orphans"] == 0

    # fix_links=True skips state_db.list_orphans() and uses fresh scan (excluding self-links)
    rep_fix = run_lint(vault, state_db=ZeroOrphanDB(), fix_links=True)
    assert rep_fix["summary"]["orphans"] >= 1

    # Default semantic contradiction LLM with offline echo provider
    monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "echo")
    sem_rep = run_lint(vault, semantic=True)
    assert "semantic" in sem_rep

    # Additional ingest_tools branch coverage:
    # - _iter_vault_docs on missing docs/
    assert ingest_tools._iter_vault_docs(tmp_path / "no_docs_here") == []
    # - _doc_timestamp mtime fallback & invalid updated_at
    (vault / "docs" / "sources").mkdir(parents=True, exist_ok=True)
    (vault / "docs" / "sources" / "nodate.md").write_text(
        "---\ntitle: No Date\nzone: sources\nupdated_at: not-a-date\n---\n\n# No Date\n\nBody.\n",
        encoding="utf-8",
    )
    (vault / "docs" / "wiki" / "topics" / "linked-nodate.md").write_text(
        "---\ntitle: Linked No Date\nzone: wiki\ntags: [t1]\nupdated_at: 2020-01-01\n---\n\n"
        "# Linked No Date\n\nSee [No Date](../../sources/nodate) and [Dup2](dup2).\n",
        encoding="utf-8",
    )
    # - semantic lint with list return, contradictions dict return, and llm_fn exception
    r_list = run_lint(
        vault,
        semantic=True,
        llm_fn=lambda ctx: [{"claim_a": "A", "claim_b": "B", "reason": "list-contra"}],
    )
    assert len(r_list["semantic"]["contradictions"]) >= 1
    assert len(r_list["semantic"]["stale_pages"]) >= 1

    r_dict = run_lint(
        vault,
        semantic=True,
        llm_fn=lambda ctx: {"contradictions": [{"claim_a": "X", "claim_b": "Y", "reason": "dict-contra"}]},
    )
    assert len(r_dict["semantic"]["contradictions"]) >= 1

    r_err = run_lint(
        vault,
        semantic=True,
        llm_fn=lambda ctx: (_ for _ in ()).throw(RuntimeError("llm down")),
    )
    assert r_err["semantic"]["contradictions"] == []

    # - state_db.list_orphans raising falls back to scan
    class BrokenOrphanDB:
        def list_orphans(self):
            raise RuntimeError("db err")

    rep_broken_db = run_lint(vault, state_db=BrokenOrphanDB())
    assert rep_broken_db["summary"]["orphans"] >= 0

    # - _merge_h2_patch on doc with no existing H2 + patch with no H2 on empty base
    assert ingest_tools._merge_h2_patch("", "Just text") == "Just text\n"
    assert "## New" in ingest_tools._merge_h2_patch("Preamble only", "## New\n\nBody")

    # - _find_illegal_table_images skips fenced code blocks
    fenced_table = "```\n| A | B |\n| ![x|500](a.png) | y |\n```\n"
    assert ingest_tools._find_illegal_table_images(fenced_table) == []

    # - _doc_zone fallback without zone frontmatter, external links skipped, notes -> wiki staleness
    (vault / "docs" / "notes" / "nozone.md").write_text(
        "---\ntitle: No Zone Note\nupdated_at: 2026-12-07T12:00:00Z\n---\n\n"
        "# No Zone Note\n\nSee [External](https://example.com), [Anchor](#top), [Mail](mailto:a@b.com), "
        "and [Linked No Date](../wiki/topics/linked-nodate.md).\n",
        encoding="utf-8",
    )
    assert ingest_tools._doc_zone("notes/nozone.md", {}) == "notes"
    assert ingest_tools._doc_zone("sources/s.md", {}) == "sources"
    sem_rev = run_lint(vault, semantic=True, llm_fn=lambda ctx: {"contradiction": False})
    assert any(s["upstream_path"] == "notes/nozone.md" for s in sem_rev["semantic"]["stale_pages"])

    # - parse_pdf URL bucket derivation when bucket=None
    def fake_put_media(vr: Path, src: str, bucket: str) -> dict[str, Any]:
        (vr / "docs" / "attachments" / bucket).mkdir(parents=True, exist_ok=True)
        return {
            "rel_path": f"attachments/{bucket}/paper.pdf",
            "abs_path": str(pdf_file),
            "sha256": "abc123",
        }

    monkeypatch.setattr(ingest_tools, "put_media", fake_put_media)
    p_url = parse_pdf(vault, "https://arxiv.org/pdf/2407.08608.pdf", bucket=None)
    assert p_url["bucket"] == "2407.08608"


def test_cli_human_outputs_error_paths_and_daemon_subcommands(
    live_vault_with_daemon: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover non-JSON Rich outputs, validation errors, stdin/file write, and daemon CLI subcommands."""
    from aiwiki import cli as cli_mod

    vault = live_vault_with_daemon
    pdf_file = _create_sample_pdf(tmp_path / "cli_human.pdf")
    img_file = tmp_path / "pic.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nHUMAN_CLI")

    # media put (new + dedup) human output
    r_m1 = runner.invoke(app, ["media", "put", str(img_file), "--bucket", "b1", "-o", str(vault)])
    assert r_m1.exit_code == 0, r_m1.output
    r_m2 = runner.invoke(app, ["media", "put", str(img_file), "--bucket", "b1", "-o", str(vault)])
    assert r_m2.exit_code == 0 and "去重复用" in r_m2.output

    # parse-pdf human output
    r_p = runner.invoke(app, ["parse-pdf", str(pdf_file), "-o", str(vault)])
    assert r_p.exit_code == 0 and "PDF 解析完成" in r_p.output

    # write from --file, stdin, --frontmatter-json, --title, and error cases
    src_md = tmp_path / "draft.md"
    src_md.write_text("# Human Topic\n\n## Details\n\nFlashAttention kernel details.\n", encoding="utf-8")
    r_wf = runner.invoke(
        app,
        [
            "write", "--zone", "wiki/topics", "--slug", "human-topic",
            "--file", str(src_md), "--title", "Human Topic",
            "--frontmatter-json", '{"tags": ["gpu"]}', "-o", str(vault),
        ],
    )
    assert r_wf.exit_code == 0 and "已写入" in r_wf.output

    r_wstdin = runner.invoke(
        app,
        ["write", "--zone", "notes", "--slug", "stdin-note", "-o", str(vault)],
        input="# Stdin Note\n\nSee [Human Topic](../wiki/topics/human-topic.md).\n",
    )
    assert r_wstdin.exit_code == 0

    # write error paths
    assert runner.invoke(app, ["write", "--zone", "notes", "--slug", "x", "--file", str(tmp_path / "nope.md"), "-o", str(vault)]).exit_code != 0
    assert runner.invoke(app, ["write", "--zone", "notes", "--slug", "x", "--content", "a", "--frontmatter-json", "not-json", "-o", str(vault)]).exit_code != 0
    assert runner.invoke(app, ["write", "--zone", "notes", "--slug", "x", "--content", "a", "--frontmatter-json", "[1,2]", "-o", str(vault)]).exit_code != 0

    # search human output (--explain + no hits + validation errors)
    r_s = runner.invoke(app, ["search", "FlashAttention", "--mode", "keyword", "--explain", "-o", str(vault)])
    assert r_s.exit_code == 0 and "检索结果" in r_s.output
    r_sno = runner.invoke(app, ["search", "zzzznonexistenttoken999", "--mode", "keyword", "-o", str(vault)])
    assert r_sno.exit_code == 0 and "未检索到" in r_sno.output
    assert runner.invoke(app, ["search", "q", "--mode", "bad", "-o", str(vault)]).exit_code != 0
    assert runner.invoke(app, ["search", "q", "--scope", "bad", "-o", str(vault)]).exit_code != 0
    assert runner.invoke(app, ["search", "q", "-o", str(tmp_path / "no_docs")]).exit_code != 0

    # read human output (full & section)
    r_r1 = runner.invoke(app, ["read", "wiki/topics/human-topic.md", "-o", str(vault)])
    assert r_r1.exit_code == 0 and "Human Topic" in r_r1.output
    r_r2 = runner.invoke(app, ["read", "wiki/topics/human-topic.md", "--section", "Details", "-o", str(vault)])
    assert r_r2.exit_code == 0 and "Section: Details" in r_r2.output

    # links human output (with neighbors, empty neighbors, invalid direction)
    r_l1 = runner.invoke(app, ["links", "notes/stdin-note.md", "--direction", "out", "-o", str(vault)])
    assert r_l1.exit_code == 0 and "human-topic.md" in r_l1.output
    r_l2 = runner.invoke(app, ["links", "notes/stdin-note.md", "--direction", "in", "-o", str(vault)])
    assert r_l2.exit_code == 0 and "暂无图谱邻接" in r_l2.output
    assert runner.invoke(app, ["links", "notes/stdin-note.md", "--direction", "bad", "-o", str(vault)]).exit_code != 0

    # lint human output (with issues)
    r_lint = runner.invoke(app, ["lint", "-o", str(vault)])
    assert r_lint.exit_code == 0 and "Lint 完成" in r_lint.output

    # export feishu validation error & human output (mocked daemon_request)
    assert runner.invoke(app, ["export", "feishu", "-o", str(vault)]).exit_code != 0
    monkeypatch.setattr(
        cli_mod,
        "_daemon_call",
        lambda *a, **kw: {
            "mode": "file", "action": "create", "doc_token": "tok1", "url": "https://feishu.cn/x",
            "total_memories": 2, "new_memories": 1, "created_entities": ["e1"], "updated_entities": [], "evolution_entries": 0,
            "ok": True, "issues": [], "summary": {"total_docs": 1, "errors": 0, "warnings": 0, "broken_links": 0, "fixed_links": 0},
            "semantic": {
                "stale_pages": [{"wiki_path": "w.md", "upstream_path": "s.md", "wiki_updated_at": "2026-01-01", "upstream_updated_at": "2026-02-01"}],
                "contradictions": [{"page_a": "a.md", "page_b": "b.md", "claim_a": "x", "claim_b": "y", "reason": "conflict"}],
            },
            "processed_impacts": 1, "updated_wiki": ["w.md"], "created_topics": [], "repaired_wiki": [], "notes_warnings": [],
            "events": ["skip-non-dict", {"source_path": "n.md", "action": "update", "targets": ["w.md"], "reason": "ok"}],
        },
    )
    assert runner.invoke(app, ["export", "feishu", "--file", "docs/a.md", "-o", str(vault)]).exit_code == 0
    assert runner.invoke(app, ["sync-memory", "-o", str(vault)]).exit_code == 0
    r_sem = runner.invoke(app, ["lint", "--semantic", "-o", str(vault)])
    assert r_sem.exit_code == 0 and "陈旧页面" in r_sem.output and "跨页事实矛盾" in r_sem.output
    r_fuse = runner.invoke(app, ["fuse", "--explain", "-o", str(vault)])
    assert r_fuse.exit_code == 0 and "慢轨融合详情" in r_fuse.output

    # daemon subcommands: start, stop, restart, logs, status (stopped & errors)
    from aiwiki.daemon import DaemonError

    monkeypatch.setattr(cli_mod, "daemon_status", lambda o: {"running": False, "vault_root": str(o)})
    assert runner.invoke(app, ["daemon", "status", "-o", str(vault)]).exit_code == 0

    monkeypatch.setattr(cli_mod, "ensure_daemon", lambda o: {"pid": 123, "vault_root": str(o)})
    assert runner.invoke(app, ["daemon", "start", "-o", str(vault)]).exit_code == 0
    assert runner.invoke(app, ["daemon", "start", "--json", "-o", str(vault)]).exit_code == 0
    monkeypatch.setattr(cli_mod, "ensure_daemon", lambda o: (_ for _ in ()).throw(DaemonError(500, "fail")))
    assert runner.invoke(app, ["daemon", "start", "-o", str(vault)]).exit_code == 1

    monkeypatch.setattr(cli_mod, "daemon_stop", lambda o: {"stopped": True, "pid": 123})
    assert runner.invoke(app, ["daemon", "stop", "-o", str(vault)]).exit_code == 0
    assert runner.invoke(app, ["daemon", "stop", "--json", "-o", str(vault)]).exit_code == 0
    monkeypatch.setattr(cli_mod, "daemon_stop", lambda o: {"stopped": False})
    assert runner.invoke(app, ["daemon", "stop", "-o", str(vault)]).exit_code == 0

    monkeypatch.setattr(cli_mod, "daemon_restart", lambda o: {"current": {"pid": 456}})
    assert runner.invoke(app, ["daemon", "restart", "-o", str(vault)]).exit_code == 0
    assert runner.invoke(app, ["daemon", "restart", "--json", "-o", str(vault)]).exit_code == 0
    monkeypatch.setattr(cli_mod, "daemon_restart", lambda o: (_ for _ in ()).throw(DaemonError(500, "fail")))
    assert runner.invoke(app, ["daemon", "restart", "-o", str(vault)]).exit_code == 1

    monkeypatch.setattr(cli_mod, "daemon_logs", lambda o, lines=50: "")
    assert runner.invoke(app, ["daemon", "logs", "-o", str(vault)]).exit_code == 0
    monkeypatch.setattr(cli_mod, "daemon_logs", lambda o, lines=50: "log line 1")
    assert runner.invoke(app, ["daemon", "logs", "-o", str(vault)]).exit_code == 0

    # MCP optional-argument branches (no section, no frontmatter, no bucket)
    r_mcp_full = wiki_read("wiki/topics/human-topic.md", vault_root=str(vault))
    assert r_mcp_full["section"] is None
    w_mcp_nofm = wiki_write(zone="notes", slug="mcp-nofm", content="# No FM\n", vault_root=str(vault))
    assert w_mcp_nofm["written"] is True
    p_mcp_nob = wiki_parse_pdf(str(pdf_file), vault_root=str(vault))
    assert p_mcp_nob["page_count"] == 2


def test_cli_legacy_commands_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover legacy CLI commands (init, outline, sample, generate, serve, vault, index) offline."""
    import subprocess as sp

    from aiwiki import builder as builder_mod
    from aiwiki import cli as cli_mod
    from aiwiki import generator as gen_mod
    from aiwiki import outline as outline_mod
    from aiwiki import review as review_mod
    from aiwiki import search_index as si_mod
    from aiwiki import sources as sources_mod
    from aiwiki.review import ReviewResult, Verdict
    from aiwiki.sources import ContextBundle

    out = tmp_path / "legacy_wiki"

    # init
    r_init = runner.invoke(app, ["init", "-o", str(out)])
    assert r_init.exit_code == 0

    # _load_bundle missing error
    with pytest.raises(Exception):
        cli_mod._load_bundle(out)

    # _make_snippet long text with match and without match
    long_txt = "x " * 120 + "FlashAttention kernel " + "y " * 120
    assert "FlashAttention" in cli_mod._make_snippet(long_txt, "FlashAttention")
    assert cli_mod._make_snippet(long_txt, "notfound").endswith("…")

    bundle = ContextBundle(topic="LLM Infra", docs=[], memories=[])
    outline_data = {"topic": "LLM Infra", "pages": [{"slug": "index", "title": "Home", "summary": "s", "sections": ["Intro"]}]}

    approve_rev = ReviewResult(
        stage="outline",
        round_index=0,
        verdicts=[Verdict(persona="架构师", approve=True, confidence=0.9, evidence=["ok"])],
    )
    reject_rev = ReviewResult(
        stage="outline",
        round_index=0,
        verdicts=[Verdict(persona="架构师", approve=False, confidence=0.9, evidence=["bad"])],
    )

    monkeypatch.setattr(sources_mod, "build_bundle", lambda *a, **kw: bundle)
    monkeypatch.setattr(outline_mod, "generate_outline", lambda b: outline_data)
    monkeypatch.setattr(outline_mod, "revise_outline", lambda b, o, fb: outline_data)
    monkeypatch.setattr(review_mod, "append_review_log", lambda *a, **kw: None)

    # outline --no-llm-review (reject once then approve)
    human_seq = iter([False, True])
    monkeypatch.setattr(outline_mod, "review_outline", lambda p: next(human_seq))
    assert runner.invoke(app, ["outline", "-t", "LLM Infra", "--no-llm-review", "-o", str(out)]).exit_code == 0

    # outline --llm-review (reject -> redo -> auto approve)
    panel_seq = iter([reject_rev, approve_rev])
    async def fake_panel_outline(*a, **kw):
        return next(panel_seq)

    monkeypatch.setattr(review_mod, "review_outline", fake_panel_outline)
    assert runner.invoke(app, ["outline", "-t", "LLM Infra", "--max-redos", "1", "-o", str(out)]).exit_code == 0

    # outline --llm-review escalating to human gate (reject once, then approve)
    async def always_reject(*a, **kw):
        return reject_rev

    monkeypatch.setattr(review_mod, "review_outline", always_reject)
    h_seq2 = iter([False, True])
    monkeypatch.setattr(outline_mod, "review_outline", lambda p: next(h_seq2))
    assert runner.invoke(app, ["outline", "-t", "LLM Infra", "--max-redos", "0", "--max-rounds", "2", "-o", str(out)]).exit_code == 0

    # outline --llm-review exhausting human rounds -> exit non-zero
    monkeypatch.setattr(outline_mod, "review_outline", lambda p: False)
    assert runner.invoke(app, ["outline", "-t", "LLM Infra", "--max-redos", "0", "--max-rounds", "1", "-o", str(out)]).exit_code != 0

    # generate before sample approved -> error
    assert runner.invoke(app, ["generate", "-o", str(out)]).exit_code != 0

    # sample --no-llm-review
    async def fake_gen_sample(o, b, out_dir, fb=None):
        p = out_dir / "docs" / "index.md"
        p.write_text("# Home\n", encoding="utf-8")
        return p

    monkeypatch.setattr(gen_mod, "generate_sample", fake_gen_sample)
    monkeypatch.setattr(cli_mod.typer, "confirm", lambda *a, **kw: True)
    assert runner.invoke(app, ["sample", "--no-llm-review", "-o", str(out)]).exit_code == 0

    # sample --llm-review (reject -> redo -> escalate human approve)
    async def fake_rev_sample(*a, **kw):
        return reject_rev

    monkeypatch.setattr(review_mod, "review_sample", fake_rev_sample)
    assert runner.invoke(app, ["sample", "--max-redos", "1", "-o", str(out)]).exit_code == 0

    # generate success
    async def fake_gen_rest(*a, **kw):
        return None

    monkeypatch.setattr(gen_mod, "generate_rest", fake_gen_rest)
    monkeypatch.setattr(builder_mod, "write_mkdocs_yml", lambda o, t, d: o / "mkdocs.yml")
    assert runner.invoke(app, ["generate", "-o", str(out)]).exit_code == 0

    # serve missing mkdocs.yml vs present
    assert runner.invoke(app, ["serve", "-o", str(tmp_path / "empty")]).exit_code != 0
    (out / "mkdocs.yml").write_text("site_name: test\n", encoding="utf-8")
    served: list[Path] = []
    monkeypatch.setattr(builder_mod, "serve", lambda o: served.append(o))
    assert runner.invoke(app, ["serve", "-o", str(out)]).exit_code == 0
    assert served == [out]

    # vault missing docs, open -a Obsidian ok, fallback obsidian:// ok, both fail
    assert runner.invoke(app, ["vault", "-o", str(tmp_path / "no_docs")]).exit_code != 0
    monkeypatch.setattr(cli_mod.subprocess, "run", lambda *a, **kw: None)
    assert runner.invoke(app, ["vault", "-o", str(out)]).exit_code == 0

    calls_open = {"n": 0}
    def open_fallback(*a, **kw):
        calls_open["n"] += 1
        if calls_open["n"] == 1:
            raise FileNotFoundError("no open")
        return None

    monkeypatch.setattr(cli_mod.subprocess, "run", open_fallback)
    assert runner.invoke(app, ["vault", "-o", str(out)]).exit_code == 0

    def open_both_fail(*a, **kw):
        raise sp.CalledProcessError(1, "open")

    monkeypatch.setattr(cli_mod.subprocess, "run", open_both_fail)
    assert runner.invoke(app, ["vault", "-o", str(out)]).exit_code != 0

    # index command routes through daemon POST /sync to avoid Qdrant lock contention
    sync_calls: list[dict[str, Any]] = []

    def fake_run_daemon(ctx, output, endpoint, payload, *, json_out, no_auto_start):
        sync_calls.append({"endpoint": endpoint, "payload": payload})
        return {"created": ["a.md"], "updated": [], "dense_embedded_chunks": 2, "scanned": 1}

    monkeypatch.setattr(cli_mod, "_run_daemon_command", fake_run_daemon)
    assert runner.invoke(app, ["index", "-o", str(out), "--rebuild"]).exit_code == 0
    assert sync_calls == [{"endpoint": "/sync", "payload": {"full": True, "dry_run": False, "explain": False}}]
