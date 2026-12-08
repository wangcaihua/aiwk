"""Offline unit tests for aiwiki.sources."""

from pathlib import Path

import pymupdf
import pytest
from docx import Document

from aiwiki import sources


def test_context_bundle_roundtrip_and_render() -> None:
    bundle = sources.ContextBundle(
        topic="KV Cache Optimization",
        docs=[sources.SourceDoc(name="paper.pdf", kind="pdf", content="PagedAttention")],
        memories=["Use vLLM for serving"],
    )
    restored = sources.ContextBundle.from_dict(bundle.to_dict())
    assert restored == bundle

    rendered = restored.render()
    assert "# 主题\nKV Cache Optimization" in rendered
    assert "# 历史记忆（来自 mem0）" in rendered
    assert "- Use vLLM for serving" in rendered
    assert "# 参考文档 1：paper.pdf（pdf）" in rendered


def test_load_and_collect_documents_md_docx_pdf(tmp_path: Path) -> None:
    # 1. Markdown & unsupported file inside a subdirectory
    sub = tmp_path / "docs_in"
    sub.mkdir()
    md_file = sub / "note.md"
    md_file.write_text("# Note\nHello world", encoding="utf-8")
    (sub / "ignore.bin").write_bytes(b"\x00\x01")

    # 2. Real DOCX with paragraph + table
    docx_file = sub / "spec.docx"
    doc = Document()
    doc.add_paragraph("System Architecture")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Key"
    table.rows[0].cells[1].text = "Value"
    doc.save(str(docx_file))

    # 3. Real single-page PDF via PyMuPDF
    pdf_file = tmp_path / "paper.pdf"
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), "FlashAttention PDF Content")
    pdf_doc.save(str(pdf_file))
    pdf_doc.close()

    collected = sources.collect_documents([sub, pdf_file, tmp_path / "nonexistent.md"])
    by_name = {d.name: d for d in collected}
    assert set(by_name.keys()) == {"note.md", "spec.docx", "paper.pdf"}
    assert by_name["note.md"].kind == "text"
    assert "Hello world" in by_name["note.md"].content
    assert by_name["spec.docx"].kind == "docx"
    assert "System Architecture" in by_name["spec.docx"].content
    assert "| Key | Value |" in by_name["spec.docx"].content
    assert by_name["paper.pdf"].kind == "pdf"
    assert "FlashAttention" in by_name["paper.pdf"].content


def test_collect_memories_budget_and_build_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeMemory:
        def search(self, topic: str, top_k: int = 10, filters=None):
            assert filters == {"user_id": "tester"}
            return {
                "results": [
                    {"memory": "m1 " + ("a" * 50)},
                    {"memory": "m2 " + ("b" * 50)},
                    {"memory": "m3 " + ("c" * 50)},
                ]
            }

    monkeypatch.setenv("MEM0_USER_ID", "tester")
    monkeypatch.setattr(sources, "build_memory", lambda: FakeMemory())
    monkeypatch.setattr(sources, "MEM0_BUDGET_CHARS", 110)

    mems = sources.collect_memories("topic", top_k=5)
    assert len(mems) == 2

    # Test _apply_doc_budget truncation and empty list
    assert sources._apply_doc_budget([]) == []
    monkeypatch.setattr(sources, "DOC_BUDGET_CHARS", 20)
    f = tmp_path / "long.txt"
    f.write_text("x" * 100, encoding="utf-8")

    bundle = sources.build_bundle("topic", doc_paths=[f], use_mem0=True)
    assert len(bundle.docs) == 1
    assert "已截断" in bundle.docs[0].content
    assert len(bundle.memories) == 2

    bundle_no_mem = sources.build_bundle("topic", doc_paths=[], use_mem0=False)
    assert bundle_no_mem.docs == []
    assert bundle_no_mem.memories == []
