"""Offline unit and end-to-end tests for the portable aiwiki-import-pdf skill."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = REPO_ROOT / "skills" / "aiwiki-import-pdf"
SCRIPT_PATH = SKILL_DIR / "scripts" / "parse_pdf.py"


def _load_parse_pdf_module() -> Any:
    spec = importlib.util.spec_from_file_location("aiwiki_import_pdf_parse_pdf", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_png_bytes(width: int, height: int, rgb: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    """Create a valid RGB PNG image in pure Python (no Pillow dependency)."""
    r, g, b = rgb
    raw_row = b"\x00" + bytes([r, g, b]) * width
    raw_data = raw_row * height
    compressed = zlib.compress(raw_data, level=6)

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _create_synthetic_pdf(pdf_path: Path) -> None:
    """Build a synthetic multi-page academic PDF with large figure, tiny icon, caption, and references."""
    import pymupdf

    doc = pymupdf.open()
    doc.set_metadata({"title": "Synthetic Fast Attention Paper"})

    # Page 1: Abstract + Method + Large Figure (240x160) + Tiny Icon (20x20) + Caption
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 72), "Synthetic Fast Attention Paper", fontsize=16)
    p1.insert_text((72, 110), "Abstract", fontsize=13)
    p1.insert_text(
        (72, 130),
        "Standard attention has quadratic memory overhead. We introduce a tiled kernel "
        "that reduces HBM traffic by 3.2x while preserving exact numerical output.",
        fontsize=10,
    )
    p1.insert_text((72, 180), "Method", fontsize=13)
    p1.insert_text(
        (72, 200),
        "We partition Q, K, V into SRAM blocks and apply online softmax rescaling.",
        fontsize=10,
    )

    large_png = _make_png_bytes(240, 160, (30, 100, 180))
    tiny_png = _make_png_bytes(20, 20, (220, 50, 50))
    p1.insert_image(pymupdf.Rect(72, 230, 312, 390), stream=large_png)
    p1.insert_image(pymupdf.Rect(500, 30, 520, 50), stream=tiny_png)
    p1.insert_text(
        (72, 410),
        "Figure 1: System overview of the tiled SRAM attention kernel.",
        fontsize=10,
    )

    # Page 2: Experiments + Discussion
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 72), "Experiments", fontsize=13)
    p2.insert_text(
        (72, 95),
        "On sequence length 8192, our method achieves 2.8x speedup over standard PyTorch attention.",
        fontsize=10,
    )
    p2.insert_text((72, 140), "Discussion", fontsize=13)
    p2.insert_text(
        (72, 165),
        "Limitations include register pressure for very large head dimensions; future work explores FP8.",
        fontsize=10,
    )

    # Page 3: References + Appendix A
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((72, 72), "References", fontsize=13)
    y = 95
    for idx in range(1, 15):
        p3.insert_text(
            (72, y),
            f"[{idx}] Author {idx}. Attention Paper Number {idx}. NeurIPS 2024.",
            fontsize=9,
        )
        y += 16
    p3.insert_text((72, y + 20), "Appendix A: Proof of Numerical Equivalence", fontsize=13)
    p3.insert_text(
        (72, y + 42),
        "Theorem 1 proof details and auxiliary lemmas omitted from main text.",
        fontsize=10,
    )

    doc.save(str(pdf_path))
    doc.close()


# ---------------------------------------------------------------------------
# 1. Unit tests for deterministic section stripping
# ---------------------------------------------------------------------------


def test_strip_trailing_sections_markdown_headings() -> None:
    mod = _load_parse_pdf_module()
    sample = (
        "# Fast Attention\n\n"
        "## Abstract\n"
        "Motivation, core idea, and 2.8x speedup on long sequences.\n\n"
        "## Method\n"
        "We tile Q, K, V in on-chip SRAM and maintain running max/sum statistics.\n\n"
        "## Experiments\n"
        "Benchmarked on GPT-2 and LLaMA across 2k-16k context lengths.\n\n"
        "## Discussion\n"
        "Limited by SRAM capacity for large head dimensions; future work targets FP8.\n\n"
        "## References\n"
        "[1] Vaswani et al. Attention Is All You Need. 2017.\n"
        "[2] Dao et al. FlashAttention. 2022.\n\n"
        "## Appendix A\n"
        "Full proof of online softmax equivalence and extra hyperparameter tables.\n"
    )

    cleaned, stripped = mod.strip_trailing_sections(sample)

    assert "## Abstract" in cleaned
    assert "## Method" in cleaned
    assert "## Experiments" in cleaned
    assert "## Discussion" in cleaned
    assert "## References" not in cleaned
    assert "## Appendix A" not in cleaned
    assert "Vaswani et al." not in cleaned
    assert "Full proof of online softmax" not in cleaned
    assert any("References" in s for s in stripped)
    assert any("Appendix A" in s for s in stripped)
    assert len(cleaned) < len(sample)


def test_strip_trailing_sections_bold_and_chinese_headings() -> None:
    mod = _load_parse_pdf_module()
    sample = (
        "# 论文标题\n\n"
        "## 摘要\n本文提出一种高效注意力机制，显著降低显存占用并提升长序列吞吐量。\n\n"
        "## 方法\n通过分块计算与在线归一化避免显式构造完整的注意力矩阵。\n\n"
        "## 实验\n在多个公开基准数据集上取得一致加速与零精度损失。\n\n"
        "**参考文献**\n"
        "[1] 某参考文献条目一。\n\n"
        "**A. Proof of Theorem 1**\n"
        "Detailed proof steps that consume many tokens.\n"
    )

    cleaned, stripped = mod.strip_trailing_sections(sample)
    assert "## 摘要" in cleaned
    assert "## 方法" in cleaned
    assert "## 实验" in cleaned
    assert "参考文献" not in cleaned
    assert "Detailed proof steps" not in cleaned
    assert len(stripped) == 2


def test_strip_trailing_sections_ignores_code_fence() -> None:
    mod = _load_parse_pdf_module()
    sample = (
        "# Paper\n\n"
        "## Method\n"
        "Example prompt template:\n"
        "```markdown\n"
        "## References\n"
        "Do not strip inside code block.\n"
        "```\n\n"
        "## Discussion\n"
        "Final discussion paragraph.\n"
    )
    cleaned, stripped = mod.strip_trailing_sections(sample)
    assert stripped == []
    assert "Final discussion paragraph." in cleaned


# ---------------------------------------------------------------------------
# 2. End-to-end synthetic PDF tests (pymupdf)
# ---------------------------------------------------------------------------


def test_parse_pdf_end_to_end_and_dedup(tmp_path: Path) -> None:
    pytest.importorskip("pymupdf")

    pdf_file = tmp_path / "synthetic_paper.pdf"
    _create_synthetic_pdf(pdf_file)

    vault_root = tmp_path / "vault"
    out_dir = tmp_path / "work"

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            str(pdf_file),
            "--vault",
            str(vault_root),
            "--bucket",
            "paper-synth",
            "--out-dir",
            str(out_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)

    # Archival & relative path checks
    assert summary["bucket"] == "paper-synth"
    assert summary["title"] == "Synthetic Fast Attention Paper"
    assert summary["page_count"] == 3
    assert summary["pdf_deduplicated"] is False
    assert summary["pdf_rel_path"].startswith("../attachments/paper-synth/synthetic_paper-")
    assert summary["pdf_rel_path"].endswith(".pdf")
    assert Path(summary["pdf_abs_path"]).is_file()
    assert Path(summary["pdf_abs_path"]).parent == vault_root / "docs" / "attachments" / "paper-synth"

    # Section stripping telemetry & body.md / manifest.json checks
    body_path = Path(summary["body_md_path"])
    manifest_path = Path(summary["manifest_path"])
    assert body_path.is_file()
    assert manifest_path.is_file()
    body_text = body_path.read_text(encoding="utf-8")
    assert "Abstract" in body_text
    assert "Method" in body_text
    assert "Experiments" in body_text
    assert "Discussion" in body_text
    assert "Author 14" not in body_text
    assert "Theorem 1 proof details" not in body_text
    assert summary["saved_pct"] > 0
    assert summary["stripped_chars"] < summary["original_chars"]
    assert len(summary["stripped_sections"]) >= 1

    # Image filtering & nearby caption checks
    assert summary["filtered_small_images"] >= 1
    assert len(summary["images"]) == 1
    img = summary["images"][0]
    assert img["page"] == 1
    assert img["width"] == 240
    assert img["height"] == 160
    assert img["rel_path"].startswith("../attachments/paper-synth/fig-p1-")
    assert Path(img["abs_path"]).is_file()
    assert any("Figure 1: System overview" in cap for cap in img["nearby_captions"])

    # Second run verifies SHA-256 deduplication
    proc2 = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            str(pdf_file),
            "--vault",
            str(vault_root),
            "--bucket",
            "paper-synth",
            "--out-dir",
            str(out_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    summary2 = json.loads(proc2.stdout)
    assert summary2["pdf_deduplicated"] is True
    assert summary2["pdf_abs_path"] == summary["pdf_abs_path"]


def test_parse_pdf_keep_appendix_and_no_vault(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("pymupdf")
    mod = _load_parse_pdf_module()

    pdf_file = tmp_path / "synthetic_paper.pdf"
    _create_synthetic_pdf(pdf_file)
    out_dir = tmp_path / "standalone_out"

    rc = mod.main(
        [
            str(pdf_file),
            "--bucket",
            "paper-keep",
            "--out-dir",
            str(out_dir),
            "--keep-appendix",
            "--json",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)

    assert summary["saved_pct"] == 0.0
    assert summary["stripped_sections"] == []
    assert summary["stripped_chars"] == summary["original_chars"]
    assert Path(summary["pdf_abs_path"]).parent == out_dir / "attachments" / "paper-keep"

    body_text = Path(summary["body_md_path"]).read_text(encoding="utf-8")
    assert "References" in body_text
    assert "Appendix A" in body_text


# ---------------------------------------------------------------------------
# 3. Skill bundle & migration contract checks
# ---------------------------------------------------------------------------

EXPECTED_SKILLS = (
    "aiwiki-read",
    "aiwiki-import-pdf",
    "aiwiki-import-feishu",
    "aiwiki-import-web",
    "aiwiki-export-feishu",
)

REMOVED_CLI_COMMANDS = (
    "aiwk import",
    "aiwk export",
    "aiwk parse-pdf",
    "aiwk daemon",
    "aiwk fuse",
    "aiwk weave",
    "aiwk sync",
    "aiwk video",
    "aiwiki import",
    "aiwiki export",
    "aiwiki parse-pdf",
    "aiwiki daemon",
    "aiwiki fuse",
    "aiwiki weave",
    "aiwiki sync",
    "aiwiki video",
)


def _parse_frontmatter(markdown_text: str) -> dict[str, Any]:
    match = re.match(r"\A---\n(.*?)\n---\n", markdown_text, flags=re.DOTALL)
    assert match is not None, "SKILL.md must begin with valid YAML frontmatter delimited by ---"
    parsed = yaml.safe_load(match.group(1))
    assert isinstance(parsed, dict), "YAML frontmatter must parse to a mapping"
    return parsed


def test_skill_bundle_structure() -> None:
    skill_md = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    assert "name: aiwiki-import-pdf" in skill_md
    for section in ("## 摘要", "## 方法", "## 实验", "## 讨论"):
        assert section in skill_md

    assert (SKILL_DIR / "scripts" / "parse_pdf.py").is_file()
    md_spec_link = SKILL_DIR / "references" / "markdown-spec.md"
    assert md_spec_link.is_symlink()
    assert md_spec_link.is_file()
    assert not (SKILL_DIR / "references" / "import-pdf.md").exists()
    assert "references/import-pdf.md" not in skill_md


def test_root_references_and_specs_directories_removed() -> None:
    assert not (REPO_ROOT / "references").exists()
    assert not (REPO_ROOT / "specs").exists()


def test_all_skills_structure_frontmatter_and_symlinks() -> None:
    skills_root = REPO_ROOT / "skills"
    markdown_spec = (skills_root / "markdown-spec.md").resolve()
    assert markdown_spec.is_file()
    assert not (skills_root / "aiwiki-export-video").exists()
    assert not (skills_root / "aiwiki-import-mem0").exists()

    for skill_name in EXPECTED_SKILLS:
        skill_dir = skills_root / skill_name
        assert skill_dir.is_dir(), f"Missing skill directory: {skill_dir}"

        skill_md_path = skill_dir / "SKILL.md"
        assert skill_md_path.is_file(), f"Missing SKILL.md: {skill_md_path}"
        fm = _parse_frontmatter(skill_md_path.read_text(encoding="utf-8"))
        assert fm.get("name") == skill_name
        desc = fm.get("description")
        assert isinstance(desc, str) and len(desc.strip()) >= 20

        spec_link = skill_dir / "references" / "markdown-spec.md"
        assert spec_link.is_symlink(), f"{spec_link} must be a symlink"
        assert os.readlink(spec_link) == "../../markdown-spec.md"
        assert spec_link.is_file(), f"Broken symlink: {spec_link}"
        assert spec_link.resolve() == markdown_spec


def test_skills_do_not_reference_removed_cli_commands() -> None:
    skills_root = REPO_ROOT / "skills"
    stale_cli_re = re.compile(
        r"\baiwiki\s+(?:catalog|search|outline|read|init|index|write|lint|vault|session-start|media|hooks|completion)\b"
    )
    for skill_name in EXPECTED_SKILLS:
        skill_md = (skills_root / skill_name / "SKILL.md").read_text(encoding="utf-8")
        assert stale_cli_re.search(skill_md) is None, (
            f"{skill_name}/SKILL.md must use `aiwk`, not `aiwiki <subcommand>`"
        )
        for removed_cmd in REMOVED_CLI_COMMANDS:
            pattern = r"\b" + re.escape(removed_cmd).replace(r"\ ", r"\s+") + r"\b"
            assert re.search(pattern, skill_md) is None, (
                f"{skill_name}/SKILL.md must not reference removed command `{removed_cmd}`"
            )


# ---------------------------------------------------------------------------
# 4. Expanded coverage for parse_pdf.py edge cases & fallbacks
# ---------------------------------------------------------------------------


def test_archive_pdf_url_download_and_missing_local_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_parse_pdf_module()
    bucket_dir = tmp_path / "attachments" / "paper-url"

    with pytest.raises(FileNotFoundError, match="PDF source not found"):
        mod.archive_pdf(str(tmp_path / "missing.pdf"), bucket_dir=bucket_dir, bucket="paper-url")

    monkeypatch.setattr(
        mod,
        "download_url_bytes",
        lambda url, default_stem="paper", default_ext=".pdf": (b"%PDF-1.4\nfake", "arxiv-2401.pdf"),
    )
    archived = mod.archive_pdf("https://arxiv.org/pdf/2401.12345.pdf", bucket_dir=bucket_dir, bucket="paper-url")
    assert archived["deduplicated"] is False
    assert archived["filename"].startswith("arxiv-2401-")
    assert archived["rel_path"].startswith("../attachments/paper-url/")
    assert Path(archived["abs_path"]).is_file()


def test_strip_trailing_sections_edge_cases_and_captions() -> None:
    mod = _load_parse_pdf_module()

    # Empty / whitespace only
    assert mod.strip_trailing_sections("   \n") == ("   \n", [])
    # No trailing sections
    assert mod.strip_trailing_sections("# Title\n\nBody text.") == ("# Title\n\nBody text.", [])

    # TOC dots and non-blank-preceded plain text should not trigger stripping;
    # late secondary heading (>=50% offset) triggers stripping.
    doc = (
        "# Paper\n\n"
        "References .......... 12\n"
        "Intro line\n"
        "References\n"
        + ("Body paragraph with lots of content. " * 20)
        + "\n\nAcknowledgments\n"
        "Thanks to everyone.\n"
    )
    cleaned, stripped = mod.strip_trailing_sections(doc)
    assert "References .......... 12" in cleaned
    assert "Thanks to everyone." not in cleaned
    assert stripped == ["Acknowledgments"]

    # Captions: short-line continuation, consecutive caption not merged, >220 truncation, dedup
    long_desc = "A" * 240
    page_text = (
        "Figure 1:\n"
        "System architecture overview.\n"
        "Figure 2:\n"
        "Figure 3: Standalone caption.\n"
        f"Table 1: {long_desc}\n"
        "Figure 1:\n"
        "System architecture overview.\n"
    )
    caps = mod.extract_page_captions(page_text)
    assert "Figure 1: System architecture overview." in caps
    assert "Figure 2:" in caps
    assert "Figure 3: Standalone caption." in caps
    long_caps = [c for c in caps if c.startswith("Table 1:")]
    assert len(long_caps) == 1
    assert len(long_caps[0]) == 220 and long_caps[0].endswith("...")


def test_pymupdf4llm_fallback_image_errors_and_cli_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("pymupdf")
    import pymupdf

    mod = _load_parse_pdf_module()

    pdf_file = tmp_path / "fallback_paper.pdf"
    _create_synthetic_pdf(pdf_file)
    # Add a second page reusing the exact same image to cover image dedup across pages
    with pymupdf.open(str(pdf_file)) as doc:
        p4 = doc.new_page(width=595, height=842)
        p4.insert_image(pymupdf.Rect(72, 72, 312, 232), stream=_make_png_bytes(240, 160, (30, 100, 180)))
        doc.save(str(tmp_path / "fallback_dedup.pdf"))

    # Simulate pymupdf4llm failing to import so it falls back to page.get_text("text")
    monkeypatch.setitem(sys.modules, "pymupdf4llm", None)

    vault = tmp_path / "v_fallback"
    # Omit --bucket and --out-dir to test default bucket inference & vault tmp dir resolution
    rc = mod.main([str(tmp_path / "fallback_dedup.pdf"), "--vault", str(vault)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["bucket"] == "fallback_dedup"
    assert Path(summary["body_md_path"]).parent == vault / ".aiwiki" / "tmp" / "fallback_dedup"
    assert "## Page 1" in Path(summary["body_md_path"]).read_text(encoding="utf-8")
    assert len(summary["images"]) == 1  # second identical image deduplicated

    # _resolve_pdf_dirs without vault_root and without out_dir
    b_name, b_dir, out_d = mod._resolve_pdf_dirs("https://example.com/2401.99999.pdf", None, None, None)
    assert b_name == "2401.99999"
    assert b_dir == out_d / "attachments" / "2401.99999"

    # _extract_page_images skips exceptions and empty image payloads
    class FakeDoc:
        def extract_image(self, xref: int) -> dict[str, Any]:
            if xref == 1:
                raise RuntimeError("corrupt xref")
            return {"image": b"", "width": 200, "height": 200}

    class FakePage:
        def get_images(self, full: bool = True) -> list[tuple[int, ...]]:
            return [(1,), (2,)]

    imgs, small = mod._extract_page_images(
        FakeDoc(), FakePage(), 1, "b", tmp_path, 120, 80, set(), []
    )
    assert imgs == [] and small == 0

    # CLI error return code 1 for missing PDF
    rc_err = mod.main([str(tmp_path / "does_not_exist.pdf")])
    assert rc_err == 1
    err_stderr = capsys.readouterr().err
    assert "error" in err_stderr
