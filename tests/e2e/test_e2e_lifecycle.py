"""End-to-end lifecycle tests driving real CLI, Git hooks, and skill script subprocesses."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import sqlite3
import struct
import subprocess
import sys
import zlib
from typing import Any

import pytest

pytestmark = pytest.mark.e2e

REPO_ROOT = Path(__file__).resolve().parents[2]
PARSE_PDF_SCRIPT = REPO_ROOT / "skills" / "aiwiki-import-pdf" / "scripts" / "parse_pdf.py"
IMPORT_FEISHU_SCRIPT = REPO_ROOT / "skills" / "aiwiki-import-feishu" / "scripts" / "import_feishu.py"


def _make_e2e_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Build an isolated deterministic subprocess environment rooted at REPO_ROOT."""
    env = os.environ.copy()
    for key in (
        "AIWIKI_VAULT",
        "AIWIKI_VAULT_ROOT",
        "AIWIKI_LLM_FAIL_MATCH",
        "EMBED_DIMS",
        "AIWIKI_LARK_CLI",
    ):
        env.pop(key, None)

    env["AIWIKI_LLM_PROVIDER"] = "echo"
    env["AIWIKI_EMBED_PROVIDER"] = "hash"
    env["AIWIKI_HOOK_ASYNC"] = "0"
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_CONFIG_SYSTEM"] = "/dev/null"

    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )
    if overrides:
        env.update(overrides)
    return env


def _run_aiwiki(
    args: list[str],
    *,
    env: dict[str, str],
    cwd: Path | None = None,
    input_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute `python -m aiwiki ...` as a real subprocess."""
    proc = subprocess.run(
        [sys.executable, "-m", "aiwiki", *args],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"aiwk {' '.join(args)} failed (exit={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _run_git(
    repo: Path,
    args: list[str],
    *,
    env: dict[str, str],
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute `git ...` inside `repo` as a real subprocess."""
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"git {' '.join(args)} failed (exit={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _parse_json_stdout(proc: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    """Parse JSON object from subprocess stdout with diagnostic context on failure."""
    raw = (proc.stdout or "").strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"Expected JSON stdout, got:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        ) from exc
    assert isinstance(parsed, dict), f"Expected JSON dict, got {type(parsed).__name__}"
    return parsed


def _make_png_bytes(
    width: int, height: int, rgb: tuple[int, int, int] = (40, 120, 200)
) -> bytes:
    """Create a valid RGB PNG image in pure Python."""
    r, g, b = rgb
    raw_row = b"\x00" + bytes([r, g, b]) * width
    compressed = zlib.compress(raw_row * height, level=6)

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
    """Create a synthetic multi-page academic PDF containing text, figure, caption, and references."""
    import pymupdf

    doc = pymupdf.open()
    doc.set_metadata({"title": "Synthetic E2E Attention Paper"})

    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 72), "Synthetic E2E Attention Paper", fontsize=16)
    p1.insert_text((72, 110), "Abstract", fontsize=13)
    p1.insert_text(
        (72, 130),
        "Standard attention incurs quadratic memory overhead. Our tiled SRAM kernel "
        "reduces HBM traffic by 3.2x while preserving exact numerical output.",
        fontsize=10,
    )
    p1.insert_text((72, 180), "Method", fontsize=13)
    p1.insert_text(
        (72, 200),
        "We partition Q, K, and V tiles into shared memory and apply online softmax rescaling.",
        fontsize=10,
    )
    p1.insert_image(
        pymupdf.Rect(72, 230, 312, 390),
        stream=_make_png_bytes(240, 160, (30, 100, 180)),
    )
    p1.insert_text(
        (72, 410),
        "Figure 1: System overview of the tiled SRAM attention kernel.",
        fontsize=10,
    )

    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 72), "Experiments", fontsize=13)
    p2.insert_text(
        (72, 95),
        "At sequence length 8192, the kernel achieves 2.8x speedup over standard PyTorch attention.",
        fontsize=10,
    )
    p2.insert_text((72, 160), "References", fontsize=13)
    p2.insert_text((72, 180), "[1] Vaswani et al. Attention Is All You Need. NeurIPS 2017.", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()


def test_e2e_1_progressive_disclosure_main_flow(tmp_path: Path) -> None:
    """E2E-1: init -> media put -> write 3 docs -> catalog -> search -> outline -> read -> lint."""
    env = _make_e2e_env()
    vault = tmp_path / "vault_pd"

    init_res = _parse_json_stdout(_run_aiwiki(["init", "--vault", str(vault), "--json"], env=env))
    assert Path(init_res["vault"]).resolve() == vault.resolve()
    assert (vault / "docs").is_dir()
    assert (vault / ".aiwiki" / "index.db").is_file()

    src_png = tmp_path / "mla_diagram.png"
    src_png.write_bytes(_make_png_bytes(160, 120))
    media_res = _parse_json_stdout(
        _run_aiwiki(["media", "put", str(src_png), "--bucket", "mla", "-V", str(vault), "--json"], env=env)
    )
    assert media_res["rel_path"].startswith("attachments/mla/")
    assert Path(media_res["abs_path"]).is_file()

    mla_att_rel = f"../{media_res['rel_path']}"
    mla_body = (
        "# Multi-Head Latent Attention (MLA)\n\n"
        f"![MLA Architecture]({mla_att_rel})\n\n"
        "MLA compresses the key-value cache into a low-rank latent vector "
        r"\(c_t^{KV} = W^{DKV} h_t\) before up-projection during attention scoring."
        "\n\n"
        "## Inference Optimization\n\n"
        "### Memory Layout\n\n"
        "During autoregressive decoding, storing only the compressed latent vector and "
        "decoupled rotary key reduces per-token KV cache footprint across every transformer "
        "layer. Absorption of the up-projection matrix into the query projection avoids "
        "materializing full-width keys and values in high-bandwidth GPU memory, improving "
        "arithmetic intensity under long-context batch serving.\n\n"
        "## Training Dynamics\n\n"
        "### Memory Layout\n\n"
        "During forward and backward propagation in training, activation checkpointing "
        "retains only the down-projected latent states across attention blocks so that "
        "recomputation of full key-value heads occurs on the fly inside SRAM. This keeps "
        "peak device activation memory bounded while maintaining exact gradient flow "
        "through the joint low-rank projection matrices.\n"
    )
    triton_body = (
        "# Triton Kernel Guide\n\n"
        "Triton enables block-level GPU programming with automatic shared-memory coalescing.\n\n"
        "See also [MLA Paper](../papers/mla.md) for how latent projection reduces HBM reads.\n"
    )
    root_body = (
        "# Vault Root Overview\n\n"
        "Entry point linking [Triton Kernel Guide](notes/triton.md) and "
        f"[MLA Diagram]({media_res['rel_path']}).\n"
    )

    for rel, body, title, fm_json in [
        (
            "papers/mla.md",
            mla_body,
            "Multi-Head Latent Attention (MLA)",
            json.dumps({"tags": ["attention", "kv-cache"], "aliases": ["MLA"]}),
        ),
        (
            "notes/triton.md",
            triton_body,
            "Triton Kernel Guide",
            json.dumps({"tags": ["triton", "gpu"]}),
        ),
        (
            "root.md",
            root_body,
            "Vault Root Overview",
            json.dumps({"tags": ["overview"]}),
        ),
    ]:
        w_res = _parse_json_stdout(
            _run_aiwiki(
                [
                    "write",
                    rel,
                    "-V",
                    str(vault),
                    "--content",
                    body,
                    "--title",
                    title,
                    "--frontmatter-json",
                    fm_json,
                    "--json",
                ],
                env=env,
            )
        )
        assert w_res["written"] is True
        assert w_res["indexed"] is True

    cat_json = _parse_json_stdout(
        _run_aiwiki(["catalog", "-V", str(vault), "--json"], env=env)
    )
    assert cat_json["total_docs"] == 3
    assert {d["path"] for d in cat_json["documents"]} == {
        "papers/mla.md",
        "notes/triton.md",
        "root.md",
    }
    assert not (vault / "docs" / "catalog.md").exists()

    cat_md = _run_aiwiki(["catalog", "-V", str(vault), "--markdown"], env=env).stdout
    assert "papers/mla.md" in cat_md
    assert "notes/triton.md" in cat_md
    assert "root.md" in cat_md
    assert not (vault / "docs" / "catalog.md").exists()

    search_res = _parse_json_stdout(
        _run_aiwiki(["search", "MLA", "-V", str(vault), "--json"], env=env)
    )
    assert search_res["total_indexed"] == 3
    assert search_res["results"], "Expected search hits for 'MLA'"
    top_path = search_res["results"][0]["path"]
    assert top_path == "papers/mla.md"

    outline_res = _parse_json_stdout(
        _run_aiwiki(["outline", top_path, "-V", str(vault), "--json"], env=env)
    )
    assert outline_res["path"] == top_path
    assert outline_res["indexed"] is True
    first_h3 = outline_res["sections"][0]["children"][0]
    sec_path = first_h3["section"]
    assert sec_path == "Inference Optimization > Memory Layout"
    start_line = int(first_h3["start_line"])
    end_line = int(first_h3["end_line"])

    sec_read = _parse_json_stdout(
        _run_aiwiki(
            ["read", top_path, "--section", sec_path, "-V", str(vault), "--json"],
            env=env,
        )
    )
    lines_read = _parse_json_stdout(
        _run_aiwiki(
            ["read", top_path, "--lines", f"{start_line}-{end_line}", "-V", str(vault), "--json"],
            env=env,
        )
    )
    raw_lines = (vault / "docs" / top_path).read_text(encoding="utf-8").splitlines()
    expected_slice = "\n".join(raw_lines[start_line - 1 : end_line])

    assert sec_read["section"] == sec_path
    assert sec_read["start_line"] == start_line
    assert sec_read["end_line"] == end_line
    assert sec_read["content"] == expected_slice
    assert lines_read["start_line"] == start_line
    assert lines_read["end_line"] == end_line
    assert lines_read["content"] == expected_slice

    lint_res = _parse_json_stdout(
        _run_aiwiki(["lint", "-V", str(vault), "--json"], env=env)
    )
    assert lint_res["ok"] is True
    assert lint_res["summary"]["errors"] == 0
    assert lint_res["summary"]["total_docs"] == 3


def test_e2e_2_git_lifecycle_hooks(tmp_path: Path) -> None:
    """E2E-2: post-commit and post-checkout hooks keep SQLite catalog synced across branches."""
    env = _make_e2e_env()
    vault = tmp_path / "vault_git"

    _run_aiwiki(["init", "-o", str(vault)], env=env)
    _run_git(vault, ["config", "user.name", "AIWiki E2E"], env=env)
    _run_git(vault, ["config", "user.email", "e2e@example.com"], env=env)
    _run_git(vault, ["symbolic-ref", "HEAD", "refs/heads/main"], env=env)

    doc_a = vault / "docs" / "a.md"
    doc_a.write_text(
        "---\ntitle: Doc A\ntags: [git, hook]\n---\n\n# Doc A\n\nInitial document on main.\n",
        encoding="utf-8",
    )
    _run_git(vault, ["add", "-A"], env=env)
    _run_git(vault, ["commit", "-m", "Add a.md on main"], env=env)

    cat1 = _parse_json_stdout(_run_aiwiki(["catalog", "-V", str(vault), "--json"], env=env))
    assert cat1["total_docs"] == 1
    assert [d["path"] for d in cat1["documents"]] == ["a.md"]

    # post-commit must not dirty docs/ or index.db* (ignore optional .aiwiki/index.lock if not gitignored)
    docs_status = _run_git(vault, ["status", "--porcelain", "--", "docs"], env=env).stdout.strip()
    assert docs_status == ""
    non_lock_status = [
        line
        for line in _run_git(vault, ["status", "--porcelain"], env=env).stdout.splitlines()
        if line.strip() and not line.endswith(".aiwiki/index.lock")
    ]
    assert non_lock_status == []

    _run_git(vault, ["checkout", "-b", "feature"], env=env)
    doc_b = vault / "docs" / "b.md"
    doc_b.write_text(
        "---\ntitle: Doc B\ntags: [feature]\n---\n\n# Doc B\n\nFeature branch document.\n",
        encoding="utf-8",
    )
    _run_git(vault, ["add", "docs/b.md"], env=env)
    _run_git(vault, ["commit", "-m", "Add b.md on feature"], env=env)

    cat2 = _parse_json_stdout(_run_aiwiki(["catalog", "-V", str(vault), "--json"], env=env))
    assert cat2["total_docs"] == 2
    assert {d["path"] for d in cat2["documents"]} == {"a.md", "b.md"}

    _run_git(vault, ["checkout", "main"], env=env)
    cat3 = _parse_json_stdout(_run_aiwiki(["catalog", "-V", str(vault), "--json"], env=env))
    assert cat3["total_docs"] == 1
    assert [d["path"] for d in cat3["documents"]] == ["a.md"]

    _run_git(vault, ["rm", "docs/a.md"], env=env)
    _run_git(vault, ["commit", "-m", "Delete a.md"], env=env)

    cat4 = _parse_json_stdout(_run_aiwiki(["catalog", "-V", str(vault), "--json"], env=env))
    assert cat4["total_docs"] == 0
    assert cat4["documents"] == []


def test_e2e_3_antichurn_and_redline_cascade_via_cli(tmp_path: Path) -> None:
    """E2E-3: Verify L2 anti-churn, redline veto, H3 rename reuse, and deletion cascade via CLI."""
    env = _make_e2e_env()
    vault = tmp_path / "vault_antichurn"
    _run_aiwiki(["init", "-V", str(vault), "--json"], env=env)

    base_section_text = (
        "Our tiled kernel keeps intermediate attention probabilities inside on-chip SRAM "
        "registers across every inner block loop, achieving 3.2x higher throughput than "
        "the baseline eager implementation while maintaining strict numerical stability. "
        "Threadgroup scheduling aligns tile boundaries to warp lanes so bank conflicts "
        "remain negligible across long-context decoding batches, and the effciency "
        "of global memory reads stays consistently high throughout sustained workloads."
    )

    def _make_doc(h3_title: str | None, section_body: str | None) -> str:
        parts = [
            "# Kernel Anti-Churn Study\n",
            "## Overview\n",
            "Short overview paragraph kept under inline threshold.\n",
            "## Analysis\n",
        ]
        if h3_title is not None and section_body is not None:
            parts.append(f"### {h3_title}\n")
            parts.append(f"{section_body}\n")
        return "\n".join(parts)

    # 1. Initial write (--no-index) + index -> creates L2/L1
    _run_aiwiki(
        [
            "write",
            "notes/kernel.md",
            "-V",
            str(vault),
            "--content",
            _make_doc("Benchmark Results", base_section_text),
            "--no-index",
            "--json",
        ],
        env=env,
    )
    idx1 = _parse_json_stdout(_run_aiwiki(["index", "-V", str(vault), "--json"], env=env))
    assert idx1["created"] == ["notes/kernel.md"]
    assert idx1["stats"]["sections_summarized"] == 1
    assert idx1["stats"]["l1_summaries_generated"] == 1

    # 2. Typo-only edit ("effciency" -> "efficiency") -> minor reuse, no L2/L1 LLM churn
    typo_fixed = base_section_text.replace("effciency", "efficiency")
    _run_aiwiki(
        [
            "write",
            "notes/kernel.md",
            "-V",
            str(vault),
            "--content",
            _make_doc("Benchmark Results", typo_fixed),
            "--no-index",
            "--json",
        ],
        env=env,
    )
    idx2 = _parse_json_stdout(_run_aiwiki(["index", "-V", str(vault), "--json"], env=env))
    assert idx2["stats"]["sections_summarized"] == 0
    assert idx2["stats"]["sections_reused_minor"] == 1
    assert idx2["stats"]["l1_summaries_generated"] == 0

    # 3. Benchmark number change (3.2x -> 1.4x) -> red-line veto triggers L2 + L1 cascade
    redline_changed = typo_fixed.replace("3.2x", "1.4x")
    _run_aiwiki(
        [
            "write",
            "notes/kernel.md",
            "-V",
            str(vault),
            "--content",
            _make_doc("Benchmark Results", redline_changed),
            "--no-index",
            "--json",
        ],
        env=env,
    )
    idx3 = _parse_json_stdout(_run_aiwiki(["index", "-V", str(vault), "--json"], env=env))
    assert idx3["stats"]["sections_redline_vetoed"] == 1
    assert idx3["stats"]["sections_summarized"] == 1
    assert idx3["stats"]["l1_summaries_generated"] == 1

    # 4. H3 heading rename without body change -> exact move reuse, no L1 regeneration
    _run_aiwiki(
        [
            "write",
            "notes/kernel.md",
            "-V",
            str(vault),
            "--content",
            _make_doc("Latency Benchmarks", redline_changed),
            "--no-index",
            "--json",
        ],
        env=env,
    )
    idx4 = _parse_json_stdout(_run_aiwiki(["index", "-V", str(vault), "--json"], env=env))
    assert (
        idx4["stats"]["sections_reused_exact"] == 1
        or idx4["stats"]["sections_reused_fuzzy_move"] == 1
    )
    assert idx4["stats"]["sections_summarized"] == 0
    assert idx4["stats"]["l1_summaries_generated"] == 0

    # 5. Delete H3 section -> L1 regenerated
    _run_aiwiki(
        [
            "write",
            "notes/kernel.md",
            "-V",
            str(vault),
            "--content",
            _make_doc(None, None),
            "--no-index",
            "--json",
        ],
        env=env,
    )
    idx5 = _parse_json_stdout(_run_aiwiki(["index", "-V", str(vault), "--json"], env=env))
    assert idx5["stats"]["l1_summaries_generated"] == 1


def test_e2e_4_skills_to_vault_integration(tmp_path: Path) -> None:
    """E2E-4: parse_pdf.py and import_feishu.py subprocesses -> write --no-index -> index -> lint."""
    vault = tmp_path / "vault_skills"
    base_env = _make_e2e_env()
    _run_aiwiki(["init", "-V", str(vault), "--json"], env=base_env)

    # Build synthetic PDF
    pdf_path = tmp_path / "synthetic_paper.pdf"
    _create_synthetic_pdf(pdf_path)

    # Build mock executable lark-cli script
    mock_lark = tmp_path / "mock_lark_cli"
    png_hex = _make_png_bytes(160, 90, (20, 150, 80)).hex()
    mock_lark.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if len(args) >= 2 and args[1] == '+fetch':\n"
        "    xml = (\n"
        "        '<title>Feishu E2E Report</title>'\n"
        "        '<h1>Summary</h1>'\n"
        "        '<p>Imported via mock lark-cli subprocess.</p>'\n"
        "        '<img src=\"imgE2eTok1\" alt=\"System Diagram\"/>'\n"
        "        '<table><thead><tr><th><p>Metric</p></th><th><p>Score</p></th></tr></thead>'\n"
        "        '<tbody><tr><td><p>Throughput</p></td><td><p>1200 tok/s</p></td></tr></tbody></table>'\n"
        "    )\n"
        "    print(json.dumps({'ok': True, 'data': {'document': {'document_id': 'doxcnE2eMock1', 'content': xml}}}))\n"
        "elif len(args) >= 2 and args[1] == '+media-download':\n"
        "    out_prefix = Path(args[args.index('--output') + 1])\n"
        "    out_file = out_prefix.with_suffix('.png')\n"
        f"    out_file.write_bytes(bytes.fromhex('{png_hex}'))\n"
        "    print(json.dumps({'ok': True, 'data': {'saved_path': str(out_file)}}))\n"
        "else:\n"
        "    print(json.dumps({'ok': False, 'error': f'unexpected args: {args}'}))\n"
        "    sys.exit(1)\n",
        encoding="utf-8",
    )
    mock_lark.chmod(0o755)
    skill_env = _make_e2e_env({"AIWIKI_LARK_CLI": str(mock_lark)})

    pdf_proc = subprocess.run(
        [
            sys.executable,
            str(PARSE_PDF_SCRIPT),
            str(pdf_path),
            "--vault",
            str(vault),
            "--bucket",
            "pdf-b",
            "--json",
        ],
        env=skill_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert pdf_proc.returncode == 0, f"parse_pdf.py failed:\n{pdf_proc.stderr}"
    pdf_res = _parse_json_stdout(pdf_proc)
    body_md_path = Path(pdf_res["body_md_path"])
    manifest_path = Path(pdf_res["manifest_path"])
    assert body_md_path.is_file()
    assert manifest_path.is_file()
    assert Path(pdf_res["pdf_abs_path"]).is_file()
    assert len(pdf_res["images"]) >= 1
    assert Path(pdf_res["images"][0]["abs_path"]).is_file()

    feishu_proc = subprocess.run(
        [
            sys.executable,
            str(IMPORT_FEISHU_SCRIPT),
            "https://feishu.cn/docx/doxcnE2eMock1",
            "--vault",
            str(vault),
            "--json",
        ],
        env=skill_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert feishu_proc.returncode == 0, f"import_feishu.py failed:\n{feishu_proc.stderr}"
    feishu_res = _parse_json_stdout(feishu_proc)
    prepared_md_path = Path(feishu_res["prepared_md_path"])
    assert prepared_md_path.is_file()
    assert feishu_res["table_count"] == 1
    assert len(feishu_res["downloaded_images"]) == 1
    feishu_att_dir = vault / "docs" / "attachments" / feishu_res["bucket"]
    assert any(feishu_att_dir.iterdir())

    # Write both into vault under subdirectories so ../attachments/... links resolve
    pdf_note = (
        f"# {pdf_res['title']}\n\n"
        f"- 原文 PDF: [PDF]({pdf_res['pdf_rel_path']})\n\n"
        f"![Figure 1]({pdf_res['images'][0]['rel_path']})\n\n"
        + body_md_path.read_text(encoding="utf-8")
    )
    _run_aiwiki(
        [
            "write",
            "papers/synthetic-e2e.md",
            "-V",
            str(vault),
            "--content",
            pdf_note,
            "--title",
            pdf_res["title"],
            "--no-index",
            "--json",
        ],
        env=skill_env,
    )
    _run_aiwiki(
        [
            "write",
            "sources/feishu-e2e.md",
            "-V",
            str(vault),
            "--no-index",
            "--json",
        ],
        env=skill_env,
        input_text=prepared_md_path.read_text(encoding="utf-8"),
    )

    idx_res = _parse_json_stdout(_run_aiwiki(["index", "-V", str(vault), "--json"], env=skill_env))
    assert set(idx_res["created"]) == {"papers/synthetic-e2e.md", "sources/feishu-e2e.md"}
    assert idx_res["failed"] == []

    lint_res = _parse_json_stdout(_run_aiwiki(["lint", "-V", str(vault), "--json"], env=skill_env))
    assert lint_res["ok"] is True
    assert lint_res["summary"]["errors"] == 0
    assert lint_res["summary"]["broken_links"] == 0
    assert lint_res["summary"]["missing_attachments"] == 0


def test_e2e_5_agent_session_start_hook_lifecycle(tmp_path: Path) -> None:
    """E2E-5: install-agent -> execute SessionStart command -> verify payload -> uninstall-agent."""
    env = _make_e2e_env()
    vault = tmp_path / "vault_hook"
    workspace = tmp_path / "workspace"
    settings_path = workspace / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)

    pre_seeded = {
        "hooks": {
            "SessionStart": [
                {"hooks": [{"type": "command", "command": "echo existing-user-hook", "timeout": 5}]}
            ],
            "PreToolUse": [
                {"matcher": "Bash", "hooks": [{"type": "command", "command": "echo keep-pretool"}]}
            ],
        }
    }
    settings_path.write_text(json.dumps(pre_seeded, indent=2), encoding="utf-8")

    _run_aiwiki(["init", "-V", str(vault), "--json"], env=env)
    _run_aiwiki(
        [
            "write",
            "notes/alpha.md",
            "-V",
            str(vault),
            "--content",
            "# Alpha Note\n\nDetailed notes about attention kernels.\n",
            "--frontmatter-json",
            json.dumps({"tags": ["attention", "triton"]}),
            "--json",
        ],
        env=env,
    )
    _run_aiwiki(
        [
            "write",
            "notes/beta.md",
            "-V",
            str(vault),
            "--content",
            "# Beta Note\n\nDetailed notes about CUDA graphs.\n",
            "--frontmatter-json",
            json.dumps({"tags": ["cuda"]}),
            "--json",
        ],
        env=env,
    )

    install_res = _parse_json_stdout(
        _run_aiwiki(
            ["hooks", "install-agent", "-V", str(vault), "--target", "claude-workspace", "--json"],
            env=env,
            cwd=workspace,
        )
    )
    assert install_res["installed"] is True
    assert install_res["target"] == "claude-workspace"

    cfg_after_install = json.loads(settings_path.read_text(encoding="utf-8"))
    ss_entries = cfg_after_install["hooks"]["SessionStart"]
    assert any("existing-user-hook" in json.dumps(e) for e in ss_entries)
    aiwiki_cmds = [
        h["command"]
        for entry in ss_entries
        for h in (entry.get("hooks") or [])
        if "aiwiki session-start" in str(h.get("command") or "")
    ]
    assert len(aiwiki_cmds) == 1

    hook_proc = subprocess.run(
        shlex.split(aiwiki_cmds[0]),
        cwd=str(workspace),
        env=env,
        input=json.dumps({"hookEventName": "SessionStart"}),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert hook_proc.returncode == 0, f"Hook command failed:\n{hook_proc.stderr}"
    hook_payload = _parse_json_stdout(hook_proc)
    assert hook_payload["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    ctx = hook_payload["hookSpecificOutput"]["additionalContext"]
    assert str(vault.resolve()) in ctx
    assert "2 篇" in ctx
    assert "attention" in ctx
    assert "triton" in ctx
    assert "aiwk search" in ctx or "-m aiwiki search" in ctx
    assert "aiwk outline" in ctx or "-m aiwiki outline" in ctx
    assert "aiwk read" in ctx or "-m aiwiki read" in ctx

    uninstall_res = _parse_json_stdout(
        _run_aiwiki(
            ["hooks", "uninstall-agent", "--target", "claude-workspace", "--json"],
            env=env,
            cwd=workspace,
        )
    )
    assert uninstall_res["removed"] is True

    cfg_after_uninstall = json.loads(settings_path.read_text(encoding="utf-8"))
    remaining_ss = cfg_after_uninstall["hooks"]["SessionStart"]
    assert any("existing-user-hook" in json.dumps(e) for e in remaining_ss)
    assert not any("aiwiki session-start" in json.dumps(e) for e in remaining_ss)
    assert cfg_after_uninstall["hooks"]["PreToolUse"] == pre_seeded["hooks"]["PreToolUse"]


def test_e2e_6_fault_isolation_and_multiprocess_lock_safety(tmp_path: Path) -> None:
    """E2E-6: Flaky provider isolates failed doc while persisting good docs; concurrent indexers stay safe."""
    base_env = _make_e2e_env()
    vault = tmp_path / "vault_fault_lock"
    _run_aiwiki(["init", "-V", str(vault), "--json"], env=base_env)

    good_text = (
        "# Good Document {idx}\n\n"
        "This document has sufficient length to trigger full L1 summarization via the "
        "configured LLM provider while remaining completely healthy and free of failure "
        "triggers across all sections and paragraphs during indexing.\n"
    )
    bad_text = (
        "# Failing Document\n\n"
        "This document is long enough to invoke LLM summarization and explicitly contains "
        "the failure marker TRIGGER_FAIL so FlakyLLMProvider raises a ProviderError only "
        "for this document while other documents in the batch succeed normally.\n"
    )

    for rel, body in [
        ("good1.md", good_text.format(idx=1)),
        ("bad_doc.md", bad_text),
        ("good2.md", good_text.format(idx=2)),
    ]:
        _run_aiwiki(
            ["write", rel, "-V", str(vault), "--content", body, "--no-index", "--json"],
            env=base_env,
        )

    flaky_env = _make_e2e_env(
        {"AIWIKI_LLM_PROVIDER": "flaky", "AIWIKI_LLM_FAIL_MATCH": "TRIGGER_FAIL"}
    )
    flaky_proc = _run_aiwiki(
        ["index", "-V", str(vault), "--json"], env=flaky_env, check=False
    )
    assert flaky_proc.returncode != 0
    flaky_res = _parse_json_stdout(flaky_proc)
    assert [item["path"] for item in flaky_res["failed"]] == ["bad_doc.md"]
    assert set(flaky_res["created"]) == {"good1.md", "good2.md"}

    cat_partial = _parse_json_stdout(_run_aiwiki(["catalog", "-V", str(vault), "--json"], env=base_env))
    assert cat_partial["total_docs"] == 2
    assert {d["path"] for d in cat_partial["documents"]} == {"good1.md", "good2.md"}

    # Remove failing doc and add 4 clean docs, then run 2 concurrent indexers
    (vault / "docs" / "bad_doc.md").unlink()
    for idx in range(3, 7):
        _run_aiwiki(
            [
                "write",
                f"good{idx}.md",
                "-V",
                str(vault),
                "--content",
                good_text.format(idx=idx),
                "--no-index",
                "--json",
            ],
            env=base_env,
        )

    p1 = subprocess.Popen(
        [sys.executable, "-m", "aiwiki", "index", "-V", str(vault), "--json"],
        env=base_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-m", "aiwiki", "index", "-V", str(vault), "--json"],
        env=base_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out1, err1 = p1.communicate(timeout=60)
    out2, err2 = p2.communicate(timeout=60)
    assert p1.returncode == 0, f"Concurrent index 1 failed:\nSTDOUT:{out1}\nSTDERR:{err1}"
    assert p2.returncode == 0, f"Concurrent index 2 failed:\nSTDOUT:{out2}\nSTDERR:{err2}"
    res1 = json.loads(out1)
    res2 = json.loads(out2)
    assert res1["failed"] == []
    assert res2["failed"] == []

    # Verify SQLite integrity and full catalog count
    with sqlite3.connect(str(vault / ".aiwiki" / "index.db")) as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()
        assert integrity == ("ok",)

    cat_final = _parse_json_stdout(_run_aiwiki(["catalog", "-V", str(vault), "--json"], env=base_env))
    assert cat_final["total_docs"] == 6
    assert {d["path"] for d in cat_final["documents"]} == {f"good{i}.md" for i in range(1, 7)}


def test_e2e_7_embedding_dimension_migration(tmp_path: Path) -> None:
    """E2E-7: Index with EMBED_DIMS=64 -> search fails at 128 -> index re-embeds without LLM churn -> search works."""
    vault = tmp_path / "vault_dims"
    env64 = _make_e2e_env({"EMBED_DIMS": "64"})
    env128 = _make_e2e_env({"EMBED_DIMS": "128"})

    _run_aiwiki(["init", "-V", str(vault), "--json"], env=env64)
    docs = [
        (
            "papers/attention.md",
            "# Attention Scaling\n\nSparse attention reduces quadratic memory cost for long sequences.\n",
        ),
        (
            "notes/caching.md",
            "# KV Caching\n\nPaged attention manages key-value blocks without contiguous allocation.\n",
        ),
    ]
    for rel, body in docs:
        _run_aiwiki(
            ["write", rel, "-V", str(vault), "--content", body, "--no-index", "--json"],
            env=env64,
        )

    idx64 = _parse_json_stdout(_run_aiwiki(["index", "-V", str(vault), "--json"], env=env64))
    assert set(idx64["created"]) == {"papers/attention.md", "notes/caching.md"}

    # Switching to EMBED_DIMS=128 without re-indexing causes strict semantic search mismatch error (exit code 1)
    bad_search = _run_aiwiki(
        ["search", "anything", "-V", str(vault), "--mode", "semantic", "--json"], env=env128, check=False
    )
    assert bad_search.returncode == 1
    bad_payload = _parse_json_stdout(bad_search)
    assert bad_payload["ok"] is False
    assert "64" in bad_payload["error"] and "128" in bad_payload["error"]

    # Default hybrid search gracefully degrades to keyword + FTS5 on dimension mismatch
    degraded_search = _parse_json_stdout(
        _run_aiwiki(["search", "attention", "-V", str(vault), "--json"], env=env128)
    )
    assert degraded_search["degraded_mode"] == "keyword"
    assert degraded_search["warnings"]
    assert any(r["path"] == "papers/attention.md" for r in degraded_search["results"])

    # Running index at EMBED_DIMS=128 auto-heals embeddings without regenerating L2/L1 summaries
    migrate_res = _parse_json_stdout(_run_aiwiki(["index", "-V", str(vault), "--json"], env=env128))
    assert sorted(migrate_res["reembedded"]) == ["notes/caching.md", "papers/attention.md"]
    assert migrate_res["stats"]["sections_summarized"] == 0
    assert migrate_res["stats"]["l1_summaries_generated"] == 0
    assert migrate_res["stats"]["l1_embeddings_generated"] == 2

    ok_search = _parse_json_stdout(
        _run_aiwiki(["search", "attention", "-V", str(vault), "--json"], env=env128)
    )
    assert ok_search["total_indexed"] == 2
    assert len(ok_search["results"]) >= 1
