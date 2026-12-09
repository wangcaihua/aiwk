"""Tests for lazy package imports, generalized fast-path CLI dispatch, and import hygiene."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

import aiwiki
from aiwiki import entry, fs_utils, indexing, providers, search, views, vault as vault_pkg
from aiwiki.vault import scaffold, write_markdown


def _make_sample_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    scaffold(vault)
    write_markdown(
        vault,
        "triton/gemm.md",
        (
            "# Triton GEMM\n\n"
            "## Overview\n\n"
            "Tiled matrix multiplication with SRAM buffering and warp specialization.\n\n"
            "## Kernel\n\n"
            "### Block Tiling\n\n"
            "Use tl.make_block_ptr for coalesced global loads and stores across CTA tiles.\n\n"
            "## Kernel\n\n"
            "### Block Tiling\n\n"
            "Duplicate section heading for ambiguity test.\n"
        ),
        auto_index=True,
    )
    return vault


def test_lazy_package_getattr_exports() -> None:
    from aiwiki.cli import app as cli_app
    from aiwiki.http_utils import download_url_bytes, is_http_url
    from aiwiki.indexing.pipeline import index_vault
    from aiwiki.providers.llm import chat_json
    from aiwiki.search.hybrid import search_l1
    from aiwiki.vault.linter import run_lint
    from aiwiki.views.catalog import build_catalog_view, render_catalog_markdown, render_catalog_table
    from aiwiki.views.outline import build_document_outline
    from aiwiki.views.reader import read_document

    assert aiwiki.app is cli_app
    assert views.build_catalog_view is build_catalog_view
    assert views.render_catalog_markdown is render_catalog_markdown
    assert views.render_catalog_table is render_catalog_table
    assert views.build_document_outline is build_document_outline
    assert views.read_document is read_document
    assert fs_utils.is_http_url is is_http_url
    assert fs_utils.download_url_bytes is download_url_bytes
    assert vault_pkg.run_lint is run_lint
    assert search.search_l1 is search_l1
    assert providers.chat_json is chat_json
    assert indexing.index_vault is index_vault

    for pkg in (aiwiki, views, fs_utils, vault_pkg, search, providers, indexing):
        with pytest.raises(AttributeError):
            _ = pkg.nonexistent_attr  # type: ignore[attr-defined]


def test_parse_fast_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIWIKI_VAULT", str(tmp_path / "env_vault"))

    parsed = entry._parse_fast_args(
        [],
        value_opts={**entry._VAULT_OPTS, "--prefix": "prefix", "-p": "prefix"},
        flag_opts={"--markdown": "markdown", "--json": "json"},
    )
    assert parsed == ([], {})
    assert entry._vault_from({}) == (tmp_path / "env_vault")

    res_space = entry._parse_fast_args(
        ["--vault", str(tmp_path / "v1"), "--prefix", "triton/", "--markdown", "--json"],
        value_opts={**entry._VAULT_OPTS, "--prefix": "prefix"},
        flag_opts={"--markdown": "markdown", "--json": "json"},
    )
    assert res_space == ([], {"vault": str(tmp_path / "v1"), "prefix": "triton/", "markdown": True, "json": True})

    res_eq = entry._parse_fast_args(
        [f"--output={tmp_path / 'v2'}", "--prefix=papers/", "--path=a.md", "--path=b.md", "--", "-pos"],
        value_opts={**entry._VAULT_OPTS, "--prefix": "prefix", "--path": "paths"},
        list_opts=("paths",),
        min_pos=1,
        max_pos=1,
    )
    assert res_eq == (["-pos"], {"vault": str(tmp_path / "v2"), "prefix": "papers/", "paths": ["a.md", "b.md"]})

    assert entry._parse_fast_args(["--vault"], value_opts=entry._VAULT_OPTS) is None
    assert entry._parse_fast_args(["--bad=1"], value_opts=entry._VAULT_OPTS) is None
    assert entry._parse_fast_args(["--help"], value_opts=entry._VAULT_OPTS) is None
    assert entry._parse_fast_args(["extra_pos"], value_opts=entry._VAULT_OPTS) is None


def test_fast_catalog_main_outputs_and_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    offline_providers: None,
) -> None:
    vault = _make_sample_vault(tmp_path)

    assert entry.main(["catalog", "--vault", str(vault), "--prefix", "triton/"]) == 0
    out_table = capsys.readouterr().out
    assert "Triton GEMM" in out_table
    assert "triton/gemm.md" in out_table

    assert entry.main(["catalog", "-o", str(vault), "-p", "nonexistent/"]) == 0
    assert "为空" in capsys.readouterr().out

    assert entry.main(["catalog", "-V", str(vault), "--prefix", "triton/", "--markdown"]) == 0
    assert "triton/gemm.md" in capsys.readouterr().out

    assert entry.main(["catalog", "-V", str(vault), "--prefix", "triton/", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_docs"] == 1
    assert payload["documents"][0]["path"] == "triton/gemm.md"

    missing = tmp_path / "missing_vault"
    assert entry.main(["catalog", "-V", str(missing)]) == 1
    assert "does not exist" in capsys.readouterr().out

    assert entry.main(["catalog", "-V", str(missing), "--json"]) == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["ok"] is False

    called: list[str] = []
    import aiwiki.cli as cli_pkg

    monkeypatch.setattr(cli_pkg, "app", lambda: called.append("typer"))
    assert entry.main(["catalog", "--help"]) == 0
    assert entry.main(["write", "--help"]) == 0
    monkeypatch.setenv("_AIWIKI_COMPLETE", "complete_zsh")
    assert entry.main(["catalog", "-V", str(vault)]) == 0
    assert called == ["typer", "typer", "typer"]


def test_fast_read_and_outline_commands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    offline_providers: None,
) -> None:
    vault = _make_sample_vault(tmp_path)

    # read: full, --section, --lines, --json, ambiguous, missing
    assert entry.main(["read", "-o", str(vault), "triton/gemm.md", "--section", "Overview"]) == 0
    out_sec = capsys.readouterr().out
    assert "Section: Overview" in out_sec
    assert "SRAM buffering" in out_sec

    assert entry.main(["read", "-o", str(vault), "triton/gemm.md", "--lines", "1-3", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["start_line"] == 1

    assert entry.main(["read", "-o", str(vault), "triton/gemm.md", "--section", "Block Tiling"]) == 1
    assert "重名歧义" in capsys.readouterr().out

    assert entry.main(["read", "-o", str(vault), "triton/gemm.md", "--section", "Block Tiling", "--json"]) == 1
    amb_json = json.loads(capsys.readouterr().out)
    assert len(amb_json["candidates"]) == 2

    assert entry.main(["read", "-o", str(vault), "missing.md"]) == 1
    assert "Document not found" in capsys.readouterr().out
    assert entry._run_read_fast(["--help"]) is None

    # outline: Rich, --raw, --json, missing
    assert entry.main(["outline", "-o", str(vault), "triton/gemm.md"]) == 0
    assert "Triton GEMM" in capsys.readouterr().out

    assert entry.main(["outline", "-o", str(vault), "triton/gemm.md", "--raw"]) == 0
    assert capsys.readouterr().out.lstrip().startswith("# Triton GEMM")

    assert entry.main(["outline", "-o", str(vault), "triton/gemm.md", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["path"] == "triton/gemm.md"

    assert entry.main(["outline", "-o", str(vault), "missing.md", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert entry._run_outline_fast(["--help"]) is None


def test_fast_search_session_lint_hooks_index_commands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    offline_providers: None,
) -> None:
    vault = _make_sample_vault(tmp_path)

    # search: keyword Rich + --explain, --json, missing docs, invalid arg fallbacks
    assert entry.main(["search", "-o", str(vault), "triton", "-m", "keyword", "--explain"]) == 0
    assert "Triton GEMM" in capsys.readouterr().out

    assert entry.main(["search", "-o", str(vault), "triton", "-m", "keyword", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["results"][0]["path"] == "triton/gemm.md"

    assert entry.main(["search", "-o", str(tmp_path / "no_vault"), "triton", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    assert entry._run_search_fast(["--help"]) is None
    assert entry._run_search_fast(["q", "-m", "bad"]) is None
    assert entry._run_search_fast(["q", "-k", "bad"]) is None
    assert entry._run_search_fast(["q", "-k", "99"]) is None
    assert entry._run_search_fast(["q", "--threshold", "2.0"]) is None

    # session-start: agy, plain, invalid format fallback, error swallowing
    assert entry.main(["session-start", "-o", str(vault), "-f", "agy"]) == 0
    assert "injectSteps" in capsys.readouterr().out
    assert entry.main(["session-start", "-o", str(vault), "-f", "plain"]) == 0
    assert "已挂载" in capsys.readouterr().out
    assert entry._run_session_start_fast(["--help"]) is None
    assert entry._run_session_start_fast(["-f", "xml"]) is None

    with monkeypatch.context() as mp:
        mp.setattr(
            "aiwiki.vault.session_hook.build_session_start_context",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        assert entry.main(["session-start", "-o", str(vault), "-f", "agy"]) == 0
        assert capsys.readouterr().out.strip() == "{}"
        assert entry.main(["session-start", "-o", str(vault), "-f", "plain"]) == 0
        assert capsys.readouterr().out == ""

    # lint: clean, --json, error
    assert entry.main(["lint", "-o", str(vault)]) == 0
    assert "Lint 完成" in capsys.readouterr().out
    assert entry.main(["lint", "-o", str(vault), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert entry._run_lint_fast(["--help"]) is None
    with monkeypatch.context() as mp:
        mp.setattr(
            "aiwiki.vault.linter.run_lint",
            lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("lint err")),
        )
        assert entry.main(["lint", "-o", str(vault), "--json"]) == 1
        assert json.loads(capsys.readouterr().out)["ok"] is False

    # hooks status & doctor
    assert entry.main(["hooks", "status", "-o", str(vault)]) == 0
    assert "post-commit" in capsys.readouterr().out
    assert entry.main(["hooks", "status", "-o", str(vault), "--json"]) == 0
    assert "is_git_repo" in json.loads(capsys.readouterr().out)

    assert entry.main(["hooks", "doctor", "-o", str(vault)]) == 0
    assert "AIWiki Hooks Doctor" in capsys.readouterr().out
    assert entry.main(["hooks", "doctor", "-o", str(vault), "--json"]) == 0
    assert "checks" in json.loads(capsys.readouterr().out)
    assert entry._run_hooks_fast(["install"]) is None
    assert entry._run_hooks_fast(["status", "--help"]) is None

    # index: --dry-run, --json, --quiet, partial failures, missing docs, invalid arg fallbacks
    assert entry.main(["index", "-o", str(vault), "--dry-run"]) == 0
    assert "DRY-RUN" in capsys.readouterr().out
    assert entry.main(["index", "-o", str(vault), "--json", "-p", "triton/gemm.md"]) == 0
    assert "stats" in json.loads(capsys.readouterr().out)
    assert entry.main(["index", "-o", str(vault), "--quiet"]) == 0
    assert entry.main(["index", "-o", str(tmp_path / "no_vault"), "--dry-run", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    assert entry._run_index_fast(["--help"]) is None
    assert entry._run_index_fast(["-w", "abc"]) is None
    assert entry._run_index_fast(["-w", "99"]) is None

    with monkeypatch.context() as mp:
        mp.setattr(
            "aiwiki.indexing.pipeline.index_vault",
            lambda *_a, **_kw: {
                "workers": 1,
                "created": [],
                "updated": [],
                "moved": [],
                "deleted": [],
                "skipped": [],
                "failed": [{"path": "broken.md", "error": "bad"}],
                "stats": {
                    "sections_summarized": 0,
                    "sections_reused_exact": 0,
                    "sections_reused_minor": 0,
                    "sections_inline_short": 0,
                    "l1_summaries_generated": 0,
                },
            },
        )
        assert entry.main(["index", "-o", str(vault), "--dry-run"]) == 1
        assert "索引失败" in capsys.readouterr().out
        assert entry.main(["index", "-o", str(vault), "--json"]) == 1
        _ = capsys.readouterr()
        assert entry.main(["index", "-o", str(vault), "--quiet"]) == 0
        mp.setenv("AIWIKI_HOOK_STRICT", "1")
        assert entry.main(["index", "-o", str(vault), "--quiet"]) == 1


@pytest.mark.parametrize(
    ("cli_args", "forbidden", "expected_substr"),
    [
        (["catalog", "--prefix", "triton/"], ("openai", "numpy", "jieba", "yaml", "typer", "pydantic"), "Triton GEMM"),
        (["read", "triton/gemm.md", "--lines", "1-5"], ("openai", "numpy", "jieba", "typer", "pydantic"), "Triton GEMM"),
        (["search", "triton", "-m", "keyword", "--json"], ("openai", "numpy", "jieba", "typer", "pydantic"), "triton/gemm.md"),
        (["session-start", "--format", "agy"], ("openai", "numpy", "jieba", "typer", "pydantic"), "injectSteps"),
        (["lint", "--json"], ("openai", "numpy", "jieba", "typer", "pydantic"), '"ok": true'),
        (["hooks", "status", "--json"], ("openai", "numpy", "jieba", "typer", "pydantic"), '"is_git_repo"'),
        (["index", "--dry-run", "--json"], ("openai", "numpy", "typer", "pydantic"), '"dry_run": true'),
    ],
)
def test_fast_commands_skip_heavy_imports_in_subprocess(
    tmp_path: Path,
    offline_providers: None,
    cli_args: list[str],
    forbidden: tuple[str, ...],
    expected_substr: str,
) -> None:
    vault = _make_sample_vault(tmp_path)
    probe = (
        "import sys; "
        "from aiwiki.entry import main; "
        "rc = main(); "
        f"bad = [m for m in {forbidden!r} if m in sys.modules]; "
        "assert not bad, f'unexpected heavy modules imported: {bad}'; "
        "raise SystemExit(rc)"
    )
    env = dict(os.environ)
    env["AIWIKI_VAULT"] = str(vault)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", probe, *cli_args],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert proc.returncode == 0, proc.stderr
    assert expected_substr in proc.stdout
    assert elapsed_ms < 800.0, f"{cli_args} took {elapsed_ms:.1f}ms"
