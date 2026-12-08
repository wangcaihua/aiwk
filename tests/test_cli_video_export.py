"""TDD unit tests for `aiwiki export video <lint|compile|preview|render>` CLI subcommands."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

import aiwiki.video_export as video_export
from aiwiki.cli import app

runner = CliRunner()


def _install_fake_video_export(
    monkeypatch: pytest.MonkeyPatch,
    *,
    lint_fn: Any = None,
    compile_fn: Any = None,
) -> Any:
    """Patch `aiwiki.video_export` functions so CLI unit tests stay isolated."""
    if lint_fn is not None:
        monkeypatch.setattr(video_export, "lint_video_script", lint_fn)
    if compile_fn is not None:
        monkeypatch.setattr(video_export, "compile_video_script", compile_fn)
    return video_export


def _sample_compile_result(tmp_path: Path, slug: str = "flash-attention") -> dict[str, Any]:
    bundle_dir = tmp_path / ".aiwiki" / "video_cache" / slug / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    storyboard_path = tmp_path / ".aiwiki" / "video_cache" / slug / "storyboard.json"
    storyboard_path.write_text(json.dumps({"slug": slug, "fps": 30, "scenes": []}), encoding="utf-8")
    (bundle_dir / "storyboard.json").write_text(
        json.dumps({"slug": slug, "fps": 30, "scenes": []}), encoding="utf-8"
    )
    return {
        "ok": True,
        "slug": slug,
        "storyboard_path": str(storyboard_path),
        "bundle_dir": str(bundle_dir),
        "total_frames": 300,
        "fps": 30,
        "scenes": 3,
        "generated_images": [],
        "generated_snapshots": [],
        "tts_cache_hits": 2,
        "tts_generated": 1,
    }


# ---------------------------------------------------------------------------
# 1. `aiwiki export video lint`
# ---------------------------------------------------------------------------


def test_export_video_lint_ok_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "docs" / "exports" / "video" / "demo.md"
    script.parent.mkdir(parents=True)
    script.write_text("# demo\n", encoding="utf-8")

    captured: dict[str, Any] = {}

    def fake_lint(script_path: Path, vault_root: Path | None = None) -> dict[str, Any]:
        captured["script_path"] = script_path
        captured["vault_root"] = vault_root
        return {
            "ok": True,
            "script": str(script_path),
            "errors": [],
            "warnings": [],
            "summary": {"scenes": 2, "beats": 4, "errors": 0, "warnings": 0},
        }

    _install_fake_video_export(monkeypatch, lint_fn=fake_lint)

    res = runner.invoke(
        app,
        ["export", "video", "lint", str(script), "--vault", str(tmp_path), "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["summary"]["scenes"] == 2
    assert captured["script_path"] == script
    assert captured["vault_root"] == tmp_path


def test_export_video_lint_errors_exit_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "demo.md"
    script.write_text("# bad\n", encoding="utf-8")

    def fake_lint(script_path: Path, vault_root: Path | None = None) -> dict[str, Any]:
        return {
            "ok": False,
            "script": str(script_path),
            "errors": [{"code": "MISSING_FRONTMATTER", "message": "Missing required frontmatter"}],
            "warnings": [{"code": "MISSING_SOURCE", "message": "source_pages entry not found"}],
            "summary": {"scenes": 0, "beats": 0, "errors": 1, "warnings": 1},
        }

    _install_fake_video_export(monkeypatch, lint_fn=fake_lint)

    # JSON mode still prints structured payload and exits 1
    res_json = runner.invoke(app, ["export", "video", "lint", str(script), "--json"])
    assert res_json.exit_code == 1
    data = json.loads(res_json.stdout)
    assert data["ok"] is False
    assert len(data["errors"]) == 1

    # Human mode prints Rich summary/table and exits 1
    res_human = runner.invoke(app, ["export", "video", "lint", str(script)])
    assert res_human.exit_code == 1
    assert "MISSING_FRONTMATTER" in res_human.output


# ---------------------------------------------------------------------------
# 2. `aiwiki export video compile`
# ---------------------------------------------------------------------------


def test_export_video_compile_flags_and_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "docs" / "exports" / "video" / "flash-attention.md"
    script.parent.mkdir(parents=True)
    script.write_text("# script\n", encoding="utf-8")

    captured: dict[str, Any] = {}

    def fake_compile(
        script_path: Path,
        vault_root: Path | None = None,
        *,
        tts_override: str | None = None,
        regen_images: bool = False,
        skip_snapshots: bool = False,
    ) -> dict[str, Any]:
        captured.update(
            script_path=script_path,
            vault_root=vault_root,
            tts_override=tts_override,
            regen_images=regen_images,
            skip_snapshots=skip_snapshots,
        )
        return _sample_compile_result(tmp_path)

    _install_fake_video_export(monkeypatch, compile_fn=fake_compile)

    res = runner.invoke(
        app,
        [
            "export",
            "video",
            "compile",
            str(script),
            "--vault",
            str(tmp_path),
            "--tts",
            "edge",
            "--regen-images",
            "--skip-snapshots",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert data["slug"] == "flash-attention"
    assert captured["tts_override"] == "edge"
    assert captured["regen_images"] is True
    assert captured["skip_snapshots"] is True
    assert captured["vault_root"] == tmp_path


def test_export_video_compile_no_tts_overrides_tts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "demo.md"
    script.write_text("# script\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    def fake_compile(
        script_path: Path,
        vault_root: Path | None = None,
        *,
        tts_override: str | None = None,
        regen_images: bool = False,
        skip_snapshots: bool = False,
    ) -> dict[str, Any]:
        captured["tts_override"] = tts_override
        return _sample_compile_result(tmp_path, slug="demo")

    _install_fake_video_export(monkeypatch, compile_fn=fake_compile)

    res = runner.invoke(app, ["export", "video", "compile", str(script), "--no-tts"])
    assert res.exit_code == 0, res.output
    assert captured["tts_override"] == "none"


def test_export_video_compile_rejects_invalid_tts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "demo.md"
    script.write_text("# script\n", encoding="utf-8")
    _install_fake_video_export(monkeypatch, compile_fn=lambda *a, **kw: {})

    res = runner.invoke(app, ["export", "video", "compile", str(script), "--tts", "invalid"])
    assert res.exit_code != 0
    assert "--tts" in res.output


@pytest.mark.parametrize("provider", ["ark", "openai", "local", "edge", "none"])
def test_export_video_compile_accepts_all_tts_providers(
    provider: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "demo.md"
    script.write_text("# script\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    def fake_compile(
        script_path: Path,
        vault_root: Path | None = None,
        *,
        tts_override: str | None = None,
        regen_images: bool = False,
        skip_snapshots: bool = False,
    ) -> dict[str, Any]:
        captured["tts_override"] = tts_override
        return _sample_compile_result(tmp_path, slug="demo")

    _install_fake_video_export(monkeypatch, compile_fn=fake_compile)
    res = runner.invoke(app, ["export", "video", "compile", str(script), "--tts", provider, "--json"])
    assert res.exit_code == 0, res.output
    assert captured["tts_override"] == provider


# ---------------------------------------------------------------------------
# 3. `aiwiki export video preview`
# ---------------------------------------------------------------------------


def test_export_video_preview_invokes_remotion_studio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "docs" / "exports" / "video" / "demo.md"
    script.parent.mkdir(parents=True)
    script.write_text("# script\n", encoding="utf-8")

    renderer_dir = tmp_path / "video-renderer"
    renderer_dir.mkdir()
    compile_res = _sample_compile_result(tmp_path, slug="demo")

    captured_compile: dict[str, Any] = {}

    def fake_compile(
        script_path: Path,
        vault_root: Path | None = None,
        *,
        tts_override: str | None = None,
        regen_images: bool = False,
        skip_snapshots: bool = False,
    ) -> dict[str, Any]:
        captured_compile["tts_override"] = tts_override
        captured_compile["vault_root"] = vault_root
        return compile_res

    _install_fake_video_export(monkeypatch, compile_fn=fake_compile)
    monkeypatch.setattr("aiwiki.cli._video_renderer_dir", lambda: renderer_dir)

    mock_run = MagicMock(return_value=subprocess.CompletedProcess(args=[], returncode=0))
    monkeypatch.setattr("aiwiki.cli.subprocess.run", mock_run)

    res = runner.invoke(
        app,
        [
            "export",
            "video",
            "preview",
            str(script),
            "--vault",
            str(tmp_path),
            "--no-tts",
            "--port",
            "3456",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured_compile["tts_override"] == "none"
    assert captured_compile["vault_root"] == tmp_path

    mock_run.assert_called_once()
    cmd = mock_run.call_args.args[0]
    kwargs = mock_run.call_args.kwargs
    assert cmd[:3] == ["npx", "remotion", "studio"]
    assert kwargs["cwd"] == renderer_dir
    assert any("3456" in str(arg) for arg in cmd)
    assert any(compile_res["bundle_dir"] in str(arg) for arg in cmd) or (
        renderer_dir / "public" / "storyboard.json"
    ).exists()


# ---------------------------------------------------------------------------
# 4. `aiwiki export video render`
# ---------------------------------------------------------------------------


def test_export_video_render_custom_output_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "docs" / "exports" / "video" / "demo.md"
    script.parent.mkdir(parents=True)
    script.write_text("# script\n", encoding="utf-8")

    renderer_dir = tmp_path / "video-renderer"
    renderer_dir.mkdir()
    compile_res = _sample_compile_result(tmp_path, slug="demo")
    out_mp4 = tmp_path / "out" / "custom.mp4"

    _install_fake_video_export(monkeypatch, compile_fn=lambda *a, **kw: compile_res)
    monkeypatch.setattr("aiwiki.cli._video_renderer_dir", lambda: renderer_dir)

    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout="rendered", stderr="")
    )
    monkeypatch.setattr("aiwiki.cli.subprocess.run", mock_run)

    res = runner.invoke(
        app,
        [
            "export",
            "video",
            "render",
            str(script),
            "-o",
            str(out_mp4),
            "--vault",
            str(tmp_path),
            "--no-tts",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["ok"] is True
    assert Path(data["output_path"]) == out_mp4.resolve()
    assert data["slug"] == "demo"

    mock_run.assert_called_once()
    cmd = mock_run.call_args.args[0]
    kwargs = mock_run.call_args.kwargs
    assert cmd[:3] == ["npx", "remotion", "render"]
    assert "StoryboardVideo" in cmd
    assert str(out_mp4.resolve()) in cmd
    assert any(compile_res["storyboard_path"] in str(arg) for arg in cmd)
    assert any(compile_res["bundle_dir"] in str(arg) for arg in cmd)
    assert kwargs["cwd"] == renderer_dir


def test_export_video_render_default_output_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "docs" / "exports" / "video" / "my-topic.md"
    script.parent.mkdir(parents=True)
    script.write_text("# script\n", encoding="utf-8")

    renderer_dir = tmp_path / "video-renderer"
    renderer_dir.mkdir()
    compile_res = _sample_compile_result(tmp_path, slug="my-topic")

    _install_fake_video_export(monkeypatch, compile_fn=lambda *a, **kw: compile_res)
    monkeypatch.setattr("aiwiki.cli._video_renderer_dir", lambda: renderer_dir)

    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
    )
    monkeypatch.setattr("aiwiki.cli.subprocess.run", mock_run)

    res = runner.invoke(
        app,
        ["export", "video", "render", str(script), "--vault", str(tmp_path), "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    expected_mp4 = (tmp_path / "docs" / "exports" / "video" / "my-topic.mp4").resolve()
    assert Path(data["output_path"]) == expected_mp4
    cmd = mock_run.call_args.args[0]
    assert str(expected_mp4) in cmd


def test_export_video_render_propagates_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "demo.md"
    script.write_text("# script\n", encoding="utf-8")

    renderer_dir = tmp_path / "video-renderer"
    renderer_dir.mkdir()
    compile_res = _sample_compile_result(tmp_path, slug="demo")

    _install_fake_video_export(monkeypatch, compile_fn=lambda *a, **kw: compile_res)
    monkeypatch.setattr("aiwiki.cli._video_renderer_dir", lambda: renderer_dir)

    mock_run = MagicMock(
        return_value=subprocess.CompletedProcess(
            args=[], returncode=2, stdout="", stderr="Remotion render failed"
        )
    )
    monkeypatch.setattr("aiwiki.cli.subprocess.run", mock_run)

    res = runner.invoke(app, ["export", "video", "render", str(script), "--json"])
    assert res.exit_code == 2
    data = json.loads(res.stdout)
    assert data["ok"] is False
    assert data["returncode"] == 2


def test_export_video_render_missing_renderer_dir_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "demo.md"
    script.write_text("# script\n", encoding="utf-8")
    _install_fake_video_export(monkeypatch, compile_fn=lambda *a, **kw: {})
    monkeypatch.setattr("aiwiki.cli._video_renderer_dir", lambda: tmp_path / "nonexistent")

    res = runner.invoke(app, ["export", "video", "render", str(script), "--json"])
    assert res.exit_code == 1
    data = json.loads(res.stdout)
    assert data["ok"] is False
    assert "video-renderer" in data["error"] or "nonexistent" in data["error"]


def test_export_video_preview_missing_renderer_dir_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "demo.md"
    script.write_text("# script\n", encoding="utf-8")
    _install_fake_video_export(monkeypatch, compile_fn=lambda *a, **kw: {})
    monkeypatch.setattr("aiwiki.cli._video_renderer_dir", lambda: tmp_path / "nonexistent")

    res = runner.invoke(app, ["export", "video", "preview", str(script)])
    assert res.exit_code == 1

