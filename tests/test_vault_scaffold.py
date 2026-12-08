"""Tests for AIWiki Phase 1 Vault scaffold (aiwiki/builder.py)."""

import json
import subprocess
from pathlib import Path

from aiwiki.builder import scaffold


EXPECTED_COLOR_GROUP_QUERIES = [
    "path:wiki/entities/",
    "path:wiki/",
    "path:notes/",
    "path:sources/",
]

EXPECTED_GITIGNORE_RULES = [
    ".aiwiki/state.db*",
    ".aiwiki/qdrant/",
    ".aiwiki/daemon.*",
    ".aiwiki/video_cache/",
    "site/",
]


def test_scaffold_creates_unified_directories(tmp_path: Path) -> None:
    vault = tmp_path / "my-vault"
    result = scaffold(vault)

    assert result == vault
    for rel in [
        ".aiwiki",
        "docs/wiki/topics",
        "docs/wiki/entities",
        "docs/notes",
        "docs/sources",
        "docs/exports/video",
        "docs/attachments",
    ]:
        assert (vault / rel).is_dir(), f"Missing directory: {rel}"


def test_scaffold_installs_image_layout_css_and_enables_snippet(tmp_path: Path) -> None:
    vault = tmp_path / "my-vault"
    scaffold(vault)

    mkdocs_css = vault / "docs" / "stylesheets" / "image-layout.css"
    obsidian_css = vault / "docs" / ".obsidian" / "snippets" / "image-layout.css"
    appearance_path = vault / "docs" / ".obsidian" / "appearance.json"

    assert mkdocs_css.is_file()
    assert obsidian_css.is_file()
    assert mkdocs_css.read_text(encoding="utf-8") == obsidian_css.read_text(encoding="utf-8")
    assert len(mkdocs_css.read_text(encoding="utf-8").strip()) > 0

    appearance = json.loads(appearance_path.read_text(encoding="utf-8"))
    assert "image-layout" in appearance.get("enabledCssSnippets", [])


def test_scaffold_creates_obsidian_graph_json(tmp_path: Path) -> None:
    vault = tmp_path / "my-vault"
    scaffold(vault)

    graph_path = vault / "docs" / ".obsidian" / "graph.json"
    assert graph_path.is_file()

    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    assert graph["showAttachments"] is False

    color_groups = graph.get("colorGroups", [])
    queries = [g["query"] for g in color_groups]
    assert queries == EXPECTED_COLOR_GROUP_QUERIES
    # path:wiki/entities/ must precede path:wiki/ so Obsidian matches entities first
    assert queries.index("path:wiki/entities/") < queries.index("path:wiki/")

    for group in color_groups:
        assert "color" in group
        assert isinstance(group["color"].get("rgb"), int)
        assert group["color"].get("a") == 1


def test_scaffold_initializes_git_repo_and_gitignore(tmp_path: Path) -> None:
    vault = tmp_path / "my-vault"
    scaffold(vault)

    assert (vault / ".git").is_dir()

    gitignore_path = vault / ".gitignore"
    assert gitignore_path.is_file()
    lines = [line.strip() for line in gitignore_path.read_text(encoding="utf-8").splitlines()]
    for rule in EXPECTED_GITIGNORE_RULES:
        assert rule in lines, f"Missing .gitignore rule: {rule}"


def test_scaffold_skips_git_init_if_already_in_git_repo(tmp_path: Path) -> None:
    parent_repo = tmp_path / "parent-repo"
    parent_repo.mkdir()
    subprocess.run(["git", "init"], cwd=str(parent_repo), check=True, capture_output=True)

    nested_vault = parent_repo / "sub-vault"
    scaffold(nested_vault)

    # Should NOT create a nested .git directory when parent is already a git repo
    assert not (nested_vault / ".git").exists()
    # Should still write .gitignore
    assert (nested_vault / ".gitignore").is_file()


def test_scaffold_is_idempotent_and_preserves_existing_settings(tmp_path: Path) -> None:
    vault = tmp_path / "my-vault"
    obsidian_dir = vault / "docs" / ".obsidian"
    obsidian_dir.mkdir(parents=True, exist_ok=True)

    # Pre-populate custom appearance.json, graph.json, and .gitignore
    appearance_path = obsidian_dir / "appearance.json"
    appearance_path.write_text(
        json.dumps(
            {
                "theme": "obsidian",
                "baseFontSize": 16,
                "enabledCssSnippets": ["my-custom-snippet"],
            }
        ),
        encoding="utf-8",
    )

    graph_path = obsidian_dir / "graph.json"
    custom_group = {"query": "tag:#important", "color": {"a": 1, "rgb": 16711680}}
    graph_path.write_text(
        json.dumps(
            {
                "showArrow": True,
                "nodeSizeMultiplier": 1.2,
                "colorGroups": [custom_group],
            }
        ),
        encoding="utf-8",
    )

    gitignore_path = vault / ".gitignore"
    gitignore_path.write_text("*.tmp\n.DS_Store\n", encoding="utf-8")

    # Run scaffold twice to verify merge + idempotency
    scaffold(vault)
    scaffold(vault)

    appearance = json.loads(appearance_path.read_text(encoding="utf-8"))
    assert appearance["theme"] == "obsidian"
    assert appearance["baseFontSize"] == 16
    assert appearance["enabledCssSnippets"] == ["my-custom-snippet", "image-layout"]

    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    assert graph["showArrow"] is True
    assert graph["nodeSizeMultiplier"] == 1.2
    assert graph["showAttachments"] is False

    queries = [g["query"] for g in graph["colorGroups"]]
    assert "tag:#important" in queries
    for q in EXPECTED_COLOR_GROUP_QUERIES:
        assert queries.count(q) == 1
    assert queries.index("path:wiki/entities/") < queries.index("path:wiki/")

    gitignore_lines = [
        line.strip()
        for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert "*.tmp" in gitignore_lines
    assert ".DS_Store" in gitignore_lines
    for rule in EXPECTED_GITIGNORE_RULES:
        assert gitignore_lines.count(rule) == 1


def test_builder_mkdocs_yml_context_serve_and_edge_cases(
    tmp_path: Path, monkeypatch
) -> None:
    import yaml

    from aiwiki import builder

    vault = tmp_path / "mk-vault"
    obsidian = vault / "docs" / ".obsidian"
    obsidian.mkdir(parents=True)
    # Corrupted JSON files should be gracefully recovered
    (obsidian / "appearance.json").write_text("{broken json", encoding="utf-8")
    (obsidian / "graph.json").write_text("{broken json", encoding="utf-8")
    # Existing .gitignore without trailing newline
    (vault / ".gitignore").write_text("*.log", encoding="utf-8")

    scaffold(vault)
    assert builder.context_path(vault) == vault / builder.CONTEXT_FILENAME

    outline = {
        "pages": [
            {"slug": "index", "title": "首页", "section": "概览"},
            {"slug": "arch", "title": "架构", "section": "核心"},
            {"slug": "perf", "title": "性能", "section": "核心"},
        ]
    }
    yml_path = builder.write_mkdocs_yml(vault, "Test Wiki", outline)
    cfg = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
    assert cfg["site_name"] == "Test Wiki"
    assert cfg["nav"] == [
        {"首页": "index.md"},
        {"核心": [{"架构": "arch.md"}, {"性能": "perf.md"}]},
    ]
    assert (vault / builder.MATH_HOOK).is_file()

    # Non-list enabledCssSnippets / colorGroups reset cleanly
    (obsidian / "appearance.json").write_text('{"enabledCssSnippets": "bad"}', encoding="utf-8")
    (obsidian / "graph.json").write_text('{"colorGroups": "bad"}', encoding="utf-8")
    scaffold(vault)
    assert json.loads((obsidian / "appearance.json").read_text())["enabledCssSnippets"] == ["image-layout"]
    assert len(json.loads((obsidian / "graph.json").read_text())["colorGroups"]) == 4

    # Exercise serve() and git FileNotFoundError fallback without spawning real processes
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(cmd)
        if cmd[0] == "git":
            raise FileNotFoundError("git not installed")
        return None

    monkeypatch.setattr(builder.subprocess, "run", fake_run)
    builder.serve(vault)
    assert ["mkdocs", "serve"] in seen_cmds
    assert builder._is_inside_git_repo(vault) is False
    builder._ensure_git_repo_and_gitignore(vault)



def test_exports_dir_is_excluded_from_daemon_sync_and_lint(tmp_path: Path) -> None:
    from aiwiki.daemon.watcher import is_watched_markdown_path
    from aiwiki.ingest_tools import run_lint
    from aiwiki.sync_engine import _is_ignored_path

    vault = tmp_path / "my-vault"
    scaffold(vault)

    export_md = vault / "docs" / "exports" / "video" / "demo.md"
    export_md.write_text(
        "---\ntitle: Demo\nzone: export\nkind: video-script\n---\n\n## S01 | title | Hello\n",
        encoding="utf-8",
    )

    assert _is_ignored_path(("exports", "video", "demo.md")) is True
    assert is_watched_markdown_path(vault / "docs", str(export_md)) is False

    lint_report = run_lint(vault)
    assert lint_report["summary"]["errors"] == 0
    assert all("exports/" not in str(issue.get("path", "")) for issue in lint_report["issues"])
