"""Lean Obsidian Vault scaffolding: free-form docs/, attachments/, CSS snippet, Git, and catalog.md."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile
import subprocess
from typing import Any

from aiwiki.index_store import IndexStore

IMAGE_LAYOUT_CSS_SRC = "image_layout.css"
IMAGE_LAYOUT_CSS_NAME = "image-layout.css"
IMAGE_LAYOUT_SNIPPET_ID = "image-layout"
AIWIKI_DIR_NAME = ".aiwiki"

DEFAULT_GITIGNORE_RULES: tuple[str, ...] = (
    ".aiwiki/index.db*",
    ".DS_Store",
)


def _install_obsidian_config(out_dir: Path) -> None:
    """Install shared image-layout CSS snippet and clean graph settings into `docs/.obsidian/`."""
    src = Path(__file__).with_name(IMAGE_LAYOUT_CSS_SRC)
    obsidian_dir = out_dir / "docs" / ".obsidian"
    snippets_dir = obsidian_dir / "snippets"
    snippets_dir.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        copyfile(src, snippets_dir / IMAGE_LAYOUT_CSS_NAME)

    appearance_path = obsidian_dir / "appearance.json"
    appearance: dict[str, Any] = {}
    if appearance_path.exists():
        try:
            loaded = json.loads(appearance_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                appearance = loaded
        except json.JSONDecodeError:
            appearance = {}
    enabled = appearance.get("enabledCssSnippets")
    if not isinstance(enabled, list):
        enabled = []
    if IMAGE_LAYOUT_SNIPPET_ID not in enabled:
        enabled.append(IMAGE_LAYOUT_SNIPPET_ID)
    appearance["enabledCssSnippets"] = enabled
    appearance_path.write_text(
        json.dumps(appearance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    graph_path = obsidian_dir / "graph.json"
    graph: dict[str, Any] = {}
    if graph_path.exists():
        try:
            loaded = json.loads(graph_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                graph = loaded
        except json.JSONDecodeError:
            graph = {}
    graph.setdefault("showAttachments", False)
    graph_path.write_text(
        json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _is_inside_git_repo(directory: Path) -> bool:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(directory),
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return res.returncode == 0 and res.stdout.strip() == "true"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _ensure_git_repo_and_gitignore(out_dir: Path) -> None:
    if not _is_inside_git_repo(out_dir):
        try:
            subprocess.run(
                ["git", "init"],
                cwd=str(out_dir),
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    gitignore_path = out_dir / ".gitignore"
    existing_text = (
        gitignore_path.read_text(encoding="utf-8") if gitignore_path.exists() else ""
    )
    existing_lines = {line.strip() for line in existing_text.splitlines() if line.strip()}
    missing = [rule for rule in DEFAULT_GITIGNORE_RULES if rule not in existing_lines]
    if missing or not gitignore_path.exists():
        prefix = existing_text
        if prefix and not prefix.endswith("\n"):
            prefix += "\n"
        new_text = prefix + "\n".join(missing) + ("\n" if missing else "")
        gitignore_path.write_text(new_text, encoding="utf-8")


def scaffold(out_dir: Path) -> Path:
    """Initialize a lean, zone-free Obsidian Vault (`docs/`, `docs/attachments/`, `.aiwiki/index.db`)."""
    out = Path(out_dir).resolve()
    (out / AIWIKI_DIR_NAME).mkdir(parents=True, exist_ok=True)
    (out / "docs" / "attachments").mkdir(parents=True, exist_ok=True)

    _install_obsidian_config(out)
    _ensure_git_repo_and_gitignore(out)
    IndexStore(out)
    return out
