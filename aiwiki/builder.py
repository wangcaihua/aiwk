"""MkDocs 工程装配：目录脚手架、mkdocs.yml 导航生成、本地预览。"""

import json
import subprocess
from pathlib import Path
from shutil import copyfile
from typing import Any

import yaml

CONTEXT_FILENAME = ".context.json"
MATH_HOOK = "_aiwiki_math.py"
IMAGE_LAYOUT_CSS_SRC = "image_layout.css"
IMAGE_LAYOUT_CSS_NAME = "image-layout.css"
IMAGE_LAYOUT_SNIPPET_ID = "image-layout"
IMAGE_LAYOUT_MKDOCS_PATH = f"stylesheets/{IMAGE_LAYOUT_CSS_NAME}"

AIWIKI_DIR_NAME = ".aiwiki"
VAULT_DOCS_SUBDIRS: tuple[str, ...] = (
    "wiki/topics",
    "wiki/entities",
    "notes",
    "sources",
    "exports/video",
    "attachments",
)

# Obsidian Graph View 预置分色（path:wiki/entities/ 必须在 path:wiki/ 之前）
DEFAULT_GRAPH_COLOR_GROUPS: tuple[dict[str, Any], ...] = (
    {"query": "path:wiki/entities/", "color": {"a": 1, "rgb": 11032055}},  # 紫色 (#a855f7)
    {"query": "path:wiki/", "color": {"a": 1, "rgb": 3900150}},           # 蓝色 (#3b82f6)
    {"query": "path:notes/", "color": {"a": 1, "rgb": 2278750}},          # 绿色 (#22c55e)
    {"query": "path:sources/", "color": {"a": 1, "rgb": 16347926}},       # 橙色 (#f97316)
)

DEFAULT_GITIGNORE_RULES: tuple[str, ...] = (
    ".aiwiki/state.db*",
    ".aiwiki/qdrant/",
    ".aiwiki/daemon.*",
    ".aiwiki/video_cache/",
    "site/",
)


def _install_image_layout_css(out_dir: Path) -> None:
    """将共享图片排版 CSS 同步安装到 MkDocs extra_css 与 Obsidian snippets。"""
    src = Path(__file__).with_name(IMAGE_LAYOUT_CSS_SRC)
    docs_dir = out_dir / "docs"

    # 1. MkDocs: docs/stylesheets/image-layout.css
    mkdocs_css = docs_dir / IMAGE_LAYOUT_MKDOCS_PATH
    mkdocs_css.parent.mkdir(parents=True, exist_ok=True)
    copyfile(src, mkdocs_css)

    # 2. Obsidian: docs/.obsidian/snippets/image-layout.css + appearance.json 启用
    obsidian_dir = docs_dir / ".obsidian"
    snippets_dir = obsidian_dir / "snippets"
    snippets_dir.mkdir(parents=True, exist_ok=True)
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


def _install_obsidian_graph_config(out_dir: Path) -> None:
    """创建或合并 docs/.obsidian/graph.json，预置 4 组目录分色并隐藏附件节点。"""
    obsidian_dir = out_dir / "docs" / ".obsidian"
    obsidian_dir.mkdir(parents=True, exist_ok=True)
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

    existing_groups = graph.get("colorGroups")
    if not isinstance(existing_groups, list):
        existing_groups = []
    existing_queries = {
        g.get("query") for g in existing_groups if isinstance(g, dict) and "query" in g
    }
    for default_group in DEFAULT_GRAPH_COLOR_GROUPS:
        if default_group["query"] not in existing_queries:
            existing_groups.append(
                {
                    "query": default_group["query"],
                    "color": dict(default_group["color"]),
                }
            )
    graph["colorGroups"] = existing_groups

    graph_path.write_text(
        json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _is_inside_git_repo(directory: Path) -> bool:
    """检查目标目录是否已位于 Git 仓库内。"""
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
    """若尚非 Git 仓库则初始化，并幂等写入衍生文件 .gitignore 规则。"""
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


DEFAULT_VAULT_CONFIG = """# AIWiki Vault 运行配置
fast_debounce_seconds: 20.0
slow_interval_seconds: 900.0
mem0_sync_interval_seconds: 86400.0
# feishu_folder_token: ""
"""

DEFAULT_INDEX_MD = """---
title: 知识库总览
zone: wiki
kind: topic
status: active
---

# 知识库总览

本知识库以 Obsidian Markdown 为唯一事实源：

- `wiki/topics/`：专题综述
- `wiki/entities/`：细粒度词条与概念网络
- `notes/`：个人手写笔记
- `sources/`：外部导入资料（PDF / 飞书 / 网页）
"""


def _ensure_default_files(out_dir: Path) -> None:
    """幂等写入默认 .aiwiki/config.yaml 与 docs/index.md（已存在不覆盖）。"""
    config_path = out_dir / AIWIKI_DIR_NAME / "config.yaml"
    if not config_path.exists():
        config_path.write_text(DEFAULT_VAULT_CONFIG, encoding="utf-8")
    index_path = out_dir / "docs" / "index.md"
    if not index_path.exists():
        index_path.write_text(DEFAULT_INDEX_MD, encoding="utf-8")


def scaffold(out_dir: Path) -> Path:
    """初始化统一 Vault 目录结构、Obsidian 双端配置、默认文件与 Git/.gitignore。"""
    (out_dir / AIWIKI_DIR_NAME).mkdir(parents=True, exist_ok=True)
    docs_dir = out_dir / "docs"
    for subdir in VAULT_DOCS_SUBDIRS:
        (docs_dir / subdir).mkdir(parents=True, exist_ok=True)

    _ensure_default_files(out_dir)
    _install_image_layout_css(out_dir)
    _install_obsidian_graph_config(out_dir)
    _ensure_git_repo_and_gitignore(out_dir)
    return out_dir


def context_path(out_dir: Path) -> Path:
    return out_dir / CONTEXT_FILENAME


def _nav_from_outline(outline: dict[str, Any]) -> list[dict[str, Any]]:
    """按大纲中 section 首次出现的顺序分组生成 MkDocs nav。"""
    nav: list[dict[str, Any]] = []
    sections: dict[str, list[dict[str, str]]] = {}
    for page in outline["pages"]:
        entry = {page["title"]: f"{page['slug']}.md"}
        if page["slug"] == "index":
            nav.append(entry)  # 首页永远置顶
        else:
            sections.setdefault(page["section"], []).append(entry)
    for section, entries in sections.items():
        nav.append({section: entries})
    return nav


def write_mkdocs_yml(out_dir: Path, topic: str, outline: dict[str, Any]) -> Path:
    config = {
        "site_name": topic or "AI Wiki",
        "theme": {"name": "material", "language": "zh"},
        "markdown_extensions": [{"pymdownx.arithmatex": {"generic": True}}],
        "hooks": [MATH_HOOK],
        "extra_css": [IMAGE_LAYOUT_MKDOCS_PATH],
        "extra_javascript": [
            "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js",
        ],
        "nav": _nav_from_outline(outline),
    }
    copyfile(Path(__file__).with_name("mkdocs_math.py"), out_dir / MATH_HOOK)
    _install_image_layout_css(out_dir)
    target = out_dir / "mkdocs.yml"
    target.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return target


def serve(out_dir: Path) -> None:
    """前台启动 mkdocs serve，Ctrl+C 退出。"""
    subprocess.run(["mkdocs", "serve"], cwd=str(out_dir), check=True)
