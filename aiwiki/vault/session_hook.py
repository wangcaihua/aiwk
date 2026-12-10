"""SessionStart prompt generator & Agent lifecycle hook installer (Antigravity & Claude Code)."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
from typing import Any, Callable

from aiwiki.errors import VaultNotInitializedError
from aiwiki.fs_utils import atomic_write_text, file_lock, iter_indexable_docs, load_json_dict
from aiwiki.parsing import parse_str_list
from aiwiki.storage import DocCatalogItem, IndexStore

HOOK_KEY_NAME = "aiwiki-session-start"
MAX_RADAR_DIRS = 8
MAX_RADAR_TAGS = 20
MAX_RADAR_TITLES = 12

SUPPORTED_FORMAT_NAMES: tuple[str, ...] = ("agy", "claude", "plain")


def _format_agy(context_text: str) -> str:
    payload = {"injectSteps": [{"systemMessage": {"systemMessage": context_text}}]}
    return json.dumps(payload, ensure_ascii=False)


def _format_claude(context_text: str) -> str:
    payload = {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": context_text,
        }
    }
    return json.dumps(payload, ensure_ascii=False)


def _format_plain(context_text: str) -> str:
    return context_text


SESSION_FORMATTERS: dict[str, Callable[[str], str]] = {
    "agy": _format_agy,
    "antigravity": _format_agy,
    "claude": _format_claude,
    "claude-code": _format_claude,
    "plain": _format_plain,
    "markdown": _format_plain,
    "md": _format_plain,
    "text": _format_plain,
}

HOOK_TARGETS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "agy-global": ("agy", "home", (".gemini", "config", "hooks.json")),
    "agy-workspace": ("agy", "workspace", (".agents", "hooks.json")),
    "claude-global": ("claude", "home", (".claude", "settings.json")),
    "claude-workspace": ("claude", "workspace", (".claude", "settings.json")),
}


def _select_diverse_recent_titles(
    docs: list[DocCatalogItem], limit: int = MAX_RADAR_TITLES
) -> list[str]:
    """Select up to `limit` titles prioritizing recency (`updated_at` desc) and `top_dir` diversity."""
    buckets: dict[str, list[DocCatalogItem]] = defaultdict(list)
    for doc in docs:
        if str(doc.title or "").strip():
            buckets[doc.top_dir or "(root)"].append(doc)
    if not buckets:
        return []

    for bucket in buckets.values():
        bucket.sort(key=lambda d: d.doc_path)
        bucket.sort(key=lambda d: str(d.updated_at or ""), reverse=True)

    ordered_keys = sorted(buckets.keys())
    ordered_keys.sort(key=lambda k: str(buckets[k][0].updated_at or ""), reverse=True)

    selected: list[str] = []
    idx = 0
    while len(selected) < limit:
        progressed = False
        for key in ordered_keys:
            bucket = buckets[key]
            if idx < len(bucket):
                selected.append(str(bucket[idx].title).strip())
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def resolve_aiwiki_cli_prefix() -> str:
    """Return an `aiwk` command prefix that works from any working directory."""
    if shutil.which("aiwk") is not None:
        return "aiwk"
    sibling = Path(sys.executable).with_name("aiwk")
    if (
        sibling.is_file()
        and os.access(sibling, os.X_OK)
        and shlex.quote(str(sibling)) == str(sibling)
    ):
        return str(sibling)
    return f"{shlex.quote(sys.executable)} -m aiwiki"


def build_session_start_context(vault_root: Path | str) -> str:
    """Build a compact (~150-300 token) SessionStart system prompt from SQLite L1 metadata."""
    vault = Path(vault_root).expanduser().resolve()
    if not vault.is_dir():
        raise VaultNotInitializedError(f"Vault directory not found: {vault}")
    vault_q = shlex.quote(str(vault))
    cli_cmd = resolve_aiwiki_cli_prefix()
    docs_initialized = (vault / "docs").is_dir()

    docs: list[DocCatalogItem] = []
    try:
        with IndexStore(vault, create_if_missing=False) as store:
            docs = store.list_catalog_items()
    except Exception:
        docs = []

    disk_paths = {rel for _, rel in iter_indexable_docs(vault)}
    indexed_paths = {doc.doc_path for doc in docs}
    unindexed_count = len(disk_paths - indexed_paths)

    dir_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()

    for doc in docs:
        dir_counts[doc.top_dir or "(root)"] += 1
        for tag in parse_str_list((doc.frontmatter or {}).get("tags")):
            tag_counts[tag] += 1

    sample_titles = _select_diverse_recent_titles(docs, limit=MAX_RADAR_TITLES)
    unindexed_hint = f" | 未索引: {unindexed_count} 篇" if unindexed_count > 0 else ""

    status_label = "已挂载" if docs_initialized else "未初始化"
    lines: list[str] = [
        f"[AIWiki 本地个人知识库{status_label} | 路径: {vault} | 已索引文档: {len(docs)} 篇{unindexed_hint}]",
    ]
    if docs:
        dir_summary = ", ".join(
            f"{k if k == '(root)' else k + '/'} ({cnt})"
            for k, cnt in dir_counts.most_common(MAX_RADAR_DIRS)
        )
        lines.append(f"- 目录分布: {dir_summary}")
        if tag_counts:
            top_tags = ", ".join(t for t, _ in tag_counts.most_common(MAX_RADAR_TAGS))
            lines.append(f"- 覆盖主题标签: {top_tags}")
        if sample_titles:
            preview_titles = "、".join(f"《{t}》" for t in sample_titles)
            more = f" 等共 {len(docs)} 篇" if len(docs) > len(sample_titles) else ""
            lines.append(f"- 部分馆藏标题: {preview_titles}{more}")
    elif not docs_initialized:
        lines.append(
            f"- 当前摘要索引为空（未检测到 docs/ 目录，请先运行 `{cli_cmd} init -o {vault_q} --json` 初始化知识库）。"
        )
    else:
        lines.append(f"- 当前摘要索引为空（若有新增 Markdown 文档，可运行 `{cli_cmd} index -o {vault_q} --json` 建立索引）。")

    lines.extend([
        "",
        "当用户问题涉及上述知识领域、过往技术笔记，或要求查阅/导入/导出知识库时，请主动使用以下【三级渐进式披露】命令按需加载上下文（切勿一次性盲读大量原始长文）：",
        f"1. [一级 L1 · 定位文档] 混合检索全文摘要：`{cli_cmd} search \"<关键词或问题>\" -o {vault_q} --json`（或浏览全局目录：`{cli_cmd} catalog -o {vault_q} --json`）",
        f"2. [二级 L2 · 查看骨架] 查看目标文档完整标题树、H3 小节摘要及行号/字数预算：`{cli_cmd} outline <文档相对路径> -o {vault_q} --json`",
        f"3. [三级 L3 · 精读原文] 仅按唯一章节路径或行号读取所需原文：`{cli_cmd} read <文档相对路径> --section \"<H2 > H3>\" -o {vault_q} --json`",
        f"（写入/修改笔记使用 `{cli_cmd} write <相对路径> -o {vault_q} --json`；导入 PDF/飞书/网页或导出飞书时请激活对应 `aiwiki-*` Skill。）",
        f"（若执行 `{cli_cmd}` 因沙箱或权限受限失败，请向用户申请审批后重试，切勿静默跳过知识库查阅。）",
    ])
    return "\n".join(lines)


def format_session_start_payload(context_text: str, fmt: str = "agy") -> str:
    """Format SessionStart output according to target Agent runtime contract."""
    formatter = SESSION_FORMATTERS.get(fmt.strip().lower())
    if formatter is None:
        raise ValueError(f"Unsupported format {fmt!r}; expected 'agy', 'claude', or 'plain'")
    return formatter(context_text)


def _resolve_hook_target(
    target: str,
    *,
    workspace_dir: Path | None = None,
    home_dir: Path | None = None,
) -> tuple[str, Path]:
    spec = HOOK_TARGETS.get(target.strip().lower())
    if spec is None:
        raise ValueError(
            f"Invalid target {target!r}; expected agy-global, agy-workspace, claude-global, or claude-workspace"
        )
    kind, base_key, rel_parts = spec
    base_dir = (
        (home_dir or Path.home()) if base_key == "home" else (workspace_dir or Path.cwd())
    ).expanduser().resolve()
    return kind, base_dir.joinpath(*rel_parts)


def build_hook_command_str(vault_root: Path | str, fmt: str) -> str:
    vault = Path(vault_root).expanduser().resolve()
    py_q = shlex.quote(sys.executable)
    vault_q = shlex.quote(str(vault))
    fmt_q = shlex.quote(fmt)
    return f"{py_q} -m aiwiki session-start -o {vault_q} --format {fmt_q}"


def _read_config_strict_or_empty(cfg_path: Path) -> tuple[dict[str, Any], str | None]:
    if not cfg_path.is_file():
        return {}, None
    raw_text = cfg_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        return {}, raw_text
    return load_json_dict(cfg_path, strict=True), raw_text


def _is_session_start_entry(entry: Any) -> bool:
    serialized = json.dumps(entry, ensure_ascii=False)
    return "aiwiki session-start" in serialized or "aiwk session-start" in serialized


def _merge_hook_entry(data: dict[str, Any], kind: str, cmd: str) -> None:
    if kind == "agy":
        data[HOOK_KEY_NAME] = {
            "enabled": True,
            "SessionStart": [{"type": "command", "command": cmd, "timeout": 10}],
        }
        return

    hooks_root = data.get("hooks")
    if not isinstance(hooks_root, dict):
        hooks_root = {}
        data["hooks"] = hooks_root
    existing_list = hooks_root.get("SessionStart")
    if not isinstance(existing_list, list):
        existing_list = []
    filtered = [
        entry
        for entry in existing_list
        if not _is_session_start_entry(entry)
    ]
    filtered.append({"hooks": [{"type": "command", "command": cmd, "timeout": 10}]})
    hooks_root["SessionStart"] = filtered


def install_agent_session_hook(
    vault_root: Path | str,
    *,
    target: str = "agy-global",
    workspace_dir: Path | None = None,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Idempotently install the AIWiki `SessionStart` hook into Antigravity or Claude Code config."""
    vault = Path(vault_root).expanduser().resolve()
    if not (vault / "docs").is_dir():
        raise VaultNotInitializedError(f"{vault}/docs 不存在，请先运行 aiwk init。")
    kind, cfg_path = _resolve_hook_target(
        target, workspace_dir=workspace_dir, home_dir=home_dir
    )
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_hook_command_str(vault, fmt=kind)
    lock_path = cfg_path.with_suffix(cfg_path.suffix + ".lock")

    with file_lock(lock_path):
        data, prev_raw = _read_config_strict_or_empty(cfg_path)
        if prev_raw is not None:
            atomic_write_text(cfg_path.with_suffix(cfg_path.suffix + ".bak"), prev_raw)
        _merge_hook_entry(data, kind, cmd)
        atomic_write_text(cfg_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    return {
        "installed": True,
        "target": target,
        "config_path": str(cfg_path),
        "vault_root": str(vault),
        "command": cmd,
    }


def _strip_hook_entry(data: dict[str, Any], kind: str) -> bool:
    if kind == "agy":
        if HOOK_KEY_NAME in data:
            data.pop(HOOK_KEY_NAME, None)
            return True
        return False

    hooks_root = data.get("hooks")
    if not isinstance(hooks_root, dict) or not isinstance(hooks_root.get("SessionStart"), list):
        return False
    orig = hooks_root["SessionStart"]
    filtered = [
        entry
        for entry in orig
        if not _is_session_start_entry(entry)
    ]
    if len(filtered) == len(orig):
        return False
    if filtered:
        hooks_root["SessionStart"] = filtered
    else:
        hooks_root.pop("SessionStart", None)
    return True


def uninstall_agent_session_hook(
    *,
    target: str = "agy-global",
    workspace_dir: Path | None = None,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Remove the AIWiki `SessionStart` hook from Antigravity or Claude Code config."""
    kind, cfg_path = _resolve_hook_target(
        target, workspace_dir=workspace_dir, home_dir=home_dir
    )
    if not cfg_path.is_file():
        return {"removed": False, "target": target, "config_path": str(cfg_path)}

    lock_path = cfg_path.with_suffix(cfg_path.suffix + ".lock")
    removed = False
    with file_lock(lock_path):
        data, prev_raw = _read_config_strict_or_empty(cfg_path)
        if prev_raw and prev_raw.strip():
            removed = _strip_hook_entry(data, kind)
            if removed:
                atomic_write_text(cfg_path.with_suffix(cfg_path.suffix + ".bak"), prev_raw)
                atomic_write_text(cfg_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    return {"removed": removed, "target": target, "config_path": str(cfg_path)}
