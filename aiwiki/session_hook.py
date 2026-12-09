"""SessionStart prompt generator & Agent lifecycle hook installer (Antigravity & Claude Code).

Reads `.aiwiki/index.db` in milliseconds (zero network) at conversation startup to inject:
1. Vault location & document count
2. Compact topic radar (folder distribution, top tags, representative titles) so the LLM
   knows *when* the user's knowledge base has relevant domain knowledge even when the user
   does not explicitly mention "AIWiki"
3. Exact 3-level progressive disclosure CLI commands bound to the Vault path (`-o <vault>`).
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shlex
import sys
from typing import Any

from aiwiki.index_store import IndexStore

HOOK_KEY_NAME = "aiwiki-session-start"
MAX_RADAR_DIRS = 8
MAX_RADAR_TAGS = 20
MAX_RADAR_TITLES = 12


def build_session_start_context(vault_root: Path | str) -> str:
    """Build a compact (~150-300 token) SessionStart system prompt from SQLite L1 metadata."""
    vault = Path(vault_root).expanduser().resolve()
    vault_q = shlex.quote(str(vault))

    docs: list[dict[str, Any]] = []
    db_file = vault / ".aiwiki" / "index.db"
    if db_file.is_file():
        try:
            store = IndexStore(vault)
            docs = store.list_docs()
        except Exception:
            docs = []

    dir_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    sample_titles: list[str] = []

    for d in docs:
        top_dir = d.get("top_dir") or "(root)"
        dir_counts[top_dir] += 1

        fm = d.get("frontmatter") or {}
        raw_tags = fm.get("tags") or []
        if isinstance(raw_tags, str):
            raw_tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        if isinstance(raw_tags, list):
            for t in raw_tags:
                ts = str(t).strip()
                if ts:
                    tag_counts[ts] += 1

        title = str(d.get("title") or "").strip()
        if title and len(sample_titles) < MAX_RADAR_TITLES:
            sample_titles.append(title)

    lines: list[str] = [
        f"[AIWiki 本地个人知识库已挂载 | 路径: {vault} | 已索引文档: {len(docs)} 篇]",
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
    else:
        lines.append("- 当前摘要索引为空（若有新增 Markdown 文档，可运行 `aiwiki index` 建立索引）。")

    lines.extend(
        [
            "",
            "当用户问题涉及上述知识领域、过往技术笔记，或要求查阅/导入/导出知识库时，请主动使用以下【三级渐进式披露】命令按需加载上下文（切勿一次性盲读大量原始长文）：",
            f"1. [一级 L1 · 定位文档] 混合检索全文摘要：`aiwiki search \"<关键词或问题>\" -o {vault_q}`（或浏览全局目录：`aiwiki catalog --markdown -o {vault_q}`）",
            f"2. [二级 L2 · 查看骨架] 查看目标文档完整标题树、H3 小节摘要及行号/字数预算：`aiwiki outline <文档相对路径> -o {vault_q}`",
            f"3. [三级 L3 · 精读原文] 仅按唯一章节路径或行号读取所需原文：`aiwiki read <文档相对路径> --section \"<H2 > H3>\" -o {vault_q}`",
            f"（写入/修改笔记使用 `aiwiki write <相对路径> -o {vault_q}`；导入 PDF/飞书/网页或导出飞书时请激活对应 `aiwiki-*` Skill。）",
        ]
    )
    return "\n".join(lines)


def format_session_start_payload(context_text: str, fmt: str = "agy") -> str:
    """Format SessionStart output according to target Agent runtime contract."""
    mode = fmt.strip().lower()
    if mode in ("agy", "antigravity"):
        # Strict Antigravity protojson SessionStart contract (see agy-customizations/docs/hooks.md)
        payload = {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": context_text,
                    }
                }
            ]
        }
        return json.dumps(payload, ensure_ascii=False)

    if mode in ("claude", "claude-code"):
        payload = {
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": context_text,
            }
        }
        return json.dumps(payload, ensure_ascii=False)

    if mode in ("plain", "markdown", "md", "text"):
        return context_text

    raise ValueError(f"Unsupported format {fmt!r}; expected 'agy', 'claude', or 'plain'")


def _resolve_hook_config_path(
    target: str,
    *,
    workspace_dir: Path | None = None,
    home_dir: Path | None = None,
) -> Path:
    home = (home_dir or Path.home()).expanduser().resolve()
    ws = (workspace_dir or Path.cwd()).expanduser().resolve()
    t = target.strip().lower()
    if t == "agy-global":
        return home / ".gemini" / "config" / "hooks.json"
    if t == "agy-workspace":
        return ws / ".agents" / "hooks.json"
    if t == "claude-global":
        return home / ".claude" / "settings.json"
    if t == "claude-workspace":
        return ws / ".claude" / "settings.json"
    raise ValueError(
        f"Invalid target {target!r}; expected agy-global, agy-workspace, claude-global, or claude-workspace"
    )


def build_hook_command_str(vault_root: Path | str, fmt: str) -> str:
    vault = Path(vault_root).expanduser().resolve()
    py_q = shlex.quote(sys.executable)
    vault_q = shlex.quote(str(vault))
    fmt_q = shlex.quote(fmt)
    return f"{py_q} -m aiwiki session-start -o {vault_q} --format {fmt_q}"


def install_agent_session_hook(
    vault_root: Path | str,
    *,
    target: str = "agy-global",
    workspace_dir: Path | None = None,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Idempotently install the AIWiki `SessionStart` hook into Antigravity or Claude Code config."""
    vault = Path(vault_root).expanduser().resolve()
    cfg_path = _resolve_hook_config_path(target, workspace_dir=workspace_dir, home_dir=home_dir)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)

    data: dict[str, Any] = {}
    if cfg_path.is_file():
        raw = cfg_path.read_text(encoding="utf-8").strip()
        if raw:
            loaded = json.loads(raw)
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected JSON object in {cfg_path}")
            data = loaded

    is_agy = target.strip().lower().startswith("agy-")
    fmt = "agy" if is_agy else "claude"
    cmd = build_hook_command_str(vault, fmt=fmt)

    if is_agy:
        # Antigravity hooks.json top-level named hook object
        data[HOOK_KEY_NAME] = {
            "enabled": True,
            "SessionStart": [
                {
                    "type": "command",
                    "command": cmd,
                    "timeout": 10,
                }
            ],
        }
    else:
        # Claude Code settings.json {"hooks": {"SessionStart": [{"hooks": [...]}]}}
        hooks_root = data.setdefault("hooks", {})
        if not isinstance(hooks_root, dict):
            hooks_root = {}
            data["hooks"] = hooks_root
        existing_list = hooks_root.get("SessionStart")
        if not isinstance(existing_list, list):
            existing_list = []
        # Filter out any previous aiwiki session-start entry
        filtered = [
            entry
            for entry in existing_list
            if "aiwiki session-start" not in json.dumps(entry, ensure_ascii=False)
        ]
        filtered.append(
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": cmd,
                        "timeout": 10,
                    }
                ]
            }
        )
        hooks_root["SessionStart"] = filtered

    cfg_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "installed": True,
        "target": target,
        "config_path": str(cfg_path),
        "vault_root": str(vault),
        "command": cmd,
    }


def uninstall_agent_session_hook(
    *,
    target: str = "agy-global",
    workspace_dir: Path | None = None,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Remove the AIWiki `SessionStart` hook from Antigravity or Claude Code config."""
    cfg_path = _resolve_hook_config_path(target, workspace_dir=workspace_dir, home_dir=home_dir)
    if not cfg_path.is_file():
        return {"removed": False, "target": target, "config_path": str(cfg_path)}

    raw = cfg_path.read_text(encoding="utf-8").strip()
    if not raw:
        return {"removed": False, "target": target, "config_path": str(cfg_path)}

    data = json.loads(raw)
    if not isinstance(data, dict):
        return {"removed": False, "target": target, "config_path": str(cfg_path)}

    removed = False
    if target.strip().lower().startswith("agy-"):
        if HOOK_KEY_NAME in data:
            data.pop(HOOK_KEY_NAME, None)
            removed = True
    else:
        hooks_root = data.get("hooks")
        if isinstance(hooks_root, dict) and isinstance(hooks_root.get("SessionStart"), list):
            orig = hooks_root["SessionStart"]
            filtered = [
                entry
                for entry in orig
                if "aiwiki session-start" not in json.dumps(entry, ensure_ascii=False)
            ]
            if len(filtered) != len(orig):
                removed = True
                if filtered:
                    hooks_root["SessionStart"] = filtered
                else:
                    hooks_root.pop("SessionStart", None)

    if removed:
        cfg_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return {"removed": removed, "target": target, "config_path": str(cfg_path)}
