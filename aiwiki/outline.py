"""大纲生成与第一道评审关卡。

流程：素材 → LLM 生成大纲 JSON → 落盘 outline.yaml → $EDITOR 人工修改 → 确认。
"""

import json
import re
from pathlib import Path
from typing import Any

import click
import typer
import yaml

from aiwiki.llm import chat_json
from aiwiki.sources import ContextBundle

OUTLINE_FILENAME = "outline.yaml"

SYSTEM_PROMPT = """你是资深技术文档架构师，负责为 AI wiki 设计目录结构。
要求：
1. 基于给定主题、参考文档和历史记忆设计 5-12 个页面，覆盖概览、核心概念、实践细节等层次。
2. 第一个页面必须是 wiki 首页，slug 固定为 index，用于总览全文并链接到其他页面。
3. 每个页面归属一个 section（章节分组），同一 section 下的页面在导航中相邻。
4. slug 使用英文小写字母、数字和连字符（如 data-model），全局唯一；不要使用空格或中文。
5. summary 用中文写 2-3 句话，说明该页要回答的问题和用到的素材。
6. sources 填写该页参考的素材名称（参考文档的 name 或 mem0），没有则留空数组。
只输出一个 JSON 对象，不要输出任何解释文字。"""

JSON_SCHEMA = """返回 JSON 结构如下：
{
  "audience": "目标读者，一句话",
  "pages": [
    {"title": "页面中文标题", "slug": "english-slug", "section": "中文章节名", "summary": "...", "sources": ["文档名或mem0"]}
  ]
}"""


def _slugify(raw: str, fallback: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    return slug or fallback


def _normalize(outline: dict[str, Any]) -> dict[str, Any]:
    """校验并修正 LLM 输出：补字段、唯一 slug、首页固定 index。"""
    pages = outline.get("pages", [])
    seen: set[str] = set()
    for index, page in enumerate(pages):
        page.setdefault("title", f"页面 {index + 1}")
        if index == 0:
            page["slug"] = "index"
        else:
            base = _slugify(str(page.get("slug", "")), f"page-{index + 1}")
            slug = base
            suffix = index + 1
            while slug in seen:
                slug = f"{base}-{suffix}"
                suffix += 1
            page["slug"] = slug
        seen.add(page["slug"])
        page.setdefault("section", "其他")
        page.setdefault("summary", "")
        page.setdefault("sources", [])
    return {"audience": outline.get("audience", ""), "pages": pages}


def generate_outline(bundle: ContextBundle) -> dict[str, Any]:
    user_prompt = f"{JSON_SCHEMA}\n\n以下是可用素材：\n\n{bundle.render()}"
    return _normalize(chat_json(SYSTEM_PROMPT, user_prompt, temperature=0.2))


REVISE_PROMPT = """你是资深技术文档架构师。上一版大纲未通过评审团评审。
请先逐条反思评审证据指向的根因（哪些页面缺乏素材依据、哪些主题方面缺失、分组或粒度有何问题），
再针对性修订大纲，禁止只做措辞层面的表面修改。
要求与初次生成完全一致：5-12 个页面、首页 slug 固定为 index、slug 英文小写连字符且唯一、
基于给定素材不得编造。只输出修订后的 JSON 对象，不要输出反思过程或解释文字。"""


def revise_outline(bundle: ContextBundle, previous: dict[str, Any], feedback: str) -> dict[str, Any]:
    """按评审团反馈修订大纲，输出仍走同一套规范化校验。"""
    user_prompt = (
        f"{JSON_SCHEMA}\n\n"
        f"## 可用素材\n{bundle.render()}\n\n"
        f"## 上一版大纲（JSON）\n{json.dumps(previous, ensure_ascii=False, indent=2)}\n\n"
        f"## 评审反馈\n{feedback}"
    )
    return _normalize(chat_json(REVISE_PROMPT, user_prompt, temperature=0.3))


def save_outline(outline: dict[str, Any], path: Path) -> None:
    path.write_text(
        yaml.safe_dump(outline, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def load_outline(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not data or "pages" not in data:
        raise typer.BadParameter(f"大纲文件格式不正确：{path}")
    return data


def review_outline(path: Path) -> bool:
    """人工审批（单次）：打开编辑器供修改，返回人工是否确认通过。"""
    edited = click.edit(filename=str(path))
    if edited is not None:
        try:
            parsed = yaml.safe_load(edited)
        except yaml.YAMLError:
            parsed = None
        if isinstance(parsed, dict) and "pages" in parsed:
            save_outline(parsed, path)
    typer.echo(f"大纲文件：{path}")
    return typer.confirm("大纲是否确认通过，进入样片生成环节？", default=True)
