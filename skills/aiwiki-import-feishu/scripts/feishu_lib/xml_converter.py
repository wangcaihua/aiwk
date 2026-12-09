"""Top-level Feishu XML-to-Markdown conversion, frontmatter merging, and table counting."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import date
from typing import Any

from aiwiki.parsing.fences import iter_lines_with_fence_state
from aiwiki.parsing.frontmatter import render_frontmatter, split_frontmatter
from aiwiki.parsing.normalize import normalize_math
from feishu_lib.code_blocks import format_code_block_element
from feishu_lib.xml_inline_and_lists import (
    is_block_child_in_list,
    is_checkbox_done,
    prefix_blockquote_lines,
    render_inline,
    render_list_element,
    render_paragraph_element,
)
from feishu_lib.xml_tables import render_table_element

_TABLE_DELIM_LINE_RE = re.compile(
    r"^\|[ \t]*:?-{3,}:?(?:[ \t]*\|[ \t]*:?-{3,}:?)*[ \t]*\|?$"
)


def render_single_block_element(child: ET.Element, img_map: dict[str, str]) -> list[str]:
    """Render a block element inside a container (callout, blockquote, list item, grid)."""
    tag = child.tag
    if tag == "p":
        rendered = render_paragraph_element(child, img_map)
        return [rendered] if rendered else []
    if tag in ("pre", "code-block", "code"):
        return [format_code_block_element(child)]
    if tag == "table":
        rendered_table = render_table_element(child, img_map)
        return [rendered_table] if rendered_table else []
    if tag == "checkbox":
        marker = "[x]" if is_checkbox_done(child) else "[ ]"
        txt = render_inline(child, img_map).strip()
        return [f"- {marker} {txt}"] if txt else [f"- {marker}"]
    if tag == "callout":
        emoji = child.attrib.get("emoji", "💡")
        sub_blocks = render_block_children(child, img_map)
        if not sub_blocks and (txt := render_inline(child, img_map).strip()):
            sub_blocks = [txt]
        return [prefix_blockquote_lines(sub_blocks, header=f"> [!NOTE] {emoji}")] if sub_blocks else []
    if tag == "blockquote":
        sub_blocks = (
            render_block_children(child, img_map)
            if any(is_block_child_in_list(ch) for ch in child)
            else ([txt] if (txt := render_inline(child, img_map).strip()) else [])
        )
        return [prefix_blockquote_lines(sub_blocks)] if sub_blocks else []
    if tag == "img":
        tok = child.attrib.get("src") or child.attrib.get("token") or ""
        alt = (child.attrib.get("alt") or "image").replace("\n", " ").strip()[:60]
        return [f"![{alt}]({img_map.get(tok, tok)})"]
    if tag == "whiteboard":
        tok = child.attrib.get("token") or child.attrib.get("src") or ""
        return [f"![白板]({img_map.get(tok, tok)})"]
    if tag in ("ul", "ol"):
        items = render_list_element(child, img_map, render_block_fn=render_single_block_element)
        return ["\n".join(items)] if items else []
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        level = min(6, int(tag[1]) + 1)
        heading_txt = render_inline(child, img_map).strip()
        return [f"{'#' * level} {heading_txt}"] if heading_txt else []
    if tag in ("hr", "divider"):
        return ["---"]
    if tag == "grid":
        return [b for col in child if col.tag == "column" for b in render_block_children(col, img_map)]
    txt = render_inline(child, img_map).strip()
    return [txt] if txt else []


def render_block_children(container: ET.Element, img_map: dict[str, str]) -> list[str]:
    """Render all child elements of a container element as block strings."""
    return [blk for child in container for blk in render_single_block_element(child, img_map)]


def _render_top_level_grid(child: ET.Element, img_map: dict[str, str]) -> list[str]:
    cols = [c for c in child if c.tag == "column"]
    if cols:
        col_cells: list[str] = []
        cap_cells: list[str] = []
        has_complex = False
        for col in cols:
            items = render_block_children(col, img_map)
            if any("```" in it or it.lstrip().startswith("| ") for it in items):
                has_complex = True
            img_item = next((it for it in items if it.startswith("![")), "")
            cap_items = [it for it in items if it != img_item]
            col_cells.append(img_item or " ")
            cap_cells.append(" ".join(cap_items).replace("\n", "<br>"))
        if any(c.startswith("![") for c in col_cells) and not has_complex:
            lines = ["| " + " | ".join(col_cells) + " |", "| " + " | ".join([":---:"] * len(col_cells)) + " |"]
            if any(c.strip() for c in cap_cells):
                lines.append("| " + " | ".join(c or " " for c in cap_cells) + " |")
            lines.append("")
            return lines
    return [f"{item}\n" for col in cols for item in render_block_children(col, img_map)]


def _render_top_level_element(
    child: ET.Element, img_map: dict[str, str], title_txt: str
) -> tuple[str, list[str]]:
    tag = child.tag
    if tag == "title":
        extracted = render_inline(child, img_map).strip()
        new_title = extracted or title_txt
        return new_title, [f"# {new_title}\n"]
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        level = min(6, int(tag[1]) + 1)
        return title_txt, [f"\n{'#' * level} {render_inline(child, img_map).strip()}\n"]
    if tag == "callout":
        emoji = child.attrib.get("emoji", "💡")
        sub_blocks = render_block_children(child, img_map)
        if not sub_blocks and (txt := render_inline(child, img_map).strip()):
            sub_blocks = [txt]
        return title_txt, ([prefix_blockquote_lines(sub_blocks, header=f"> [!NOTE] {emoji}") + "\n"] if sub_blocks else [])
    if tag == "blockquote":
        blocks = render_single_block_element(child, img_map)
        return title_txt, (["\n".join(blocks) + "\n"] if blocks else [])
    if tag == "grid":
        return title_txt, _render_top_level_grid(child, img_map)
    if tag in ("img", "whiteboard"):
        rendered = render_single_block_element(child, img_map)
        return title_txt, [f"\n{rendered[0]}\n"]
    if tag == "p":
        rp = render_paragraph_element(child, img_map)
        if not rp:
            return title_txt, []
        return title_txt, [rp if (rp.startswith("$$\n") and rp.endswith("\n$$")) else f"{rp}\n"]
    if tag in ("ul", "ol"):
        items = render_list_element(child, img_map, render_block_fn=render_single_block_element)
        return title_txt, ([*items, ""] if items else [])
    if tag == "checkbox":
        blocks = render_single_block_element(child, img_map)
        return title_txt, ([*blocks, ""] if blocks else [])
    if tag == "table":
        rt = render_table_element(child, img_map)
        return title_txt, ([f"{rt}\n"] if rt else [])
    if tag in ("pre", "code-block", "code"):
        return title_txt, [f"{format_code_block_element(child)}\n"]
    if tag in ("hr", "divider"):
        return title_txt, ["\n---\n"]
    txt = render_inline(child, img_map).strip()
    return title_txt, ([f"{txt}\n"] if txt else [])


def convert_feishu_xml_to_markdown(
    xml_content: str,
    *,
    doc_token: str,
    source_url: str,
    img_map: dict[str, str],
    fallback_title: str = "Feishu Document",
) -> tuple[str, str]:
    """Convert Feishu XML document content into markdown-spec.md compliant Markdown."""
    root = ET.fromstring(f"<doc>{xml_content}</doc>")
    title_txt = fallback_title
    body_lines: list[str] = []
    for child in root:
        title_txt, emitted = _render_top_level_element(child, img_map, title_txt)
        body_lines.extend(emitted)

    if not body_lines or not body_lines[0].startswith("# "):
        body_lines.insert(0, f"# {title_txt}\n")

    fm_block = render_frontmatter(
        {
            "title": title_txt,
            "aliases": [],
            "tags": [],
            "source_url": source_url,
            "feishu_doc_token": doc_token,
            "skill": "aiwiki-import-feishu",
            "updated_at": date.today().isoformat(),
        }
    )
    full_md = f"{fm_block}\n" + "\n".join(body_lines).strip() + "\n"
    return title_txt, full_md


def render_markdown_with_frontmatter(
    prepared_md: str,
    *,
    preserved_aliases: Any = None,
    preserved_tags: Any = None,
) -> str:
    """Merge preserved aliases/tags into frontmatter and normalize math delimiters."""
    fm, body = split_frontmatter(prepared_md)
    if preserved_aliases:
        fm["aliases"] = preserved_aliases
    if preserved_tags:
        fm["tags"] = preserved_tags
    if "updated_at" in fm and fm["updated_at"] is not None:
        fm["updated_at"] = str(fm["updated_at"])
    final_body = normalize_math(body).strip() + "\n"
    fm_block = render_frontmatter(fm)
    return f"{fm_block}\n{final_body}" if fm_block else final_body


def count_markdown_tables(markdown_text: str) -> int:
    """Count GFM pipe tables outside fenced code blocks."""
    _, body = split_frontmatter(markdown_text)
    count = 0
    prev_was_pipe = False
    for _, raw_line, in_fence in iter_lines_with_fence_state(body):
        if in_fence:
            prev_was_pipe = False
            continue
        stripped = raw_line.strip()
        is_pipe = stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2
        if is_pipe and prev_was_pipe and _TABLE_DELIM_LINE_RE.match(stripped):
            count += 1
        prev_was_pipe = is_pipe
    return count
