"""Inline element, paragraph, blockquote, and list XML-to-Markdown renderers."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Callable

from feishu_lib.code_blocks import (
    extract_code_text,
    extract_element_raw_lang,
    format_code_block_element,
    format_fenced_code,
    format_inline_code_span,
    format_table_code_block,
    format_table_code_block_element,
    try_format_multiline_code_paragraph,
)

_BLOCK_ELEMENT_TAGS = frozenset(
    {
        "p", "pre", "code-block", "callout", "blockquote", "ul", "ol",
        "checkbox", "table", "grid", "img", "whiteboard",
        "h1", "h2", "h3", "h4", "h5", "h6", "hr", "divider",
    }
)


def _render_inline_code_child(
    child: ET.Element, *, in_table: bool
) -> str:
    tag = child.tag
    if tag == "code":
        code_txt = extract_code_text(child)
        if not code_txt:
            return ""
        if "\n" in code_txt:
            if in_table:
                return format_table_code_block(
                    code_txt,
                    raw_lang=extract_element_raw_lang(child),
                    caption=child.attrib.get("caption") or "",
                )
            fenced = format_fenced_code(code_txt, raw_lang=extract_element_raw_lang(child))
            return f"\n\n{fenced}\n\n"
        return format_inline_code_span(code_txt)
    if in_table:
        return format_table_code_block_element(child)
    return f"\n\n{format_code_block_element(child)}\n\n"


def _wrap_emphasis(inner: str, marker: str) -> str:
    core = inner.strip()
    if not core:
        return inner
    lead = inner[: len(inner) - len(inner.lstrip())]
    trail = inner[len(inner.rstrip()) :]
    return f"{lead}{marker}{core}{marker}{trail}"


def extract_latex_text(el: ET.Element) -> str:
    """Extract raw LaTeX text, converting `<br/>` children to newlines."""
    parts: list[str] = [el.text] if el.text else []
    for ch in el:
        if ch.tag == "br":
            parts.append("\n")
        else:
            parts.append(extract_latex_text(ch))
        if ch.tail:
            parts.append(ch.tail)
    return "".join(parts)


def render_inline_child(
    child: ET.Element, img_map: dict[str, str], *, in_table: bool = False
) -> str:
    """Render a single inline child element into Markdown."""
    tag = child.tag
    if tag in ("code", "pre", "code-block"):
        return _render_inline_code_child(child, in_table=in_table)

    if tag == "latex":
        raw_latex = extract_latex_text(child)
        if in_table:
            expr = " ".join(ln.strip() for ln in raw_latex.splitlines() if ln.strip())
            return f"${expr}$" if expr else ""
        stripped = raw_latex.strip()
        return f"${stripped}$" if stripped else ""

    inner = render_inline(child, img_map, in_table=in_table)
    if tag in ("b", "strong"):
        return _wrap_emphasis(inner, "**")
    if tag in ("i", "em"):
        return _wrap_emphasis(inner, "*")
    if tag in ("s", "del", "strike"):
        return _wrap_emphasis(inner, "~~")
    if tag == "u":
        return f"<u>{inner}</u>" if inner.strip() else inner
    if tag == "a":
        return f"[{inner}]({child.attrib.get('href', '')})"
    if tag == "img":
        tok = child.attrib.get("src") or child.attrib.get("token") or ""
        alt = (child.attrib.get("alt") or "image").replace("\n", " ").strip()[:60]
        return f"![{alt}]({img_map.get(tok, tok)})"
    if tag == "whiteboard":
        tok = child.attrib.get("token") or child.attrib.get("src") or ""
        return f"![白板]({img_map.get(tok, tok)})"
    if tag == "br":
        return "<br>" if in_table else "  \n"
    return inner


def render_inline(
    el: ET.Element, img_map: dict[str, str], *, in_table: bool = False
) -> str:
    """Render an XML element's inline text and children into Markdown."""
    parts: list[str] = []
    if el.text:
        parts.append(el.text)
    for child in el:
        parts.append(render_inline_child(child, img_map, in_table=in_table))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def prefix_blockquote_lines(blocks: list[str], *, header: str | None = None) -> str:
    """Prefix rendered Markdown block lines with `> ` for callouts and blockquotes."""
    q_lines: list[str] = [header] if header else []
    for block in blocks:
        for ln in block.splitlines():
            q_lines.append(f"> {ln}" if ln else ">")
    return "\n".join(q_lines)


def is_block_child_in_list(child: ET.Element) -> bool:
    """Return True if a child element inside <li>/<td> should be rendered as a block."""
    if child.tag in _BLOCK_ELEMENT_TAGS:
        return True
    if child.tag == "code":
        if child.attrib.get("lang") or child.attrib.get("language"):
            return True
        if "\n" in extract_code_text(child):
            return True
    return False


def is_checkbox_done(el: ET.Element) -> bool:
    """Return True if a Feishu <checkbox> element is checked."""
    val = (el.attrib.get("done") or el.attrib.get("checked") or "").strip().lower()
    return val in ("true", "1", "yes")


def _render_list_item_blocks(
    li: ET.Element,
    img_map: dict[str, str],
    render_block_fn: Callable[[ET.Element, dict[str, str]], list[str]],
) -> list[str]:
    pure_code = try_format_multiline_code_paragraph(li)
    if pure_code is not None:
        return [pure_code]
    if not any(is_block_child_in_list(ch) for ch in li):
        txt = render_inline(li, img_map).strip()
        return [txt] if txt else []

    li_blocks: list[str] = []
    inline_buf: list[str] = [li.text] if li.text else []
    for ch in li:
        if is_block_child_in_list(ch):
            flushed = "".join(inline_buf).strip()
            inline_buf.clear()
            if flushed:
                li_blocks.append(flushed)
            li_blocks.extend(render_block_fn(ch, img_map))
        else:
            inline_buf.append(render_inline_child(ch, img_map))
        if ch.tail:
            inline_buf.append(ch.tail)
    flushed = "".join(inline_buf).strip()
    if flushed:
        li_blocks.append(flushed)
    return li_blocks


def render_list_element(
    list_el: ET.Element,
    img_map: dict[str, str],
    render_block_fn: Callable[[ET.Element, dict[str, str]], list[str]] | None = None,
) -> list[str]:
    """Render an <ol> or <ul> element into indented Markdown list items."""
    if render_block_fn is None:
        from feishu_lib.xml_converter import render_single_block_element

        render_block_fn = render_single_block_element

    is_ordered = list_el.tag == "ol"
    raw_start = (list_el.attrib.get("start") or "").strip() if is_ordered else ""
    next_num = int(raw_start) if raw_start.isdigit() and int(raw_start) > 0 else 1
    rendered_items: list[str] = []
    for li in list_el:
        if is_ordered:
            raw_seq = (li.attrib.get("seq") or "").strip()
            cur_num = int(raw_seq) if raw_seq.isdigit() and int(raw_seq) > 0 else next_num
            next_num = cur_num + 1
            prefix = f"{cur_num}."
        else:
            prefix = "-"
        cont_indent = " " * (len(prefix) + 1)
        li_blocks = _render_list_item_blocks(li, img_map, render_block_fn)
        item_lines = [ln for blk in li_blocks for ln in blk.splitlines()]
        if not item_lines:
            continue
        first_line = f"{prefix} {item_lines[0]}" if item_lines[0] else prefix
        formatted = [first_line] + [f"{cont_indent}{ln}" if ln else "" for ln in item_lines[1:]]
        rendered_items.append("\n".join(formatted))
    return rendered_items


def render_paragraph_element(p_el: ET.Element, img_map: dict[str, str]) -> str:
    """Render a top-level <p> element, handling standalone LaTeX and multiline code."""
    sub = list(p_el)
    if (
        len(sub) == 1
        and sub[0].tag == "latex"
        and not (p_el.text or "").strip()
        and not (sub[0].tail or "").strip()
    ):
        expr = (sub[0].text or "").strip()
        return f"$$\n{expr}\n$$"

    multiline_code = try_format_multiline_code_paragraph(p_el)
    if multiline_code is not None:
        return multiline_code
    return render_inline(p_el, img_map).strip()
