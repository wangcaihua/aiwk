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

FILE_TAGS = frozenset({"file", "attachment"})
TOGGLE_TAGS = frozenset({"toggle", "details"})
MENTION_DOC_TAGS = frozenset({"mention-doc", "mention_doc"})
MENTION_USER_TAGS = frozenset({"mention-user", "mention_user"})
SHEET_TAGS = frozenset({"sheet", "embedded-sheet", "embedded_sheet"})
BITABLE_TAGS = frozenset({"bitable", "embedded-bitable", "embedded_bitable"})
EMBEDDED_DATA_TAGS = SHEET_TAGS | BITABLE_TAGS

_BLOCK_ELEMENT_TAGS = frozenset(
    {
        "p", "pre", "code-block", "callout", "blockquote", "ul", "ol",
        "checkbox", "table", "grid", "img", "whiteboard",
        "h1", "h2", "h3", "h4", "h5", "h6", "hr", "divider",
    }
    | FILE_TAGS
    | TOGGLE_TAGS
    | EMBEDDED_DATA_TAGS
)


def collapse_inline_ws(text: str) -> str:
    """Collapse internal whitespace and newlines into single spaces."""
    return " ".join(text.split())


def extract_file_info(el: ET.Element) -> tuple[str, str, str]:
    """Extract `(token, name, url)` from a Feishu `<file>` or `<attachment>` element."""
    token = (
        el.attrib.get("token")
        or el.attrib.get("file_token")
        or el.attrib.get("src")
        or ""
    ).strip()
    raw_name = (
        el.attrib.get("name")
        or el.attrib.get("title")
        or "".join(el.itertext())
        or ""
    )
    name = collapse_inline_ws(raw_name)
    url = (el.attrib.get("url") or el.attrib.get("href") or "").strip()
    return token, name, url


def render_file_link(el: ET.Element, img_map: dict[str, str]) -> str:
    """Render `<file>` / `<attachment>` into a localized or placeholder Markdown link."""
    token, name, url = extract_file_info(el)
    if token:
        display = name or token
        target = img_map.get(token) or f"feishu-file://{token}"
        return f"[📎 {display}]({target})"
    display = name or "附件"
    if url:
        return f"[文件: {display}]({url})"
    return f"[文件: {display}]"


def render_mention_doc(
    el: ET.Element, img_map: dict[str, str], *, in_table: bool = False
) -> str:
    """Render `<mention-doc>` / `<mention_doc>` as `[title](url)` when resolvable."""
    inner_txt = collapse_inline_ws(render_inline(el, img_map, in_table=in_table))
    attr_title = collapse_inline_ws(
        el.attrib.get("title") or el.attrib.get("text") or el.attrib.get("name") or ""
    )
    url = (el.attrib.get("url") or el.attrib.get("href") or "").strip()
    token = (
        el.attrib.get("token")
        or el.attrib.get("doc_token")
        or el.attrib.get("obj_token")
        or ""
    ).strip()
    doc_type = (el.attrib.get("type") or el.attrib.get("obj_type") or "").strip().lower()
    if not url and token:
        kind = "wiki" if doc_type == "wiki" else "docx"
        url = f"https://feishu.cn/{kind}/{token}"
    label = inner_txt or attr_title or token or url
    if not label:
        return ""
    if url:
        return f"[{label}]({url})"
    return label


def render_mention_user(
    el: ET.Element, img_map: dict[str, str], *, in_table: bool = False
) -> str:
    """Render `<mention-user>` / `<mention_user>` as `@Name`."""
    inner_txt = collapse_inline_ws(render_inline(el, img_map, in_table=in_table))
    attr_name = collapse_inline_ws(
        el.attrib.get("name")
        or el.attrib.get("user_name")
        or el.attrib.get("display_name")
        or el.attrib.get("title")
        or el.attrib.get("text")
        or ""
    )
    fallback_id = collapse_inline_ws(
        el.attrib.get("open_id") or el.attrib.get("user_id") or el.attrib.get("id") or ""
    )
    name = inner_txt or attr_name or fallback_id
    if not name:
        return ""
    return name if name.startswith("@") else f"@{name}"


def extract_embedded_data_info(
    el: ET.Element, img_map: dict[str, str]
) -> tuple[bool, str, str, str, str]:
    """Extract `(is_bitable, kind_label, display_title, resolved_url, token)` for sheet/bitable."""
    is_bitable = el.tag in BITABLE_TAGS
    kind_label = "飞书多维表格" if is_bitable else "飞书表格"
    token = (
        el.attrib.get("token")
        or el.attrib.get("sheet_token")
        or el.attrib.get("bitable_token")
        or el.attrib.get("app_token")
        or el.attrib.get("spreadsheet_token")
        or el.attrib.get("src")
        or ""
    ).strip()
    url = (el.attrib.get("url") or el.attrib.get("href") or "").strip()
    if not url and token:
        url_seg = "base" if is_bitable else "sheets"
        url = f"https://feishu.cn/{url_seg}/{token}"
    raw_title = (
        el.attrib.get("title")
        or el.attrib.get("name")
        or el.attrib.get("caption")
        or ""
    ).strip()
    if not raw_title:
        raw_title = render_inline(el, img_map).strip()
    display_title = collapse_inline_ws(raw_title) or kind_label
    return is_bitable, kind_label, display_title, url, token


def render_embedded_data_inline(el: ET.Element, img_map: dict[str, str]) -> str:
    """Render an inline or single-line `<sheet>` / `<bitable>` reference."""
    is_bitable, _, display_title, url, _ = extract_embedded_data_info(el, img_map)
    icon = "📋" if is_bitable else "📊"
    if url:
        return f"{icon} [{display_title}]({url})"
    return f"{icon} {display_title}"


def split_toggle_header(
    el: ET.Element, img_map: dict[str, str], *, in_table: bool = False
) -> tuple[str, ET.Element | None, bool]:
    """Extract `(summary_text, consumed_header_child, has_explicit_summary)` from `<toggle>`/`<details>`."""
    header_child = next(
        (ch for ch in el if ch.tag in ("summary", "header", "title")),
        None,
    )
    child_summary = (
        collapse_inline_ws(render_inline(header_child, img_map, in_table=in_table))
        if header_child is not None
        else ""
    )
    attr_summary = collapse_inline_ws(
        el.attrib.get("title") or el.attrib.get("summary") or el.attrib.get("label") or ""
    )
    explicit = bool(attr_summary or child_summary)
    summary = attr_summary or child_summary or "详情"
    return summary, header_child, explicit


def render_inline_leaf_tag(
    child: ET.Element, img_map: dict[str, str], *, in_table: bool = False
) -> str | None:
    """Render leaf/mention/media XML tags that depend on tag+attributes, or return None."""
    tag = child.tag
    if tag == "img":
        tok = child.attrib.get("src") or child.attrib.get("token") or ""
        alt = collapse_inline_ws(child.attrib.get("alt") or "image")[:60]
        return f"![{alt}]({img_map.get(tok, tok)})"
    if tag == "whiteboard":
        tok = child.attrib.get("token") or child.attrib.get("src") or ""
        return f"![白板]({img_map.get(tok, tok)})"
    if tag in FILE_TAGS:
        return render_file_link(child, img_map)
    if tag in MENTION_DOC_TAGS:
        return render_mention_doc(child, img_map, in_table=in_table)
    if tag in MENTION_USER_TAGS:
        return render_mention_user(child, img_map, in_table=in_table)
    if tag in EMBEDDED_DATA_TAGS:
        return render_embedded_data_inline(child, img_map)
    return None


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


def format_display_latex(el: ET.Element) -> str:
    """Extract and format a standalone `<latex>` element as a `$$` block."""
    raw = extract_latex_text(el).replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in raw.splitlines() if ln.strip()]
    expr = "\n".join(lines).strip()
    return f"$$\n{expr}\n$$" if expr else ""


def render_inline_child(
    child: ET.Element, img_map: dict[str, str], *, in_table: bool = False
) -> str:
    """Render a single inline child element into Markdown."""
    tag = child.tag
    if tag in ("code", "pre", "code-block"):
        return _render_inline_code_child(child, in_table=in_table)

    if tag == "latex":
        raw_latex = extract_latex_text(child)
        expr = " ".join(ln.strip() for ln in raw_latex.splitlines() if ln.strip())
        return f"${expr}$" if expr else ""

    leaf = render_inline_leaf_tag(child, img_map, in_table=in_table)
    if leaf is not None:
        return leaf

    if tag in TOGGLE_TAGS:
        if in_table:
            from feishu_lib.xml_tables import render_table_block_element

            blocks = render_table_block_element(child, img_map)
            return "<br>".join(blocks) if blocks else ""
        from feishu_lib.xml_converter import render_toggle_element

        rendered = render_toggle_element(child, img_map)
        return f"\n\n{rendered}\n\n" if rendered else ""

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


def collect_mixed_children_blocks(
    container: ET.Element,
    img_map: dict[str, str],
    *,
    render_block_fn: Callable[[ET.Element, dict[str, str]], list[str]],
    in_table: bool = False,
    skip_child: ET.Element | None = None,
) -> list[str]:
    """Render mixed inline text and block children inside a container in document order."""
    blocks: list[str] = []
    inline_buf: list[str] = [container.text] if container.text else []

    def _flush() -> None:
        raw = "".join(inline_buf)
        inline_buf.clear()
        flushed = collapse_inline_ws(raw) if in_table else raw.strip()
        if flushed:
            blocks.append(flushed)

    for ch in container:
        if skip_child is not None and ch is skip_child:
            if ch.tail:
                inline_buf.append(ch.tail)
            continue
        if is_block_child_in_list(ch):
            _flush()
            blocks.extend(render_block_fn(ch, img_map))
        else:
            inline_buf.append(render_inline_child(ch, img_map, in_table=in_table))
        if ch.tail:
            inline_buf.append(ch.tail)
    _flush()
    return blocks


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
    return collect_mixed_children_blocks(
        li, img_map, render_block_fn=render_block_fn, in_table=False
    )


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
        return format_display_latex(sub[0])

    multiline_code = try_format_multiline_code_paragraph(p_el)
    if multiline_code is not None:
        return multiline_code
    return render_inline(p_el, img_map).strip()
