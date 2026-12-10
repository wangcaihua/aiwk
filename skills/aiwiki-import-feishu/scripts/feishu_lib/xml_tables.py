"""GFM table cell and list/code/nested-block rendering for Feishu XML tables."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from feishu_lib.code_blocks import (
    extract_code_text,
    format_table_code_block_element,
    try_format_multiline_code_in_table,
)
from feishu_lib.xml_inline_and_lists import (
    TOGGLE_TAGS,
    collect_mixed_children_blocks,
    extract_latex_text,
    is_block_child_in_list,
    is_checkbox_done,
    render_inline,
    render_inline_child,
    render_inline_leaf_tag,
    split_toggle_header,
)


def clean_table_inline_fragment(text: str) -> str:
    """Collapse physical newlines and trim leading/trailing `<br>` inside table fragments."""
    cleaned = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()
    return re.sub(r"^(?:<br>\s*)+|(?:\s*<br>)+$", "", cleaned).strip()


def render_table_paragraph_element(p_el: ET.Element, img_map: dict[str, str]) -> str:
    """Render a `<p>` element inside a GFM table cell."""
    sub = list(p_el)
    if (
        len(sub) == 1
        and sub[0].tag == "latex"
        and not (p_el.text or "").strip()
        and not (sub[0].tail or "").strip()
    ):
        expr = " ".join(ln.strip() for ln in extract_latex_text(sub[0]).splitlines() if ln.strip())
        return f"${expr}$" if expr else ""

    multiline_code = try_format_multiline_code_in_table(p_el)
    if multiline_code is not None:
        return multiline_code
    return clean_table_inline_fragment(render_inline(p_el, img_map, in_table=True))


def _collect_table_item_segments(
    item_el: ET.Element, img_map: dict[str, str], *, depth: int
) -> list[tuple[str, str]]:
    segments: list[tuple[str, str]] = []
    inline_buf: list[str] = [item_el.text] if item_el.text else []

    def _flush_inline() -> None:
        flushed = clean_table_inline_fragment("".join(inline_buf))
        inline_buf.clear()
        if flushed:
            segments.append(("pre" if flushed.startswith("<pre") else "content", flushed))

    for ch in item_el:
        if is_block_child_in_list(ch):
            _flush_inline()
            if ch.tag in ("ul", "ol"):
                for sub_line in render_table_list_element(ch, img_map, depth=depth + 1):
                    segments.append(("nested", sub_line))
            elif ch.tag == "checkbox":
                cb_depth = depth + 1 if any(k != "nested" for k, _ in segments) else depth
                for sub_line in render_table_checkbox_element(ch, img_map, depth=cb_depth):
                    segments.append(("nested", sub_line))
            else:
                for blk in render_table_block_element(ch, img_map):
                    if blk:
                        segments.append(("pre" if blk.startswith("<pre") else "content", blk))
        else:
            inline_buf.append(render_inline_child(ch, img_map, in_table=True))
        if ch.tail:
            inline_buf.append(ch.tail)
    _flush_inline()
    return segments


def render_table_item_with_prefix(
    item_el: ET.Element, img_map: dict[str, str], *, prefix: str, depth: int
) -> list[str]:
    """Render a list or checkbox item inside a table cell with proper indentation."""
    pure_code = try_format_multiline_code_in_table(item_el)
    if pure_code is not None:
        return [f"{prefix}{pure_code}"]
    if not any(is_block_child_in_list(ch) for ch in item_el):
        txt = clean_table_inline_fragment(render_inline(item_el, img_map, in_table=True))
        return [f"{prefix}{txt}"] if txt else []

    segments = _collect_table_item_segments(item_el, img_map, depth=depth)
    if not segments:
        return []
    if all(kind == "nested" for kind, _ in segments):
        return [txt for _, txt in segments]

    out_lines: list[str] = []
    prefixed_first = False
    cont_indent = "&nbsp;&nbsp;" * (depth + 1)
    for kind, txt in segments:
        if kind == "nested":
            out_lines.append(txt)
        elif not prefixed_first:
            out_lines.append(f"{prefix}{txt}")
            prefixed_first = True
        elif kind == "pre":
            out_lines.append(txt)
        else:
            out_lines.append(f"{cont_indent}{txt}")
    return out_lines


def render_table_checkbox_element(
    cb_el: ET.Element, img_map: dict[str, str], *, depth: int = 0
) -> list[str]:
    """Render a `<checkbox>` element inside a GFM table cell."""
    marker = "☑" if is_checkbox_done(cb_el) else "☐"
    indent = "&nbsp;&nbsp;" * depth
    return render_table_item_with_prefix(cb_el, img_map, prefix=f"{indent}{marker} ", depth=depth)


def render_table_list_element(
    list_el: ET.Element, img_map: dict[str, str], *, depth: int = 0
) -> list[str]:
    """Render an `<ul>` or `<ol>` element inside a GFM table cell."""
    is_ordered = list_el.tag == "ol"
    indent = "&nbsp;&nbsp;" * depth
    rendered_lines: list[str] = []
    raw_start = (list_el.attrib.get("start") or "").strip() if is_ordered else ""
    next_num = int(raw_start) if raw_start.isdigit() and int(raw_start) > 0 else 1
    for child in list_el:
        if child.tag == "checkbox":
            rendered_lines.extend(render_table_checkbox_element(child, img_map, depth=depth))
            continue
        if child.tag in ("ul", "ol"):
            rendered_lines.extend(render_table_list_element(child, img_map, depth=depth + 1))
            continue
        if is_ordered:
            raw_seq = (child.attrib.get("seq") or "").strip()
            item_idx = int(raw_seq) if raw_seq.isdigit() and int(raw_seq) > 0 else next_num
            next_num = item_idx + 1
        if "done" in child.attrib or "checked" in child.attrib:
            marker = "☑" if is_checkbox_done(child) else "☐"
            prefix = f"{indent}{marker} "
        elif is_ordered:
            prefix = f"{item_idx}. " if depth == 0 else f"{indent}{item_idx}) "
        else:
            prefix = "• " if depth == 0 else f"{indent}◦ "
        rendered_lines.extend(render_table_item_with_prefix(child, img_map, prefix=prefix, depth=depth))
    return rendered_lines


def _render_table_container_block(child: ET.Element, img_map: dict[str, str]) -> list[str]:
    tag = child.tag
    if tag == "callout":
        emoji = child.attrib.get("emoji", "💡")
        sub_blocks = [b for sub in child for b in render_table_block_element(sub, img_map)]
        if not sub_blocks:
            txt = clean_table_inline_fragment(render_inline(child, img_map, in_table=True))
            sub_blocks = [txt] if txt else []
        if sub_blocks and emoji:
            sub_blocks[0] = f"{emoji} {sub_blocks[0]}"
        return sub_blocks
    if tag == "blockquote":
        if any(is_block_child_in_list(ch) for ch in child):
            sub_blocks = [b for sub in child for b in render_table_block_element(sub, img_map)]
        else:
            txt = clean_table_inline_fragment(render_inline(child, img_map, in_table=True))
            sub_blocks = [txt] if txt else []
        return [f"▎ {b}" for b in sub_blocks if b]
    if tag == "grid":
        return [
            b for col in child if col.tag == "column"
            for sub in col for b in render_table_block_element(sub, img_map)
        ]
    nested_rows: list[str] = []
    for tr in _iter_table_rows(child):
        row_cells = [render_table_cell(c, img_map) for c in tr if c.tag in ("td", "th")]
        if any(row_cells):
            nested_rows.append(" / ".join(c for c in row_cells if c))
    return nested_rows


def _render_table_toggle_element(
    el: ET.Element, img_map: dict[str, str]
) -> list[str]:
    """Render `<toggle>` / `<details>` inside a GFM table cell on a single physical line."""
    summary, header_child, explicit = split_toggle_header(el, img_map, in_table=True)
    blocks = collect_mixed_children_blocks(
        el,
        img_map,
        render_block_fn=render_table_block_element,
        in_table=True,
        skip_child=header_child,
    )
    if not blocks and not explicit:
        return []
    body_str = "<br>".join(b for b in blocks if b)
    return [f"<details><summary>{summary}</summary>{body_str}</details>"]


def render_table_block_element(child: ET.Element, img_map: dict[str, str]) -> list[str]:
    """Render any block element nested inside a GFM table cell."""
    tag = child.tag
    if tag == "p":
        rendered = render_table_paragraph_element(child, img_map)
        return [rendered] if rendered else []
    if tag in ("pre", "code-block", "code"):
        return [format_table_code_block_element(child)] if extract_code_text(child) else []
    if tag in ("ul", "ol"):
        return render_table_list_element(child, img_map, depth=0)
    if tag == "checkbox":
        return render_table_checkbox_element(child, img_map, depth=0)
    if tag in TOGGLE_TAGS:
        return _render_table_toggle_element(child, img_map)
    leaf = render_inline_leaf_tag(child, img_map, in_table=True)
    if leaf is not None:
        return [leaf] if leaf else []
    if tag in ("callout", "blockquote", "grid", "table"):
        return _render_table_container_block(child, img_map)
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        heading_txt = clean_table_inline_fragment(render_inline(child, img_map, in_table=True))
        return [f"**{heading_txt}**"] if heading_txt else []
    if tag in ("hr", "divider"):
        return ["---"]
    txt = clean_table_inline_fragment(render_inline(child, img_map, in_table=True))
    return [txt] if txt else []


def render_table_cell(cell: ET.Element, img_map: dict[str, str]) -> str:
    """Render a `<td>` or `<th>` cell into a single-line escaped GFM table cell string."""
    pure_code = try_format_multiline_code_in_table(cell)
    if pure_code is not None:
        blocks = [pure_code]
    elif any(is_block_child_in_list(ch) for ch in cell):
        blocks = []
        inline_buf: list[str] = [cell.text] if cell.text else []
        for ch in cell:
            if is_block_child_in_list(ch):
                flushed = clean_table_inline_fragment("".join(inline_buf))
                inline_buf.clear()
                if flushed:
                    blocks.append(flushed)
                blocks.extend(render_table_block_element(ch, img_map))
            else:
                inline_buf.append(render_inline_child(ch, img_map, in_table=True))
            if ch.tail:
                inline_buf.append(ch.tail)
        flushed = clean_table_inline_fragment("".join(inline_buf))
        if flushed:
            blocks.append(flushed)
    else:
        txt = clean_table_inline_fragment(render_inline(cell, img_map, in_table=True))
        blocks = [txt] if txt else []

    cell_txt = "<br>".join(b for b in blocks if b)
    cell_txt = cell_txt.replace("\r\n", "<br>").replace("\r", "<br>").replace("\n", "<br>")
    return re.sub(r"(?<!\\)\|", r"\\|", cell_txt)


def _iter_table_rows(table_el: ET.Element) -> list[ET.Element]:
    rows: list[ET.Element] = []
    for child in table_el:
        if child.tag == "tr":
            rows.append(child)
        elif child.tag in ("thead", "tbody", "tfoot"):
            rows.extend(sub for sub in child if sub.tag == "tr")
    return rows


def _parse_span(cell: ET.Element, *keys: str) -> int:
    for key in keys:
        raw = (cell.attrib.get(key) or "").strip()
        if raw.isdigit() and int(raw) > 1:
            return int(raw)
    return 1


def render_table_element(table_el: ET.Element, img_map: dict[str, str]) -> str:
    """Render a Feishu `<table>` element into a GFM Markdown pipe table."""
    rows: list[list[str]] = []
    pending_rowspans: dict[int, int] = {}
    for tr in _iter_table_rows(table_el):
        cell_elems = [c for c in tr if c.tag in ("td", "th")]
        if not cell_elems:
            continue
        cells: list[str] = []
        col_idx = 0

        def _advance_spanned() -> None:
            nonlocal col_idx
            while pending_rowspans.get(col_idx, 0) > 0:
                cells.append("")
                rem = pending_rowspans[col_idx] - 1
                if rem > 0:
                    pending_rowspans[col_idx] = rem
                else:
                    del pending_rowspans[col_idx]
                col_idx += 1

        for cell in cell_elems:
            _advance_spanned()
            colspan = _parse_span(cell, "colspan", "col_span")
            rowspan = _parse_span(cell, "rowspan", "row_span")
            cells.append(render_table_cell(cell, img_map))
            if colspan > 1:
                cells.extend([""] * (colspan - 1))
            if rowspan > 1:
                for col in range(col_idx, col_idx + colspan):
                    pending_rowspans[col] = rowspan - 1
            col_idx += colspan

        if pending_rowspans:
            max_col = max(pending_rowspans)
            while col_idx <= max_col:
                if pending_rowspans.get(col_idx, 0) > 0:
                    cells.append("")
                    rem = pending_rowspans[col_idx] - 1
                    if rem > 0:
                        pending_rowspans[col_idx] = rem
                    else:
                        del pending_rowspans[col_idx]
                else:
                    cells.append("")
                col_idx += 1

        rows.append(cells)

    if not rows:
        return ""
    ncols = max(len(r) for r in rows)
    if ncols == 0:
        return ""
    header = rows[0] + [""] * (ncols - len(rows[0]))
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * ncols) + " |"]
    for r in rows[1:]:
        lines.append("| " + " | ".join(r + [""] * (ncols - len(r))) + " |")
    return "\n".join(lines)
