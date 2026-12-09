"""Markdown line-ending, math-delimiter, and L0 anti-churn text normalization."""

from __future__ import annotations

import re

from aiwiki.parsing.fences import split_fenced_blocks

_BLOCK = re.compile(
    r"(?P<fence>^[ \t]{0,3}(?P<marker>`{3,}|~{3,})[^\n]*\n"
    r".*?^[ \t]{0,3}(?P=marker)[ \t]*(?=\n|$))"
    r"|(?:^[ \t]*\n)*(?P<math>^[ \t]*\$\$[ \t]*\n"
    r".*?^[ \t]*\$\$[ \t]*(?=\n|$))"
    r"(?:(?!\n(?:[ \t]*\n)*[ \t]*\$\$[ \t]*(?=\n|$))(?:\n[ \t]*(?=\n))*)?",
    re.MULTILINE | re.DOTALL,
)
_INLINE_CODE_SPAN_RE = re.compile(r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\1(?!`)")
_DISPLAY = re.compile(
    r"(?<!\\)\\\[(.*?)\\\]|^[ \t]*\$\$([^\n]+?)\$\$[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_INLINE = re.compile(r"(?<!\\)\\\(([^\n]+?)\\\)")

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_NORM_MD_IMG_OR_LINK_RE = re.compile(r"(!?)\[([^\[\]\n]*)\]\([^)\n]+\)")
_NORM_WIKILINK_ALIAS_RE = re.compile(r"(!?)\[\[[^\[\]\n|]+\|([^\[\]\n]+)\]\]")
_NORM_BOLD_RE = re.compile(r"\*\*([^\n*]+?)\*\*|__([^\n_]+?)__")
_LIST_BULLET_RE = re.compile(r"^([ \t]*)[*+-][ \t]+")
_ORDERED_LIST_RE = re.compile(r"^([ \t]*\d+\.)[ \t]+")
_TABLE_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")

_CJK_PUNCT_TRANS = str.maketrans(
    {
        "，": ",",
        "。": ".",
        "：": ":",
        "；": ";",
        "！": "!",
        "？": "?",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "、": ",",
        "\u3000": " ",
    }
)
_SPACE_AROUND_PUNCT_RE = re.compile(r"[ \t]*([,:;!?()\[\]])[ \t]*")


def normalize_crlf(text: str) -> str:
    """Normalize CRLF and CR line endings to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def compact_display_math(markdown: str) -> str:
    """Remove blank lines immediately around standalone `$$` math blocks."""
    return _BLOCK.sub(lambda match: match["fence"] or match["math"], markdown)


def _rewrite_math_prose(text: str) -> str:
    text = _DISPLAY.sub(
        lambda m: "\n\n$$\n" + (m[1] or m[2]).strip() + "\n$$\n\n",
        text,
    )
    return _INLINE.sub(lambda m: f"${m[1].strip()}$", text)


def normalize_math(markdown: str) -> str:
    """Normalize LaTeX math delimiters for Obsidian while preserving code blocks/spans."""
    parts: list[str] = []
    for is_fence, chunk in split_fenced_blocks(markdown):
        if is_fence:
            parts.append(chunk)
            continue
        start = 0
        for span in _INLINE_CODE_SPAN_RE.finditer(chunk):
            parts.append(_rewrite_math_prose(chunk[start : span.start()]))
            parts.append(span[0])
            start = span.end()
        parts.append(_rewrite_math_prose(chunk[start:]))
    return compact_display_math("".join(parts))


def _normalize_table_line(line: str) -> str:
    stripped = line.strip()
    if "|" not in stripped:
        return line
    if not (stripped.startswith("|") or stripped.endswith("|") or stripped.count("|") >= 2):
        return line
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    norm_cells = [
        "---" if _TABLE_SEP_CELL_RE.match(c) else re.sub(r"[ \t]+", " ", c)
        for c in cells
    ]
    return "| " + " | ".join(norm_cells) + " |"


def _normalize_prose_chunk(prose: str) -> str:
    prose = _NORM_MD_IMG_OR_LINK_RE.sub(r"\1[\2]", prose)
    prose = _NORM_WIKILINK_ALIAS_RE.sub(r"\1[\2]", prose)
    return _NORM_BOLD_RE.sub(lambda bm: bm.group(1) or bm.group(2) or "", prose)


def normalize_section_text(text: str) -> str:
    """L0 anti-churn normalization for section body text."""
    cleaned = normalize_crlf(_HTML_COMMENT_RE.sub("", text))
    parts = [
        chunk if is_fence else _normalize_prose_chunk(chunk)
        for is_fence, chunk in split_fenced_blocks(cleaned)
    ]

    out_lines: list[str] = []
    for raw_line in "".join(parts).splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        line = _LIST_BULLET_RE.sub(r"\1- ", line)
        line = _ORDERED_LIST_RE.sub(r"\1 ", line)
        line = _normalize_table_line(line)
        line = line.translate(_CJK_PUNCT_TRANS)
        line = re.sub(r"[ \t]+", " ", line).strip()
        line = _SPACE_AROUND_PUNCT_RE.sub(r"\1", line)
        if line:
            out_lines.append(line)
    return "\n".join(out_lines)


normalize_chunk_text = normalize_section_text
