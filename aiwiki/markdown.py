"""Markdown math normalization conventions for Obsidian documents."""

from __future__ import annotations

import re

_BLOCK = re.compile(
    r"(?P<fence>^[ \t]{0,3}(?P<marker>`{3,}|~{3,})[^\n]*\n"
    r".*?^[ \t]{0,3}(?P=marker)[ \t]*(?=\n|$))"
    r"|(?:^[ \t]*\n)*(?P<math>^[ \t]*\$\$[ \t]*\n"
    r".*?^[ \t]*\$\$[ \t]*(?=\n|$))"
    r"(?:(?!\n(?:[ \t]*\n)*[ \t]*\$\$[ \t]*(?=\n|$))(?:\n[ \t]*(?=\n))*)?",
    re.MULTILINE | re.DOTALL,
)
_PROTECTED = re.compile(
    r"(^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n.*?^[ \t]{0,3}\2[ \t]*(?=\n|$)|"
    r"(?<!`)(`+)(?!`)[^\n]*?(?<!`)\3(?!`))",
    re.MULTILINE | re.DOTALL,
)
_DISPLAY = re.compile(
    r"(?<!\\)\\\[(.*?)\\\]|^[ \t]*\$\$([^\n]+?)\$\$[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_INLINE = re.compile(r"(?<!\\)\\\(([^\n]+?)\\\)")


def compact_display_math(markdown: str) -> str:
    """Remove blank lines immediately around standalone `$$` math blocks."""
    return _BLOCK.sub(lambda match: match["fence"] or match["math"], markdown)


def normalize_math(markdown: str) -> str:
    """Normalize LaTeX math delimiters for Obsidian while preserving code blocks/spans."""

    def rewrite(text: str) -> str:
        text = _DISPLAY.sub(
            lambda m: "\n\n$$\n" + (m[1] or m[2]).strip() + "\n$$\n\n",
            text,
        )
        return _INLINE.sub(lambda m: f"${m[1].strip()}$", text)

    result: list[str] = []
    start = 0
    for code in _PROTECTED.finditer(markdown):
        result.extend((rewrite(markdown[start : code.start()]), code[0]))
        start = code.end()
    result.append(rewrite(markdown[start:]))
    return compact_display_math("".join(result))
