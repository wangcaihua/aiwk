"""Markdown conventions shared by generated pages and wiki migrations."""

import re

from aiwiki.mkdocs_math import compact_display_math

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


def normalize_math(markdown: str) -> str:
    """Use Obsidian/MkDocs math delimiters, preserving code examples."""
    def rewrite(text: str) -> str:
        text = _DISPLAY.sub(
            lambda m: "\n\n$$\n" + (m[1] or m[2]).strip() + "\n$$\n\n", text,
        )
        return _INLINE.sub(lambda m: f"${m[1].strip()}$", text)

    result = []
    start = 0
    for code in _PROTECTED.finditer(markdown):
        result.extend((rewrite(markdown[start:code.start()]), code[0]))
        start = code.end()
    result.append(rewrite(markdown[start:]))
    return compact_display_math("".join(result))
