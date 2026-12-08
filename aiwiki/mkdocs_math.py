"""Keep vault Markdown compact while giving Arithmatex its block boundaries."""

import re

_BLOCK = re.compile(
    r"(?P<fence>^[ \t]{0,3}(?P<marker>`{3,}|~{3,})[^\n]*\n"
    r".*?^[ \t]{0,3}(?P=marker)[ \t]*(?=\n|$))"
    r"|(?:^[ \t]*\n)*(?P<math>^[ \t]*\$\$[ \t]*\n"
    r".*?^[ \t]*\$\$[ \t]*(?=\n|$))"
    # The next block removes its own leading blanks; keep its separating newline.
    r"(?:(?!\n(?:[ \t]*\n)*[ \t]*\$\$[ \t]*(?=\n|$))(?:\n[ \t]*(?=\n))*)?",
    re.MULTILINE | re.DOTALL,
)


def compact_display_math(markdown: str) -> str:
    """Remove blank lines immediately around standalone math in vault files."""
    return _BLOCK.sub(lambda match: match["fence"] or match["math"], markdown)


def on_page_markdown(markdown: str, **_kwargs) -> str:
    """Supply blank lines in memory for Python-Markdown's block parser."""
    return _BLOCK.sub(lambda match: match["fence"] or f'\n{match["math"]}\n', markdown)
