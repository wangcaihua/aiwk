"""Offline unit tests for aiwiki.markdown and aiwiki.mkdocs_math."""

from aiwiki.markdown import normalize_math
from aiwiki.mkdocs_math import compact_display_math, on_page_markdown


def test_normalize_math_converts_latex_and_preserves_code() -> None:
    src = (
        "Inline \\(x + y\\) and display:\n"
        "\\[ E = mc^2 \\]\n"
        "Also single-line:\n"
        "$$a^2 + b^2 = c^2$$\n"
        "Keep inline code `\\(not math\\)` intact.\n"
        "```python\n"
        "expr = r'\\[not math\\]'\n"
        "```\n"
        "~~~\n"
        "$$\nraw_tilde_fence\n$$\n"
        "~~~\n"
    )
    out = normalize_math(src)
    assert "$x + y$" in out
    assert "$$\nE = mc^2\n$$" in out
    assert "$$\na^2 + b^2 = c^2\n$$" in out
    assert "`\\(not math\\)`" in out
    assert "expr = r'\\[not math\\]'" in out
    assert "raw_tilde_fence" in out
    # No blank lines immediately surrounding standalone $$ blocks
    assert "\n\n$$\nE = mc^2\n$$\n\n" not in out


def test_compact_display_math_and_mkdocs_hook() -> None:
    vault_md = "Before:\n\n\n$$\nx = 1\n$$\n\n\nAfter.\n"
    compacted = compact_display_math(vault_md)
    assert compacted == "Before:\n$$\nx = 1\n$$\nAfter.\n"

    rendered = on_page_markdown(compacted)
    assert rendered == "Before:\n\n$$\nx = 1\n$$\n\nAfter.\n"


def test_mkdocs_math_preserves_fenced_code_blocks() -> None:
    md = "```md\n\n$$\nkeep_me\n$$\n\n```\n"
    assert compact_display_math(md) == md
    assert on_page_markdown(md) == md
