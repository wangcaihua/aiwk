"""Offline unit tests for aiwiki.markdown."""

from aiwiki.markdown import compact_display_math, normalize_math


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
    assert "\n\n$$\nE = mc^2\n$$\n\n" not in out


def test_compact_display_math_preserves_fenced_code_blocks() -> None:
    vault_md = "Before:\n\n\n$$\nx = 1\n$$\n\n\nAfter.\n"
    assert compact_display_math(vault_md) == "Before:\n$$\nx = 1\n$$\nAfter.\n"

    md = "```md\n\n$$\nkeep_me\n$$\n\n```\n"
    assert compact_display_math(md) == md
