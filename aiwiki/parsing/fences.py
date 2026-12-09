"""CommonMark code-fence state machine and block splitting helpers."""

from __future__ import annotations

import re
from typing import Iterator

_FENCE_LINE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")


def _iter_lines_with_fence_id(
    text: str, *, keepends: bool = False
) -> Iterator[tuple[int, str, bool, int]]:
    """Yield `(0_based_idx, line, in_fence, fence_block_id)` using CommonMark fence rules."""
    in_fence = False
    fence_char = ""
    fence_len = 0
    block_id = 0

    for idx, raw_line in enumerate(text.splitlines(keepends=True)):
        line_no_eol = raw_line.rstrip("\r\n")
        out_line = raw_line if keepends else line_no_eol
        m_fence = _FENCE_LINE_RE.match(line_no_eol)

        if not in_fence:
            if m_fence:
                seq, rest = m_fence.group(1), m_fence.group(2)
                # CommonMark: backtick info string cannot contain backticks.
                if not (seq[0] == "`" and "`" in rest):
                    in_fence = True
                    fence_char = seq[0]
                    fence_len = len(seq)
                    block_id += 1
                    yield idx, out_line, True, block_id
                    continue
        elif m_fence:
            seq, rest = m_fence.group(1), m_fence.group(2)
            if seq[0] == fence_char and len(seq) >= fence_len and not rest.strip():
                cur_id = block_id
                in_fence = False
                fence_char = ""
                fence_len = 0
                yield idx, out_line, True, cur_id
                continue

        yield idx, out_line, in_fence, (block_id if in_fence else 0)


def iter_lines_with_fence_state(
    text: str, *, keepends: bool = False
) -> Iterator[tuple[int, str, bool]]:
    """Yield `(0_based_idx, line, in_fence)` where opening, inner, and closing fence lines have `in_fence=True`."""
    for idx, line, in_fence, _ in _iter_lines_with_fence_id(text, keepends=keepends):
        yield idx, line, in_fence


def split_fenced_blocks(text: str) -> list[tuple[bool, str]]:
    """Split `text` into contiguous `(is_fence, chunk)` tuples preserving exact content."""
    if not text:
        return []
    chunks: list[tuple[bool, str]] = []
    cur_key: tuple[bool, int] | None = None
    buf: list[str] = []

    for _, line, in_fence, block_id in _iter_lines_with_fence_id(text, keepends=True):
        key = (in_fence, block_id)
        if cur_key is None:
            cur_key = key
        elif key != cur_key:
            chunks.append((cur_key[0], "".join(buf)))
            buf = []
            cur_key = key
        buf.append(line)

    if buf and cur_key is not None:
        chunks.append((cur_key[0], "".join(buf)))
    return chunks


def strip_code_fences(text: str, *, preserve_newlines: bool = True) -> str:
    """Remove fenced code blocks, optionally preserving newline counts."""
    out: list[str] = []
    for is_fence, chunk in split_fenced_blocks(text):
        if not is_fence:
            out.append(chunk)
        elif preserve_newlines:
            out.append("\n" * chunk.count("\n"))
    return "".join(out)
