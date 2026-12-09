"""Semantic red-line signature extraction to veto minor-edit tolerance on critical diffs."""

from __future__ import annotations

import re

from aiwiki.parsing.fences import split_fenced_blocks
from aiwiki.parsing.normalize import normalize_crlf

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_DISPLAY_MATH_RE = re.compile(r"\$\$(.*?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)")
_BLOCKQUOTE_LINE_START_RE = re.compile(r"^[ \t]*>+[ \t]?", re.MULTILINE)
_REL_OP_RE = re.compile(r">=|<=|!=|==|<=>|->|<-|=>|[↔→←≥≤≠≈><]")
_METRIC_NUMBER_RE = re.compile(
    r"\b(?:fp16|bf16|fp8|fp32|int8|int4|tf32)\b"
    r"|\b[vV]\d+(?:\.\d+)*\b"
    r"|(?<![A-Za-z_])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:%|[kKmMgGtT][bB]?|[xX×]|ms|ns|us|s)?\b",
    re.IGNORECASE,
)

# Non-negation Chinese idioms containing '不'/'非'/'无' that mean "very / many / regardless".
_ZH_SAFE_IDIOMS_RE = re.compile(
    r"非常|非凡|非但|不得不|不同|不少|不断|不过|不仅|不论|不妨|不管|不光|不止|不难|不外乎|无非|无论|无数|无限|无比"
)
_ZH_EXPLICIT_POLARITY_RE = re.compile(
    r"不再|并非|不是|不能|不可|不会|不要|不得|不必|不支持|不变|不改|不需要|"
    r"无需|无法|无关|无效|禁止|严禁|取消|废弃|没有|并未|尚未|未曾|绝不|必须|只能|"
    r"[不非无未没]"
)
_EN_POLARITY_RE = re.compile(
    r"\b(?:not|no|never|none|neither|nor|without|cannot|true|false|"
    r"enable|enabled|disable|disabled|must|only|forbid|forbidden|deprecated)\b",
    re.IGNORECASE,
)

_REDLINE_CATEGORIES = ("polarity", "numbers", "math", "code_and_ops")


def _strip_code_comments(fence_block: str) -> str:
    """Keep executable code tokens inside fenced code blocks while ignoring comment-only edits."""
    lines = fence_block.splitlines()
    inner = lines[1:-1] if len(lines) >= 2 else lines
    kept: list[str] = []
    for ln in inner:
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            continue
        kept.append(re.sub(r"\s+", " ", s))
    return "\n".join(kept)


def extract_redline_signature(text: str) -> dict[str, list[str]]:
    """Extract 4 hard semantic categories (code/ops, math, numbers, polarity)."""
    cleaned = normalize_crlf(_HTML_COMMENT_RE.sub("", text))

    code_and_ops: list[str] = []
    non_fence_parts: list[str] = []
    for is_fence, chunk in split_fenced_blocks(cleaned):
        if is_fence:
            code_body = _strip_code_comments(chunk)
            if code_body:
                code_and_ops.append(f"FENCE:{code_body}")
        else:
            non_fence_parts.append(chunk)
    no_fences = " ".join(non_fence_parts)

    for m in _INLINE_CODE_RE.finditer(no_fences):
        code_and_ops.append("CODE:" + re.sub(r"\s+", " ", m.group(1).strip()))
    no_code = _INLINE_CODE_RE.sub(" ", no_fences)

    math_tokens: list[str] = [
        re.sub(r"\s+", "", m.group(1)) for m in _DISPLAY_MATH_RE.finditer(no_code)
    ]
    no_disp_math = _DISPLAY_MATH_RE.sub(" ", no_code)
    for m in _INLINE_MATH_RE.finditer(no_disp_math):
        math_tokens.append(re.sub(r"\s+", "", m.group(1)))
    prose_only = _INLINE_MATH_RE.sub(" ", no_disp_math)

    no_bq = _BLOCKQUOTE_LINE_START_RE.sub("", prose_only)
    for m in _REL_OP_RE.finditer(no_bq):
        code_and_ops.append("OP:" + m.group(0))

    numbers = [m.group(0).lower() for m in _METRIC_NUMBER_RE.finditer(prose_only)]

    masked_prose = _ZH_SAFE_IDIOMS_RE.sub(" ", prose_only)
    pol_events: list[tuple[int, str]] = [
        (m.start(), m.group(0)) for m in _ZH_EXPLICIT_POLARITY_RE.finditer(masked_prose)
    ]
    pol_events.extend(
        (m.start(), m.group(0).lower()) for m in _EN_POLARITY_RE.finditer(masked_prose)
    )
    pol_events.sort(key=lambda item: item[0])

    return {
        "code_and_ops": code_and_ops,
        "math": math_tokens,
        "numbers": numbers,
        "polarity": [tok for _, tok in pol_events],
    }


def has_redline_change(old_text: str, new_text: str) -> tuple[bool, list[str]]:
    """Return `(triggered, changed_categories)` comparing semantic red-line tokens."""
    sig_old = extract_redline_signature(old_text)
    sig_new = extract_redline_signature(new_text)
    changed = [cat for cat in _REDLINE_CATEGORIES if sig_old[cat] != sig_new[cat]]
    return bool(changed), changed
