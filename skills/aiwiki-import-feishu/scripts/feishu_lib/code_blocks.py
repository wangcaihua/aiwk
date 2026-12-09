"""Code block language normalization, inference, fenced and table formatting."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

_PLAINTEXT_LANGS = frozenset(
    {"", "plaintext", "plain_text", "plain-text", "plain text", "text", "txt", "none", "auto"}
)

_LANG_ALIASES: dict[str, str] = {
    "c++": "cpp", "cpp": "cpp", "cxx": "cpp", "cc": "cpp", "hpp": "cpp", "h++": "cpp",
    "c": "c", "c#": "csharp", "csharp": "csharp", "cs": "csharp", "f#": "fsharp", "fsharp": "fsharp",
    "objective-c": "objc", "objective_c": "objc", "objectivec": "objc", "obj-c": "objc", "objc": "objc",
    "shell": "bash", "sh": "bash", "bash": "bash", "zsh": "bash", "console": "bash",
    "shellscript": "bash", "shell_script": "bash", "python": "python", "python3": "python", "py": "python",
    "cuda": "cuda", "cu": "cuda", "cuh": "cuda", "ptx": "ptx", "dockerfile": "dockerfile",
    "docker": "dockerfile", "makefile": "makefile", "make": "makefile", "cmake": "cmake",
    "javascript": "javascript", "js": "javascript", "mjs": "javascript", "cjs": "javascript",
    "typescript": "typescript", "ts": "typescript", "jsx": "jsx", "tsx": "tsx",
    "golang": "go", "go": "go", "rust": "rust", "rs": "rust", "java": "java",
    "kotlin": "kotlin", "kt": "kotlin", "swift": "swift", "ruby": "ruby", "rb": "ruby",
    "php": "php", "perl": "perl", "lua": "lua", "r": "r", "julia": "julia", "scala": "scala",
    "sql": "sql", "json": "json", "yaml": "yaml", "yml": "yaml", "toml": "toml", "ini": "ini",
    "xml": "xml", "html": "html", "css": "css", "scss": "scss", "markdown": "markdown",
    "md": "markdown", "latex": "latex", "tex": "latex", "protobuf": "protobuf", "proto": "protobuf",
    "graphql": "graphql", "diff": "diff", "powershell": "powershell", "ps1": "powershell",
    "pwsh": "powershell", "assembly": "asm", "asm": "asm", "nasm": "asm", "sass": "sass",
    "glsl": "glsl", "hlsl": "hlsl", "matlab": "matlab", "fortran": "fortran",
    "visualbasic": "vb", "visual_basic": "vb", "vb": "vb", "vbscript": "vbscript",
}

_INLINE_CODE_WRAPPER_TAGS = frozenset(
    {"code", "br", "b", "strong", "i", "em", "u", "s", "del", "mark", "span", "font"}
)

_LANG_TOKEN_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ptx", (".version", ".target", "ld.global", "st.global", "ld.shared", "st.shared", "mma.sync", "cp.async", "bar.sync")),
    ("cuda", ("<<<", "__global__", "__device__", "__shared__", "__launch_bounds__")),
    ("python", ("@triton.jit", "@triton.autotune", "import triton", "from triton", "import torch", "from torch", "tl.program_id", "tl.load", "tl.store")),
    ("cpp", ("cudaMalloc", "cudaHostAlloc", "cudaFree", "cudaMemcpy", "cudaStream", "torch::", "std::", "#include", "void*", "void *", "nullptr", "reinterpret_cast", "static_cast")),
    ("bash", ("nsys ", "ncu ", "nvidia-smi", "pip install", "pip3 install", "conda install", "export ", "#!/bin/bash", "#!/usr/bin/env bash", "#!/bin/sh", "torchrun ")),
)


def _extract_code_raw(el: ET.Element) -> str:
    parts: list[str] = []
    if el.text:
        parts.append(el.text)
    children = list(el)
    for idx, child in enumerate(children):
        if child.tag == "br":
            parts.append("\n")
        elif child.tag in ("p", "div"):
            inner = _extract_code_raw(child)
            parts.append(inner)
            if idx + 1 < len(children) and not inner.endswith("\n"):
                parts.append("\n")
        else:
            parts.append(_extract_code_raw(child))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def extract_code_text(el: ET.Element) -> str:
    """Recursively extract plain code text from <pre>/<code> without Markdown formatting."""
    raw = _extract_code_raw(el).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in raw.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _code_fence(code_text: str) -> str:
    max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", code_text)), default=0)
    return "`" * (max_ticks + 1 if max_ticks >= 3 else 3)


def infer_code_lang(code_text: str) -> str:
    """Infer programming language for untagged or plaintext code blocks."""
    if not code_text.strip():
        return "text"
    for lang, tokens in _LANG_TOKEN_HINTS[:3]:
        if any(tok in code_text for tok in tokens):
            return lang
    if (
        ("def " in code_text and "self" in code_text)
        or re.search(r"^\s*(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(", code_text, re.MULTILINE)
        or re.search(r"^\s*class\s+[A-Za-z_]\w*(?:\([^)]*\))?\s*:\s*$", code_text, re.MULTILINE)
    ):
        return "python"
    for lang, tokens in _LANG_TOKEN_HINTS[3:]:
        if any(tok in code_text for tok in tokens):
            return lang
    return "text"


def normalize_code_lang(raw_lang: str, code_text: str) -> str:
    """Normalize Feishu code language identifier or infer from code text (fallback 'text')."""
    cleaned = (raw_lang or "").strip().lower()
    if cleaned in _PLAINTEXT_LANGS:
        return infer_code_lang(code_text)
    if cleaned in _LANG_ALIASES:
        return _LANG_ALIASES[cleaned]
    sanitized = re.sub(r"[^a-z0-9_+-]+", "", cleaned)
    if not sanitized or sanitized in _PLAINTEXT_LANGS:
        return infer_code_lang(code_text)
    return _LANG_ALIASES.get(sanitized, sanitized)


def extract_element_raw_lang(el: ET.Element) -> str:
    """Extract raw language attribute or class hint from a code element tree."""
    raw_lang = el.attrib.get("lang") or el.attrib.get("language") or ""
    if raw_lang:
        return raw_lang
    for sub in el.iter():
        if sub is el or sub.tag not in ("code", "pre", "code-block"):
            continue
        cand = sub.attrib.get("lang") or sub.attrib.get("language") or ""
        if cand:
            return cand
        cls = sub.attrib.get("class") or ""
        m = re.search(r"(?:language|lang)-([A-Za-z0-9_+#.-]+)", cls)
        if m:
            return m.group(1)
    return ""


def format_fenced_code(code_txt: str, *, raw_lang: str = "", caption: str = "") -> str:
    lang = normalize_code_lang(raw_lang, code_txt)
    fence = _code_fence(code_txt)
    fenced = f"{fence}{lang}\n{code_txt}\n{fence}" if code_txt else f"{fence}{lang}\n{fence}"
    cap = caption.strip()
    return f"**{cap}**\n{fenced}" if cap else fenced


def format_code_block_element(el: ET.Element) -> str:
    return format_fenced_code(
        extract_code_text(el),
        raw_lang=extract_element_raw_lang(el),
        caption=el.attrib.get("caption") or "",
    )


def format_table_code_block(code_txt: str, *, raw_lang: str = "", caption: str = "") -> str:
    """Format a multi-line or block code snippet as single-line HTML <pre><code> inside GFM tables."""
    norm_code = code_txt.replace("\r\n", "\n").replace("\r", "\n")
    lang = normalize_code_lang(raw_lang, norm_code)
    escaped = (
        norm_code.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("|", "&#124;")
        .replace("$", "&#36;")
        .replace("\\", "&#92;")
        .replace("*", "&#42;")
        .replace("`", "&#96;")
        .replace("~", "&#126;")
        .replace("](", "]&#40;")
    )
    escaped = re.sub(r"(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])", "&#95;", escaped)
    block_html = f'<pre><code class="language-{lang}">{escaped.replace(chr(10), "<br>")}</code></pre>'
    cap = caption.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()
    if cap:
        escaped_cap = re.sub(
            r"(?<!\\)\|", r"\\|", cap.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        return f"**{escaped_cap}**<br>{block_html}"
    return block_html


def format_table_code_block_element(el: ET.Element) -> str:
    return format_table_code_block(
        extract_code_text(el),
        raw_lang=extract_element_raw_lang(el),
        caption=el.attrib.get("caption") or "",
    )


def _has_only_code_content(el: ET.Element, *, inside_code: bool = False) -> tuple[bool, bool]:
    is_code_here = inside_code or el.tag == "code"
    saw_code = el.tag == "code"
    if not is_code_here and (el.text or "").strip():
        return False, saw_code
    for child in el:
        if not is_code_here and child.tag not in _INLINE_CODE_WRAPPER_TAGS:
            return False, saw_code
        child_ok, child_saw_code = _has_only_code_content(child, inside_code=is_code_here)
        saw_code = saw_code or child_saw_code
        if not child_ok or (not is_code_here and (child.tail or "").strip()):
            return False, saw_code
    return True, saw_code


def try_format_multiline_code_paragraph(p_el: ET.Element) -> str | None:
    """If <p> has only <code>/<br>/wrapper tags spanning multiple lines, format as fenced block."""
    ok, saw_code = _has_only_code_content(p_el, inside_code=False)
    if not (ok and saw_code):
        return None
    code_txt = extract_code_text(p_el)
    if "\n" not in code_txt:
        return None
    return format_fenced_code(code_txt, raw_lang=extract_element_raw_lang(p_el))


def try_format_multiline_code_in_table(el: ET.Element) -> str | None:
    """If an element inside a table cell contains only multi-line code, format as <pre><code>."""
    ok, saw_code = _has_only_code_content(el, inside_code=False)
    if not (ok and saw_code):
        return None
    code_txt = extract_code_text(el)
    if "\n" not in code_txt:
        return None
    return format_table_code_block(
        code_txt, raw_lang=extract_element_raw_lang(el), caption=el.attrib.get("caption") or ""
    )


def format_inline_code_span(code_txt: str) -> str:
    """Format an inline code span, upgrading backtick delimiters when needed."""
    if not code_txt:
        return ""
    if "`" not in code_txt:
        return f"`{code_txt}`"
    max_ticks = max(len(m.group(0)) for m in re.finditer(r"`+", code_txt))
    ticks = "`" * max(2, max_ticks + 1)
    if code_txt.startswith(("`", " ")) or code_txt.endswith(("`", " ")):
        return f"{ticks} {code_txt} {ticks}"
    return f"{ticks}{code_txt}{ticks}"
