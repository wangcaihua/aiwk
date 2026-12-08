#!/usr/bin/env python3
"""Deterministic Feishu / Lark document fetcher, media localizer, and Markdown converter.

Replaces multi-turn Agent XML parsing and N separate `aiwiki media put` CLI calls
with a single fast, concurrent, runtime-agnostic command.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any


_TOKEN_URL_RE = re.compile(r"/(?:docx|wiki)/([A-Za-z0-9]+)")


def extract_doc_token(doc_or_url: str) -> str:
    raw = doc_or_url.strip()
    m = _TOKEN_URL_RE.search(raw)
    if m:
        return m.group(1)
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme in ("http", "https") and parsed.path:
        seg = parsed.path.rstrip("/").rsplit("/", 1)[-1]
        if seg:
            return seg
    return raw


def _make_slug(text: str, default: str = "doc") -> str:
    cleaned = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "-", text.strip().lower()).strip("-")
    return cleaned or default


def _sanitize_segment(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-.")
    return cleaned or "asset"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _lark_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("LARK_CLI_NO_PROXY", "1")
    env.setdefault("LARKSUITE_CLI_NO_UPDATE_NOTIFIER", "1")
    env.setdefault("LARKSUITE_CLI_NO_SKILLS_NOTIFIER", "1")
    return env


def _run_lark_json(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
    lark_bin = os.environ.get("AIWIKI_LARK_CLI", "lark-cli").strip() or "lark-cli"
    proc = subprocess.run(
        [lark_bin, *args],
        capture_output=True,
        text=True,
        env=_lark_env(),
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"lark-cli failed (exit {proc.returncode}): {msg}")
    stdout = (proc.stdout or "").strip()
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start == -1 or end <= start:
        raise RuntimeError(f"lark-cli returned non-JSON output: {stdout[:300]}")
    data = json.loads(stdout[start : end + 1])
    if data.get("ok") is False:
        raise RuntimeError(f"lark-cli error: {data.get('error') or data}")
    return data


def _archive_file_dedup(src_file: Path, bucket_dir: Path, bucket: str) -> str:
    bucket_dir.mkdir(parents=True, exist_ok=True)
    data = src_file.read_bytes()
    digest = _sha256_bytes(data)
    for existing in sorted(bucket_dir.iterdir()):
        if existing.is_file() and _sha256_bytes(existing.read_bytes()) == digest:
            return f"../attachments/{bucket}/{existing.name}"
    stem = _sanitize_segment(src_file.stem or "asset")
    ext = src_file.suffix.lower() or ".png"
    dest_name = f"{stem}-{digest[:8]}{ext}"
    dest = bucket_dir / dest_name
    dest.write_bytes(data)
    return f"../attachments/{bucket}/{dest_name}"


def trim_whiteboard_whitespace(
    img_path: Path,
    *,
    padding: int = 24,
    bg_tolerance: int = 6,
) -> dict[str, Any]:
    """Deterministically and idempotently crop excessive blank canvas margins on whiteboard images."""
    try:
        from PIL import Image, ImageChops, ImageOps
    except ImportError:
        print(
            "Warning: Pillow (PIL) is not installed; skipping whiteboard whitespace trim.",
            file=sys.stderr,
        )
        return {"trimmed": False}

    img_path = Path(img_path)
    try:
        with Image.open(img_path) as im:
            im.load()
            orig_format = (im.format or "").upper()
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")
            else:
                rgb = im.convert("RGB")
    except (OSError, ValueError) as exc:
        print(
            f"Warning: unable to read image for whiteboard trim ({img_path}): {exc}",
            file=sys.stderr,
        )
        return {"trimmed": False}

    w, h = rgb.size
    if w <= 0 or h <= 0:
        return {"trimmed": False, "old_size": [w, h], "new_size": [w, h]}

    corners: list[tuple[int, int, int]] = [
        rgb.getpixel((0, 0)),
        rgb.getpixel((w - 1, 0)),
        rgb.getpixel((0, h - 1)),
        rgb.getpixel((w - 1, h - 1)),
    ]
    bg_color: tuple[int, int, int] = (255, 255, 255)
    best_cluster: list[tuple[int, int, int]] = []
    for c in corners:
        cluster = [
            other
            for other in corners
            if max(abs(c[0] - other[0]), abs(c[1] - other[1]), abs(c[2] - other[2])) <= bg_tolerance
        ]
        if len(cluster) > len(best_cluster):
            best_cluster = cluster

    if len(best_cluster) >= 3:
        counts: dict[tuple[int, int, int], int] = {}
        for px in best_cluster:
            counts[px] = counts.get(px, 0) + 1
        top_color, top_count = max(counts.items(), key=lambda kv: kv[1])
        if top_count >= 2:
            bg_color = top_color
        else:
            def _median_ch(ch: int) -> int:
                vals = sorted(px[ch] for px in best_cluster)
                mid = len(vals) // 2
                return vals[mid] if len(vals) % 2 == 1 else (vals[mid - 1] + vals[mid] + 1) // 2

            bg_color = (_median_ch(0), _median_ch(1), _median_ch(2))

    bg_img = Image.new("RGB", rgb.size, bg_color)
    r, g, b = ImageChops.difference(rgb, bg_img).split()
    max_diff = ImageChops.lighter(ImageChops.lighter(r, g), b)
    mask = max_diff.point(lambda v: 255 if v > bg_tolerance else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return {"trimmed": False, "old_size": [w, h], "new_size": [w, h]}

    padded = ImageOps.expand(rgb.crop(bbox), border=padding, fill=bg_color)
    should_save = (
        padded.width * padded.height < int(w * h * 0.92)
        or (w - padded.width > 16)
        or (h - padded.height > 16)
    )
    if not should_save:
        return {"trimmed": False, "old_size": [w, h], "new_size": [w, h]}

    ext = img_path.suffix.lower()
    if ext in (".jpg", ".jpeg") or (not ext and orig_format == "JPEG"):
        padded.save(img_path, format="JPEG", quality=92, optimize=True)
    elif ext == ".png" or (not ext and orig_format == "PNG"):
        padded.save(img_path, format="PNG", optimize=True)
    elif ext == ".webp" or (not ext and orig_format == "WEBP"):
        padded.save(img_path, format="WEBP", quality=92)
    else:
        padded.save(img_path)

    return {
        "trimmed": True,
        "old_size": [w, h],
        "new_size": [padded.width, padded.height],
        "bbox": list(bbox),
        "bg_color": list(bg_color),
    }


def _download_media_item(
    token: str,
    media_type: str,
    idx: int,
    tmp_dir: Path,
    bucket_dir: Path,
    bucket: str,
) -> tuple[str, str]:
    if token and bucket_dir.is_dir():
        tok_prefix = token[:8]
        cached = sorted(p for p in bucket_dir.glob(f"*-{tok_prefix}-*") if p.is_file())
        if not cached:
            sanitized_prefix = _sanitize_segment(tok_prefix)
            if sanitized_prefix != tok_prefix:
                cached = sorted(p for p in bucket_dir.glob(f"*-{sanitized_prefix}-*") if p.is_file())
        if cached:
            return token, f"../attachments/{bucket}/{cached[0].name}"

    out_prefix = tmp_dir / f"{media_type}-{idx}-{token[:8]}"
    args = ["docs", "+media-download", "--as", "user", "--token", token, "--output", str(out_prefix)]
    if media_type == "whiteboard":
        args.extend(["--type", "whiteboard"])
    res = _run_lark_json(args, timeout=60.0)
    saved_raw = (res.get("data") or {}).get("saved_path")
    if saved_raw and Path(saved_raw).is_file():
        saved = Path(saved_raw)
    else:
        candidates = sorted(tmp_dir.glob(f"{out_prefix.name}*"))
        if not candidates:
            raise RuntimeError(f"Downloaded file not found for token {token}")
        saved = candidates[0]
    if media_type == "whiteboard":
        trim_whiteboard_whitespace(saved)
    rel_path = _archive_file_dedup(saved, bucket_dir, bucket)
    return token, rel_path


_PLAINTEXT_LANGS = frozenset(
    {
        "",
        "plaintext",
        "plain_text",
        "plain-text",
        "plain text",
        "text",
        "txt",
        "none",
        "auto",
    }
)

_LANG_ALIASES: dict[str, str] = {
    "c++": "cpp",
    "cpp": "cpp",
    "cxx": "cpp",
    "cc": "cpp",
    "hpp": "cpp",
    "h++": "cpp",
    "c": "c",
    "c#": "csharp",
    "csharp": "csharp",
    "cs": "csharp",
    "f#": "fsharp",
    "fsharp": "fsharp",
    "objective-c": "objc",
    "objective_c": "objc",
    "objectivec": "objc",
    "obj-c": "objc",
    "objc": "objc",
    "shell": "bash",
    "sh": "bash",
    "bash": "bash",
    "zsh": "bash",
    "console": "bash",
    "shellscript": "bash",
    "shell_script": "bash",
    "python": "python",
    "python3": "python",
    "py": "python",
    "cuda": "cuda",
    "cu": "cuda",
    "cuh": "cuda",
    "ptx": "ptx",
    "dockerfile": "dockerfile",
    "docker": "dockerfile",
    "makefile": "makefile",
    "make": "makefile",
    "cmake": "cmake",
    "javascript": "javascript",
    "js": "javascript",
    "mjs": "javascript",
    "cjs": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "jsx": "jsx",
    "tsx": "tsx",
    "golang": "go",
    "go": "go",
    "rust": "rust",
    "rs": "rust",
    "java": "java",
    "kotlin": "kotlin",
    "kt": "kotlin",
    "swift": "swift",
    "ruby": "ruby",
    "rb": "ruby",
    "php": "php",
    "perl": "perl",
    "lua": "lua",
    "r": "r",
    "julia": "julia",
    "scala": "scala",
    "sql": "sql",
    "json": "json",
    "yaml": "yaml",
    "yml": "yaml",
    "toml": "toml",
    "ini": "ini",
    "xml": "xml",
    "html": "html",
    "css": "css",
    "scss": "scss",
    "markdown": "markdown",
    "md": "markdown",
    "latex": "latex",
    "tex": "latex",
    "protobuf": "protobuf",
    "proto": "protobuf",
    "graphql": "graphql",
    "diff": "diff",
    "powershell": "powershell",
    "ps1": "powershell",
    "pwsh": "powershell",
    "assembly": "asm",
    "asm": "asm",
    "nasm": "asm",
    "sass": "sass",
    "glsl": "glsl",
    "hlsl": "hlsl",
    "matlab": "matlab",
    "fortran": "fortran",
    "visualbasic": "vb",
    "visual_basic": "vb",
    "vb": "vb",
    "vbscript": "vbscript",
}

_INLINE_CODE_WRAPPER_TAGS = frozenset(
    {"code", "br", "b", "strong", "i", "em", "u", "s", "del", "mark", "span", "font"}
)

_BLOCK_ELEMENT_TAGS = frozenset(
    {
        "p",
        "pre",
        "code-block",
        "callout",
        "blockquote",
        "ul",
        "ol",
        "table",
        "grid",
        "img",
        "whiteboard",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "divider",
    }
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


def _extract_code_text(el: ET.Element) -> str:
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


def _infer_code_lang(code_text: str) -> str:
    if not code_text.strip():
        return "text"
    # 1. PTX assembly
    if any(
        tok in code_text
        for tok in (
            ".version",
            ".target",
            "ld.global",
            "st.global",
            "ld.shared",
            "st.shared",
            "mma.sync",
            "cp.async",
            "bar.sync",
        )
    ):
        return "ptx"
    # 2. CUDA kernel / device code
    if any(tok in code_text for tok in ("<<<", "__global__", "__device__", "__shared__", "__launch_bounds__")):
        return "cuda"
    # 3. Python / PyTorch / Triton
    if (
        any(
            tok in code_text
            for tok in (
                "@triton.jit",
                "@triton.autotune",
                "import triton",
                "from triton",
                "import torch",
                "from torch",
                "tl.program_id",
                "tl.load",
                "tl.store",
            )
        )
        or ("def " in code_text and "self" in code_text)
        or re.search(r"^\s*(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(", code_text, re.MULTILINE)
        or re.search(r"^\s*class\s+[A-Za-z_]\w*(?:\([^)]*\))?\s*:\s*$", code_text, re.MULTILINE)
    ):
        return "python"
    # 4. C / C++ / CUDA host runtime / LibTorch
    if any(
        tok in code_text
        for tok in (
            "cudaMalloc",
            "cudaHostAlloc",
            "cudaFree",
            "cudaMemcpy",
            "cudaStream",
            "torch::",
            "std::",
            "#include",
            "void*",
            "void *",
            "nullptr",
            "reinterpret_cast",
            "static_cast",
        )
    ):
        return "cpp"
    # 5. Bash / GPU profiling & CLI commands
    if any(
        tok in code_text
        for tok in (
            "nsys ",
            "ncu ",
            "nvidia-smi",
            "pip install",
            "pip3 install",
            "conda install",
            "export ",
            "#!/bin/bash",
            "#!/usr/bin/env bash",
            "#!/bin/sh",
            "torchrun ",
        )
    ):
        return "bash"
    return "text"


def _normalize_code_lang(raw_lang: str, code_text: str) -> str:
    """Normalize Feishu code language identifier or infer from code text (fallback 'text')."""
    cleaned = (raw_lang or "").strip().lower()
    if cleaned in _PLAINTEXT_LANGS:
        return _infer_code_lang(code_text)
    if cleaned in _LANG_ALIASES:
        return _LANG_ALIASES[cleaned]
    sanitized = re.sub(r"[^a-z0-9_+-]+", "", cleaned)
    if not sanitized or sanitized in _PLAINTEXT_LANGS:
        return _infer_code_lang(code_text)
    return _LANG_ALIASES.get(sanitized, sanitized)


def _extract_element_raw_lang(el: ET.Element) -> str:
    raw_lang = el.attrib.get("lang") or el.attrib.get("language") or ""
    if raw_lang:
        return raw_lang
    for sub in el.iter():
        if sub is el:
            continue
        if sub.tag in ("code", "pre", "code-block"):
            cand = sub.attrib.get("lang") or sub.attrib.get("language") or ""
            if cand:
                return cand
            cls = sub.attrib.get("class") or ""
            m = re.search(r"(?:language|lang)-([A-Za-z0-9_+#.-]+)", cls)
            if m:
                return m.group(1)
    return ""


def _format_fenced_code(code_txt: str, *, raw_lang: str = "", caption: str = "") -> str:
    lang = _normalize_code_lang(raw_lang, code_txt)
    fence = _code_fence(code_txt)
    fenced = f"{fence}{lang}\n{code_txt}\n{fence}" if code_txt else f"{fence}{lang}\n{fence}"
    cap = caption.strip()
    if cap:
        return f"**{cap}**\n{fenced}"
    return fenced


def _format_code_block_element(el: ET.Element) -> str:
    raw_lang = _extract_element_raw_lang(el)
    caption = el.attrib.get("caption") or ""
    code_txt = _extract_code_text(el)
    return _format_fenced_code(code_txt, raw_lang=raw_lang, caption=caption)


def _has_only_code_content(el: ET.Element, *, inside_code: bool = False) -> tuple[bool, bool]:
    """Return (is_valid_pure_code_tree, saw_code_tag)."""
    is_code_here = inside_code or el.tag == "code"
    saw_code = el.tag == "code"

    if not is_code_here and (el.text or "").strip():
        return False, saw_code

    for child in el:
        if not is_code_here and child.tag not in _INLINE_CODE_WRAPPER_TAGS:
            return False, saw_code
        child_ok, child_saw_code = _has_only_code_content(child, inside_code=is_code_here)
        saw_code = saw_code or child_saw_code
        if not child_ok:
            return False, saw_code
        if not is_code_here and (child.tail or "").strip():
            return False, saw_code

    return True, saw_code


def _try_format_multiline_code_paragraph(p_el: ET.Element) -> str | None:
    """If <p> has no plain text outside <code>/<br>/<b>/<span> and spans multiple lines, format as fenced block."""
    ok, saw_code = _has_only_code_content(p_el, inside_code=False)
    if not (ok and saw_code):
        return None
    code_txt = _extract_code_text(p_el)
    if "\n" not in code_txt:
        return None
    raw_lang = _extract_element_raw_lang(p_el)
    return _format_fenced_code(code_txt, raw_lang=raw_lang)


def _format_inline_code_span(code_txt: str) -> str:
    if not code_txt:
        return ""
    if "`" not in code_txt:
        return f"`{code_txt}`"
    max_ticks = max(len(m.group(0)) for m in re.finditer(r"`+", code_txt))
    ticks = "`" * max(2, max_ticks + 1)
    if code_txt.startswith(("`", " ")) or code_txt.endswith(("`", " ")):
        return f"{ticks} {code_txt} {ticks}"
    return f"{ticks}{code_txt}{ticks}"


def _render_inline_child(child: ET.Element, img_map: dict[str, str], *, in_table: bool = False) -> str:
    tag = child.tag
    if tag == "code":
        code_txt = _extract_code_text(child)
        if not code_txt:
            return ""
        if "\n" in code_txt:
            if in_table:
                return "<br>".join(_format_inline_code_span(ln) for ln in code_txt.splitlines() if ln.strip())
            fenced = _format_fenced_code(code_txt, raw_lang=_extract_element_raw_lang(child))
            return f"\n\n{fenced}\n\n"
        return _format_inline_code_span(code_txt)
    if tag == "pre" or tag == "code-block":
        if in_table:
            code_txt = _extract_code_text(child)
            return "<br>".join(_format_inline_code_span(ln) for ln in code_txt.splitlines() if ln.strip())
        return f"\n\n{_format_code_block_element(child)}\n\n"

    inner = _render_inline(child, img_map, in_table=in_table)
    if tag in ("b", "strong"):
        if not inner:
            return ""
        if not inner.strip():
            return inner
        return f"**{inner}**"
    if tag in ("i", "em"):
        if not inner:
            return ""
        if not inner.strip():
            return inner
        return f"*{inner}*"
    if tag == "latex":
        return f"${inner.strip()}$"
    if tag == "a":
        href = child.attrib.get("href", "")
        return f"[{inner}]({href})"
    if tag == "img":
        tok = child.attrib.get("src") or child.attrib.get("token") or ""
        alt = (child.attrib.get("alt") or "image").replace("\n", " ").strip()[:60]
        rel = img_map.get(tok, tok)
        return f"![{alt}]({rel})"
    if tag == "whiteboard":
        tok = child.attrib.get("token") or child.attrib.get("src") or ""
        rel = img_map.get(tok, tok)
        return f"![白板]({rel})"
    if tag == "br":
        return "  \n"
    return inner


def _render_inline(el: ET.Element, img_map: dict[str, str], *, in_table: bool = False) -> str:
    parts: list[str] = []
    if el.text:
        parts.append(el.text)
    for child in el:
        parts.append(_render_inline_child(child, img_map, in_table=in_table))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def _prefix_blockquote_lines(blocks: list[str], *, header: str | None = None) -> str:
    q_lines: list[str] = []
    if header:
        q_lines.append(header)
    for block in blocks:
        for ln in block.splitlines():
            q_lines.append(f"> {ln}" if ln else ">")
    return "\n".join(q_lines)


def _is_block_child_in_list(child: ET.Element) -> bool:
    if child.tag in _BLOCK_ELEMENT_TAGS:
        return True
    if child.tag == "code":
        if child.attrib.get("lang") or child.attrib.get("language"):
            return True
        if "\n" in _extract_code_text(child):
            return True
    return False


def _render_list_element(list_el: ET.Element, img_map: dict[str, str]) -> list[str]:
    is_ordered = list_el.tag == "ol"
    rendered_items: list[str] = []
    for idx, li in enumerate(list_el, start=1):
        prefix = f"{idx}." if is_ordered else "-"
        cont_indent = " " * (len(prefix) + 1)

        pure_code = _try_format_multiline_code_paragraph(li)
        if pure_code is not None:
            li_blocks = [pure_code]
        elif any(_is_block_child_in_list(ch) for ch in li):
            li_blocks = []
            inline_buf: list[str] = []
            if li.text:
                inline_buf.append(li.text)
            for ch in li:
                if _is_block_child_in_list(ch):
                    flushed = "".join(inline_buf).strip()
                    inline_buf.clear()
                    if flushed:
                        li_blocks.append(flushed)
                    li_blocks.extend(_render_single_block_element(ch, img_map))
                else:
                    inline_buf.append(_render_inline_child(ch, img_map))
                if ch.tail:
                    inline_buf.append(ch.tail)
            flushed = "".join(inline_buf).strip()
            if flushed:
                li_blocks.append(flushed)
        else:
            txt = _render_inline(li, img_map).strip()
            li_blocks = [txt] if txt else []

        if not li_blocks:
            continue

        item_lines: list[str] = []
        for blk in li_blocks:
            item_lines.extend(blk.splitlines())
        if not item_lines:
            continue

        first_line = f"{prefix} {item_lines[0]}" if item_lines[0] else prefix
        formatted_lines = [first_line]
        for ln in item_lines[1:]:
            formatted_lines.append(f"{cont_indent}{ln}" if ln else "")
        rendered_items.append("\n".join(formatted_lines))
    return rendered_items


def _render_paragraph_element(p_el: ET.Element, img_map: dict[str, str]) -> str:
    sub = list(p_el)
    if (
        len(sub) == 1
        and sub[0].tag == "latex"
        and not (p_el.text or "").strip()
        and not (sub[0].tail or "").strip()
    ):
        expr = (sub[0].text or "").strip()
        return f"$$\n{expr}\n$$"

    multiline_code = _try_format_multiline_code_paragraph(p_el)
    if multiline_code is not None:
        return multiline_code

    return _render_inline(p_el, img_map).strip()


def _render_single_block_element(child: ET.Element, img_map: dict[str, str]) -> list[str]:
    tag = child.tag
    if tag == "p":
        rendered = _render_paragraph_element(child, img_map)
        return [rendered] if rendered else []
    if tag in ("pre", "code-block", "code"):
        return [_format_code_block_element(child)]
    if tag == "callout":
        emoji = child.attrib.get("emoji", "💡")
        sub_blocks = _render_block_children(child, img_map)
        if not sub_blocks:
            txt = _render_inline(child, img_map).strip()
            if txt:
                sub_blocks = [txt]
        if sub_blocks:
            return [_prefix_blockquote_lines(sub_blocks, header=f"> [!NOTE] {emoji}")]
        return []
    if tag == "blockquote":
        has_block_children = any(_is_block_child_in_list(ch) for ch in child)
        if has_block_children:
            sub_blocks = _render_block_children(child, img_map)
        else:
            txt = _render_inline(child, img_map).strip()
            sub_blocks = [txt] if txt else []
        if sub_blocks:
            return [_prefix_blockquote_lines(sub_blocks)]
        return []
    if tag == "img":
        tok = child.attrib.get("src") or child.attrib.get("token") or ""
        alt = (child.attrib.get("alt") or "image").replace("\n", " ").strip()[:60]
        rel = img_map.get(tok, tok)
        return [f"![{alt}]({rel})"]
    if tag == "whiteboard":
        tok = child.attrib.get("token") or child.attrib.get("src") or ""
        rel = img_map.get(tok, tok)
        return [f"![白板]({rel})"]
    if tag in ("ul", "ol"):
        items = _render_list_element(child, img_map)
        return ["\n".join(items)] if items else []
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        level = min(6, int(tag[1]) + 1)
        heading_txt = _render_inline(child, img_map).strip()
        return [f"{'#' * level} {heading_txt}"] if heading_txt else []
    if tag in ("hr", "divider"):
        return ["---"]
    if tag == "grid":
        cols = [c for c in child if c.tag == "column"]
        out_grid: list[str] = []
        for col in cols:
            out_grid.extend(_render_block_children(col, img_map))
        return out_grid
    txt = _render_inline(child, img_map).strip()
    return [txt] if txt else []


def _render_block_children(container: ET.Element, img_map: dict[str, str]) -> list[str]:
    out: list[str] = []
    for child in container:
        out.extend(_render_single_block_element(child, img_map))
    return out


def convert_feishu_xml_to_markdown(
    xml_content: str,
    *,
    doc_token: str,
    source_url: str,
    img_map: dict[str, str],
    fallback_title: str = "Feishu Document",
) -> tuple[str, str]:
    """Convert Feishu XML document content into markdown-spec.md compliant Markdown."""
    root = ET.fromstring(f"<doc>{xml_content}</doc>")

    title_txt = fallback_title
    body_lines: list[str] = []

    for child in root:
        tag = child.tag
        if tag == "title":
            extracted = _render_inline(child, img_map).strip()
            if extracted:
                title_txt = extracted
            body_lines.append(f"# {title_txt}\n")
        elif tag == "h1":
            body_lines.append(f"\n## {_render_inline(child, img_map).strip()}\n")
        elif tag == "h2":
            body_lines.append(f"\n### {_render_inline(child, img_map).strip()}\n")
        elif tag == "h3":
            body_lines.append(f"\n#### {_render_inline(child, img_map).strip()}\n")
        elif tag == "h4":
            body_lines.append(f"\n##### {_render_inline(child, img_map).strip()}\n")
        elif tag in ("h5", "h6"):
            body_lines.append(f"\n###### {_render_inline(child, img_map).strip()}\n")
        elif tag == "callout":
            emoji = child.attrib.get("emoji", "💡")
            sub_blocks = _render_block_children(child, img_map)
            if not sub_blocks:
                txt = _render_inline(child, img_map).strip()
                if txt:
                    sub_blocks = [txt]
            if sub_blocks:
                body_lines.append(_prefix_blockquote_lines(sub_blocks, header=f"> [!NOTE] {emoji}") + "\n")
        elif tag == "blockquote":
            blocks = _render_single_block_element(child, img_map)
            if blocks:
                body_lines.append("\n".join(blocks) + "\n")
        elif tag == "grid":
            cols = [c for c in child if c.tag == "column"]
            if cols:
                col_cells: list[str] = []
                cap_cells: list[str] = []
                has_fenced_in_col = False
                for col in cols:
                    items = _render_block_children(col, img_map)
                    if any("```" in it for it in items):
                        has_fenced_in_col = True
                    img_item = next((it for it in items if it.startswith("![")), "")
                    cap_items = [it for it in items if it != img_item]
                    col_cells.append(img_item or " ")
                    cap_cells.append(" ".join(cap_items).replace("\n", "<br>"))
                if any(c.startswith("![") for c in col_cells) and not has_fenced_in_col:
                    body_lines.append("| " + " | ".join(col_cells) + " |")
                    body_lines.append("| " + " | ".join([":---:"] * len(col_cells)) + " |")
                    if any(c.strip() for c in cap_cells):
                        body_lines.append("| " + " | ".join(c or " " for c in cap_cells) + " |")
                    body_lines.append("")
                    continue
            for col in cols:
                for item in _render_block_children(col, img_map):
                    body_lines.append(f"{item}\n")
        elif tag == "img":
            tok = child.attrib.get("src") or child.attrib.get("token") or ""
            alt = (child.attrib.get("alt") or "image").replace("\n", " ").strip()[:60]
            rel = img_map.get(tok, tok)
            body_lines.append(f"\n![{alt}]({rel})\n")
        elif tag == "whiteboard":
            tok = child.attrib.get("token") or child.attrib.get("src") or ""
            rel = img_map.get(tok, tok)
            body_lines.append(f"\n![白板]({rel})\n")
        elif tag == "p":
            rendered_p = _render_paragraph_element(child, img_map)
            if rendered_p:
                if rendered_p.startswith("$$\n") and rendered_p.endswith("\n$$"):
                    body_lines.append(rendered_p)
                else:
                    body_lines.append(f"{rendered_p}\n")
        elif tag in ("ul", "ol"):
            items = _render_list_element(child, img_map)
            if items:
                body_lines.extend(items)
                body_lines.append("")
        elif tag == "table":
            rows: list[list[str]] = []
            for section in child:
                if section.tag in ("thead", "tbody"):
                    for tr in section:
                        cells: list[str] = []
                        for cell in tr:
                            cell_txt = " ".join(
                                _render_inline(p, img_map, in_table=True).strip() for p in cell
                            ).strip()
                            if not cell_txt:
                                cell_txt = _render_inline(cell, img_map, in_table=True).strip()
                            cell_txt = cell_txt.replace("\n", "<br>").replace("|", "\\|")
                            cells.append(cell_txt)
                        rows.append(cells)
            if rows:
                ncols = len(rows[0])
                body_lines.append("| " + " | ".join(rows[0]) + " |")
                body_lines.append("| " + " | ".join(["---"] * ncols) + " |")
                for r in rows[1:]:
                    r_pad = r + [""] * (ncols - len(r))
                    body_lines.append("| " + " | ".join(r_pad[:ncols]) + " |")
                body_lines.append("")
        elif tag in ("pre", "code-block", "code"):
            body_lines.append(f"{_format_code_block_element(child)}\n")
        elif tag in ("hr", "divider"):
            body_lines.append("\n---\n")
        else:
            txt = _render_inline(child, img_map).strip()
            if txt:
                body_lines.append(f"{txt}\n")

    if not body_lines or not body_lines[0].startswith("# "):
        body_lines.insert(0, f"# {title_txt}\n")

    fm_lines = [
        "---",
        f"title: {json.dumps(title_txt, ensure_ascii=False)}",
        "zone: sources",
        "kind: feishu",
        "aliases: []",
        "tags: []",
        f"source_url: {source_url}",
        f"feishu_doc_token: {doc_token}",
        "skill: aiwiki-import-feishu",
        "status: active",
        f"updated_at: {date.today().isoformat()}",
        "---",
        "",
    ]
    full_md = "\n".join(fm_lines) + "\n".join(body_lines).strip() + "\n"
    return title_txt, full_md


def import_feishu_doc(
    doc_or_url: str,
    *,
    vault_root: Path | None = None,
    slug: str | None = None,
    out_dir: Path | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    doc_token = extract_doc_token(doc_or_url)
    source_url = (
        doc_or_url.strip()
        if doc_or_url.strip().startswith(("http://", "https://"))
        else f"https://feishu.cn/docx/{doc_token}"
    )

    fetched = _run_lark_json(
        ["docs", "+fetch", "--as", "user", "--doc", doc_or_url, "--format", "json"],
        timeout=60.0,
    )
    doc_data = (fetched.get("data") or {}).get("document") or {}
    xml_content = str(doc_data.get("content") or "")
    doc_token = str(doc_data.get("document_id") or doc_token)
    bucket = f"feishu-{doc_token}"

    work_dir = (
        out_dir.expanduser().resolve()
        if out_dir is not None
        else (
            vault_root.expanduser().resolve() / ".aiwiki" / "tmp" / bucket
            if vault_root is not None
            else Path(tempfile.gettempdir()) / f"aiwiki-{bucket}"
        )
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    bucket_dir = (
        vault_root.expanduser().resolve() / "docs" / "attachments" / bucket
        if vault_root is not None
        else work_dir / "attachments" / bucket
    )

    root = ET.fromstring(f"<doc>{xml_content}</doc>")
    media_tasks: list[tuple[str, str]] = []
    seen_tokens: set[str] = set()
    for elem in root.iter():
        if elem.tag == "img":
            tok = elem.attrib.get("src") or elem.attrib.get("token") or ""
            if tok and tok not in seen_tokens:
                seen_tokens.add(tok)
                media_tasks.append((tok, "media"))
        elif elem.tag == "whiteboard":
            tok = elem.attrib.get("token") or elem.attrib.get("src") or ""
            if tok and tok not in seen_tokens:
                seen_tokens.add(tok)
                media_tasks.append((tok, "whiteboard"))

    img_map: dict[str, str] = {}
    if media_tasks:
        dl_parent = Path("/tmp") if Path("/tmp").is_dir() else work_dir
        with tempfile.TemporaryDirectory(prefix="aiwiki-feishu-dl-", dir=str(dl_parent)) as tmp:
            tmp_dir = Path(tmp)
            max_w = max(1, min(workers, len(media_tasks)))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                futures = [
                    pool.submit(_download_media_item, tok, mtype, idx, tmp_dir, bucket_dir, bucket)
                    for idx, (tok, mtype) in enumerate(media_tasks, start=1)
                ]
                for fut in futures:
                    tok, rel = fut.result()
                    img_map[tok] = rel

    title_txt, prepared_md = convert_feishu_xml_to_markdown(
        xml_content,
        doc_token=doc_token,
        source_url=source_url,
        img_map=img_map,
    )
    final_slug = slug or f"feishu-{_make_slug(title_txt, default=doc_token[:12].lower())}"
    prepared_path = work_dir / "prepared.md"
    prepared_path.write_text(prepared_md, encoding="utf-8")

    return {
        "title": title_txt,
        "slug": final_slug,
        "doc_token": doc_token,
        "source_url": source_url,
        "bucket": bucket,
        "downloaded_images": img_map,
        "prepared_md_path": str(prepared_path),
        "chars": len(prepared_md),
    }


_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\n]+)\)")
_SHA8_STEM_RE = re.compile(r"^(.*)-([0-9a-f]{8})$")


def _extract_md_link_path(raw_target: str) -> str:
    cleaned = raw_target.strip()
    if cleaned.startswith("<") and ">" in cleaned:
        cleaned = cleaned[1 : cleaned.index(">")].strip()
    else:
        cleaned = cleaned.split()[0] if cleaned else ""
    cleaned = cleaned.split("#", 1)[0].split("?", 1)[0].strip()
    return cleaned


def trim_vault_whiteboards(vault_root: Path, *, padding: int = 24) -> dict[str, Any]:
    """Discover and batch-trim all whiteboard images in an AIWiki Vault, updating SHA-8 filenames & Markdown links."""
    vault_path = Path(vault_root).expanduser().resolve()
    docs_dir = vault_path / "docs"
    attachments_dir = docs_dir / "attachments"

    if not attachments_dir.is_dir():
        return {
            "vault_root": str(vault_path),
            "discovered_count": 0,
            "trimmed_count": 0,
            "skipped_count": 0,
            "updated_markdown_files": [],
            "trimmed": [],
            "skipped": [],
        }

    md_files = sorted(
        p
        for p in docs_dir.rglob("*.md")
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(docs_dir).parts)
    )

    candidate_set: set[Path] = set()
    for p in attachments_dir.rglob("*"):
        if p.is_file() and p.name.lower().startswith("whiteboard-"):
            candidate_set.add(p.resolve())

    att_root_resolved = attachments_dir.resolve()
    for md_path in md_files:
        try:
            text = md_path.read_text(encoding="utf-8")
        except OSError:
            continue
        for match in _MD_IMAGE_RE.finditer(text):
            alt_text, raw_target = match.group(1), match.group(2)
            if "白板" not in alt_text and "whiteboard" not in alt_text.lower():
                continue
            link_path = _extract_md_link_path(raw_target)
            if not link_path or link_path.startswith(("http://", "https://", "data:")):
                continue
            decoded = urllib.parse.unquote(link_path)
            resolved = (md_path.parent / decoded).resolve()
            if resolved.is_file() and resolved.is_relative_to(att_root_resolved):
                candidate_set.add(resolved)

    candidates = sorted(candidate_set)
    trimmed_items: list[dict[str, Any]] = []
    skipped_items: list[dict[str, Any]] = []
    replacements: list[tuple[re.Pattern[str], str]] = []

    for img_path in candidates:
        old_rel_vault = img_path.relative_to(vault_path).as_posix()
        old_rel_att = img_path.relative_to(att_root_resolved).as_posix()
        res = trim_whiteboard_whitespace(img_path, padding=padding)
        if not res.get("trimmed"):
            skipped_items.append(
                {
                    "path": old_rel_vault,
                    "old_size": res.get("old_size"),
                    "new_size": res.get("new_size"),
                }
            )
            continue

        new_path = img_path
        stem_match = _SHA8_STEM_RE.match(img_path.stem)
        if stem_match:
            stem_base = stem_match.group(1)
            new_sha8 = _sha256_bytes(img_path.read_bytes())[:8]
            target_path = img_path.with_name(f"{stem_base}-{new_sha8}{img_path.suffix}")
            if target_path != img_path:
                img_path.replace(target_path)
                new_path = target_path

                new_rel_att = new_path.relative_to(att_root_resolved).as_posix()
                old_token = f"attachments/{old_rel_att}"
                new_token = f"attachments/{new_rel_att}"
                replacements.append(
                    (re.compile(re.escape(old_token) + r"(?![A-Za-z0-9._-])"), new_token)
                )
                quoted_old = f"attachments/{urllib.parse.quote(old_rel_att, safe='/')}"
                quoted_new = f"attachments/{urllib.parse.quote(new_rel_att, safe='/')}"
                if quoted_old != old_token:
                    replacements.append(
                        (re.compile(re.escape(quoted_old) + r"(?![A-Za-z0-9._%-])"), quoted_new)
                    )

        trimmed_items.append(
            {
                "old_path": old_rel_vault,
                "new_path": new_path.relative_to(vault_path).as_posix(),
                "renamed": new_path != img_path,
                "old_size": res.get("old_size"),
                "new_size": res.get("new_size"),
            }
        )

    updated_md_files: list[str] = []
    if replacements:
        for md_path in md_files:
            try:
                orig_text = md_path.read_text(encoding="utf-8")
            except OSError:
                continue
            updated_text = orig_text
            for pat, repl in replacements:
                updated_text = pat.sub(repl, updated_text)
            if updated_text != orig_text:
                md_path.write_text(updated_text, encoding="utf-8")
                updated_md_files.append(md_path.relative_to(vault_path).as_posix())

    return {
        "vault_root": str(vault_path),
        "discovered_count": len(candidates),
        "trimmed_count": len(trimmed_items),
        "skipped_count": len(skipped_items),
        "updated_markdown_files": updated_md_files,
        "trimmed": trimmed_items,
        "skipped": skipped_items,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch a Feishu doc, concurrently archive media, and emit compliant Markdown."
    )
    parser.add_argument("doc", nargs="?", default=None, help="Feishu doc URL or token")
    parser.add_argument("--vault", type=Path, default=None, help="Target AIWiki vault root")
    parser.add_argument("--slug", default=None, help="Target slug (defaults to feishu-<title-slug>)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output dir for prepared.md")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent media download workers")
    parser.add_argument(
        "--trim-whiteboards",
        action="store_true",
        help="Batch auto-crop excessive whitespace on all whiteboard images in --vault",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=24,
        help="Uniform margin in pixels around trimmed whiteboard diagrams (default: 24)",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    args = parser.parse_args(argv)

    if args.trim_whiteboards:
        if args.vault is None:
            parser.error("--vault is required when --trim-whiteboards is passed")
        res = trim_vault_whiteboards(args.vault, padding=args.padding)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(
                f"Trimmed {res['trimmed_count']}/{res['discovered_count']} whiteboard images "
                f"(updated {len(res['updated_markdown_files'])} markdown files)"
            )
        return 0

    if not args.doc:
        parser.error("the following arguments are required: doc (unless --trim-whiteboards is passed)")

    res = import_feishu_doc(
        args.doc,
        vault_root=args.vault,
        slug=args.slug,
        out_dir=args.out_dir,
        workers=args.workers,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"Prepared {res['prepared_md_path']} (slug={res['slug']}, images={len(res['downloaded_images'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
