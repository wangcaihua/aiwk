"""Zero-API local Markdown parser, L0 normalizer, and 4-category structural signature extractor."""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import yaml

VALID_ZONES = frozenset({"wiki", "notes", "sources"})
IGNORED_DIRS = frozenset({".obsidian", "attachments", "stylesheets", "exports", ".git"})
ATTACHMENT_EXTS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".svg",
        ".bmp",
        ".ico",
        ".pdf",
        ".mp4",
        ".mp3",
        ".wav",
        ".mov",
        ".zip",
        ".tar",
        ".gz",
    }
)
EXTERNAL_SCHEMES = ("http://", "https://", "mailto:", "tel:", "data:", "javascript:")

# ---------- Dataclasses ----------


@dataclass
class ParsedLink:
    raw_target: str
    link_type: str  # "md_link" | "wikilink" | "attachment"
    label: str = ""


@dataclass
class ParsedChunk:
    h2_title: str
    seq: int
    text: str
    norm_text: str
    norm_sha256: str
    struct_sig: str


@dataclass
class ParsedDoc:
    path: str
    zone: str
    title: str
    aliases: list[str]
    status: str
    frontmatter: dict[str, Any]
    body: str
    file_sha256: str
    chunks: list[ParsedChunk] = field(default_factory=list)
    links: list[ParsedLink] = field(default_factory=list)


# ---------- Path & Zone Helpers ----------


def normalize_rel_path(rel_path: str) -> str:
    """Normalize a vault-relative path to POSIX forward slashes without leading './'."""
    p = rel_path.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    p = p.lstrip("/")
    return posixpath.normpath(p) if p else ""


def infer_zone(rel_path: str, frontmatter: dict[str, Any] | None = None) -> str:
    """Infer document zone from path; root *.md defaults to 'wiki' for backward compatibility."""
    norm = normalize_rel_path(rel_path)
    if norm.startswith("wiki/"):
        return "wiki"
    if norm.startswith("notes/"):
        return "notes"
    if norm.startswith("sources/"):
        return "sources"
    if frontmatter:
        fm_zone = str(frontmatter.get("zone") or "").strip().lower()
        if fm_zone in VALID_ZONES:
            return fm_zone
    return "wiki"


def resolve_relative_path(src_path: str, raw_target: str) -> str | None:
    """Resolve a relative Markdown link target against src_path inside docs/."""
    target = unquote(raw_target.strip())
    if not target or target.startswith("#"):
        return None
    if target.lower().startswith(EXTERNAL_SCHEMES):
        return None
    # Drop fragment and query
    target = target.split("#", 1)[0].split("?", 1)[0].strip()
    if not target:
        return None
    src_dir = posixpath.dirname(normalize_rel_path(src_path))
    if target.startswith("/"):
        joined = target.lstrip("/")
    else:
        joined = posixpath.join(src_dir, target) if src_dir else target
    resolved = posixpath.normpath(joined)
    if resolved.startswith("..") or resolved == ".":
        return None
    return resolved


# ---------- L0 Normalization ----------

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_NORM_MD_LINK_RE = re.compile(r"(?<!\!)\[([^\[\]\n]+)\]\([^)\n]+\)")
_NORM_WIKILINK_ALIAS_RE = re.compile(r"(?<!\!)\[\[[^\[\]\n|]+\|([^\[\]\n]+)\]\]")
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


def _normalize_table_line(line: str) -> str:
    stripped = line.strip()
    if "|" not in stripped:
        return line
    # Only treat as table row if it starts/ends with '|' or has >= 2 pipes
    if not (stripped.startswith("|") or stripped.endswith("|") or stripped.count("|") >= 2):
        return line
    inner = stripped.strip("|")
    cells = [c.strip() for c in inner.split("|")]
    norm_cells = [
        "---" if _TABLE_SEP_CELL_RE.match(c) else re.sub(r"[ \t]+", " ", c)
        for c in cells
    ]
    return "| " + " | ".join(norm_cells) + " |"


def normalize_chunk_text(text: str) -> str:
    """L0 format normalization: strip comments, link targets, whitespace, blank lines, list bullets, table padding, CJK/ASCII punct."""
    cleaned = _HTML_COMMENT_RE.sub("", text)
    cleaned = _NORM_MD_LINK_RE.sub(r"[\1]", cleaned)
    cleaned = _NORM_WIKILINK_ALIAS_RE.sub(r"[\1]", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    out_lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue  # collapse all blank lines
        line = _LIST_BULLET_RE.sub(r"\1- ", line)
        line = _ORDERED_LIST_RE.sub(r"\1 ", line)
        line = _normalize_table_line(line)
        line = line.translate(_CJK_PUNCT_TRANS)
        line = re.sub(r"[ \t]+", " ", line).strip()
        line = _SPACE_AROUND_PUNCT_RE.sub(r"\1", line)
        if line:
            out_lines.append(line)

    return "\n".join(out_lines)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------- 4-Category Hard Semantic Triggers (struct_sig) ----------

_FENCED_CODE_RE = re.compile(r"(```[^\n]*\n.*?```|~~~[^\n]*\n.*?~~~)", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_DISPLAY_MATH_RE = re.compile(r"\$\$(.*?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)")
_COMPLEXITY_RE = re.compile(r"\b[OΘΩ]\([^)\n]{1,64}\)")
_VERSION_RE = re.compile(r"\b[vV]\d+(?:\.\d+)*\b")
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z_])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:%|[kKmMgGtT][bB]?|[xX×]|ms|ns|us|s)?\b"
    r"|\b[A-Za-z]{1,6}\d+(?:\.\d+)*[A-Za-z]?\b"
)
_COMP_OP_RE = re.compile(r">=|<=|!=|==|<=>|->|<-|=>|[↔→←≥≤≠≈><]")
_BLOCKQUOTE_PREFIX_RE = re.compile(r"^[ \t]*>+[ \t]?", re.MULTILINE)

_ZH_NEG_MOD_WORDS = (
    "不再",
    "并非",
    "不是",
    "不能",
    "不可",
    "不会",
    "不要",
    "不得",
    "禁止",
    "取消",
    "无需",
    "避免",
    "拒绝",
    "没有",
    "只能",
    "必须",
    "默认",
    "可选",
    "改为",
    "强制",
    "严禁",
    "不",
    "无",
    "未",
    "没",
    "仅",
)
_ZH_NEG_MOD_RE = re.compile(
    "|".join(re.escape(w) for w in _ZH_NEG_MOD_WORDS) + r"|非(?!常)"
)
_EN_NEG_MOD_RE = re.compile(
    r"\b(?:not|no|never|none|neither|nor|without|forbid|forbidden|disable|disabled|"
    r"deprecated|remove|removed|must|only|default|optional|required|instead)\b",
    re.IGNORECASE,
)


def _extract_entities_ordered(text: str, known_entities: set[str] | None) -> list[str]:
    if not known_entities:
        return []
    cleaned_entities = sorted(
        {e.strip() for e in known_entities if e and e.strip()},
        key=len,
        reverse=True,
    )
    if not cleaned_entities:
        return []

    parts: list[str] = []
    for ent in cleaned_entities:
        esc = re.escape(ent)
        # Apply word boundaries on ASCII edges to avoid matching inside unrelated words
        if re.match(r"^[A-Za-z0-9]", ent):
            esc = r"(?<![A-Za-z0-9_])" + esc
        if re.search(r"[A-Za-z0-9]$", ent):
            esc = esc + r"(?![A-Za-z0-9_])"
        parts.append(esc)

    pattern = re.compile("|".join(parts), re.IGNORECASE)
    return [m.group(0).lower() for m in pattern.finditer(text)]


def extract_struct_features(
    text: str, known_entities: set[str] | None = None
) -> dict[str, list[str]]:
    """Extract the 4 hard semantic trigger categories in order of appearance."""
    no_comments = _HTML_COMMENT_RE.sub("", text)

    # 1. Code blocks & inline code
    code_ops: list[str] = []
    for m in _FENCED_CODE_RE.finditer(no_comments):
        code_ops.append("FENCE:" + re.sub(r"\s+", " ", m.group(0).strip()))
    without_fences = _FENCED_CODE_RE.sub(" ", no_comments)
    for m in _INLINE_CODE_RE.finditer(without_fences):
        code_ops.append("CODE:" + m.group(1).strip())
    without_code = _INLINE_CODE_RE.sub(" ", without_fences)

    # Comparison / relation operators (ignore markdown blockquote '>' at line start)
    no_bq = _BLOCKQUOTE_PREFIX_RE.sub("", without_code)
    for m in _COMP_OP_RE.finditer(no_bq):
        code_ops.append("OP:" + m.group(0))

    # 2. Math / numbers / percentages / complexity / versions
    math_numbers: list[str] = []
    for m in _DISPLAY_MATH_RE.finditer(without_code):
        math_numbers.append("MATH:" + re.sub(r"\s+", "", m.group(1)))
    without_display_math = _DISPLAY_MATH_RE.sub(" ", without_code)
    for m in _INLINE_MATH_RE.finditer(without_display_math):
        math_numbers.append("MATH:" + re.sub(r"\s+", "", m.group(1)))
    without_math = _INLINE_MATH_RE.sub(" ", without_display_math)

    for m in _COMPLEXITY_RE.finditer(without_math):
        math_numbers.append("COMPLEXITY:" + re.sub(r"\s+", "", m.group(0)))
    for m in _VERSION_RE.finditer(without_math):
        math_numbers.append("VER:" + m.group(0).lower())
    for m in _NUMBER_RE.finditer(without_math):
        math_numbers.append("NUM:" + m.group(0).lower())

    # 3. Negation & modality words (in order)
    neg_matches: list[tuple[int, str]] = []
    for m in _ZH_NEG_MOD_RE.finditer(without_code):
        neg_matches.append((m.start(), m.group(0)))
    for m in _EN_NEG_MOD_RE.finditer(without_code):
        neg_matches.append((m.start(), m.group(0).lower()))
    neg_matches.sort(key=lambda x: x[0])
    negation_modality = [w for _, w in neg_matches]

    # 4. Vault known entities in appearance order
    entities = _extract_entities_ordered(no_comments, known_entities)

    return {
        "math_numbers": math_numbers,
        "code_ops": code_ops,
        "negation_modality": negation_modality,
        "entities": entities,
    }


def extract_struct_sig(text: str, known_entities: set[str] | None = None) -> str:
    """Return a deterministic canonical signature capturing all 4 hard semantic triggers."""
    features = extract_struct_features(text, known_entities=known_entities)
    return json.dumps(features, ensure_ascii=False, separators=(",", ":"))


# ---------- Frontmatter, Chunking & Link Extraction ----------

_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)|\A---[ \t]*\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_WIKILINK_RE = re.compile(r"(!)?\[\[([^\[\]\n]+)\]\]")
_MD_LINK_RE = re.compile(r"(!)?\[([^\[\]\n]*)\]\(([^)\n]+)\)")


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split leading YAML frontmatter from Markdown text.

    Returns `(frontmatter_dict, body)`. If no valid YAML mapping frontmatter is
    present, returns `({}, text)` without raising or stripping content.
    """
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    raw_yaml = m.group(1) or ""
    body = text[m.end() :]
    if not raw_yaml.strip():
        return {}, body
    try:
        parsed = yaml.safe_load(raw_yaml)
        if isinstance(parsed, dict):
            return parsed, body
    except yaml.YAMLError:
        pass
    return {}, text


def render_frontmatter(frontmatter: dict[str, Any]) -> str:
    """Render a frontmatter dict into a `---\\n...\\n---\\n` YAML block (empty string if empty)."""
    if not frontmatter:
        return ""
    dumped = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
    return f"---\n{dumped}\n---\n"


def replace_frontmatter(text: str, updates: dict[str, Any]) -> str:
    """Merge `updates` into existing frontmatter (or prepend new frontmatter), preserving exact body."""
    fm, body = split_frontmatter(text)
    merged = dict(fm)
    merged.update(updates)
    fm_block = render_frontmatter(merged)
    if not fm_block:
        return body
    if not fm and body and not body.startswith("\n"):
        return f"{fm_block}\n{body}"
    return f"{fm_block}{body}"


def _extract_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    return split_frontmatter(content)


def _parse_aliases(raw_aliases: Any) -> list[str]:
    if not raw_aliases:
        return []
    if isinstance(raw_aliases, str):
        return [a.strip() for a in raw_aliases.split(",") if a.strip()]
    if isinstance(raw_aliases, list):
        return [str(a).strip() for a in raw_aliases if str(a).strip()]
    return []


def _strip_code_for_links(body: str) -> str:
    no_fences = _FENCED_CODE_RE.sub("", body)
    return _INLINE_CODE_RE.sub("", no_fences)


def _is_attachment_target(target: str) -> bool:
    clean = target.split("#", 1)[0].split("?", 1)[0].strip().lower()
    if "attachments/" in clean:
        return True
    _, ext = posixpath.splitext(clean)
    return ext in ATTACHMENT_EXTS


def _extract_links(body: str) -> list[ParsedLink]:
    cleaned = _strip_code_for_links(body)
    seen: set[tuple[str, str]] = set()
    links: list[ParsedLink] = []

    # Wikilinks & Obsidian embeds: [[target|alias]] / ![[target]]
    for m in _WIKILINK_RE.finditer(cleaned):
        is_embed = bool(m.group(1))
        inner = m.group(2).strip()
        if not inner:
            continue
        target_part, _, label_part = inner.partition("|")
        target_part = target_part.split("#", 1)[0].strip()
        if not target_part:
            continue
        link_type = "attachment" if (is_embed or _is_attachment_target(target_part)) else "wikilink"
        key = (target_part, link_type)
        if key not in seen:
            seen.add(key)
            links.append(ParsedLink(raw_target=target_part, link_type=link_type, label=label_part.strip()))

    # Standard Markdown links & images: [label](target) / ![alt](target)
    for m in _MD_LINK_RE.finditer(cleaned):
        is_image = bool(m.group(1))
        label = m.group(2).strip()
        raw_dest = m.group(3).strip()
        # Strip optional title: (path "title")
        if raw_dest.startswith("<") and ">" in raw_dest:
            dest = raw_dest[1 : raw_dest.index(">")].strip()
        else:
            dest = raw_dest.split()[0].strip() if raw_dest else ""
        if not dest or dest.startswith("#") or dest.lower().startswith(EXTERNAL_SCHEMES):
            continue
        # Strip fragment
        dest_no_frag = dest.split("#", 1)[0].strip()
        if not dest_no_frag:
            continue
        link_type = "attachment" if (is_image or _is_attachment_target(dest_no_frag)) else "md_link"
        key = (dest_no_frag, link_type)
        if key not in seen:
            seen.add(key)
            links.append(ParsedLink(raw_target=dest_no_frag, link_type=link_type, label=label))

    return links


def _split_paragraphs_keeping_fences(lines: list[str]) -> list[str]:
    """Split section lines into paragraphs on blank lines without splitting fenced code blocks."""
    paragraphs: list[str] = []
    buf: list[str] = []
    in_fence = False
    fence_marker = ""

    for line in lines:
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_marker = stripped[:3]
            buf.append(line)
            continue
        if in_fence:
            buf.append(line)
            if stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            continue

        if not line.strip():
            if buf:
                para = "\n".join(buf).strip()
                if para:
                    paragraphs.append(para)
                buf = []
        else:
            buf.append(line)

    if buf:
        para = "\n".join(buf).strip()
        if para:
            paragraphs.append(para)
    return paragraphs


def _chunk_body(
    body: str,
    max_chars: int = 800,
    known_entities: set[str] | None = None,
) -> tuple[str | None, list[ParsedChunk]]:
    """Extract H1 title and split body by H2 headings, with paragraph splitting at max_chars."""
    lines = body.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    h1_title: str | None = None
    sections: list[tuple[str, list[str]]] = []
    current_h2 = "概述"
    buf: list[str] = []
    in_fence = False
    fence_marker = ""

    for line in lines:
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_marker = stripped[:3]
            buf.append(line)
            continue
        if in_fence:
            buf.append(line)
            if stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            continue

        if line.startswith("# ") and not line.startswith("## "):
            if h1_title is None:
                h1_title = line[2:].strip()
                continue
        if line.startswith("## ") and not line.startswith("### "):
            if any(l.strip() for l in buf):
                sections.append((current_h2, buf))
            current_h2 = line[3:].strip()
            buf = []
            continue
        buf.append(line)

    if any(l.strip() for l in buf):
        sections.append((current_h2, buf))

    def _split_oversized(para: str) -> list[str]:
        if len(para) <= max_chars:
            return [para]
        parts: list[str] = []
        cur_lines: list[str] = []
        cur_len = 0
        for ln in para.splitlines():
            if len(ln) > max_chars:
                if cur_lines:
                    parts.append("\n".join(cur_lines))
                    cur_lines = []
                    cur_len = 0
                for start in range(0, len(ln), max_chars):
                    parts.append(ln[start : start + max_chars])
                continue
            add = len(ln) + (1 if cur_lines else 0)
            if cur_lines and cur_len + add > max_chars:
                parts.append("\n".join(cur_lines))
                cur_lines = [ln]
                cur_len = len(ln)
            else:
                cur_lines.append(ln)
                cur_len += add
        if cur_lines:
            parts.append("\n".join(cur_lines))
        return parts

    chunks: list[ParsedChunk] = []
    seq = 0
    for heading, sec_lines in sections:
        raw_paragraphs = _split_paragraphs_keeping_fences(sec_lines)
        paragraphs: list[str] = []
        for p in raw_paragraphs:
            paragraphs.extend(_split_oversized(p))
        if not paragraphs:
            continue

        window: list[str] = []
        window_len = 0
        for para in paragraphs:
            add_len = len(para) + (2 if window else 0)
            if window and window_len + add_len > max_chars:
                chunk_text = "\n\n".join(window)
                norm = normalize_chunk_text(chunk_text)
                chunks.append(
                    ParsedChunk(
                        h2_title=heading,
                        seq=seq,
                        text=chunk_text,
                        norm_text=norm,
                        norm_sha256=sha256_text(norm),
                        struct_sig=extract_struct_sig(chunk_text, known_entities=known_entities),
                    )
                )
                seq += 1
                window = [para]
                window_len = len(para)
            else:
                window.append(para)
                window_len += add_len

        if window:
            chunk_text = "\n\n".join(window)
            norm = normalize_chunk_text(chunk_text)
            chunks.append(
                ParsedChunk(
                    h2_title=heading,
                    seq=seq,
                    text=chunk_text,
                    norm_text=norm,
                    norm_sha256=sha256_text(norm),
                    struct_sig=extract_struct_sig(chunk_text, known_entities=known_entities),
                )
            )
            seq += 1

    return h1_title, chunks


def parse_document(
    rel_path: str,
    content: str,
    max_chars: int = 800,
    known_entities: set[str] | None = None,
) -> ParsedDoc:
    """Parse a Markdown document into frontmatter, zone, title, aliases, H2 chunks, and links."""
    norm_path = normalize_rel_path(rel_path)
    frontmatter, body = split_frontmatter(content)
    zone = infer_zone(norm_path, frontmatter)
    h1_title, chunks = _chunk_body(body, max_chars=max_chars, known_entities=known_entities)
    title = h1_title or str(frontmatter.get("title") or "").strip() or Path(norm_path).stem
    aliases = _parse_aliases(frontmatter.get("aliases"))
    status = str(frontmatter.get("status") or "active").strip().lower() or "active"
    links = _extract_links(body)

    return ParsedDoc(
        path=norm_path,
        zone=zone,
        title=title,
        aliases=aliases,
        status=status,
        frontmatter=frontmatter,
        body=body,
        file_sha256=sha256_text(content),
        chunks=chunks,
        links=links,
    )
