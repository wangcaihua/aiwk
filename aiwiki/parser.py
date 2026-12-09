"""Code-fence-aware Markdown parser, frontmatter tools, L0 text normalizer, and section-tree extractor."""

from __future__ import annotations

import hashlib
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import yaml

IGNORED_DIRS = frozenset({".obsidian", "attachments", "stylesheets", ".git"})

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

MIN_H3_SUMMARY_CHARS = 250
MIN_DIRECT_SUMMARY_CHARS = 350


class AmbiguousSectionError(KeyError):
    """Raised when a short section name matches multiple sections in the same document."""

    def __init__(self, query: str, candidates: list[str]) -> None:
        self.query = query
        self.candidates = candidates
        super().__init__(
            f"Section {query!r} is ambiguous; specify one of: {candidates}"
        )


@dataclass
class ParsedLink:
    raw_target: str
    link_type: str  # "md_link" | "wikilink" | "attachment"
    label: str = ""


@dataclass
class HeadingNode:
    """A single ATX heading (H1..H6) outside fenced code blocks, with exact 1-based file line spans."""

    level: int
    title: str
    heading_path: str
    start_line: int          # 1-based line number of the heading itself in the raw file
    end_line: int            # 1-based inclusive end line of the entire subtree
    direct_end_line: int     # 1-based inclusive end line before the first child heading
    subtree_text: str        # Full raw markdown of the subtree (including heading line)
    body_text: str           # Subtree markdown excluding the heading line itself
    direct_body_text: str    # Direct text under this heading before any deeper child heading
    child_titles: list[str] = field(default_factory=list)


@dataclass
class FoldUnit:
    """A unit in the L2 progressive disclosure view that is either shown inline or summarized."""

    section_key: str         # Stable key within document, e.g. "h3:Forward计算 > 内层计算"
    heading_path: str        # Human/Agent addressable path, e.g. "Forward计算 > 内层计算"
    kind: str                # "lead" | "h2_direct" | "h3_subtree"
    level: int               # 1, 2, or 3
    title: str
    start_line: int          # 1-based start line in raw file
    end_line: int            # 1-based end line in raw file
    raw_text: str            # Raw body text (excluding its own heading line if kind != "lead")
    norm_text: str           # Normalized text for anti-churn comparison
    norm_sha256: str         # SHA-256 of norm_text
    char_count: int          # Non-whitespace/effective character count of raw_text
    needs_summary: bool      # True if char_count exceeds threshold and requires LLM summary
    subheadings: list[str] = field(default_factory=list)  # H4+ titles folded inside an H3 unit


@dataclass
class OutlineH2Block:
    """Structured H2 block (or synthetic top block) for deterministic L2 outline rendering."""

    heading: HeadingNode | None
    direct_unit: FoldUnit | None
    h3_units: list[ tuple[HeadingNode, FoldUnit] ] = field(default_factory=list)


@dataclass
class ParsedDocumentTree:
    path: str
    top_dir: str
    title: str
    aliases: list[str]
    tags: list[str]
    frontmatter: dict[str, Any]
    raw_text: str
    body: str
    body_start_line: int
    total_lines: int
    char_count: int
    file_sha256: str
    structure_sig: str
    h2_titles: list[str]
    headings: list[HeadingNode]
    lead_unit: FoldUnit | None
    h2_blocks: list[OutlineH2Block]
    fold_units: list[FoldUnit]
    links: list[ParsedLink]


# ---------- Path Helpers ----------


def normalize_rel_path(rel_path: str) -> str:
    """Normalize a docs-relative path to POSIX forward slashes without leading './'."""
    p = rel_path.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    p = p.lstrip("/")
    return posixpath.normpath(p) if p else ""


def extract_top_dir(rel_path: str) -> str:
    """Return top-level directory inside docs/ ('' for root-level files)."""
    norm = normalize_rel_path(rel_path)
    if "/" not in norm:
        return ""
    return norm.split("/", 1)[0]


def is_indexable_doc_rel_path(rel_path: str) -> bool:
    """Return True if a docs-relative path is a user Markdown document (not in ignored/hidden dirs)."""
    norm = normalize_rel_path(rel_path)
    if not norm or not norm.endswith(".md"):
        return False
    parts = norm.split("/")
    for part in parts[:-1]:
        if part in IGNORED_DIRS or part.startswith("."):
            return False
    if parts[-1].startswith("."):
        return False
    return True


def resolve_relative_path(src_path: str, raw_target: str) -> str | None:
    """Resolve a relative Markdown link target against src_path inside docs/."""
    target = unquote(raw_target.strip())
    if not target or target.startswith("#"):
        return None
    if target.lower().startswith(EXTERNAL_SCHEMES):
        return None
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


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------- L0 Text Normalization (Anti-Churn) ----------

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_NORM_MD_IMG_OR_LINK_RE = re.compile(r"(!?)\[([^\[\]\n]*)\]\([^)\n]+\)")
_NORM_WIKILINK_ALIAS_RE = re.compile(r"(!?)\[\[[^\[\]\n|]+\|([^\[\]\n]+)\]\]")
_NORM_BOLD_RE = re.compile(r"\*\*([^\n*]+?)\*\*|__([^\n_]+?)__")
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
    if not (stripped.startswith("|") or stripped.endswith("|") or stripped.count("|") >= 2):
        return line
    inner = stripped.strip("|")
    cells = [c.strip() for c in inner.split("|")]
    norm_cells = [
        "---" if _TABLE_SEP_CELL_RE.match(c) else re.sub(r"[ \t]+", " ", c)
        for c in cells
    ]
    return "| " + " | ".join(norm_cells) + " |"


def normalize_section_text(text: str) -> str:
    """L0 format normalization: strip comments, link/image URLs (keeping alt/label), bold markers outside code, whitespace, blank lines, punctuation width, and table padding."""
    cleaned = _HTML_COMMENT_RE.sub("", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    # Preserve fenced code blocks verbatim (except collapsing whitespace lines) while normalizing prose formatting
    parts: list[str] = []
    last = 0
    for m in _FENCED_CODE_RE.finditer(cleaned):
        prose = cleaned[last : m.start()]
        prose = _NORM_MD_IMG_OR_LINK_RE.sub(r"\1[\2]", prose)
        prose = _NORM_WIKILINK_ALIAS_RE.sub(r"\1[\2]", prose)
        prose = _NORM_BOLD_RE.sub(lambda bm: bm.group(1) or bm.group(2) or "", prose)
        parts.append(prose)
        parts.append(m.group(0))
        last = m.end()
    tail_prose = cleaned[last:]
    tail_prose = _NORM_MD_IMG_OR_LINK_RE.sub(r"\1[\2]", tail_prose)
    tail_prose = _NORM_WIKILINK_ALIAS_RE.sub(r"\1[\2]", tail_prose)
    tail_prose = _NORM_BOLD_RE.sub(lambda bm: bm.group(1) or bm.group(2) or "", tail_prose)
    parts.append(tail_prose)
    cleaned = "".join(parts)

    out_lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            continue
        line = _LIST_BULLET_RE.sub(r"\1- ", line)
        line = _ORDERED_LIST_RE.sub(r"\1 ", line)
        line = _normalize_table_line(line)
        line = line.translate(_CJK_PUNCT_TRANS)
        line = re.sub(r"[ \t]+", " ", line).strip()
        line = _SPACE_AROUND_PUNCT_RE.sub(r"\1", line)
        if line:
            out_lines.append(line)

    return "\n".join(out_lines)


# Backward-compatible alias
normalize_chunk_text = normalize_section_text


# ---------- Semantic Red-Line Guard (Anti-False-Negative) ----------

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

# Non-negation Chinese idioms containing '不'/'非'/'无' that mean "very / many / regardless" rather than negation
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


def _strip_code_comments(fence_block: str) -> str:
    """Keep executable code tokens inside fenced code blocks while ignoring comment-only edits."""
    lines = fence_block.splitlines()
    if len(lines) >= 2:
        inner = lines[1:-1]
    else:
        inner = lines
    kept: list[str] = []
    for ln in inner:
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            continue
        kept.append(re.sub(r"\s+", " ", s))
    return "\n".join(kept)


def extract_redline_signature(text: str) -> dict[str, list[str]]:
    """Extract 4 hard semantic categories (code/ops, math, numbers/metrics, polarity/negation).

    Any change in these 4 categories vetoes the 0.88 minor-edit similarity tolerance so
    1-word negation flips or benchmark number fixes ALWAYS trigger L2 re-summarization.
    """
    cleaned = _HTML_COMMENT_RE.sub("", text)

    # 1. Code blocks & inline code
    code_and_ops: list[str] = []
    for m in _FENCED_CODE_RE.finditer(cleaned):
        code_body = _strip_code_comments(m.group(0))
        if code_body:
            code_and_ops.append(f"FENCE:{code_body}")
    no_fences = _FENCED_CODE_RE.sub(" ", cleaned)

    for m in _INLINE_CODE_RE.finditer(no_fences):
        code_and_ops.append("CODE:" + re.sub(r"\s+", " ", m.group(1).strip()))
    no_code = _INLINE_CODE_RE.sub(" ", no_fences)

    # 2. Math formulas ($...$ and $$...$$)
    math_tokens: list[str] = []
    for m in _DISPLAY_MATH_RE.finditer(no_code):
        math_tokens.append(re.sub(r"\s+", "", m.group(1)))
    no_disp_math = _DISPLAY_MATH_RE.sub(" ", no_code)
    for m in _INLINE_MATH_RE.finditer(no_disp_math):
        math_tokens.append(re.sub(r"\s+", "", m.group(1)))
    prose_only = _INLINE_MATH_RE.sub(" ", no_disp_math)

    # Symbolic comparison/relation operators in prose
    no_bq = _BLOCKQUOTE_LINE_START_RE.sub("", prose_only)
    for m in _REL_OP_RE.finditer(no_bq):
        code_and_ops.append("OP:" + m.group(0))

    # 3. Numbers, percentages, multipliers, versions, precision types
    numbers = [m.group(0).lower() for m in _METRIC_NUMBER_RE.finditer(prose_only)]

    # 4. Polarity / negation / hard modality (after masking safe non-negation idioms)
    masked_prose = _ZH_SAFE_IDIOMS_RE.sub(" ", prose_only)
    pol_events: list[tuple[int, str]] = []
    for m in _ZH_EXPLICIT_POLARITY_RE.finditer(masked_prose):
        pol_events.append((m.start(), m.group(0)))
    for m in _EN_POLARITY_RE.finditer(masked_prose):
        pol_events.append((m.start(), m.group(0).lower()))
    pol_events.sort(key=lambda item: item[0])
    polarity = [tok for _, tok in pol_events]

    return {
        "code_and_ops": code_and_ops,
        "math": math_tokens,
        "numbers": numbers,
        "polarity": polarity,
    }


def has_redline_change(old_text: str, new_text: str) -> tuple[bool, list[str]]:
    """Return `(triggered, changed_categories)` comparing hard semantic tokens between `old_text` and `new_text`."""
    sig_old = extract_redline_signature(old_text)
    sig_new = extract_redline_signature(new_text)
    changed = [cat for cat in ("polarity", "numbers", "math", "code_and_ops") if sig_old[cat] != sig_new[cat]]
    return bool(changed), changed


# ---------- Frontmatter & Links ----------

_FRONTMATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)|\A---[ \t]*\r?\n---[ \t]*(?:\r?\n|\Z)",
    re.DOTALL,
)
_FENCED_CODE_RE = re.compile(
    r"^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n.*?^[ \t]{0,3}\1[ \t]*(?=\n|$)",
    re.MULTILINE | re.DOTALL,
)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_WIKILINK_RE = re.compile(r"(!)?\[\[([^\[\]\n]+)\]\]")
_MD_LINK_RE = re.compile(r"(!)?\[([^\[\]\n]*)\]\(([^)\n]+)\)")


def split_frontmatter_with_offset(text: str) -> tuple[dict[str, Any], str, int]:
    """Split YAML frontmatter from Markdown text, returning `(frontmatter, body, body_start_line_1based)`."""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text, 1
    raw_yaml = m.group(1) or ""
    prefix = text[: m.end()]
    body = text[m.end() :]
    body_start_line = prefix.count("\n") + 1
    if not raw_yaml.strip():
        return {}, body, body_start_line
    try:
        parsed = yaml.safe_load(raw_yaml)
        if isinstance(parsed, dict):
            return parsed, body, body_start_line
    except yaml.YAMLError:
        pass
    return {}, text, 1


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    fm, body, _ = split_frontmatter_with_offset(text)
    return fm, body


def render_frontmatter(frontmatter: dict[str, Any]) -> str:
    if not frontmatter:
        return ""
    dumped = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
    return f"---\n{dumped}\n---\n"


def replace_frontmatter(text: str, updates: dict[str, Any]) -> str:
    fm, body = split_frontmatter(text)
    merged = dict(fm)
    merged.update(updates)
    fm_block = render_frontmatter(merged)
    if not fm_block:
        return body
    if not fm and body and not body.startswith("\n"):
        return f"{fm_block}\n{body}"
    return f"{fm_block}{body}"


def _parse_str_list(raw_val: Any) -> list[str]:
    if not raw_val:
        return []
    if isinstance(raw_val, str):
        return [x.strip() for x in raw_val.split(",") if x.strip()]
    if isinstance(raw_val, list):
        return [str(x).strip() for x in raw_val if str(x).strip()]
    return []


def _is_attachment_target(target: str) -> bool:
    clean = target.split("#", 1)[0].split("?", 1)[0].strip().lower()
    if "attachments/" in clean:
        return True
    _, ext = posixpath.splitext(clean)
    return ext in ATTACHMENT_EXTS


def extract_links(body: str) -> list[ParsedLink]:
    """Extract Markdown links, wikilinks, and attachment links outside code blocks."""
    no_fences = _FENCED_CODE_RE.sub("", body)
    cleaned = _INLINE_CODE_RE.sub("", no_fences)
    seen: set[tuple[str, str]] = set()
    links: list[ParsedLink] = []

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

    for m in _MD_LINK_RE.finditer(cleaned):
        is_image = bool(m.group(1))
        label = m.group(2).strip()
        raw_dest = m.group(3).strip()
        if raw_dest.startswith("<") and ">" in raw_dest:
            dest = raw_dest[1 : raw_dest.index(">")].strip()
        else:
            dest = raw_dest.split()[0].strip() if raw_dest else ""
        if not dest or dest.startswith("#") or dest.lower().startswith(EXTERNAL_SCHEMES):
            continue
        dest_no_frag = dest.split("#", 1)[0].strip()
        if not dest_no_frag:
            continue
        link_type = "attachment" if (is_image or _is_attachment_target(dest_no_frag)) else "md_link"
        key = (dest_no_frag, link_type)
        if key not in seen:
            seen.add(key)
            links.append(ParsedLink(raw_target=dest_no_frag, link_type=link_type, label=label))

    return links


# Backward-compatible alias for skill tests
_extract_links = extract_links


# ---------- Code-Fence-Aware Section Tree Parser ----------

_ATX_HEADING_RE = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")


def _scan_headings_in_lines(body_lines: list[str]) -> list[tuple[int, int, str]]:
    """Return list of `(0_based_body_line_idx, heading_level, title)` skipping fenced code blocks."""
    found: list[tuple[int, int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for idx, raw_line in enumerate(body_lines):
        m_fence = _FENCE_OPEN_RE.match(raw_line)
        if m_fence:
            seq = m_fence.group(1)
            rest = m_fence.group(2)
            if not in_fence:
                # CommonMark: backtick info string cannot contain backticks
                if seq[0] == "`" and "`" in rest:
                    pass
                else:
                    in_fence = True
                    fence_char = seq[0]
                    fence_len = len(seq)
                    continue
            else:
                if seq[0] == fence_char and len(seq) >= fence_len and not rest.strip():
                    in_fence = False
                    fence_char = ""
                    fence_len = 0
                    continue

        if in_fence:
            continue

        m_head = _ATX_HEADING_RE.match(raw_line)
        if m_head:
            level = len(m_head.group(1))
            title = m_head.group(2).strip()
            if title:
                found.append((idx, level, title))

    return found


def _make_fold_unit(
    *,
    section_key: str,
    heading_path: str,
    kind: str,
    level: int,
    title: str,
    start_line: int,
    end_line: int,
    raw_text: str,
    min_summary_chars: int,
    subheadings: list[str] | None = None,
) -> FoldUnit:
    stripped = raw_text.strip()
    norm = normalize_section_text(stripped)
    char_count = len(stripped)
    return FoldUnit(
        section_key=section_key,
        heading_path=heading_path,
        kind=kind,
        level=level,
        title=title,
        start_line=start_line,
        end_line=max(start_line, end_line),
        raw_text=stripped,
        norm_text=norm,
        norm_sha256=sha256_text(norm),
        char_count=char_count,
        needs_summary=char_count >= min_summary_chars,
        subheadings=list(subheadings or []),
    )


def parse_document_tree(
    rel_path: str,
    raw_text: str,
    *,
    min_h3_summary_chars: int = MIN_H3_SUMMARY_CHARS,
    min_direct_summary_chars: int = MIN_DIRECT_SUMMARY_CHARS,
) -> ParsedDocumentTree:
    """Parse a Markdown file into its heading tree and L2 progressive-disclosure fold units."""
    norm_path = normalize_rel_path(rel_path)
    top_dir = extract_top_dir(norm_path)
    normalized_raw = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    total_lines = max(1, len(normalized_raw.splitlines()))

    frontmatter, body, body_start_line = split_frontmatter_with_offset(normalized_raw)
    body_lines = body.splitlines()
    raw_headings = _scan_headings_in_lines(body_lines)

    h1_headings = [h for h in raw_headings if h[1] == 1]
    single_top_h1 = len(h1_headings) == 1 and raw_headings and raw_headings[0][1] == 1
    first_h1_title = h1_headings[0][2] if h1_headings else None

    doc_title = (
        str(frontmatter.get("title") or "").strip()
        or first_h1_title
        or Path(norm_path).stem
    )
    aliases = _parse_str_list(frontmatter.get("aliases"))
    tags = _parse_str_list(frontmatter.get("tags"))

    # Build HeadingNode list with exact spans and unique breadcrumb paths
    heading_nodes: list[HeadingNode] = []
    stack: list[tuple[int, str]] = []  # (level, title)
    seen_paths: dict[str, int] = {}

    for i, (line_idx, level, title) in enumerate(raw_headings):
        # Find subtree end (next heading with level <= current level)
        end_body_idx = len(body_lines) - 1
        direct_end_idx = len(body_lines) - 1
        found_child = False
        for next_line_idx, next_level, _ in raw_headings[i + 1 :]:
            if next_level <= level:
                end_body_idx = next_line_idx - 1
                if not found_child:
                    direct_end_idx = next_line_idx - 1
                break
            elif not found_child:
                found_child = True
                direct_end_idx = next_line_idx - 1

        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))

        # Construct breadcrumb path (omit single document-level H1 from section breadcrumbs)
        path_parts = [
            t
            for idx_s, (lvl, t) in enumerate(stack)
            if not (single_top_h1 and idx_s == 0 and lvl == 1)
        ]
        base_path = " > ".join(path_parts) if path_parts else title
        count = seen_paths.get(base_path, 0) + 1
        seen_paths[base_path] = count
        unique_path = base_path if count == 1 else f"{base_path} ({count})"

        subtree_lines = body_lines[line_idx : end_body_idx + 1]
        body_only_lines = body_lines[line_idx + 1 : end_body_idx + 1]
        direct_only_lines = (
            body_lines[line_idx + 1 : direct_end_idx + 1]
            if direct_end_idx >= line_idx + 1
            else []
        )

        # Trim trailing blank lines for cleaner line-range reporting
        eff_end_idx = end_body_idx
        while eff_end_idx > line_idx and not body_lines[eff_end_idx].strip():
            eff_end_idx -= 1

        eff_direct_end_idx = max(line_idx, direct_end_idx)
        while eff_direct_end_idx > line_idx and not body_lines[eff_direct_end_idx].strip():
            eff_direct_end_idx -= 1

        heading_nodes.append(
            HeadingNode(
                level=level,
                title=title,
                heading_path=unique_path,
                start_line=body_start_line + line_idx,
                end_line=body_start_line + eff_end_idx,
                direct_end_line=body_start_line + eff_direct_end_idx,
                subtree_text="\n".join(subtree_lines).strip(),
                body_text="\n".join(body_only_lines).strip(),
                direct_body_text="\n".join(direct_only_lines).strip(),
            )
        )

    # Populate immediate/nested child_titles for H3 nodes (to display H4+ hints in L2)
    for idx, node in enumerate(heading_nodes):
        children: list[str] = []
        for nxt in heading_nodes[idx + 1 :]:
            if nxt.start_line > node.end_line or nxt.level <= node.level:
                break
            children.append(nxt.title)
        node.child_titles = children

    # Build L2 structure:
    # 1. Lead text before first H2/H3+ heading
    non_h1_indices = [i for i, n in enumerate(heading_nodes) if n.level >= 2]
    if non_h1_indices:
        first_sub_start_file_line = heading_nodes[non_h1_indices[0]].start_line
        lead_end_body_idx = (first_sub_start_file_line - body_start_line) - 1
    else:
        lead_end_body_idx = len(body_lines) - 1

    lead_start_body_idx = 0
    if single_top_h1 and raw_headings:
        lead_start_body_idx = raw_headings[0][0] + 1

    lead_unit: FoldUnit | None = None
    fold_units: list[FoldUnit] = []

    if lead_end_body_idx >= lead_start_body_idx:
        lead_raw = "\n".join(body_lines[lead_start_body_idx : lead_end_body_idx + 1]).strip()
        if lead_raw:
            lead_unit = _make_fold_unit(
                section_key="lead",
                heading_path="导语",
                kind="lead",
                level=1,
                title=doc_title,
                start_line=body_start_line + lead_start_body_idx,
                end_line=body_start_line + lead_end_body_idx,
                raw_text=lead_raw,
                min_summary_chars=min_direct_summary_chars,
            )
            fold_units.append(lead_unit)

    # 2. Group remaining sections into H2 blocks (if doc jumps directly to H3 without H2, create a synthetic block)
    h2_blocks: list[OutlineH2Block] = []
    idx = 0
    while idx < len(heading_nodes):
        node = heading_nodes[idx]
        if node.level == 1:
            if not single_top_h1 and node.direct_body_text:
                # Multi-H1 doc: treat secondary H1 direct text like an H2 block
                u = _make_fold_unit(
                    section_key=f"h1:{node.heading_path}",
                    heading_path=node.heading_path,
                    kind="h2_direct",
                    level=1,
                    title=node.title,
                    start_line=node.start_line,
                    end_line=node.direct_end_line,
                    raw_text=node.direct_body_text,
                    min_summary_chars=min_direct_summary_chars,
                )
                fold_units.append(u)
                h2_blocks.append(OutlineH2Block(heading=node, direct_unit=u))
            idx += 1
            continue

        if node.level == 2:
            direct_unit: FoldUnit | None = None
            if node.direct_body_text:
                direct_unit = _make_fold_unit(
                    section_key=f"h2:{node.heading_path}",
                    heading_path=node.heading_path,
                    kind="h2_direct",
                    level=2,
                    title=node.title,
                    start_line=node.start_line,
                    end_line=node.direct_end_line,
                    raw_text=node.direct_body_text,
                    min_summary_chars=min_direct_summary_chars,
                )
                fold_units.append(direct_unit)

            block = OutlineH2Block(heading=node, direct_unit=direct_unit)
            j = idx + 1
            while j < len(heading_nodes) and heading_nodes[j].level > 2 and heading_nodes[j].start_line <= node.end_line:
                child = heading_nodes[j]
                if child.level == 3:
                    h3_unit = _make_fold_unit(
                        section_key=f"h3:{child.heading_path}",
                        heading_path=child.heading_path,
                        kind="h3_subtree",
                        level=3,
                        title=child.title,
                        start_line=child.start_line,
                        end_line=child.end_line,
                        raw_text=child.body_text,
                        min_summary_chars=min_h3_summary_chars,
                        subheadings=child.child_titles,
                    )
                    fold_units.append(h3_unit)
                    block.h3_units.append((child, h3_unit))
                    # Skip H4+ inside this H3 because H3 folds its entire subtree
                    k = j + 1
                    while (
                        k < len(heading_nodes)
                        and heading_nodes[k].level > 3
                        and heading_nodes[k].start_line <= child.end_line
                    ):
                        k += 1
                    j = k
                else:
                    # Rare case: H2 jumped directly to H4 without H3 -> fold at that H4
                    h4_unit = _make_fold_unit(
                        section_key=f"h3:{child.heading_path}",
                        heading_path=child.heading_path,
                        kind="h3_subtree",
                        level=3,
                        title=child.title,
                        start_line=child.start_line,
                        end_line=child.end_line,
                        raw_text=child.body_text,
                        min_summary_chars=min_h3_summary_chars,
                        subheadings=child.child_titles,
                    )
                    fold_units.append(h4_unit)
                    block.h3_units.append((child, h4_unit))
                    k = j + 1
                    while (
                        k < len(heading_nodes)
                        and heading_nodes[k].level > child.level
                        and heading_nodes[k].start_line <= child.end_line
                    ):
                        k += 1
                    j = k
            h2_blocks.append(block)
            idx = j
            continue

        # Orphan H3+ before any H2
        orphan_block = OutlineH2Block(heading=None, direct_unit=None)
        while idx < len(heading_nodes) and heading_nodes[idx].level >= 3:
            child = heading_nodes[idx]
            u = _make_fold_unit(
                section_key=f"h3:{child.heading_path}",
                heading_path=child.heading_path,
                kind="h3_subtree",
                level=3,
                title=child.title,
                start_line=child.start_line,
                end_line=child.end_line,
                raw_text=child.body_text,
                min_summary_chars=min_h3_summary_chars,
                subheadings=child.child_titles,
            )
            fold_units.append(u)
            orphan_block.h3_units.append((child, u))
            k = idx + 1
            while (
                k < len(heading_nodes)
                and heading_nodes[k].level > child.level
                and heading_nodes[k].start_line <= child.end_line
            ):
                k += 1
            idx = k
        h2_blocks.append(orphan_block)

    h2_titles = [n.title for n in heading_nodes if n.level == 2]
    structure_items = [f"{n.level}:{n.title}" for n in heading_nodes if n.level <= 2]
    structure_sig = sha256_text(f"{doc_title}\n" + "\n".join(structure_items))

    return ParsedDocumentTree(
        path=norm_path,
        top_dir=top_dir,
        title=doc_title,
        aliases=aliases,
        tags=tags,
        frontmatter=frontmatter,
        raw_text=normalized_raw,
        body=body,
        body_start_line=body_start_line,
        total_lines=total_lines,
        char_count=len(body.strip()),
        file_sha256=sha256_text(normalized_raw),
        structure_sig=structure_sig,
        h2_titles=h2_titles,
        headings=heading_nodes,
        lead_unit=lead_unit,
        h2_blocks=h2_blocks,
        fold_units=fold_units,
        links=extract_links(body),
    )


def _norm_lookup(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def resolve_section_node(tree: ParsedDocumentTree, section_query: str) -> HeadingNode:
    """Resolve a section query ('H2 > H3', 'H2', or unique 'H3') to a HeadingNode.

    Raises AmbiguousSectionError if multiple sections match, or KeyError if none match.
    """
    q = _norm_lookup(section_query)
    if not q:
        raise KeyError("Empty section query")

    # Exclude document-root single H1 if there are subheadings, unless user explicitly queried H1 title
    candidates = [n for n in tree.headings if not (n.level == 1 and len(tree.headings) > 1 and n == tree.headings[0])]
    if not candidates:
        candidates = list(tree.headings)

    # 1. Exact heading_path match (case-insensitive)
    exact_path = [n for n in candidates if _norm_lookup(n.heading_path) == q]
    if len(exact_path) == 1:
        return exact_path[0]

    # 2. Flexible '>' path match (each segment matched by exact or substring)
    if ">" in q:
        q_parts = [p.strip() for p in q.split(">") if p.strip()]
        seg_matches: list[HeadingNode] = []
        for n in candidates:
            n_parts = [_norm_lookup(p) for p in n.heading_path.split(">")]
            if len(n_parts) >= len(q_parts):
                tail = n_parts[-len(q_parts) :]
                if all(qp in tp for qp, tp in zip(q_parts, tail)):
                    seg_matches.append(n)
        if len(seg_matches) == 1:
            return seg_matches[0]
        if len(seg_matches) > 1:
            raise AmbiguousSectionError(section_query, [n.heading_path for n in seg_matches])

    # 3. Exact title match
    exact_title = [n for n in candidates if _norm_lookup(n.title) == q]
    if len(exact_title) == 1:
        return exact_title[0]
    if len(exact_title) > 1:
        raise AmbiguousSectionError(section_query, [n.heading_path for n in exact_title])

    # 4. Substring match on heading_path or title
    sub_matches = [n for n in candidates if q in _norm_lookup(n.heading_path)]
    if len(sub_matches) == 1:
        return sub_matches[0]
    if len(sub_matches) > 1:
        # Prefer shallowest match ONLY if all deeper matches are children of that single match
        top = min(sub_matches, key=lambda n: n.level)
        if all(
            m == top or (m.start_line >= top.start_line and m.end_line <= top.end_line and q in _norm_lookup(top.title))
            for m in sub_matches
        ):
            return top
        raise AmbiguousSectionError(section_query, [n.heading_path for n in sub_matches])

    available = [n.heading_path for n in candidates]
    raise KeyError(
        f"Section {section_query!r} not found in {tree.path}; available sections: {available}"
    )
