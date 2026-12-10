"""Idempotent Feishu vault indexing, incremental change detection, and cross-link rewriting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Iterator, Mapping
import urllib.parse

from aiwiki.fs_utils import iter_indexable_docs, relative_md_link
from aiwiki.parsing.fences import split_fenced_blocks
from aiwiki.parsing.frontmatter import parse_str_list, split_frontmatter, split_frontmatter_with_offset

_FEISHU_HOST_RE = re.compile(
    r"^(?:[a-z0-9-]+\.)*(?:feishu(?:-[a-z0-9-]+)?\.(?:cn|net)|larksuite\.com|larkoffice\.com|lark\.cn)$",
    re.IGNORECASE,
)
_TOKEN_PATH_RE = re.compile(r"/(docx|wiki)/([A-Za-z0-9]+)/?(?:$|[?#])")
_INLINE_TOKEN_PATH_RE = re.compile(r"/(docx|wiki)/([A-Za-z0-9]+)")
_NUMERIC_TS_RE = re.compile(r"^\d+(?:\.\d+)?$")
_ISO_HAS_TIME_RE = re.compile(r"[T :]")
_BLANK_LINE_RE = re.compile(r"\r?\n[ \t]*\r?\n")

_LINK_REWRITE_RE = re.compile(
    r"\\."
    r"|!\[(?:[^\[\]\n]|\[[^\[\]\n]*\])*\]\([^)\n]+\)"
    r"|\[((?:[^\[\]\n]|\[[^\[\]\n]*\])*)\]\(([^)\n]+)\)"
    r"|(^[\t ]{0,3}\[[^\]\n]+\]:[\t ]*)(?:<([^>\n]+)>|([^\s\n]+))([\t ]*(?:\"[^\"\n]*\"|'[^'\n]*'|\([^)\n]*\))?[\t ]*)$"
    r"|<((?:https?://)[^<>\s]+)>"
    r"|(?<![=\"'A-Za-z0-9_/])(https?://[^\s<>\[\]()\"'「」『』【】（）《》“”‘’]+)",
    re.MULTILINE,
)


@dataclass
class FeishuVaultEntry:
    """Metadata for an indexed Feishu-imported Markdown document in an AIWiki vault."""

    rel_path: str
    abs_path: Path
    feishu_doc_token: str | None = None
    feishu_wiki_token: str | None = None
    source_url_tokens: tuple[str, ...] = ()
    feishu_revision_id: str | None = None
    feishu_modified_time: str | None = None
    title: str | None = None
    tags: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)


def _opt_str(val: Any) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    text = str(val).strip()
    return text or None


def _is_feishu_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        return False
    return bool(_FEISHU_HOST_RE.match(parsed.hostname))


def _extract_typed_feishu_tokens(url: str | None) -> tuple[tuple[str, str], ...]:
    """Extract `(kind, token)` pairs (`kind` in {'docx', 'wiki'}) from a Feishu/Lark URL."""
    raw = _opt_str(url)
    if not raw or not _is_feishu_url(raw):
        return ()
    parsed = urllib.parse.urlsplit(raw)
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for match in _INLINE_TOKEN_PATH_RE.finditer(parsed.path or ""):
        pair = (match.group(1).lower(), match.group(2))
        if pair not in seen:
            seen.add(pair)
            found.append(pair)
    return tuple(found)


def extract_feishu_url_tokens(url: str | None) -> tuple[str, ...]:
    """Extract unique docx/wiki tokens from a Feishu/Lark URL in order of appearance."""
    tokens: list[str] = []
    seen: set[str] = set()
    for _, tok in _extract_typed_feishu_tokens(url):
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return tuple(tokens)


def _normalize_token_arg(raw: str | None, expected_kind: str) -> str | None:
    val = _opt_str(raw)
    if not val:
        return None
    if "://" in val:
        typed = _extract_typed_feishu_tokens(val)
        for kind, tok in typed:
            if kind == expected_kind:
                return tok
        return typed[0][1] if typed else None
    m = _INLINE_TOKEN_PATH_RE.search(val)
    if m:
        return m.group(2)
    return val


def _register_entry_keys(
    index: dict[str, FeishuVaultEntry],
    entry: FeishuVaultEntry,
    typed_url_tokens: tuple[tuple[str, str], ...],
) -> None:
    if entry.feishu_doc_token:
        index.setdefault(f"docx:{entry.feishu_doc_token}", entry)
        index.setdefault(entry.feishu_doc_token, entry)
    if entry.feishu_wiki_token:
        index.setdefault(f"wiki:{entry.feishu_wiki_token}", entry)
        index.setdefault(entry.feishu_wiki_token, entry)
    for kind, tok in typed_url_tokens:
        index.setdefault(f"{kind}:{tok}", entry)
        index.setdefault(tok, entry)


def build_feishu_vault_index(vault_root: Path | str) -> dict[str, FeishuVaultEntry]:
    """Scan `<vault_root>/docs/**/*.md` and index Feishu-sourced documents by token keys.

    Populates both typed keys (`docx:<tok>`, `wiki:<tok>`) and bare `<tok>` keys
    from `feishu_doc_token`, `feishu_wiki_token`, and Feishu/Lark `source_url`
    frontmatter fields. Entries carrying explicit `feishu_doc_token` or
    `feishu_wiki_token` take precedence over `source_url`-only entries on collision.
    """
    entries: list[tuple[FeishuVaultEntry, tuple[tuple[str, str], ...]]] = []
    for abs_path, rel_path in iter_indexable_docs(vault_root):
        try:
            text = abs_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        fm, _ = split_frontmatter(text)
        if not fm:
            continue
        doc_token = _normalize_token_arg(_opt_str(fm.get("feishu_doc_token")), "docx")
        wiki_token = _normalize_token_arg(_opt_str(fm.get("feishu_wiki_token")), "wiki")
        typed_url_tokens = _extract_typed_feishu_tokens(_opt_str(fm.get("source_url")))
        url_tokens = tuple(dict.fromkeys(tok for _, tok in typed_url_tokens))

        if not (doc_token or wiki_token or url_tokens):
            continue

        entry = FeishuVaultEntry(
            rel_path=rel_path,
            abs_path=abs_path,
            feishu_doc_token=doc_token,
            feishu_wiki_token=wiki_token,
            source_url_tokens=url_tokens,
            feishu_revision_id=_opt_str(fm.get("feishu_revision_id")),
            feishu_modified_time=_opt_str(fm.get("feishu_modified_time")),
            title=_opt_str(fm.get("title")),
            tags=parse_str_list(fm.get("tags")),
            aliases=parse_str_list(fm.get("aliases")),
        )
        entries.append((entry, typed_url_tokens))

    # Index explicit-token notes first so legacy URL-only references don't shadow them.
    index: dict[str, FeishuVaultEntry] = {}
    for entry, typed_url_tokens in entries:
        if entry.feishu_doc_token or entry.feishu_wiki_token:
            _register_entry_keys(index, entry, typed_url_tokens)
    for entry, typed_url_tokens in entries:
        if not (entry.feishu_doc_token or entry.feishu_wiki_token):
            _register_entry_keys(index, entry, typed_url_tokens)
    return index


def find_existing_feishu_doc(
    index: Mapping[str, FeishuVaultEntry],
    *,
    doc_token: str | None = None,
    wiki_token: str | None = None,
    source_url: str | None = None,
) -> FeishuVaultEntry | None:
    """Resolve an existing vault note by `doc_token`, `wiki_token`, or `source_url`.

    Lookup priority:
      1. `doc_token` (`docx:<tok>`, then `<tok>`)
      2. `wiki_token` (`wiki:<tok>`, then `<tok>`)
      3. Tokens extracted from `source_url` (`<kind>:<tok>`, then `<tok>`)
    """
    norm_doc = _normalize_token_arg(doc_token, "docx")
    if norm_doc:
        for key in (f"docx:{norm_doc}", norm_doc):
            if key in index:
                return index[key]

    norm_wiki = _normalize_token_arg(wiki_token, "wiki")
    if norm_wiki:
        for key in (f"wiki:{norm_wiki}", norm_wiki):
            if key in index:
                return index[key]

    for kind, tok in _extract_typed_feishu_tokens(source_url):
        for key in (f"{kind}:{tok}", tok):
            if key in index:
                return index[key]

    return None


def build_token_to_rel_path(index: Mapping[str, FeishuVaultEntry]) -> dict[str, str]:
    """Build a `{token_key: rel_path}` lookup map suitable for `rewrite_feishu_internal_links`."""
    return {key: entry.rel_path for key, entry in index.items()}


def _normalize_timestamp(val: Any) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, datetime):
        dt = val.astimezone(timezone.utc) if val.tzinfo is not None else val
        return dt.isoformat()
    text = str(val).strip()
    if not text:
        return None
    if _NUMERIC_TS_RE.match(text):
        num = float(text)
        if num >= 1e12:
            num /= 1000.0
        try:
            return datetime.fromtimestamp(num, tz=timezone.utc).isoformat()
        except (OSError, OverflowError, ValueError):
            return text
    if _ISO_HAS_TIME_RE.search(text):
        iso_candidate = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
        try:
            dt = datetime.fromisoformat(iso_candidate)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc)
            return dt.isoformat()
        except ValueError:
            pass
    return text


def is_feishu_doc_unchanged(
    entry: FeishuVaultEntry | None,
    *,
    remote_revision_id: str | None = None,
    remote_modified_time: str | None = None,
) -> bool:
    """Return True only when remote metadata positively matches the local vault entry.

    Prefers `revision_id` when both local and remote revision IDs are present;
    otherwise compares normalized `modified_time`. Returns False if `entry` is
    None or if neither comparable metadata pair is available.
    """
    if entry is None:
        return False

    local_rev = _opt_str(entry.feishu_revision_id)
    remote_rev = _opt_str(remote_revision_id)
    if local_rev is not None and remote_rev is not None:
        return local_rev == remote_rev

    local_mtime = _normalize_timestamp(entry.feishu_modified_time)
    remote_mtime = _normalize_timestamp(remote_modified_time)
    if local_mtime is not None and remote_mtime is not None:
        return local_mtime == remote_mtime

    return False


def _iter_inline_code_segments(text: str) -> Iterator[tuple[bool, str]]:
    """Split non-fence Markdown text into `(is_inline_code, chunk)` pairs."""
    n = len(text)
    i = 0
    plain_start = 0

    while i < n:
        pos = text.find("`", i)
        if pos == -1:
            break

        # Skip backslash-escaped backtick outside a code span.
        bs_count = 0
        k = pos - 1
        while k >= 0 and text[k] == "\\":
            bs_count += 1
            k -= 1
        if bs_count % 2 == 1:
            i = pos + 1
            continue

        open_end = pos + 1
        while open_end < n and text[open_end] == "`":
            open_end += 1
        tick_len = open_end - pos

        blank_match = _BLANK_LINE_RE.search(text, open_end)
        search_limit = blank_match.start() if blank_match else n

        close_pos = -1
        j = open_end
        while j < search_limit:
            cand = text.find("`", j, search_limit)
            if cand == -1:
                break
            cand_end = cand + 1
            while cand_end < search_limit and text[cand_end] == "`":
                cand_end += 1
            if cand_end - cand == tick_len:
                close_pos = cand_end
                break
            j = cand_end

        if close_pos != -1:
            if pos > plain_start:
                yield False, text[plain_start:pos]
            yield True, text[pos:close_pos]
            i = close_pos
            plain_start = close_pos
        else:
            # Unmatched backtick run is literal text per CommonMark.
            i = open_end

    if plain_start < n:
        yield False, text[plain_start:]


def _resolve_feishu_url(
    url: str,
    *,
    current_rel_path: str,
    token_to_rel_path: Mapping[str, str],
) -> str | None:
    raw = url.strip()
    if not _is_feishu_url(raw):
        return None
    parsed = urllib.parse.urlsplit(raw)
    m = _TOKEN_PATH_RE.match(parsed.path or "")
    if not m:
        return None
    kind, token = m.group(1).lower(), m.group(2)
    target_rel = None
    for key in (f"{kind}:{token}", token):
        cand = token_to_rel_path.get(key)
        if cand:
            target_rel = cand
            break
    if not target_rel:
        return None
    rel_link = relative_md_link(current_rel_path, target_rel)
    if parsed.fragment:
        return f"{rel_link}#{parsed.fragment}"
    return rel_link


def _split_md_destination(raw_dest: str) -> tuple[str, str]:
    stripped = raw_dest.strip()
    if stripped.startswith("<"):
        end = stripped.find(">")
        if end != -1:
            return stripped[1:end].strip(), stripped[end + 1 :]
    m = re.match(r"^(\S+)([\t ]+.*)?$", stripped)
    if not m:
        return stripped, ""
    return m.group(1), m.group(2) or ""


def _rewrite_plain_segment(
    segment: str,
    *,
    current_rel_path: str,
    token_to_rel_path: Mapping[str, str],
) -> tuple[str, int]:
    count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal count
        full = match.group(0)

        # 1. Inline link: [label](dest)
        if match.group(1) is not None:
            label = match.group(1)
            raw_dest = match.group(2)
            url, suffix = _split_md_destination(raw_dest)
            resolved = _resolve_feishu_url(
                url, current_rel_path=current_rel_path, token_to_rel_path=token_to_rel_path
            )
            if resolved is None:
                return full
            count += 1
            dest_str = f"<{resolved}>" if " " in resolved else resolved
            return f"[{label}]({dest_str}{suffix})"

        # 2. Reference link definition: [id]: url "title"
        if match.group(3) is not None:
            prefix = match.group(3)
            url = match.group(4) or match.group(5) or ""
            suffix = match.group(6) or ""
            resolved = _resolve_feishu_url(
                url, current_rel_path=current_rel_path, token_to_rel_path=token_to_rel_path
            )
            if resolved is None:
                return full
            count += 1
            dest_str = f"<{resolved}>" if " " in resolved else resolved
            return f"{prefix}{dest_str}{suffix}"

        # 3. Autolink: <https://...>
        if match.group(7) is not None:
            url = match.group(7)
            resolved = _resolve_feishu_url(
                url, current_rel_path=current_rel_path, token_to_rel_path=token_to_rel_path
            )
            if resolved is None:
                return full
            count += 1
            return f"[{resolved}]({resolved})"

        # 4. Bare URL mention: https://...
        if match.group(8) is not None:
            raw_url = match.group(8)
            core_url = raw_url.rstrip(".,;:!?。，；：！？、")
            trailing = raw_url[len(core_url) :]
            resolved = _resolve_feishu_url(
                core_url, current_rel_path=current_rel_path, token_to_rel_path=token_to_rel_path
            )
            if resolved is None:
                return full
            count += 1
            return f"[{resolved}]({resolved}){trailing}"

        # Escaped sequence or image link (![alt](...)) — preserve verbatim.
        return full

    rewritten = _LINK_REWRITE_RE.sub(_replace, segment)
    return rewritten, count


def rewrite_feishu_internal_links(
    markdown: str,
    *,
    current_rel_path: str,
    token_to_rel_path: Mapping[str, str],
) -> tuple[str, int]:
    """Rewrite Feishu/Lark doc & wiki URLs pointing to imported notes into relative Markdown links.

    Preserves YAML frontmatter, fenced code blocks (`` ``` `` / `` ~~~ ``),
    inline code spans (including multi-backtick spans), image embeds, and
    unresolved external Feishu links. Preserves URL ``#anchor`` fragments.
    """
    if not markdown or not token_to_rel_path:
        return markdown, 0

    _, body, body_start_line = split_frontmatter_with_offset(markdown)
    if body_start_line > 1:
        prefix = markdown[: len(markdown) - len(body)]
    else:
        prefix = ""
        body = markdown

    out_parts: list[str] = [prefix] if prefix else []
    total_rewritten = 0

    for is_fence, chunk in split_fenced_blocks(body):
        if is_fence:
            out_parts.append(chunk)
            continue
        for is_code, seg in _iter_inline_code_segments(chunk):
            if is_code:
                out_parts.append(seg)
                continue
            rewritten, n_changes = _rewrite_plain_segment(
                seg,
                current_rel_path=current_rel_path,
                token_to_rel_path=token_to_rel_path,
            )
            out_parts.append(rewritten)
            total_rewritten += n_changes

    return "".join(out_parts), total_rewritten


__all__ = [
    "FeishuVaultEntry",
    "build_feishu_vault_index",
    "build_token_to_rel_path",
    "extract_feishu_url_tokens",
    "find_existing_feishu_doc",
    "is_feishu_doc_unchanged",
    "rewrite_feishu_internal_links",
]
