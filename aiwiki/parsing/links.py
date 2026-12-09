"""Markdown link, wikilink, and attachment extraction outside code blocks."""

from __future__ import annotations

from dataclasses import dataclass
import posixpath
import re

from aiwiki.fs_utils import ATTACHMENT_EXTS, EXTERNAL_SCHEMES
from aiwiki.parsing.fences import strip_code_fences

_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_WIKILINK_RE = re.compile(r"(!)?\[\[([^\[\]\n]+)\]\]")
_MD_LINK_RE = re.compile(r"(!)?\[([^\[\]\n]*)\]\(([^)\n]+)\)")


@dataclass
class ParsedLink:
    """A parsed Markdown link, wikilink, or attachment reference."""

    raw_target: str
    link_type: str  # "md_link" | "wikilink" | "attachment"
    label: str = ""


def _is_attachment_target(target: str) -> bool:
    clean = target.split("#", 1)[0].split("?", 1)[0].strip().lower()
    if "attachments/" in clean:
        return True
    _, ext = posixpath.splitext(clean)
    return ext in ATTACHMENT_EXTS


def extract_links(body: str) -> list[ParsedLink]:
    """Extract Markdown links, wikilinks, and attachment links outside code blocks."""
    cleaned = _INLINE_CODE_RE.sub("", strip_code_fences(body, preserve_newlines=False))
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
        link_type = (
            "attachment"
            if (is_embed or _is_attachment_target(target_part))
            else "wikilink"
        )
        key = (target_part, link_type)
        if key not in seen:
            seen.add(key)
            links.append(
                ParsedLink(
                    raw_target=target_part,
                    link_type=link_type,
                    label=label_part.strip(),
                )
            )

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
        link_type = (
            "attachment"
            if (is_image or _is_attachment_target(dest_no_frag))
            else "md_link"
        )
        key = (dest_no_frag, link_type)
        if key not in seen:
            seen.add(key)
            links.append(
                ParsedLink(raw_target=dest_no_frag, link_type=link_type, label=label)
            )

    return links
