"""Code-fence-aware Markdown section-tree parser and section query resolver."""

from __future__ import annotations

from pathlib import Path
import re

from aiwiki.errors import AmbiguousSectionError, SectionNotFoundError
from aiwiki.fs_utils import extract_top_dir, normalize_rel_path, sha256_text
from aiwiki.parsing.fences import iter_lines_with_fence_state
from aiwiki.parsing.frontmatter import parse_str_list, split_frontmatter_with_offset
from aiwiki.parsing.models import FoldKind, FoldUnit, HeadingNode, OutlineBlock, ParsedDocumentTree
from aiwiki.parsing.normalize import normalize_crlf

_ATX_HEADING_RE = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")


def scan_headings(body_lines: list[str]) -> list[tuple[int, int, str]]:
    """Return `(0_based_body_line_idx, level, title)` skipping fenced code blocks."""
    if not body_lines:
        return []
    found: list[tuple[int, int, str]] = []
    for idx, line, in_fence in iter_lines_with_fence_state("\n".join(body_lines)):
        if in_fence:
            continue
        m_head = _ATX_HEADING_RE.match(line)
        if m_head:
            title = m_head.group(2).strip()
            if title:
                found.append((idx, len(m_head.group(1)), title))
    return found


def _make_fold_unit(
    *, section_key: str, heading_path: str, kind: FoldKind, level: int, title: str,
    start_line: int, end_line: int, raw_text: str, min_summary_chars: int,
    subheadings: list[str] | None = None,
) -> FoldUnit:
    stripped = raw_text.strip()
    char_count = len(stripped)
    return FoldUnit(
        section_key=section_key, heading_path=heading_path, kind=kind, level=level,
        title=title, start_line=start_line, end_line=max(start_line, end_line),
        raw_text=stripped, char_count=char_count,
        needs_summary=char_count >= min_summary_chars, subheadings=list(subheadings or []),
    )


def _trim_blank_tail(body_lines: list[str], floor_idx: int, end_idx: int) -> int:
    eff = max(floor_idx, end_idx)
    while eff > floor_idx and not body_lines[eff].strip():
        eff -= 1
    return eff


def _build_heading_nodes(
    body_lines: list[str],
    raw_headings: list[tuple[int, int, str]],
    body_start_line: int,
    single_top_h1: bool,
) -> list[HeadingNode]:
    """Build HeadingNode objects with exact line spans and breadcrumbs in O(H) time."""
    num_h = len(raw_headings)
    end_body_indices = [len(body_lines) - 1] * num_h
    open_stack: list[int] = []
    for i, (line_idx, level, _) in enumerate(raw_headings):
        while open_stack and raw_headings[open_stack[-1]][1] >= level:
            end_body_indices[open_stack.pop()] = line_idx - 1
        open_stack.append(i)

    anc_stack: list[tuple[int, int, str]] = []
    child_titles_by_idx: list[list[str]] = [[] for _ in range(num_h)]
    seen_paths: dict[str, int] = {}
    nodes: list[HeadingNode] = []

    for i, (line_idx, level, title) in enumerate(raw_headings):
        while anc_stack and anc_stack[-1][1] >= level:
            anc_stack.pop()
        for anc_idx, _, _ in anc_stack:
            child_titles_by_idx[anc_idx].append(title)
        anc_stack.append((i, level, title))

        path_parts = [
            t
            for idx_s, (_, lvl, t) in enumerate(anc_stack)
            if not (single_top_h1 and idx_s == 0 and lvl == 1)
        ]
        base_path = " > ".join(path_parts) if path_parts else title
        count = seen_paths.get(base_path, 0) + 1
        seen_paths[base_path] = count
        unique_path = base_path if count == 1 else f"{base_path} ({count})"

        end_idx = end_body_indices[i]
        direct_end = raw_headings[i + 1][0] - 1 if i + 1 < num_h else len(body_lines) - 1
        eff_end = _trim_blank_tail(body_lines, line_idx, end_idx)
        eff_direct = _trim_blank_tail(body_lines, line_idx, direct_end)
        direct_lines = (
            body_lines[line_idx + 1 : direct_end + 1] if direct_end >= line_idx + 1 else []
        )
        nodes.append(HeadingNode(
            level=level, title=title, heading_path=unique_path,
            start_line=body_start_line + line_idx, end_line=body_start_line + eff_end,
            direct_end_line=body_start_line + eff_direct,
            subtree_text="\n".join(body_lines[line_idx : end_idx + 1]).strip(),
            body_text="\n".join(body_lines[line_idx + 1 : end_idx + 1]).strip(),
            direct_body_text="\n".join(direct_lines).strip(),
        ))

    for i, node in enumerate(nodes):
        node.child_titles = child_titles_by_idx[i]
    return nodes


def _build_lead_unit(
    body_lines: list[str], raw_headings: list[tuple[int, int, str]],
    heading_nodes: list[HeadingNode], body_start_line: int, doc_title: str,
    single_top_h1: bool, min_direct_summary_chars: int,
) -> FoldUnit | None:
    non_h1 = [n for n in heading_nodes if n.level >= 2]
    lead_end = (non_h1[0].start_line - body_start_line) - 1 if non_h1 else len(body_lines) - 1
    lead_start = raw_headings[0][0] + 1 if single_top_h1 and raw_headings else 0
    if lead_end < lead_start:
        return None
    lead_raw = "\n".join(body_lines[lead_start : lead_end + 1]).strip()
    if not lead_raw:
        return None
    return _make_fold_unit(
        section_key="lead", heading_path="导语", kind=FoldKind.LEAD, level=1, title=doc_title,
        start_line=body_start_line + lead_start, end_line=body_start_line + lead_end,
        raw_text=lead_raw, min_summary_chars=min_direct_summary_chars,
    )


def _make_direct_unit(node: HeadingNode, min_direct_summary_chars: int) -> FoldUnit:
    return _make_fold_unit(
        section_key=f"h{node.level}:{node.heading_path}", heading_path=node.heading_path,
        kind=FoldKind.H2_DIRECT, level=node.level, title=node.title,
        start_line=node.start_line, end_line=node.direct_end_line,
        raw_text=node.direct_body_text, min_summary_chars=min_direct_summary_chars,
    )


def _fold_child_node(
    heading_nodes: list[HeadingNode], idx: int, min_h3_summary_chars: int
) -> tuple[FoldUnit, int]:
    child = heading_nodes[idx]
    unit = _make_fold_unit(
        section_key=f"h{child.level}:{child.heading_path}", heading_path=child.heading_path,
        kind=FoldKind.H3_SUBTREE, level=child.level, title=child.title,
        start_line=child.start_line, end_line=child.end_line, raw_text=child.body_text,
        min_summary_chars=min_h3_summary_chars, subheadings=child.child_titles,
    )
    nxt = idx + 1
    while nxt < len(heading_nodes) and heading_nodes[nxt].level > child.level and heading_nodes[nxt].start_line <= child.end_line:
        nxt += 1
    return unit, nxt


def _build_outline_blocks(
    heading_nodes: list[HeadingNode], single_top_h1: bool,
    min_h3_summary_chars: int, min_direct_summary_chars: int,
) -> tuple[list[OutlineBlock], list[FoldUnit]]:
    h2_blocks: list[OutlineBlock] = []
    fold_units: list[FoldUnit] = []
    idx = 0

    while idx < len(heading_nodes):
        node = heading_nodes[idx]
        if node.level == 1:
            if not single_top_h1 and node.direct_body_text:
                unit = _make_direct_unit(node, min_direct_summary_chars)
                fold_units.append(unit)
                h2_blocks.append(OutlineBlock(heading=node, direct_unit=unit))
            idx += 1
            continue

        if node.level == 2:
            direct_unit = _make_direct_unit(node, min_direct_summary_chars) if node.direct_body_text else None
            if direct_unit is not None:
                fold_units.append(direct_unit)
            block = OutlineBlock(heading=node, direct_unit=direct_unit)
            j = idx + 1
            while j < len(heading_nodes) and heading_nodes[j].level > 2 and heading_nodes[j].start_line <= node.end_line:
                child = heading_nodes[j]
                unit, j = _fold_child_node(heading_nodes, j, min_h3_summary_chars)
                fold_units.append(unit)
                block.h3_units.append((child, unit))
            h2_blocks.append(block)
            idx = j
            continue

        orphan_block = OutlineBlock(heading=None, direct_unit=None)
        while idx < len(heading_nodes) and heading_nodes[idx].level >= 3:
            child = heading_nodes[idx]
            unit, idx = _fold_child_node(heading_nodes, idx, min_h3_summary_chars)
            fold_units.append(unit)
            orphan_block.h3_units.append((child, unit))
        h2_blocks.append(orphan_block)

    return h2_blocks, fold_units


def parse_document_tree(
    rel_path: str, raw_text: str, *, min_h3_summary_chars: int = 250, min_direct_summary_chars: int = 350,
) -> ParsedDocumentTree:
    """Parse a Markdown file into its heading tree and L2 progressive-disclosure units."""
    norm_path = normalize_rel_path(rel_path)
    normalized_raw = normalize_crlf(raw_text)
    total_lines = max(1, len(normalized_raw.splitlines()))

    frontmatter, body, body_start_line = split_frontmatter_with_offset(normalized_raw)
    body_lines = body.splitlines()
    raw_headings = scan_headings(body_lines)

    h1_headings = [h for h in raw_headings if h[1] == 1]
    single_top_h1 = len(h1_headings) == 1 and bool(raw_headings) and raw_headings[0][1] == 1
    first_h1 = h1_headings[0][2] if h1_headings else None
    doc_title = str(frontmatter.get("title") or "").strip() or first_h1 or Path(norm_path).stem

    heading_nodes = _build_heading_nodes(body_lines, raw_headings, body_start_line, single_top_h1)
    lead_unit = _build_lead_unit(
        body_lines, raw_headings, heading_nodes, body_start_line,
        doc_title, single_top_h1, min_direct_summary_chars,
    )
    h2_blocks, body_units = _build_outline_blocks(
        heading_nodes, single_top_h1, min_h3_summary_chars, min_direct_summary_chars
    )
    fold_units = ([lead_unit] if lead_unit is not None else []) + body_units
    sig_items = [f"{n.level}:{n.title}" for n in heading_nodes if n.level <= 2]
    return ParsedDocumentTree(
        path=norm_path, top_dir=extract_top_dir(norm_path), title=doc_title,
        aliases=parse_str_list(frontmatter.get("aliases")), tags=parse_str_list(frontmatter.get("tags")),
        frontmatter=frontmatter, raw_text=normalized_raw, body=body,
        body_start_line=body_start_line, total_lines=total_lines, char_count=len(body.strip()),
        structure_sig=sha256_text(f"{doc_title}\n" + "\n".join(sig_items)),
        h2_titles=[n.title for n in heading_nodes if n.level == 2],
        headings=heading_nodes, lead_unit=lead_unit, h2_blocks=h2_blocks,
        fold_units=fold_units,
    )


def _norm_lookup(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _pick_unique(matches: list[HeadingNode], query: str) -> HeadingNode | None:
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise AmbiguousSectionError(query, [n.heading_path for n in matches])
    return None


def resolve_section_node(tree: ParsedDocumentTree, section_query: str) -> HeadingNode:
    """Resolve a section query ('H2 > H3', 'H2', or unique 'H3') to a HeadingNode."""
    q = _norm_lookup(section_query)
    candidates = [
        n for n in tree.headings
        if not (n.level == 1 and len(tree.headings) > 1 and n == tree.headings[0])
    ] or list(tree.headings)
    available = [n.heading_path for n in candidates]
    if not q:
        raise SectionNotFoundError(section_query, tree.path, available)

    if hit := _pick_unique([n for n in candidates if _norm_lookup(n.heading_path) == q], section_query):
        return hit

    if ">" in q:
        q_parts = [p.strip() for p in q.split(">") if p.strip()]
        seg_matches = [
            n for n in candidates
            if len(n_parts := [_norm_lookup(p) for p in n.heading_path.split(">")]) >= len(q_parts)
            and all(qp in tp for qp, tp in zip(q_parts, n_parts[-len(q_parts) :]))
        ]
        if hit := _pick_unique(seg_matches, section_query):
            return hit

    if hit := _pick_unique([n for n in candidates if _norm_lookup(n.title) == q], section_query):
        return hit

    sub_matches = [n for n in candidates if q in _norm_lookup(n.heading_path)]
    if len(sub_matches) == 1:
        return sub_matches[0]
    if len(sub_matches) > 1:
        top = min(sub_matches, key=lambda n: n.level)
        if all(
            m == top or (m.start_line >= top.start_line and m.end_line <= top.end_line and q in _norm_lookup(top.title))
            for m in sub_matches
        ):
            return top
        raise AmbiguousSectionError(section_query, [n.heading_path for n in sub_matches])

    raise SectionNotFoundError(section_query, tree.path, available)
