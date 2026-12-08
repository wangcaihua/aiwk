"""Semantic diff engine: 3-step chunk alignment, sentence-level delta, and cascaded T0/M0/T1a/T1b/T2/T3 classifier."""

from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import jieba

from aiwiki.parser import (
    ParsedChunk,
    ParsedDoc,
    extract_struct_features,
    normalize_chunk_text,
    sha256_text,
)

jieba.setLogLevel(logging.WARNING)

ChunkChangeLevel = Literal["T0", "T1a", "T1b", "T2"]
DocChangeLevel = Literal["T0", "M0", "T1a", "T1b", "T2", "T3"]
ChunkAction = Literal["skip", "bm25_only", "reembed", "insert", "delete"]

# Thresholds aligned with DESIGN.md Section 5.2
T1A_JACCARD_THRESHOLD = 0.90
GRAY_ZONE_LOW = 0.45
T1B_SEMANTIC_THRESHOLD = 0.92
MAX_CHANGE_RATIO = 0.25
MAX_NET_ADDED_CHARS = 120
BIGRAM_ALIGN_MIN_SIM = 0.25
T3_SUBSTANTIVE_RATIO = 0.40


# ---------- Dataclasses ----------


@dataclass
class AlignedChunkPair:
    old_chunk: dict[str, Any] | None
    new_chunk: ParsedChunk | dict[str, Any] | None
    match_type: Literal["exact_h2", "exact_norm_hash", "bigram_match", "added", "deleted"]
    similarity: float = 0.0


@dataclass
class ChangeDecision:
    level: ChunkChangeLevel
    reason: str
    jaccard: float
    old_delta: str = ""
    new_delta: str = ""


@dataclass
class ChunkChangeRecord:
    pair: AlignedChunkPair
    decision: ChangeDecision
    action: ChunkAction


@dataclass
class DocChangePlan:
    doc_path: str
    level: DocChangeLevel
    reason: str
    metadata_changed: bool = False
    links_changed: bool = False
    outline_reorganized: bool = False
    chunk_decisions: list[ChunkChangeRecord] = field(default_factory=list)
    chunks_to_reembed: list[ParsedChunk | dict[str, Any]] = field(default_factory=list)
    chunks_to_update_bm25: list[tuple[dict[str, Any], ParsedChunk | dict[str, Any]]] = field(
        default_factory=list
    )
    chunks_to_delete: list[dict[str, Any]] = field(default_factory=list)
    chunks_unchanged: list[tuple[dict[str, Any], ParsedChunk | dict[str, Any]]] = field(
        default_factory=list
    )


# ---------- Field Access Helpers ----------


def _get_field(chunk: ParsedChunk | dict[str, Any], name: str, default: Any = "") -> Any:
    if isinstance(chunk, dict):
        return chunk.get(name, default)
    return getattr(chunk, name, default)


def _get_chunk_text(chunk: ParsedChunk | dict[str, Any]) -> str:
    if isinstance(chunk, dict):
        return str(chunk.get("text") or chunk.get("anchor_text") or "")
    return chunk.text


def _get_anchor_text(old_chunk: dict[str, Any] | ParsedChunk) -> str:
    if isinstance(old_chunk, dict):
        return str(old_chunk.get("anchor_text") or old_chunk.get("text") or "")
    return old_chunk.text


def _get_norm_sha(chunk: ParsedChunk | dict[str, Any]) -> str:
    sha = _get_field(chunk, "norm_sha256", "")
    if sha:
        return str(sha)
    return sha256_text(normalize_chunk_text(_get_chunk_text(chunk)))


# ---------- Tokenization & N-gram Jaccard ----------

_TOKEN_SEGMENT_RE = re.compile(
    r"[\u4e00-\u9fff]+|[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*"
)
_CJK_ONLY_RE = re.compile(r"^[\u4e00-\u9fff]+$")


def _tokenize_jieba(text: str) -> list[str]:
    """Mixed CJK/ASCII tokenizer preserving hyphenated identifiers (e.g. Pre-Norm, FP8)."""
    tokens: list[str] = []
    for seg in _TOKEN_SEGMENT_RE.findall(text):
        if _CJK_ONLY_RE.match(seg):
            for w in jieba.cut(seg):
                w = w.strip()
                if w:
                    tokens.append(w)
        else:
            tokens.append(seg.lower())
    return tokens


def _char_bigrams(text: str) -> set[str]:
    compact = re.sub(r"\s+", "", normalize_chunk_text(text).lower())
    if len(compact) < 2:
        return {compact} if compact else set()
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def _set_jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def hybrid_token_jaccard(text_a: str, text_b: str) -> float:
    """Compute jieba 1-gram + 2-gram hybrid Jaccard similarity (order-sensitive)."""
    j1, j2 = _token_j1_j2(text_a, text_b)
    return 0.5 * j1 + 0.5 * j2


def _token_j1_j2(text_a: str, text_b: str) -> tuple[float, float]:
    toks_a = _tokenize_jieba(text_a)
    toks_b = _tokenize_jieba(text_b)
    if not toks_a and not toks_b:
        return 1.0, 1.0
    if not toks_a or not toks_b:
        return 0.0, 0.0

    j1 = _set_jaccard(set(toks_a), set(toks_b))
    if len(toks_a) >= 2 and len(toks_b) >= 2:
        bg_a = {(toks_a[i], toks_a[i + 1]) for i in range(len(toks_a) - 1)}
        bg_b = {(toks_b[i], toks_b[i + 1]) for i in range(len(toks_b) - 1)}
        j2 = _set_jaccard(bg_a, bg_b)
    else:
        j2 = j1
    return j1, j2


# ---------- Step 1: 3-Step Chunk Alignment ----------


def align_chunks(
    old_chunks: list[dict[str, Any]],
    new_chunks: list[ParsedChunk | dict[str, Any]],
) -> list[AlignedChunkPair]:
    """3-step chunk alignment:
    1. Exact h2_title match (tie-broken by norm_sha256 then seq)
    2. Exact norm_sha256 match (captures pure heading rename / section reorder)
    3. 2-gram overlap greedy bipartite match (captures heading rename + minor body tweak)
    """
    unmatched_old = list(range(len(old_chunks)))
    unmatched_new = list(range(len(new_chunks)))
    pairs: list[AlignedChunkPair] = []

    # Step 1: Exact h2_title match
    old_by_h2: dict[str, list[int]] = {}
    for oi in unmatched_old:
        h2 = str(_get_field(old_chunks[oi], "h2_title", ""))
        old_by_h2.setdefault(h2, []).append(oi)

    new_by_h2: dict[str, list[int]] = {}
    for ni in unmatched_new:
        h2 = str(_get_field(new_chunks[ni], "h2_title", ""))
        new_by_h2.setdefault(h2, []).append(ni)

    matched_old_set: set[int] = set()
    matched_new_set: set[int] = set()

    for h2, old_indices in old_by_h2.items():
        new_indices = new_by_h2.get(h2)
        if not new_indices:
            continue
        rem_old = list(old_indices)
        rem_new = list(new_indices)

        # Within same h2_title, pair identical norm_sha256 first
        for oi in list(rem_old):
            osha = _get_norm_sha(old_chunks[oi])
            for ni in list(rem_new):
                if _get_norm_sha(new_chunks[ni]) == osha:
                    pairs.append(
                        AlignedChunkPair(
                            old_chunk=old_chunks[oi],
                            new_chunk=new_chunks[ni],
                            match_type="exact_h2",
                            similarity=1.0,
                        )
                    )
                    matched_old_set.add(oi)
                    matched_new_set.add(ni)
                    rem_old.remove(oi)
                    rem_new.remove(ni)
                    break

        # Pair remaining chunks with same h2_title in order
        for oi, ni in zip(rem_old, rem_new):
            pairs.append(
                AlignedChunkPair(
                    old_chunk=old_chunks[oi],
                    new_chunk=new_chunks[ni],
                    match_type="exact_h2",
                    similarity=1.0,
                )
            )
            matched_old_set.add(oi)
            matched_new_set.add(ni)

    unmatched_old = [i for i in unmatched_old if i not in matched_old_set]
    unmatched_new = [i for i in unmatched_new if i not in matched_new_set]

    # Step 2: Exact norm_sha256 match (heading rename / section reorder)
    new_by_sha: dict[str, list[int]] = {}
    for ni in unmatched_new:
        new_by_sha.setdefault(_get_norm_sha(new_chunks[ni]), []).append(ni)

    for oi in list(unmatched_old):
        osha = _get_norm_sha(old_chunks[oi])
        candidates = new_by_sha.get(osha)
        if candidates:
            ni = candidates.pop(0)
            pairs.append(
                AlignedChunkPair(
                    old_chunk=old_chunks[oi],
                    new_chunk=new_chunks[ni],
                    match_type="exact_norm_hash",
                    similarity=1.0,
                )
            )
            matched_old_set.add(oi)
            matched_new_set.add(ni)

    unmatched_old = [i for i in unmatched_old if i not in matched_old_set]
    unmatched_new = [i for i in unmatched_new if i not in matched_new_set]

    # Step 3: 2-gram overlap greedy maximum-weight bipartite match
    if unmatched_old and unmatched_new:
        old_bg = {oi: _char_bigrams(_get_anchor_text(old_chunks[oi])) for oi in unmatched_old}
        new_bg = {ni: _char_bigrams(_get_chunk_text(new_chunks[ni])) for ni in unmatched_new}
        scored: list[tuple[float, int, int]] = []
        for oi in unmatched_old:
            for ni in unmatched_new:
                sim = _set_jaccard(old_bg[oi], new_bg[ni])
                if sim >= BIGRAM_ALIGN_MIN_SIM:
                    scored.append((sim, oi, ni))
        scored.sort(key=lambda x: x[0], reverse=True)
        for sim, oi, ni in scored:
            if oi in matched_old_set or ni in matched_new_set:
                continue
            pairs.append(
                AlignedChunkPair(
                    old_chunk=old_chunks[oi],
                    new_chunk=new_chunks[ni],
                    match_type="bigram_match",
                    similarity=sim,
                )
            )
            matched_old_set.add(oi)
            matched_new_set.add(ni)

    unmatched_old = [i for i in unmatched_old if i not in matched_old_set]
    unmatched_new = [i for i in unmatched_new if i not in matched_new_set]

    for oi in unmatched_old:
        pairs.append(
            AlignedChunkPair(
                old_chunk=old_chunks[oi],
                new_chunk=None,
                match_type="deleted",
                similarity=0.0,
            )
        )
    for ni in unmatched_new:
        pairs.append(
            AlignedChunkPair(
                old_chunk=None,
                new_chunk=new_chunks[ni],
                match_type="added",
                similarity=0.0,
            )
        )

    # Sort deterministically by new seq (then old seq for deleted)
    def _sort_key(p: AlignedChunkPair) -> tuple[int, int]:
        if p.new_chunk is not None:
            return (0, int(_get_field(p.new_chunk, "seq", 0)))
        return (1, int(_get_field(p.old_chunk, "seq", 0)))

    pairs.sort(key=_sort_key)
    return pairs


# ---------- Step 2: Sentence-Level Delta ----------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])|(?<=\.)\s+|\n+")


def _split_sentences(text: str) -> list[str]:
    parts = _SENTENCE_SPLIT_RE.split(text.replace("\r\n", "\n"))
    return [p.strip() for p in parts if p and p.strip()]


def extract_sentence_delta(anchor_text: str, new_text: str) -> tuple[str, str]:
    """Extract only the sentences that changed between anchor_text and new_text."""
    old_sents = _split_sentences(anchor_text)
    new_sents = _split_sentences(new_text)
    old_norm_sents = [normalize_chunk_text(s) for s in old_sents]
    new_norm_sents = [normalize_chunk_text(s) for s in new_sents]

    sm = difflib.SequenceMatcher(None, old_norm_sents, new_norm_sents)
    old_changed: list[str] = []
    new_changed: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        old_changed.extend(old_sents[i1:i2])
        new_changed.extend(new_sents[j1:j2])

    return " ".join(old_changed).strip(), " ".join(new_changed).strip()


# ---------- Step 3: Cascaded Chunk Classifier ----------


def _format_feature_diff(old_vals: list[str], new_vals: list[str]) -> str:
    old_clean = [v.split(":", 1)[-1] for v in old_vals]
    new_clean = [v.split(":", 1)[-1] for v in new_vals]
    removed = [v for v in old_clean if v not in new_clean]
    added = [v for v in new_clean if v not in old_clean]
    if removed or added:
        left = ",".join(removed[:3]) or "∅"
        right = ",".join(added[:3]) or "∅"
        return f"{left}→{right}"
    return f"{','.join(old_clean[:3])}→{','.join(new_clean[:3])}"


def classify_chunk_change(
    old_chunk: dict[str, Any],
    new_chunk: ParsedChunk | dict[str, Any],
    known_entities: set[str] | None = None,
    semantic_sim_fn: Callable[[str, str], float] | None = None,
) -> ChangeDecision:
    """Classify a single aligned chunk change into T0 | T1a | T1b | T2 with human-readable reason."""
    anchor_text = _get_anchor_text(old_chunk)
    new_text = _get_chunk_text(new_chunk)
    anchor_norm = normalize_chunk_text(anchor_text)
    new_norm = normalize_chunk_text(new_text)

    # Stage 0: L0 format / whitespace / punctuation / section move invariance
    if _get_norm_sha(old_chunk) == _get_norm_sha(new_chunk) or anchor_norm == new_norm:
        old_h2 = str(_get_field(old_chunk, "h2_title", ""))
        new_h2 = str(_get_field(new_chunk, "h2_title", ""))
        old_seq = int(_get_field(old_chunk, "seq", 0))
        new_seq = int(_get_field(new_chunk, "seq", 0))
        if old_h2 != new_h2:
            reason = f"T0: 仅章节标题微调({old_h2}→{new_h2})，正文归一化哈希一致"
        elif old_seq != new_seq:
            reason = "T0: 仅章节移动，正文归一化哈希一致"
        else:
            reason = "T0: 归一化哈希一致(仅格式/空白/标点调整)"
        return ChangeDecision(level="T0", reason=reason, jaccard=1.0)

    # Sentence-level delta against anchor_text (prevents length dilution & cumulative drift)
    old_delta, new_delta = extract_sentence_delta(anchor_text, new_text)
    if normalize_chunk_text(old_delta) == normalize_chunk_text(new_delta):
        return ChangeDecision(
            level="T0",
            reason="T0: 句级归一化一致(仅格式/空白/标点调整)",
            jaccard=1.0,
        )

    # Stage 1: 4 hard semantic triggers on full anchor_text vs new_text
    # (Running on full texts guarantees multi-line fenced code blocks and $$...$$ display math
    # never lose their delimiters when sentence-splitting on newlines; unchanged content cancels out.)
    old_feat = extract_struct_features(anchor_text, known_entities=known_entities)
    new_feat = extract_struct_features(new_text, known_entities=known_entities)

    if old_feat["math_numbers"] != new_feat["math_numbers"]:
        diff_str = _format_feature_diff(old_feat["math_numbers"], new_feat["math_numbers"])
        return ChangeDecision(
            level="T2",
            reason=f"T2: 触发数字/公式红线 {diff_str}",
            jaccard=hybrid_token_jaccard(old_delta, new_delta),
            old_delta=old_delta,
            new_delta=new_delta,
        )

    if old_feat["code_ops"] != new_feat["code_ops"]:
        diff_str = _format_feature_diff(old_feat["code_ops"], new_feat["code_ops"])
        return ChangeDecision(
            level="T2",
            reason=f"T2: 触发代码/关系符红线 {diff_str}",
            jaccard=hybrid_token_jaccard(old_delta, new_delta),
            old_delta=old_delta,
            new_delta=new_delta,
        )

    if old_feat["negation_modality"] != new_feat["negation_modality"]:
        diff_str = _format_feature_diff(
            old_feat["negation_modality"], new_feat["negation_modality"]
        )
        return ChangeDecision(
            level="T2",
            reason=f"T2: 触发否定/情态词红线 {diff_str}",
            jaccard=hybrid_token_jaccard(old_delta, new_delta),
            old_delta=old_delta,
            new_delta=new_delta,
        )

    if old_feat["entities"] != new_feat["entities"]:
        diff_str = _format_feature_diff(old_feat["entities"], new_feat["entities"])
        return ChangeDecision(
            level="T2",
            reason=f"T2: 触发实体红线 {diff_str}",
            jaccard=hybrid_token_jaccard(old_delta, new_delta),
            old_delta=old_delta,
            new_delta=new_delta,
        )

    # Stage 1b: Volume / cumulative drift threshold against anchor_text
    sm_chars = difflib.SequenceMatcher(None, anchor_norm, new_norm)
    changed_chars = sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in sm_chars.get_opcodes()
        if tag != "equal"
    )
    change_ratio = changed_chars / max(len(anchor_norm), 1)
    net_added = len(new_norm) - len(anchor_norm)
    j1, j2 = _token_j1_j2(old_delta, new_delta)
    jaccard = 0.5 * j1 + 0.5 * j2

    if change_ratio > MAX_CHANGE_RATIO or net_added > MAX_NET_ADDED_CHARS:
        return ChangeDecision(
            level="T2",
            reason=f"T2: 相对锚点改动幅度超阈(占比 {change_ratio:.0%}, 净增 {net_added:+d} 字)",
            jaccard=jaccard,
            old_delta=old_delta,
            new_delta=new_delta,
        )

    # Stage 2: jieba 1-gram + 2-gram hybrid Jaccard >= 0.90 -> T1a
    # Also allow strict 1-2 char typo fix anywhere in a normal sentence when no hard triggers fired and j2 >= 0.65
    old_delta_norm = normalize_chunk_text(old_delta)
    new_delta_norm = normalize_chunk_text(new_delta)
    sm_delta = difflib.SequenceMatcher(None, old_delta_norm, new_delta_norm)
    delta_char_ratio = sm_delta.ratio()
    delta_changed_chars = sum(
        max(i2 - i1, j2_ - j1_)
        for tag, i1, i2, j1_, j2_ in sm_delta.get_opcodes()
        if tag != "equal"
    )
    if round(jaccard, 2) >= T1A_JACCARD_THRESHOLD:
        return ChangeDecision(
            level="T1a",
            reason=f"T1a: 局部 1/2-gram Jaccard={jaccard:.2f}",
            jaccard=jaccard,
            old_delta=old_delta,
            new_delta=new_delta,
        )
    if delta_changed_chars <= 2 and delta_char_ratio >= 0.95 and j2 >= 0.65:
        return ChangeDecision(
            level="T1a",
            reason=f"T1a: 极小错字修正(1/2-gram={jaccard:.2f}, 字符相似度={delta_char_ratio:.2f})",
            jaccard=max(jaccard, delta_char_ratio),
            old_delta=old_delta,
            new_delta=new_delta,
        )

    # Stage 3: Gray zone (0.45 ~ 0.90) with optional local semantic similarity scorer
    if jaccard >= GRAY_ZONE_LOW and semantic_sim_fn is not None:
        sim = float(semantic_sim_fn(old_delta, new_delta))
        if sim >= T1B_SEMANTIC_THRESHOLD:
            return ChangeDecision(
                level="T1b",
                reason=f"T1b: 灰区语义等价(sim={sim:.2f}, jaccard={jaccard:.2f})",
                jaccard=jaccard,
                old_delta=old_delta,
                new_delta=new_delta,
            )
        return ChangeDecision(
            level="T2",
            reason=f"T2: 灰区语义异动(sim={sim:.2f}, jaccard={jaccard:.2f})",
            jaccard=jaccard,
            old_delta=old_delta,
            new_delta=new_delta,
        )

    return ChangeDecision(
        level="T2",
        reason=f"T2: 局部 1/2-gram Jaccard={jaccard:.2f} 低于 {T1A_JACCARD_THRESHOLD:.2f}",
        jaccard=jaccard,
        old_delta=old_delta,
        new_delta=new_delta,
    )


# ---------- Step 4: Document-Level Classification ----------


def _detect_metadata_changed(old_doc: dict[str, Any] | None, new_doc: ParsedDoc) -> bool:
    if old_doc is None:
        return True
    if str(old_doc.get("title") or "") != new_doc.title:
        return True
    if str(old_doc.get("status") or "active") != new_doc.status:
        return True
    if list(old_doc.get("aliases") or []) != list(new_doc.aliases):
        return True
    old_fm = old_doc.get("frontmatter") or {}
    if old_fm != new_doc.frontmatter:
        return True
    return False


def _detect_links_changed(
    old_links: list[dict[str, Any]] | None,
    new_doc: ParsedDoc,
) -> bool:
    if old_links is None:
        return False
    old_set = {(str(l["raw_target"]), str(l["link_type"])) for l in old_links}
    new_set = {(l.raw_target, l.link_type) for l in new_doc.links}
    return old_set != new_set


def classify_document_change(
    old_doc: dict[str, Any] | None,
    old_chunks: list[dict[str, Any]],
    new_doc: ParsedDoc,
    known_entities: set[str] | None = None,
    semantic_sim_fn: Callable[[str, str], float] | None = None,
    old_links: list[dict[str, Any]] | None = None,
) -> DocChangePlan:
    """Classify a document update into T0 | M0 | T1a | T1b | T2 | T3 and build an execution plan."""
    pairs = align_chunks(old_chunks, new_doc.chunks)
    chunk_decisions: list[ChunkChangeRecord] = []
    chunks_to_reembed: list[ParsedChunk | dict[str, Any]] = []
    chunks_to_update_bm25: list[tuple[dict[str, Any], ParsedChunk | dict[str, Any]]] = []
    chunks_to_delete: list[dict[str, Any]] = []
    chunks_unchanged: list[tuple[dict[str, Any], ParsedChunk | dict[str, Any]]] = []

    substantive_count = 0
    has_t1a = False
    has_t1b = False

    for pair in pairs:
        if pair.match_type == "added" and pair.new_chunk is not None:
            dec = ChangeDecision(level="T2", reason="T2: 新增章节 Chunk", jaccard=0.0)
            chunk_decisions.append(ChunkChangeRecord(pair=pair, decision=dec, action="insert"))
            chunks_to_reembed.append(pair.new_chunk)
            substantive_count += 1
        elif pair.match_type == "deleted" and pair.old_chunk is not None:
            dec = ChangeDecision(level="T2", reason="T2: 删除章节 Chunk", jaccard=0.0)
            chunk_decisions.append(ChunkChangeRecord(pair=pair, decision=dec, action="delete"))
            chunks_to_delete.append(pair.old_chunk)
            substantive_count += 1
        elif pair.old_chunk is not None and pair.new_chunk is not None:
            dec = classify_chunk_change(
                pair.old_chunk,
                pair.new_chunk,
                known_entities=known_entities,
                semantic_sim_fn=semantic_sim_fn,
            )
            if dec.level == "T0":
                action: ChunkAction = "skip"
                chunks_unchanged.append((pair.old_chunk, pair.new_chunk))
            elif dec.level == "T1a":
                action = "bm25_only"
                chunks_to_update_bm25.append((pair.old_chunk, pair.new_chunk))
                has_t1a = True
            elif dec.level == "T1b":
                action = "bm25_only"
                chunks_to_update_bm25.append((pair.old_chunk, pair.new_chunk))
                has_t1b = True
            else:
                action = "reembed"
                chunks_to_reembed.append(pair.new_chunk)
                substantive_count += 1
            chunk_decisions.append(ChunkChangeRecord(pair=pair, decision=dec, action=action))

    metadata_changed = _detect_metadata_changed(old_doc, new_doc)
    links_changed = _detect_links_changed(old_links, new_doc)

    # Detect H2 outline reorganization (ignoring pure T0 reorders)
    old_h2_set = {str(_get_field(c, "h2_title", "")) for c in old_chunks}
    new_h2_set = {c.h2_title for c in new_doc.chunks}
    h2_jaccard = _set_jaccard(old_h2_set, new_h2_set)
    outline_reorganized = (
        substantive_count > 0
        and len(old_h2_set | new_h2_set) >= 2
        and h2_jaccard < 0.60
    )

    total_chunks = max(len(old_chunks), len(new_doc.chunks), 1)
    substantive_ratio = substantive_count / total_chunks

    if (substantive_count >= 2 and substantive_ratio > T3_SUBSTANTIVE_RATIO) or outline_reorganized:
        level: DocChangeLevel = "T3"
        reason = (
            f"T3: 结构性/大幅异动({substantive_count}/{total_chunks} Chunks 异动, "
            f"H2 重合度={h2_jaccard:.2f})"
        )
    elif substantive_count > 0:
        level = "T2"
        t2_reasons = [
            r.decision.reason
            for r in chunk_decisions
            if r.action in ("reembed", "insert", "delete")
        ]
        reason = "; ".join(t2_reasons[:3])
    elif has_t1b:
        level = "T1b"
        reason = "T1b: 存在同义不同形改写，仅更新 BM25"
    elif has_t1a:
        level = "T1a"
        reason = "T1a: 存在错字/微调，仅更新 BM25"
    elif metadata_changed or links_changed:
        level = "M0"
        reason = "M0: 仅 frontmatter 元数据或链接变更，0 嵌入更新 payload"
    else:
        level = "T0"
        reason = "T0: 仅格式/空白/标点或章节移动，跳过索引更新"

    return DocChangePlan(
        doc_path=new_doc.path,
        level=level,
        reason=reason,
        metadata_changed=metadata_changed,
        links_changed=links_changed,
        outline_reorganized=outline_reorganized,
        chunk_decisions=chunk_decisions,
        chunks_to_reembed=chunks_to_reembed,
        chunks_to_update_bm25=chunks_to_update_bm25,
        chunks_to_delete=chunks_to_delete,
        chunks_unchanged=chunks_unchanged,
    )
