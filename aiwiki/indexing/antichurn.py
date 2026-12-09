"""Anti-churn similarity checks, red-line gating, and L2 section matching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import difflib

from aiwiki.parsing import FoldUnit, has_redline_change
from aiwiki.settings import IndexingSettings
from aiwiki.storage import SectionRecord


def _strip_common_affixes(a: str, b: str) -> tuple[int, int, str, str]:
    la, lb = len(a), len(b)
    limit = min(la, lb)
    prefix = 0
    while prefix < limit and a[prefix] == b[prefix]:
        prefix += 1
    suffix = 0
    while suffix < (limit - prefix) and a[la - 1 - suffix] == b[lb - 1 - suffix]:
        suffix += 1
    return prefix, suffix, a[prefix : la - suffix], b[prefix : lb - suffix]


def text_similarity(a: str, b: str) -> float:
    """Fast similarity stripping exact common prefix/suffix before SequenceMatcher."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    prefix, suffix, mid_a, mid_b = _strip_common_affixes(a, b)
    sm = difflib.SequenceMatcher(None, mid_a, mid_b, autojunk=False)
    mid_matches = sum(blk.size for blk in sm.get_matching_blocks())
    return (2.0 * (prefix + suffix + mid_matches)) / (len(a) + len(b))


def check_similarity_threshold(
    anchor_text: str,
    current_text: str,
    *,
    min_similarity: float = 0.88,
    max_len_delta: float = 0.15,
) -> float | None:
    """Return exact similarity >= min_similarity, or None if pruned or below threshold."""
    if anchor_text == current_text:
        return 1.0
    if not anchor_text or not current_text:
        return None
    la, lb = len(anchor_text), len(current_text)
    if abs(lb - la) / max(la, 1) > max_len_delta:
        return None

    prefix, suffix, mid_a, mid_b = _strip_common_affixes(anchor_text, current_text)
    sm = difflib.SequenceMatcher(None, mid_a, mid_b, autojunk=False)
    total_len = la + lb
    mid_len_half = (len(mid_a) + len(mid_b)) / 2.0

    real_quick_ub = (2.0 * (prefix + suffix + sm.real_quick_ratio() * mid_len_half)) / total_len
    if real_quick_ub < min_similarity:
        return None

    quick_ub = (2.0 * (prefix + suffix + sm.quick_ratio() * mid_len_half)) / total_len
    if quick_ub < min_similarity:
        return None

    mid_matches = sum(blk.size for blk in sm.get_matching_blocks())
    sim = (2.0 * (prefix + suffix + mid_matches)) / total_len
    return sim if sim >= min_similarity else None


def is_minor_text_edit(
    anchor_norm_text: str,
    current_norm_text: str,
    *,
    min_similarity: float = 0.88,
    max_len_delta: float = 0.15,
    check_redlines: bool = True,
) -> bool:
    """Return True iff current_norm_text is a minor prose edit without red-line diffs."""
    if check_similarity_threshold(
        anchor_norm_text,
        current_norm_text,
        min_similarity=min_similarity,
        max_len_delta=max_len_delta,
    ) is None:
        return False
    if check_redlines and has_redline_change(anchor_norm_text, current_norm_text)[0]:
        return False
    return True


@dataclass
class IndexStats:
    """Aggregated L2/L1 indexing counters."""

    sections_summarized: int = 0
    sections_reused_exact: int = 0
    sections_reused_minor: int = 0
    sections_reused_fuzzy_move: int = 0
    sections_redline_vetoed: int = 0
    sections_inline_short: int = 0
    l1_summaries_generated: int = 0
    l1_embeddings_generated: int = 0

    def to_dict(self) -> dict[str, int]:
        """Return counters as a plain dictionary."""
        return asdict(self)

    def add_inplace(self, other: IndexStats) -> None:
        """Accumulate counters from another IndexStats instance."""
        self.sections_summarized += other.sections_summarized
        self.sections_reused_exact += other.sections_reused_exact
        self.sections_reused_minor += other.sections_reused_minor
        self.sections_reused_fuzzy_move += other.sections_reused_fuzzy_move
        self.sections_redline_vetoed += other.sections_redline_vetoed
        self.sections_inline_short += other.sections_inline_short
        self.l1_summaries_generated += other.l1_summaries_generated
        self.l1_embeddings_generated += other.l1_embeddings_generated


class SectionMatcher:
    """Matches current FoldUnits against cached SectionRecords without churn."""

    def __init__(
        self,
        old_sections: dict[str, SectionRecord],
        has_existing_doc: bool,
        indexing: IndexingSettings | None = None,
    ) -> None:
        cfg = indexing if indexing is not None else IndexingSettings()
        self._old = old_sections
        self._has_existing_doc = has_existing_doc
        self._min_sim = cfg.minor_edit_similarity_min
        self._max_len_delta = cfg.minor_edit_len_delta_max
        self._claimed: set[str] = set()
        self.matched: dict[str, SectionRecord] = {}
        self.stats = IndexStats()
        self.inline_substantive_changed = False

    def _reused_record(self, unit: FoldUnit, old: SectionRecord) -> SectionRecord:
        return SectionRecord(
            section_key=unit.section_key,
            heading_path=unit.heading_path,
            level=unit.level,
            anchor_norm_sha=old.anchor_norm_sha,
            anchor_norm_text=old.anchor_norm_text,
            char_count=unit.char_count,
            is_summarized=True,
            summary=old.summary,
            raw_text=unit.raw_text,
            embedding_blob=old.embedding_blob,
        )

    def _inline_record(
        self, unit: FoldUnit, old: SectionRecord | None = None
    ) -> SectionRecord:
        reused_blob = (
            old.embedding_blob
            if (
                old is not None
                and not old.is_summarized
                and old.anchor_norm_sha == unit.norm_sha256
            )
            else None
        )
        return SectionRecord(
            section_key=unit.section_key,
            heading_path=unit.heading_path,
            level=unit.level,
            anchor_norm_sha=unit.norm_sha256,
            anchor_norm_text=unit.norm_text,
            char_count=unit.char_count,
            is_summarized=False,
            summary=unit.raw_text,
            raw_text=unit.raw_text,
            embedding_blob=reused_blob,
        )

    def _pass1_inline_and_exact_same_path(
        self, units: list[FoldUnit]
    ) -> tuple[list[FoldUnit], list[FoldUnit]]:
        pending_inline: list[FoldUnit] = []
        pending_long: list[FoldUnit] = []
        for unit in units:
            old_sec = self._old.get(unit.section_key)
            if not unit.needs_summary:
                self.stats.sections_inline_short += 1
                if (
                    old_sec is not None
                    and unit.section_key not in self._claimed
                    and not old_sec.is_summarized
                    and old_sec.anchor_norm_sha == unit.norm_sha256
                ):
                    self._claimed.add(unit.section_key)
                    self.matched[unit.section_key] = self._inline_record(unit, old_sec)
                else:
                    pending_inline.append(unit)
                continue

            if (
                old_sec is not None
                and unit.section_key not in self._claimed
                and old_sec.is_summarized
                and old_sec.anchor_norm_sha == unit.norm_sha256
            ):
                self._claimed.add(unit.section_key)
                self.stats.sections_reused_exact += 1
                self.matched[unit.section_key] = self._reused_record(unit, old_sec)
                continue
            pending_long.append(unit)
        return pending_inline, pending_long

    def _pass1a_inline_exact_sha_moves(self, pending_inline: list[FoldUnit]) -> None:
        if not pending_inline:
            return
        unclaimed_inline_by_sha: dict[str, list[tuple[str, SectionRecord]]] = {}
        for old_k, old_s in self._old.items():
            if old_k not in self._claimed and not old_s.is_summarized and old_s.anchor_norm_sha:
                unclaimed_inline_by_sha.setdefault(old_s.anchor_norm_sha, []).append((old_k, old_s))

        still_pending_inline: list[FoldUnit] = []
        for unit in pending_inline:
            hit = next(
                (
                    (ok, os_row)
                    for ok, os_row in unclaimed_inline_by_sha.get(unit.norm_sha256, [])
                    if ok not in self._claimed
                ),
                None,
            )
            if hit is not None:
                matched_key, moved_sec = hit
                self._claimed.add(matched_key)
                self.matched[unit.section_key] = self._inline_record(unit, moved_sec)
            else:
                still_pending_inline.append(unit)

        for unit in still_pending_inline:
            same_old = self._old.get(unit.section_key)
            if same_old is not None and unit.section_key not in self._claimed:
                self._claimed.add(unit.section_key)
                if self._has_existing_doc and not is_minor_text_edit(
                    same_old.anchor_norm_text,
                    unit.norm_text,
                    min_similarity=self._min_sim,
                    max_len_delta=self._max_len_delta,
                ):
                    self.inline_substantive_changed = True
                self.matched[unit.section_key] = self._inline_record(unit, same_old)
            else:
                if self._has_existing_doc:
                    self.inline_substantive_changed = True
                self.matched[unit.section_key] = self._inline_record(unit, None)

    def _pass1b_exact_sha_moves(self, pending: list[FoldUnit]) -> list[FoldUnit]:
        unclaimed_by_sha: dict[str, list[tuple[str, SectionRecord]]] = {}
        for old_k, old_s in self._old.items():
            if old_k not in self._claimed and old_s.is_summarized and old_s.summary:
                unclaimed_by_sha.setdefault(old_s.anchor_norm_sha, []).append((old_k, old_s))

        still_pending: list[FoldUnit] = []
        for unit in pending:
            hit = next(
                (
                    (ok, os_row)
                    for ok, os_row in unclaimed_by_sha.get(unit.norm_sha256, [])
                    if ok not in self._claimed
                ),
                None,
            )
            if hit is not None:
                matched_key, moved_sec = hit
                self._claimed.add(matched_key)
                self.stats.sections_reused_exact += 1
                self.matched[unit.section_key] = self._reused_record(unit, moved_sec)
            else:
                still_pending.append(unit)
        return still_pending

    def _find_best_fuzzy_move(self, unit: FoldUnit) -> tuple[str, SectionRecord] | None:
        best_sim = 0.0
        best: tuple[str, SectionRecord] | None = None
        for ok, os_row in self._old.items():
            if ok in self._claimed or not os_row.is_summarized or not os_row.anchor_norm_text:
                continue
            sim = check_similarity_threshold(
                os_row.anchor_norm_text,
                unit.norm_text,
                min_similarity=self._min_sim,
                max_len_delta=self._max_len_delta,
            )
            if sim is not None and sim > best_sim:
                best_sim = sim
                best = (ok, os_row)
        return best

    def _pass2_minor_and_fuzzy_moves(self, pending: list[FoldUnit]) -> list[FoldUnit]:
        dirty: list[FoldUnit] = []
        for unit in pending:
            same_old = self._old.get(unit.section_key)
            cand_key: str | None = None
            cand_sec: SectionRecord | None = None
            is_fuzzy_move = False

            if (
                same_old is not None
                and unit.section_key not in self._claimed
                and same_old.is_summarized
                and same_old.anchor_norm_text
            ):
                sim = check_similarity_threshold(
                    same_old.anchor_norm_text,
                    unit.norm_text,
                    min_similarity=self._min_sim,
                    max_len_delta=self._max_len_delta,
                )
                if sim is not None:
                    cand_key, cand_sec = unit.section_key, same_old
                else:
                    self._claimed.add(unit.section_key)
            else:
                best = self._find_best_fuzzy_move(unit)
                if best is not None:
                    cand_key, cand_sec = best
                    is_fuzzy_move = True

            if cand_sec is None or cand_key is None:
                dirty.append(unit)
                continue

            self._claimed.add(cand_key)
            if has_redline_change(cand_sec.anchor_norm_text, unit.norm_text)[0]:
                self.stats.sections_redline_vetoed += 1
                dirty.append(unit)
                continue

            if is_fuzzy_move:
                self.stats.sections_reused_fuzzy_move += 1
            else:
                self.stats.sections_reused_minor += 1
            self.matched[unit.section_key] = self._reused_record(unit, cand_sec)
        return dirty

    def match(self, units: list[FoldUnit]) -> list[FoldUnit]:
        """Run Pass 1, 1a, 1b, and 2 across units and return units requiring LLM summarization."""
        pending_inline, pending_long = self._pass1_inline_and_exact_same_path(units)
        self._pass1a_inline_exact_sha_moves(pending_inline)
        still_pending = self._pass1b_exact_sha_moves(pending_long)
        return self._pass2_minor_and_fuzzy_moves(still_pending)

    def deleted_keys(self) -> set[str]:
        """Return old section keys that were not claimed by any current unit."""
        return set(self._old.keys()) - self._claimed
