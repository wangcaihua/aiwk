"""Chinese/English technical BM25 tokenization, profiling, and scoring."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

from aiwiki.settings import SearchSettings
from aiwiki.storage import DocRecord

_ASCII_WORD_RE = re.compile(r"[a-z0-9_+#.-]{2,}")
_ASCII_SIMPLE_RE = re.compile(r"[a-z0-9]+")
_CJK_OR_WORD_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_JIEBA: Any = None


def _get_jieba() -> Any:
    global _JIEBA
    if _JIEBA is None:
        import jieba

        jieba.setLogLevel(20)
        _JIEBA = jieba
    return _JIEBA


def _load_stopwords() -> frozenset[str]:
    sw_path = Path(__file__).resolve().parent.parent / "stopwords_zh.txt"
    words = {
        "的", "了", "和", "与", "及", "或", "在", "是", "对", "中", "为", "等",
        "the", "a", "an", "of", "to", "in", "for", "on", "with", "and", "or", "is", "are",
    }
    if sw_path.is_file():
        for line in sw_path.read_text(encoding="utf-8").splitlines():
            w = line.strip().lower()
            if w:
                words.add(w)
    return frozenset(words)


_STOPWORDS = _load_stopwords()


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize Chinese + English technical text for BM25 indexing/querying."""
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = []
    # Preserve technical ASCII terms (e.g. flashattention2, kv_cache, zero-3, tl.make_block_ptr)
    for m in _ASCII_WORD_RE.finditer(lowered):
        tok = m.group(0).strip("._-")
        if len(tok) >= 2 and tok not in _STOPWORDS:
            tokens.append(tok)
    if _CJK_RE.search(lowered):
        for seg in _get_jieba().cut_for_search(lowered):
            s = seg.strip()
            if not s or s in _STOPWORDS:
                continue
            if _CJK_OR_WORD_RE.fullmatch(s):
                tokens.append(s)
    else:
        for m in _ASCII_SIMPLE_RE.finditer(lowered):
            s = m.group(0)
            if s not in _STOPWORDS:
                tokens.append(s)
    return tokens


def build_bm25_profile(
    *,
    doc_path: str,
    title: str,
    aliases: list[str],
    tags: list[str],
    h2_titles: list[str],
    doc_summary: str,
    settings: SearchSettings | None = None,
) -> dict[str, Any]:
    """Build weighted term-frequency profile for a document's L1 summary record."""
    cfg = settings if settings is not None else SearchSettings()
    tf: dict[str, float] = {}

    def _add(text: str, weight: float) -> None:
        for tok in tokenize_for_bm25(text):
            tf[tok] = tf.get(tok, 0.0) + weight

    stem = Path(doc_path).stem.replace("-", " ").replace("_", " ")
    _add(title, cfg.title_weight)
    _add(stem, cfg.stem_weight)
    for alias in aliases:
        _add(alias, cfg.alias_weight)
    for tag in tags:
        _add(tag, cfg.tag_weight)
    for h2 in h2_titles:
        _add(h2, cfg.h2_weight)
    _add(doc_summary, cfg.summary_weight)

    dl = sum(tf.values())
    compact_tf = {k: round(v, 3) for k, v in tf.items()}
    return {"tf": compact_tf, "dl": round(dl, 3)}


def score_bm25(
    query: str,
    docs: list[DocRecord],
    settings: SearchSettings | None = None,
) -> dict[str, float]:
    """Compute Okapi BM25 scores over pre-indexed L1 DocRecord profiles."""
    scores: dict[str, float] = {d.doc_path: 0.0 for d in docs}
    q_tokens = tokenize_for_bm25(query)
    if not docs or not q_tokens:
        return scores

    cfg = settings if settings is not None else SearchSettings()
    n_docs = len(docs)
    avgdl = sum(float(d.bm25_profile.get("dl") or 0.0) for d in docs) / max(1, n_docs)
    if avgdl <= 0.0:
        avgdl = 1.0

    df: dict[str, int] = {
        qt: sum(1 for d in docs if qt in (d.bm25_profile.get("tf") or {}))
        for qt in set(q_tokens)
    }
    k1 = cfg.bm25_k1
    b = cfg.bm25_b

    for d in docs:
        tf_map: dict[str, float] = d.bm25_profile.get("tf") or {}
        dl = float(d.bm25_profile.get("dl") or 0.0)
        score = 0.0
        for qt in q_tokens:
            f = float(tf_map.get(qt, 0.0))
            if f <= 0.0:
                continue
            n_q = df.get(qt, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = f + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (f * (k1 + 1.0)) / max(1e-9, denom)
        scores[d.doc_path] = score

    return scores
