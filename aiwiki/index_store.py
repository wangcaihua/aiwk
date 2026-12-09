"""Lightweight SQLite cache for L1/L2 summaries and L1 hybrid (Dense + BM25) search.

Replaces legacy Qdrant, fastembed, and complex multi-table StateDB with a single
lock-free SQLite file (.aiwiki/index.db) that is 100% derived from Markdown.
"""

from __future__ import annotations

from array import array
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable

import jieba

from aiwiki.embeddings import embed_text
from aiwiki.parser import normalize_rel_path

INDEX_DB_REL_PATH = Path(".aiwiki") / "index.db"

_ASCII_WORD_RE = re.compile(r"[a-z0-9_+#.-]{2,}")
_CJK_OR_WORD_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")

# Silence noisy jieba startup logs
jieba.setLogLevel(20)


def _load_stopwords() -> frozenset[str]:
    sw_path = Path(__file__).with_name("stopwords_zh.txt")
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


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    for seg in jieba.cut_for_search(lowered):
        s = seg.strip()
        if not s or s in _STOPWORDS:
            continue
        if _CJK_OR_WORD_RE.fullmatch(s):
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
) -> dict[str, Any]:
    """Build weighted term-frequency profile for a document's L1 summary record."""
    tf: dict[str, float] = {}

    def _add(text: str, weight: float) -> None:
        for tok in tokenize_for_bm25(text):
            tf[tok] = tf.get(tok, 0.0) + weight

    stem = Path(doc_path).stem.replace("-", " ").replace("_", " ")
    _add(title, 2.5)
    _add(stem, 2.0)
    for alias in aliases:
        _add(alias, 2.5)
    for tag in tags:
        _add(tag, 2.2)
    for h2 in h2_titles:
        _add(h2, 1.5)
    _add(doc_summary, 1.0)

    dl = sum(tf.values())
    # Round floats slightly for compact JSON storage
    compact_tf = {k: round(v, 3) for k, v in tf.items()}
    return {"tf": compact_tf, "dl": round(dl, 3)}


def build_l1_embed_input(
    *,
    title: str,
    aliases: list[str],
    tags: list[str],
    h2_titles: list[str],
    doc_summary: str,
) -> str:
    """Compose the single concise L1 text string sent to the embedding model."""
    lines = [f"标题: {title}"]
    if aliases:
        lines.append(f"别名: {', '.join(aliases)}")
    if tags:
        lines.append(f"标签: {', '.join(tags)}")
    if h2_titles:
        lines.append(f"章节大纲: {' / '.join(h2_titles)}")
    lines.append(f"摘要: {doc_summary}")
    return "\n".join(lines)


def pack_embedding(vec: list[float] | None) -> bytes | None:
    """Unit-normalize a float vector and pack as compact little-endian float32 bytes."""
    if not vec:
        return None
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm > 0.0:
        normed = [float(x) / norm for x in vec]
    else:
        normed = [0.0 for _ in vec]
    arr = array("f", normed)
    return arr.tobytes()


def unpack_embedding(blob: bytes | None) -> array[float] | None:
    if not blob:
        return None
    arr = array("f")
    arr.frombytes(blob)
    return arr


def _cosine_unit(q_arr: array[float], d_arr: array[float] | None) -> float:
    if d_arr is None or len(q_arr) != len(d_arr):
        return 0.0
    return float(sum(a * b for a, b in zip(q_arr, d_arr)))


def _matches_prefix(doc_path: str, prefix: str | None) -> bool:
    if not prefix:
        return True
    norm_p = normalize_rel_path(prefix).rstrip("/")
    if not norm_p or norm_p == ".":
        return True
    return doc_path == norm_p or doc_path == f"{norm_p}.md" or doc_path.startswith(f"{norm_p}/")


class IndexStore:
    """Single-file SQLite store for L1 document catalog, embeddings/BM25, and L2 section summary cache."""

    def __init__(self, vault_root: Path | str) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.db_path = self.vault_root / INDEX_DB_REL_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS doc_index (
                    doc_path             TEXT PRIMARY KEY,
                    top_dir              TEXT NOT NULL,
                    title                TEXT NOT NULL,
                    frontmatter_json     TEXT NOT NULL,
                    h2_titles_json       TEXT NOT NULL,
                    file_sha256          TEXT NOT NULL,
                    structure_sig        TEXT NOT NULL,
                    char_count           INTEGER NOT NULL,
                    doc_summary          TEXT NOT NULL,
                    embedding_blob       BLOB,
                    bm25_profile_json    TEXT NOT NULL,
                    updated_at           TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS section_summaries (
                    doc_path             TEXT NOT NULL REFERENCES doc_index(doc_path) ON DELETE CASCADE,
                    section_key          TEXT NOT NULL,
                    heading_path         TEXT NOT NULL,
                    level                INTEGER NOT NULL,
                    anchor_norm_sha      TEXT NOT NULL,
                    anchor_norm_text     TEXT NOT NULL,
                    char_count           INTEGER NOT NULL,
                    is_summarized        INTEGER NOT NULL,
                    summary              TEXT NOT NULL,
                    updated_at           TEXT NOT NULL,
                    PRIMARY KEY (doc_path, section_key)
                );
                """
            )

    def clear_all(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM section_summaries")
            conn.execute("DELETE FROM doc_index")

    def get_doc(self, doc_path: str) -> dict[str, Any] | None:
        norm = normalize_rel_path(doc_path)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM doc_index WHERE doc_path = ?", (norm,)
            ).fetchone()
        return self._decode_doc_row(row) if row else None

    def list_docs(self, prefix: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM doc_index ORDER BY top_dir ASC, doc_path ASC"
            ).fetchall()
        docs = [self._decode_doc_row(r) for r in rows]
        if prefix:
            docs = [d for d in docs if _matches_prefix(d["doc_path"], prefix)]
        return docs

    def get_section_summaries(self, doc_path: str) -> dict[str, dict[str, Any]]:
        norm = normalize_rel_path(doc_path)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM section_summaries WHERE doc_path = ?", (norm,)
            ).fetchall()
        return {str(r["section_key"]): dict(r) for r in rows}

    def upsert_doc_and_sections(
        self,
        *,
        doc_path: str,
        top_dir: str,
        title: str,
        frontmatter: dict[str, Any],
        h2_titles: list[str],
        file_sha256: str,
        structure_sig: str,
        char_count: int,
        doc_summary: str,
        embedding_blob: bytes | None,
        bm25_profile: dict[str, Any],
        sections: list[dict[str, Any]],
    ) -> None:
        norm_path = normalize_rel_path(doc_path)
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO doc_index (
                    doc_path, top_dir, title, frontmatter_json, h2_titles_json,
                    file_sha256, structure_sig, char_count, doc_summary,
                    embedding_blob, bm25_profile_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_path) DO UPDATE SET
                    top_dir = excluded.top_dir,
                    title = excluded.title,
                    frontmatter_json = excluded.frontmatter_json,
                    h2_titles_json = excluded.h2_titles_json,
                    file_sha256 = excluded.file_sha256,
                    structure_sig = excluded.structure_sig,
                    char_count = excluded.char_count,
                    doc_summary = excluded.doc_summary,
                    embedding_blob = excluded.embedding_blob,
                    bm25_profile_json = excluded.bm25_profile_json,
                    updated_at = excluded.updated_at
                """,
                (
                    norm_path,
                    top_dir,
                    title,
                    json.dumps(frontmatter, ensure_ascii=False),
                    json.dumps(h2_titles, ensure_ascii=False),
                    file_sha256,
                    structure_sig,
                    int(char_count),
                    doc_summary,
                    embedding_blob,
                    json.dumps(bm25_profile, ensure_ascii=False),
                    now,
                ),
            )
            conn.execute("DELETE FROM section_summaries WHERE doc_path = ?", (norm_path,))
            if sections:
                conn.executemany(
                    """
                    INSERT INTO section_summaries (
                        doc_path, section_key, heading_path, level,
                        anchor_norm_sha, anchor_norm_text, char_count,
                        is_summarized, summary, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            norm_path,
                            s["section_key"],
                            s["heading_path"],
                            int(s["level"]),
                            s["anchor_norm_sha"],
                            s["anchor_norm_text"],
                            int(s["char_count"]),
                            1 if s.get("is_summarized") else 0,
                            s["summary"],
                            s.get("updated_at") or now,
                        )
                        for s in sections
                    ],
                )

    def delete_docs(self, doc_paths: list[str]) -> int:
        if not doc_paths:
            return 0
        normed = [normalize_rel_path(p) for p in doc_paths if p]
        with self._connect() as conn:
            cur = conn.executemany(
                "DELETE FROM doc_index WHERE doc_path = ?", [(p,) for p in normed]
            )
            return cur.rowcount if cur.rowcount and cur.rowcount > 0 else len(normed)

    @staticmethod
    def _decode_doc_row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["frontmatter"] = json.loads(d.pop("frontmatter_json") or "{}")
        except json.JSONDecodeError:
            d["frontmatter"] = {}
        try:
            d["h2_titles"] = json.loads(d.pop("h2_titles_json") or "[]")
        except json.JSONDecodeError:
            d["h2_titles"] = []
        try:
            d["bm25_profile"] = json.loads(d.pop("bm25_profile_json") or '{"tf":{},"dl":0}')
        except json.JSONDecodeError:
            d["bm25_profile"] = {"tf": {}, "dl": 0.0}
        return d

    def search_l1(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        prefix: str | None = None,
        top_k: int = 5,
        threshold: float = 0.25,
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> dict[str, Any]:
        """Execute hybrid/semantic/keyword search strictly over L1 document summaries."""
        if mode not in ("hybrid", "semantic", "keyword"):
            raise ValueError(f"Invalid search mode {mode!r}; expected hybrid, semantic, or keyword")

        docs = self.list_docs(prefix=prefix)
        if not docs or not query.strip():
            return {"query": query, "mode": mode, "prefix": prefix, "total_indexed": len(docs), "results": []}

        n_docs = len(docs)

        # 1. BM25 scoring
        bm25_scores: dict[str, float] = {d["doc_path"]: 0.0 for d in docs}
        if mode in ("hybrid", "keyword"):
            q_tokens = tokenize_for_bm25(query)
            if q_tokens:
                avgdl = sum(float(d["bm25_profile"].get("dl") or 0.0) for d in docs) / max(1, n_docs)
                if avgdl <= 0.0:
                    avgdl = 1.0
                df: dict[str, int] = {}
                for qt in set(q_tokens):
                    df[qt] = sum(1 for d in docs if qt in (d["bm25_profile"].get("tf") or {}))
                k1 = 1.5
                b = 0.75
                for d in docs:
                    tf_map: dict[str, float] = d["bm25_profile"].get("tf") or {}
                    dl = float(d["bm25_profile"].get("dl") or 0.0)
                    score = 0.0
                    for qt in q_tokens:
                        f = float(tf_map.get(qt, 0.0))
                        if f <= 0.0:
                            continue
                        n_q = df.get(qt, 0)
                        idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
                        denom = f + k1 * (1.0 - b + b * (dl / avgdl))
                        score += idf * (f * (k1 + 1.0)) / max(1e-9, denom)
                    bm25_scores[d["doc_path"]] = score

        # 2. Semantic scoring
        sem_scores: dict[str, float] = {d["doc_path"]: 0.0 for d in docs}
        if mode in ("hybrid", "semantic"):
            fn = embed_fn or embed_text
            q_vec = fn(query)
            q_blob = pack_embedding(q_vec)
            q_arr = unpack_embedding(q_blob)
            if q_arr is not None:
                for d in docs:
                    d_arr = unpack_embedding(d.get("embedding_blob"))
                    sem_scores[d["doc_path"]] = _cosine_unit(q_arr, d_arr)

        # 3. Rank & combine
        sem_ranked = sorted(docs, key=lambda d: sem_scores[d["doc_path"]], reverse=True)
        bm25_ranked = sorted(docs, key=lambda d: bm25_scores[d["doc_path"]], reverse=True)
        sem_rank_map = {d["doc_path"]: idx for idx, d in enumerate(sem_ranked, start=1)}
        bm25_rank_map = {d["doc_path"]: idx for idx, d in enumerate(bm25_ranked, start=1)}

        scored_items: list[dict[str, Any]] = []
        for d in docs:
            p = d["doc_path"]
            s_sem = sem_scores[p]
            s_bm25 = bm25_scores[p]

            if mode == "semantic":
                if s_sem < threshold:
                    continue
                final_score = s_sem
            elif mode == "keyword":
                if s_bm25 <= 0.0:
                    continue
                final_score = s_bm25
            else:
                if s_bm25 <= 0.0 and s_sem < threshold:
                    continue
                sem_norm = max(0.0, s_sem)
                bm25_norm = s_bm25 / (s_bm25 + 2.5) if s_bm25 > 0.0 else 0.0
                rrf = 0.0
                if s_sem > 0.0:
                    rrf += 1.0 / (60.0 + sem_rank_map[p])
                if s_bm25 > 0.0:
                    rrf += 1.0 / (60.0 + bm25_rank_map[p])
                final_score = 0.55 * sem_norm + 0.35 * bm25_norm + 6.0 * rrf

            fm = d.get("frontmatter") or {}
            scored_items.append(
                {
                    "path": p,
                    "top_dir": d["top_dir"],
                    "title": d["title"],
                    "tags": fm.get("tags") or [],
                    "char_count": d["char_count"],
                    "h2_sections": d["h2_titles"],
                    "summary": d["doc_summary"],
                    "score": round(final_score, 4),
                    "score_details": {
                        "semantic_score": round(s_sem, 4),
                        "bm25_score": round(s_bm25, 4),
                    },
                    "next_step": f"aiwiki outline {p}",
                }
            )

        scored_items.sort(key=lambda item: item["score"], reverse=True)
        return {
            "query": query,
            "mode": mode,
            "prefix": prefix,
            "total_indexed": n_docs,
            "results": scored_items[: max(1, top_k)],
        }
