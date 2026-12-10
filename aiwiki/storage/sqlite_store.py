"""Single-file SQLite store for L1 catalog, search profiles, and L2 section cache."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from aiwiki.fs_utils import normalize_rel_path
from aiwiki.storage.models import DocCatalogItem, DocRecord, SectionRecord

SCHEMA_VERSION = 3
INDEX_DB_REL_PATH = Path(".aiwiki") / "index.db"
_BATCH_SIZE = 500

_DOC_INDEX_DDL = """CREATE TABLE IF NOT EXISTS doc_index (
    doc_path TEXT PRIMARY KEY, top_dir TEXT NOT NULL, title TEXT NOT NULL,
    frontmatter_json TEXT NOT NULL, h2_titles_json TEXT NOT NULL,
    file_sha256 TEXT NOT NULL, structure_sig TEXT NOT NULL,
    char_count INTEGER NOT NULL, doc_summary TEXT NOT NULL,
    embedding_blob BLOB, bm25_profile_json TEXT NOT NULL, updated_at TEXT NOT NULL,
    embed_sig TEXT NOT NULL DEFAULT '', summary_sig TEXT NOT NULL DEFAULT '')"""

_SECTION_SUMMARIES_DDL = """CREATE TABLE IF NOT EXISTS section_summaries (
    doc_path TEXT NOT NULL REFERENCES doc_index(doc_path) ON DELETE CASCADE,
    section_key TEXT NOT NULL, heading_path TEXT NOT NULL, level INTEGER NOT NULL,
    anchor_norm_sha TEXT NOT NULL, anchor_norm_text TEXT NOT NULL,
    char_count INTEGER NOT NULL, is_summarized INTEGER NOT NULL,
    summary TEXT NOT NULL, updated_at TEXT NOT NULL,
    raw_text TEXT NOT NULL DEFAULT '', embedding_blob BLOB,
    PRIMARY KEY (doc_path, section_key))"""

_SECTION_FTS_DDL = """CREATE VIRTUAL TABLE IF NOT EXISTS section_fts USING fts5(
    doc_path UNINDEXED, section_key UNINDEXED, heading_path, tokenized_text, tokenize='unicode61')"""

_INDEX_META_DDL = "CREATE TABLE IF NOT EXISTS index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"

_STAGED_SECTIONS_DDL = """CREATE TABLE IF NOT EXISTS staged_sections (
    doc_path TEXT NOT NULL, section_key TEXT NOT NULL, summary_sig TEXT NOT NULL,
    heading_path TEXT NOT NULL, level INTEGER NOT NULL,
    anchor_norm_sha TEXT NOT NULL, anchor_norm_text TEXT NOT NULL,
    char_count INTEGER NOT NULL, is_summarized INTEGER NOT NULL,
    summary TEXT NOT NULL, raw_text TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL, PRIMARY KEY (doc_path, section_key))"""

_STAGED_SECTION_INSERT_SQL = """INSERT INTO staged_sections (
    doc_path, section_key, summary_sig, heading_path, level,
    anchor_norm_sha, anchor_norm_text, char_count, is_summarized,
    summary, raw_text, updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""

_DOC_UPSERT_SQL = """INSERT INTO doc_index (
    doc_path, top_dir, title, frontmatter_json, h2_titles_json, file_sha256,
    structure_sig, char_count, doc_summary, embedding_blob, bm25_profile_json, updated_at,
    embed_sig, summary_sig
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(doc_path) DO UPDATE SET
    top_dir=excluded.top_dir, title=excluded.title, frontmatter_json=excluded.frontmatter_json,
    h2_titles_json=excluded.h2_titles_json, file_sha256=excluded.file_sha256,
    structure_sig=excluded.structure_sig, char_count=excluded.char_count,
    doc_summary=excluded.doc_summary, embedding_blob=excluded.embedding_blob,
    bm25_profile_json=excluded.bm25_profile_json, updated_at=excluded.updated_at,
    embed_sig=excluded.embed_sig, summary_sig=excluded.summary_sig"""

_SECTION_INSERT_SQL = """INSERT INTO section_summaries (
    doc_path, section_key, heading_path, level, anchor_norm_sha,
    anchor_norm_text, char_count, is_summarized, summary, updated_at,
    raw_text, embedding_blob
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""

_SECTION_FTS_INSERT_SQL = """INSERT INTO section_fts (
    doc_path, section_key, heading_path, tokenized_text
) VALUES (?, ?, ?, ?)"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_json(raw: str | None, expected: type, default: Any) -> Any:
    if not raw:
        return default
    try:
        val = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return default
    return val if isinstance(val, expected) else default

def _safe_bm25(raw: str | None) -> dict[str, Any]:
    val = _safe_json(raw, dict, {})
    tf, dl = val.get("tf"), val.get("dl", 0.0)
    return {"tf": tf if isinstance(tf, dict) else {}, "dl": float(dl) if isinstance(dl, (int, float)) else 0.0}

def _fts_tokens(text: str) -> str:
    from aiwiki.search.bm25 import tokenize_for_bm25

    return " ".join(tokenize_for_bm25(text))


def _escape_fts_query(query_tokens: list[str]) -> str:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in query_tokens:
        tok = raw.replace("\x00", "").strip()
        if not tok or tok in seen:
            continue
        seen.add(tok)
        cleaned.append('"' + tok.replace('"', '""') + '"')
    return " OR ".join(cleaned)


def _prefix_condition(prefix: str | None) -> tuple[str, tuple[str, ...]]:
    if not prefix:
        return "", ()
    norm_p = normalize_rel_path(prefix).rstrip("/")
    if not norm_p or norm_p == ".":
        return "", ()
    esc = norm_p.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return "(doc_path = ? OR doc_path = ? OR doc_path LIKE ? ESCAPE '\\')", (norm_p, f"{norm_p}.md", f"{esc}/%")


def _prefix_where(prefix: str | None) -> tuple[str, tuple[str, ...]]:
    cond, params = _prefix_condition(prefix)
    return (f" WHERE {cond}", params) if cond else ("", ())


def _decode_doc(r: sqlite3.Row) -> DocRecord:
    blob = r["embedding_blob"]
    return DocRecord(
        doc_path=str(r["doc_path"]), top_dir=str(r["top_dir"]), title=str(r["title"]),
        frontmatter=_safe_json(r["frontmatter_json"], dict, {}),
        h2_titles=[str(x) for x in _safe_json(r["h2_titles_json"], list, [])],
        file_sha256=str(r["file_sha256"]), structure_sig=str(r["structure_sig"]),
        char_count=int(r["char_count"]), doc_summary=str(r["doc_summary"]),
        embedding_blob=bytes(blob) if blob is not None else None,
        bm25_profile=_safe_bm25(r["bm25_profile_json"]), updated_at=str(r["updated_at"]),
        embed_sig=str(r["embed_sig"]), summary_sig=str(r["summary_sig"]),
    )


def _decode_catalog(r: sqlite3.Row) -> DocCatalogItem:
    return DocCatalogItem(
        doc_path=str(r["doc_path"]), top_dir=str(r["top_dir"]), title=str(r["title"]),
        frontmatter=_safe_json(r["frontmatter_json"], dict, {}),
        h2_titles=[str(x) for x in _safe_json(r["h2_titles_json"], list, [])],
        char_count=int(r["char_count"]), doc_summary=str(r["doc_summary"]), updated_at=str(r["updated_at"]),
    )


def _decode_section(r: sqlite3.Row) -> SectionRecord:
    blob = r["embedding_blob"]
    return SectionRecord(
        section_key=str(r["section_key"]), heading_path=str(r["heading_path"]),
        level=int(r["level"]), anchor_norm_sha=str(r["anchor_norm_sha"]),
        anchor_norm_text=str(r["anchor_norm_text"]), char_count=int(r["char_count"]),
        is_summarized=bool(r["is_summarized"]), summary=str(r["summary"]), updated_at=str(r["updated_at"]),
        raw_text=str(r["raw_text"]), embedding_blob=bytes(blob) if blob is not None else None,
    )


def _decode_staged_section(r: sqlite3.Row) -> SectionRecord:
    return SectionRecord(
        section_key=str(r["section_key"]), heading_path=str(r["heading_path"]),
        level=int(r["level"]), anchor_norm_sha=str(r["anchor_norm_sha"]),
        anchor_norm_text=str(r["anchor_norm_text"]), char_count=int(r["char_count"]),
        is_summarized=bool(r["is_summarized"]), summary=str(r["summary"]), updated_at=str(r["updated_at"]),
        raw_text=str(r["raw_text"]), embedding_blob=None,
    )


def _has_staged_sections_table(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'staged_sections' LIMIT 1"
        ).fetchone()
        is not None
    )


def _ensure_staged_sections_table(conn: sqlite3.Connection) -> None:
    conn.execute(_STAGED_SECTIONS_DDL)


def _write_doc_in_tx(
    conn: sqlite3.Connection,
    doc: DocRecord,
    sections: list[SectionRecord],
    now: str,
    *,
    has_staged_table: bool | None = None,
) -> None:
    norm_path = normalize_rel_path(doc.doc_path)
    conn.execute(
        _DOC_UPSERT_SQL,
        (
            norm_path, doc.top_dir, doc.title,
            json.dumps(doc.frontmatter, ensure_ascii=False, default=str),
            json.dumps(doc.h2_titles, ensure_ascii=False),
            doc.file_sha256, doc.structure_sig, int(doc.char_count),
            doc.doc_summary, doc.embedding_blob,
            json.dumps(doc.bm25_profile, ensure_ascii=False), doc.updated_at or now,
            doc.embed_sig, doc.summary_sig,
        ),
    )
    conn.execute("DELETE FROM section_summaries WHERE doc_path = ?", (norm_path,))
    conn.execute("DELETE FROM section_fts WHERE doc_path = ?", (norm_path,))
    has_staged = _has_staged_sections_table(conn) if has_staged_table is None else has_staged_table
    if has_staged:
        conn.execute("DELETE FROM staged_sections WHERE doc_path = ?", (norm_path,))
    if sections:
        conn.executemany(
            _SECTION_INSERT_SQL,
            [
                (
                    norm_path, s.section_key, s.heading_path, int(s.level),
                    s.anchor_norm_sha, s.anchor_norm_text, int(s.char_count),
                    1 if s.is_summarized else 0, s.summary, s.updated_at or now,
                    s.raw_text, s.embedding_blob,
                )
                for s in sections
            ],
        )
        conn.executemany(
            _SECTION_FTS_INSERT_SQL,
            [
                (
                    norm_path,
                    s.section_key,
                    s.heading_path,
                    _fts_tokens(f"{s.heading_path}\n{s.raw_text}\n{s.summary}"),
                )
                for s in sections
            ],
        )


class IndexStore:
    """Persistent WAL-mode SQLite store for AIWiki L1/L2 derived index."""

    def __init__(self, vault_root: Path | str, *, create_if_missing: bool = True) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.db_path = self.vault_root / INDEX_DB_REL_PATH
        self._conn: sqlite3.Connection | None = None
        self._has_staged_table: bool | None = None
        self._in_tx_depth: int = 0
        if not create_if_missing and not self.db_path.is_file():
            return
        if create_if_missing:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        self._conn = conn
        if self.schema_version() < SCHEMA_VERSION:
            self._migrate()

    def exists(self) -> bool:
        return self.db_path.is_file()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        self._has_staged_table = None
        self._in_tx_depth = 0

    def __enter__(self) -> IndexStore:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def schema_version(self) -> int:
        if self._conn is None:
            return 0
        row = self._conn.execute("PRAGMA user_version").fetchone()
        return int(row[0]) if row else 0

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("IndexStore database does not exist (create_if_missing=False)")
        return self._conn

    def _has_staged_sections_table(self) -> bool:
        if self._conn is None:
            return False
        if self._has_staged_table is None:
            self._has_staged_table = _has_staged_sections_table(self._conn)
        return self._has_staged_table

    def _ensure_staged_sections_table(self) -> None:
        conn = self._require_conn()
        _ensure_staged_sections_table(conn)
        self._has_staged_table = True

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Reentrant transaction context manager using BEGIN/COMMIT/ROLLBACK or SAVEPOINT."""
        conn = self._require_conn()
        if self._in_tx_depth == 0:
            conn.execute("BEGIN")
            self._in_tx_depth = 1
            try:
                yield
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                finally:
                    self._in_tx_depth = 0
                    self._has_staged_table = None
                raise
            else:
                try:
                    conn.execute("COMMIT")
                except BaseException:
                    try:
                        if conn.in_transaction:
                            conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                    raise
                finally:
                    self._in_tx_depth = 0
        else:
            sp_name = f"sp_{self._in_tx_depth}"
            conn.execute(f"SAVEPOINT {sp_name}")
            self._in_tx_depth += 1
            try:
                yield
            except BaseException:
                try:
                    conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                    conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                finally:
                    self._in_tx_depth -= 1
                    self._has_staged_table = None
                raise
            else:
                try:
                    conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                finally:
                    self._in_tx_depth -= 1

    def _migrate(self) -> None:
        conn = self._require_conn()
        ver = self.schema_version()
        with conn:
            if ver < 2:
                conn.execute(_DOC_INDEX_DDL)
                conn.execute(_SECTION_SUMMARIES_DDL)
                conn.execute(_INDEX_META_DDL)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_doc_top_dir ON doc_index(top_dir, doc_path)")
            if ver < 3:
                doc_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(doc_index)").fetchall()}
                if "embed_sig" not in doc_cols:
                    conn.execute("ALTER TABLE doc_index ADD COLUMN embed_sig TEXT NOT NULL DEFAULT ''")
                if "summary_sig" not in doc_cols:
                    conn.execute("ALTER TABLE doc_index ADD COLUMN summary_sig TEXT NOT NULL DEFAULT ''")
                sec_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(section_summaries)").fetchall()}
                if "raw_text" not in sec_cols:
                    conn.execute("ALTER TABLE section_summaries ADD COLUMN raw_text TEXT NOT NULL DEFAULT ''")
                if "embedding_blob" not in sec_cols:
                    conn.execute("ALTER TABLE section_summaries ADD COLUMN embedding_blob BLOB")
                conn.execute(_SECTION_FTS_DDL)
                conn.execute(_STAGED_SECTIONS_DDL)
                existing_secs = conn.execute(
                    "SELECT doc_path, section_key, heading_path, raw_text, summary FROM section_summaries"
                ).fetchall()
                if existing_secs:
                    conn.execute("DELETE FROM section_fts")
                    conn.executemany(
                        _SECTION_FTS_INSERT_SQL,
                        [
                            (
                                str(r["doc_path"]),
                                str(r["section_key"]),
                                str(r["heading_path"]),
                                _fts_tokens(f"{r['heading_path']}\n{r['raw_text']}\n{r['summary']}"),
                            )
                            for r in existing_secs
                        ],
                    )
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def get_meta(self) -> dict[str, str]:
        if self._conn is None:
            return {}
        return {str(r["key"]): str(r["value"]) for r in self._conn.execute("SELECT key, value FROM index_meta").fetchall()}

    def set_meta(self, entries: dict[str, str]) -> None:
        if not entries:
            return
        conn = self._require_conn()
        with self.transaction():
            conn.executemany(
                "INSERT INTO index_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [(str(k), str(v)) for k, v in entries.items()],
            )

    def all_embeddings_match(self, embed_sig: str, expected_bytes: int) -> bool:
        """Return True if DB is absent or all doc & section embeddings match `embed_sig` and `expected_bytes`."""
        if self._conn is None:
            return True
        doc_mismatch = (
            self._conn.execute(
                "SELECT 1 FROM doc_index "
                "WHERE embed_sig != ? OR (embedding_blob IS NOT NULL AND length(embedding_blob) != ?) "
                "LIMIT 1",
                (embed_sig, int(expected_bytes)),
            ).fetchone()
            is not None
        )
        if doc_mismatch:
            return False
        sec_mismatch = (
            self._conn.execute(
                "SELECT 1 FROM section_summaries "
                "WHERE embedding_blob IS NULL OR length(embedding_blob) != ? "
                "LIMIT 1",
                (int(expected_bytes),),
            ).fetchone()
            is not None
        )
        return not sec_mismatch

    def all_summaries_match(self, summary_sig: str) -> bool:
        """Return True if DB is absent or every `doc_index` row matches `summary_sig`."""
        if self._conn is None:
            return True
        return (
            self._conn.execute(
                "SELECT 1 FROM doc_index WHERE summary_sig != ? LIMIT 1",
                (summary_sig,),
            ).fetchone()
            is None
        )

    def get_doc(self, doc_path: str) -> DocRecord | None:
        if self._conn is None:
            return None
        norm = normalize_rel_path(doc_path)
        if not norm:
            return None
        row = self._conn.execute("SELECT * FROM doc_index WHERE doc_path = ?", (norm,)).fetchone()
        return _decode_doc(row) if row else None

    def get_docs_map(self, doc_paths: list[str] | None = None) -> dict[str, DocRecord]:
        if self._conn is None:
            return {}
        if doc_paths is None:
            return {r["doc_path"]: _decode_doc(r) for r in self._conn.execute("SELECT * FROM doc_index").fetchall()}
        normed = [p for p in (normalize_rel_path(x) for x in doc_paths if x) if p]
        result: dict[str, DocRecord] = {}
        for i in range(0, len(normed), _BATCH_SIZE):
            chunk = normed[i : i + _BATCH_SIZE]
            ph = ",".join("?" for _ in chunk)
            for row in self._conn.execute(f"SELECT * FROM doc_index WHERE doc_path IN ({ph})", chunk).fetchall():
                rec = _decode_doc(row)
                result[rec.doc_path] = rec
        return result

    def list_catalog_items(self, prefix: str | None = None) -> list[DocCatalogItem]:
        if self._conn is None:
            return []
        where, params = _prefix_where(prefix)
        sql = (
            "SELECT doc_path, top_dir, title, frontmatter_json, h2_titles_json, "
            f"char_count, doc_summary, updated_at FROM doc_index{where} ORDER BY top_dir ASC, doc_path ASC"
        )
        return [_decode_catalog(r) for r in self._conn.execute(sql, params).fetchall()]

    def list_search_records(self, prefix: str | None = None) -> list[DocRecord]:
        if self._conn is None:
            return []
        where, params = _prefix_where(prefix)
        sql = f"SELECT * FROM doc_index{where} ORDER BY top_dir ASC, doc_path ASC"
        return [_decode_doc(r) for r in self._conn.execute(sql, params).fetchall()]

    def get_section_summaries(self, doc_path: str) -> dict[str, SectionRecord]:
        if self._conn is None:
            return {}
        norm = normalize_rel_path(doc_path)
        if not norm:
            return {}
        rows = self._conn.execute("SELECT * FROM section_summaries WHERE doc_path = ?", (norm,)).fetchall()
        return {str(r["section_key"]): _decode_section(r) for r in rows}

    def get_sections_for_docs(self, doc_paths: list[str]) -> dict[str, dict[str, SectionRecord]]:
        if self._conn is None or not doc_paths:
            return {}
        normed = list(dict.fromkeys(p for p in (normalize_rel_path(x) for x in doc_paths if x) if p))
        if not normed:
            return {}
        out: dict[str, dict[str, SectionRecord]] = {p: {} for p in normed}
        for i in range(0, len(normed), _BATCH_SIZE):
            chunk = normed[i : i + _BATCH_SIZE]
            ph = ",".join("?" for _ in chunk)
            for r in self._conn.execute(f"SELECT * FROM section_summaries WHERE doc_path IN ({ph})", chunk).fetchall():
                out[str(r["doc_path"])][str(r["section_key"])] = _decode_section(r)
        return out

    def list_section_records(self, prefix: str | None = None) -> list[tuple[str, SectionRecord]]:
        if self._conn is None:
            return []
        where, params = _prefix_where(prefix)
        sql = f"SELECT * FROM section_summaries{where} ORDER BY doc_path ASC, section_key ASC"
        return [(str(r["doc_path"]), _decode_section(r)) for r in self._conn.execute(sql, params).fetchall()]

    def search_sections_fts(
        self,
        query_tokens: list[str],
        *,
        prefix: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if self._conn is None or not query_tokens:
            return []
        fts_expr = _escape_fts_query(query_tokens)
        if not fts_expr:
            return []
        cond, prefix_params = _prefix_condition(prefix)
        where_extra = f" AND {cond}" if cond else ""
        sql = (
            "SELECT doc_path, section_key, heading_path, bm25(section_fts) AS bm25_rank "
            f"FROM section_fts WHERE section_fts MATCH ?{where_extra} "
            "ORDER BY bm25(section_fts) ASC LIMIT ?"
        )
        rows = self._conn.execute(sql, (fts_expr, *prefix_params, max(1, int(limit)))).fetchall()
        return [
            {
                "doc_path": str(r["doc_path"]),
                "section_key": str(r["section_key"]),
                "heading_path": str(r["heading_path"]),
                "bm25_rank": float(r["bm25_rank"]),
            }
            for r in rows
        ]

    def upsert_doc(self, doc: DocRecord, sections: list[SectionRecord]) -> None:
        conn = self._require_conn()
        now = _utc_now_iso()
        has_staged = self._has_staged_sections_table()
        with self.transaction():
            _write_doc_in_tx(conn, doc, sections, now, has_staged_table=has_staged)

    def move_doc(
        self,
        old_doc_path: str,
        doc: DocRecord,
        sections: list[SectionRecord],
    ) -> None:
        """Atomically delete `old_doc_path` and upsert `doc` with `sections` in one transaction."""
        conn = self._require_conn()
        norm_old = normalize_rel_path(old_doc_path)
        norm_new = normalize_rel_path(doc.doc_path)
        now = _utc_now_iso()
        has_staged = self._has_staged_sections_table()
        with self.transaction():
            if norm_old and norm_old != norm_new:
                conn.execute("DELETE FROM section_summaries WHERE doc_path = ?", (norm_old,))
                conn.execute("DELETE FROM section_fts WHERE doc_path = ?", (norm_old,))
                if has_staged:
                    conn.execute("DELETE FROM staged_sections WHERE doc_path = ?", (norm_old,))
                conn.execute("DELETE FROM doc_index WHERE doc_path = ?", (norm_old,))
            _write_doc_in_tx(conn, doc, sections, now, has_staged_table=has_staged)

    def update_embeddings_batch(
        self,
        updates: list[tuple[str, bytes | None]],
        *,
        embed_sig: str | None = None,
    ) -> None:
        if not updates:
            return
        conn = self._require_conn()
        now = _utc_now_iso()
        with self.transaction():
            if embed_sig is not None:
                conn.executemany(
                    "UPDATE doc_index SET embedding_blob = ?, embed_sig = ?, updated_at = ? WHERE doc_path = ?",
                    [(blob, embed_sig, now, normalize_rel_path(p)) for p, blob in updates],
                )
            else:
                conn.executemany(
                    "UPDATE doc_index SET embedding_blob = ?, updated_at = ? WHERE doc_path = ?",
                    [(blob, now, normalize_rel_path(p)) for p, blob in updates],
                )

    def update_section_embeddings_batch(
        self, updates: list[tuple[str, str, bytes | None]]
    ) -> None:
        if not updates:
            return
        conn = self._require_conn()
        now = _utc_now_iso()
        with self.transaction():
            conn.executemany(
                "UPDATE section_summaries SET embedding_blob = ?, updated_at = ? WHERE doc_path = ? AND section_key = ?",
                [(blob, now, normalize_rel_path(p), sk) for p, sk, blob in updates],
            )

    def update_embeddings_batch_guarded(
        self,
        updates: list[tuple[str, bytes | None, str, str]],
        *,
        embed_sig: str | None = None,
    ) -> list[str]:
        """CAS-guarded batch update of L1 doc embeddings; returns updated `doc_path`s."""
        if not updates:
            return []
        conn = self._require_conn()
        now = _utc_now_iso()
        updated_paths: list[str] = []
        with self.transaction():
            for raw_path, blob, expected_sha, expected_summary in updates:
                norm_path = normalize_rel_path(raw_path)
                if not norm_path:
                    continue
                if embed_sig is not None:
                    cur = conn.execute(
                        "UPDATE doc_index SET embedding_blob = ?, embed_sig = ?, updated_at = ? "
                        "WHERE doc_path = ? AND file_sha256 = ? AND doc_summary = ?",
                        (blob, embed_sig, now, norm_path, expected_sha, expected_summary),
                    )
                else:
                    cur = conn.execute(
                        "UPDATE doc_index SET embedding_blob = ?, updated_at = ? "
                        "WHERE doc_path = ? AND file_sha256 = ? AND doc_summary = ?",
                        (blob, now, norm_path, expected_sha, expected_summary),
                    )
                if cur.rowcount and cur.rowcount > 0:
                    updated_paths.append(norm_path)
        return updated_paths

    def update_section_embeddings_batch_guarded(
        self,
        updates: list[tuple[str, str, bytes | None, str, str, str]],
    ) -> int:
        """CAS-guarded batch update of L2 section embeddings; returns updated row count."""
        if not updates:
            return 0
        conn = self._require_conn()
        now = _utc_now_iso()
        updated_count = 0
        with self.transaction():
            for raw_path, section_key, blob, expected_anchor_sha, expected_summary, expected_file_sha in updates:
                norm_path = normalize_rel_path(raw_path)
                if not norm_path:
                    continue
                cur = conn.execute(
                    "UPDATE section_summaries SET embedding_blob = ?, updated_at = ? "
                    "WHERE doc_path = ? AND section_key = ? AND anchor_norm_sha = ? AND summary = ? "
                    "AND EXISTS (SELECT 1 FROM doc_index "
                    "WHERE doc_index.doc_path = section_summaries.doc_path AND doc_index.file_sha256 = ?)",
                    (blob, now, norm_path, section_key, expected_anchor_sha, expected_summary, expected_file_sha),
                )
                if cur.rowcount and cur.rowcount > 0:
                    updated_count += cur.rowcount
        return updated_count

    def save_staged_sections(
        self,
        doc_path: str,
        sections: list[SectionRecord],
        *,
        summary_sig: str,
    ) -> None:
        """Persist staged L2 summaries for a partially failed or interrupted doc."""
        conn = self._require_conn()
        norm_path = normalize_rel_path(doc_path)
        if not norm_path:
            return
        now = _utc_now_iso()
        with self.transaction():
            self._ensure_staged_sections_table()
            conn.execute("DELETE FROM staged_sections WHERE doc_path = ?", (norm_path,))
            if sections:
                conn.executemany(
                    _STAGED_SECTION_INSERT_SQL,
                    [
                        (
                            norm_path,
                            s.section_key,
                            summary_sig,
                            s.heading_path,
                            int(s.level),
                            s.anchor_norm_sha,
                            s.anchor_norm_text,
                            int(s.char_count),
                            1 if s.is_summarized else 0,
                            s.summary,
                            s.raw_text,
                            s.updated_at or now,
                        )
                        for s in sections
                    ],
                )

    def get_staged_sections(
        self,
        doc_paths: list[str],
        *,
        summary_sig: str,
    ) -> dict[str, dict[str, SectionRecord]]:
        """Retrieve staged L2 SectionRecords matching `summary_sig` for `doc_paths`."""
        if self._conn is None or not doc_paths:
            return {}
        if not self._has_staged_sections_table():
            return {}
        normed = list(dict.fromkeys(p for p in (normalize_rel_path(x) for x in doc_paths if x) if p))
        if not normed:
            return {}
        out: dict[str, dict[str, SectionRecord]] = {}
        for i in range(0, len(normed), _BATCH_SIZE):
            chunk = normed[i : i + _BATCH_SIZE]
            ph = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT * FROM staged_sections WHERE summary_sig = ? AND doc_path IN ({ph})",
                (summary_sig, *chunk),
            ).fetchall()
            for r in rows:
                dp = str(r["doc_path"])
                out.setdefault(dp, {})[str(r["section_key"])] = _decode_staged_section(r)
        return out

    def delete_staged_sections(self, doc_paths: list[str]) -> None:
        """Delete staged L2 rows for `doc_paths` if `staged_sections` exists."""
        if self._conn is None or not doc_paths:
            return
        if not self._has_staged_sections_table():
            return
        normed = list(dict.fromkeys(p for p in (normalize_rel_path(x) for x in doc_paths if x) if p))
        if not normed:
            return
        with self.transaction():
            for i in range(0, len(normed), _BATCH_SIZE):
                chunk = normed[i : i + _BATCH_SIZE]
                ph = ",".join("?" for _ in chunk)
                self._conn.execute(f"DELETE FROM staged_sections WHERE doc_path IN ({ph})", chunk)

    def purge_orphan_staged_sections(self, live_doc_paths: set[str]) -> int:
        """Delete `staged_sections` rows whose `doc_path` is not in `live_doc_paths`."""
        if self._conn is None or not self._has_staged_sections_table():
            return 0
        norm_live = {normalize_rel_path(p) for p in live_doc_paths if p}
        staged_paths = [
            str(r[0])
            for r in self._conn.execute("SELECT DISTINCT doc_path FROM staged_sections").fetchall()
        ]
        orphans = [p for p in staged_paths if p not in norm_live]
        if not orphans:
            return 0
        deleted = 0
        with self.transaction():
            for i in range(0, len(orphans), _BATCH_SIZE):
                chunk = orphans[i : i + _BATCH_SIZE]
                ph = ",".join("?" for _ in chunk)
                cur = self._conn.execute(f"DELETE FROM staged_sections WHERE doc_path IN ({ph})", chunk)
                deleted += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
        return deleted

    def list_doc_shas(self) -> dict[str, str]:
        """Return `{doc_path: file_sha256}` for all records currently in `doc_index`."""
        if self._conn is None:
            return {}
        rows = self._conn.execute("SELECT doc_path, file_sha256 FROM doc_index").fetchall()
        return {str(r["doc_path"]): str(r["file_sha256"]) for r in rows}

    def purge_orphan_sections(self) -> tuple[int, int]:
        """Delete L2 and FTS rows whose `doc_path` is absent from `doc_index`."""
        if self._conn is None:
            return 0, 0
        has_sec = (
            self._conn.execute(
                "SELECT 1 FROM section_summaries WHERE doc_path NOT IN (SELECT doc_path FROM doc_index) LIMIT 1"
            ).fetchone()
            is not None
        )
        has_fts = (
            self._conn.execute(
                "SELECT 1 FROM section_fts WHERE doc_path NOT IN (SELECT doc_path FROM doc_index) LIMIT 1"
            ).fetchone()
            is not None
        )
        if not has_sec and not has_fts:
            return 0, 0
        sec_deleted = 0
        fts_deleted = 0
        with self.transaction():
            if has_sec:
                cur_sec = self._conn.execute(
                    "DELETE FROM section_summaries WHERE doc_path NOT IN (SELECT doc_path FROM doc_index)"
                )
                sec_deleted = cur_sec.rowcount if cur_sec.rowcount and cur_sec.rowcount > 0 else 0
            if has_fts:
                cur_fts = self._conn.execute(
                    "DELETE FROM section_fts WHERE doc_path NOT IN (SELECT doc_path FROM doc_index)"
                )
                fts_deleted = cur_fts.rowcount if cur_fts.rowcount and cur_fts.rowcount > 0 else 0
        return sec_deleted, fts_deleted

    def delete_docs(self, doc_paths: list[str]) -> int:
        if self._conn is None or not doc_paths:
            return 0
        normed = [p for p in (normalize_rel_path(x) for x in doc_paths if x) if p]
        if not normed:
            return 0
        deleted = 0
        has_staged = self._has_staged_sections_table()
        with self.transaction():
            for i in range(0, len(normed), _BATCH_SIZE):
                chunk = normed[i : i + _BATCH_SIZE]
                ph = ",".join("?" for _ in chunk)
                self._conn.execute(f"DELETE FROM section_summaries WHERE doc_path IN ({ph})", chunk)
                self._conn.execute(f"DELETE FROM section_fts WHERE doc_path IN ({ph})", chunk)
                if has_staged:
                    self._conn.execute(f"DELETE FROM staged_sections WHERE doc_path IN ({ph})", chunk)
                cur = self._conn.execute(f"DELETE FROM doc_index WHERE doc_path IN ({ph})", chunk)
                deleted += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
        return deleted
