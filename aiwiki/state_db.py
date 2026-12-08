"""SQLite WAL state database & knowledge graph edge manager (.aiwiki/state.db)."""

from __future__ import annotations

import glob
import json
import posixpath
import sqlite3
import threading
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from aiwiki.parser import ParsedLink, infer_zone, normalize_rel_path, resolve_relative_path

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    path             TEXT PRIMARY KEY,
    zone             TEXT NOT NULL,
    title            TEXT NOT NULL,
    aliases_json     TEXT NOT NULL,
    file_sha256      TEXT NOT NULL,
    last_ai_sha256   TEXT,
    frontmatter_json TEXT NOT NULL,
    status           TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id         TEXT PRIMARY KEY,
    doc_path         TEXT NOT NULL REFERENCES documents(path) ON DELETE CASCADE ON UPDATE CASCADE,
    h2_title         TEXT NOT NULL,
    seq              INTEGER NOT NULL,
    norm_sha256      TEXT NOT NULL,
    anchor_text      TEXT NOT NULL,
    struct_sig       TEXT NOT NULL,
    qdrant_point_id  TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_path ON chunks(doc_path);

CREATE TABLE IF NOT EXISTS links (
    src_path         TEXT NOT NULL,
    raw_target       TEXT NOT NULL,
    dst_path         TEXT,
    link_type        TEXT NOT NULL,
    is_broken        INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (src_path, raw_target, link_type)
);

CREATE INDEX IF NOT EXISTS idx_links_dst_path ON links(dst_path);
CREATE INDEX IF NOT EXISTS idx_links_broken ON links(is_broken);

CREATE TABLE IF NOT EXISTS sync_cursors (
    key              TEXT PRIMARY KEY,
    value            TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pending_impacts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type       TEXT NOT NULL,
    source_path      TEXT NOT NULL,
    detail_json      TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'pending',
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pending_impacts_status ON pending_impacts(status);
"""

_ALLOWED_CHUNK_UPDATE_FIELDS = frozenset(
    {
        "doc_path",
        "h2_title",
        "seq",
        "norm_sha256",
        "anchor_text",
        "struct_sig",
        "qdrant_point_id",
        "updated_at",
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _row_to_doc(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    try:
        d["aliases"] = json.loads(d["aliases_json"])
    except (TypeError, ValueError):
        d["aliases"] = []
    try:
        d["frontmatter"] = json.loads(d["frontmatter_json"])
    except (TypeError, ValueError):
        d["frontmatter"] = {}
    return d


class StateDB:
    """Thread-safe SQLite WAL state store for AIWiki derived metadata, chunks, and graph edges."""

    def __init__(self, vault_or_db_path: Path | str) -> None:
        p = Path(vault_or_db_path)
        if p.suffix == ".db":
            self.db_path = p
        else:
            self.db_path = p / ".aiwiki" / "state.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._tx_depth = 0
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout=30000;")
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(_SCHEMA_SQL)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """Serialize writes in an explicit BEGIN IMMEDIATE transaction under RLock."""
        with self._lock:
            is_outer = self._tx_depth == 0
            if is_outer:
                self._conn.execute("BEGIN IMMEDIATE")
            self._tx_depth += 1
            try:
                yield self._conn
            except BaseException:
                self._tx_depth -= 1
                if is_outer and self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            else:
                self._tx_depth -= 1
                if is_outer and self._conn.in_transaction:
                    self._conn.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()

    def __enter__(self) -> "StateDB":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ---------- Documents CRUD ----------

    def upsert_document(
        self,
        path: str,
        zone: str,
        title: str,
        aliases: list[str],
        file_sha256: str,
        frontmatter: dict[str, Any],
        status: str = "active",
        last_ai_sha256: str | None = None,
        updated_at: str | None = None,
    ) -> None:
        norm_path = normalize_rel_path(path)
        now = updated_at or _utc_now()
        with self._tx():
            if last_ai_sha256 is None:
                row = self._conn.execute(
                    "SELECT last_ai_sha256 FROM documents WHERE path = ?",
                    (norm_path,),
                ).fetchone()
                if row is not None:
                    last_ai_sha256 = row["last_ai_sha256"]

            self._conn.execute(
                """
                INSERT INTO documents (
                    path, zone, title, aliases_json, file_sha256,
                    last_ai_sha256, frontmatter_json, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    zone = excluded.zone,
                    title = excluded.title,
                    aliases_json = excluded.aliases_json,
                    file_sha256 = excluded.file_sha256,
                    last_ai_sha256 = excluded.last_ai_sha256,
                    frontmatter_json = excluded.frontmatter_json,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    norm_path,
                    zone,
                    title,
                    _json_dumps(aliases or []),
                    file_sha256,
                    last_ai_sha256,
                    _json_dumps(frontmatter or {}),
                    status,
                    now,
                ),
            )

    def set_last_ai_sha256(self, path: str, sha: str) -> None:
        """Update only `last_ai_sha256` (and `updated_at`) for an existing document."""
        norm_path = normalize_rel_path(path)
        now = _utc_now()
        with self._tx():
            self._conn.execute(
                "UPDATE documents SET last_ai_sha256 = ?, updated_at = ? WHERE path = ?",
                (sha, now, norm_path),
            )

    def get_document(self, path: str) -> dict[str, Any] | None:
        norm_path = normalize_rel_path(path)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE path = ?",
                (norm_path,),
            ).fetchone()
            return _row_to_doc(row) if row is not None else None

    def list_documents(
        self,
        zone: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if zone is not None:
            clauses.append("zone = ?")
            params.append(zone)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM documents{where} ORDER BY path ASC",
                params,
            ).fetchall()
            return [_row_to_doc(r) for r in rows]

    def delete_document(self, path: str) -> list[str]:
        """Cascade-delete document & chunks, remove outgoing links, mark incoming links broken.

        Returns the list of deleted qdrant_point_ids for atomic vector cleanup.
        """
        norm_path = normalize_rel_path(path)
        with self._tx():
            point_rows = self._conn.execute(
                "SELECT qdrant_point_id FROM chunks WHERE doc_path = ?",
                (norm_path,),
            ).fetchall()
            point_ids = [r["qdrant_point_id"] for r in point_rows]

            self._conn.execute("DELETE FROM links WHERE src_path = ?", (norm_path,))
            self._conn.execute(
                "UPDATE links SET dst_path = NULL, is_broken = 1 WHERE dst_path = ?",
                (norm_path,),
            )
            self._conn.execute("DELETE FROM documents WHERE path = ?", (norm_path,))
            return point_ids

    def rename_document(
        self,
        old_path: str,
        new_path: str,
        new_zone: str | None = None,
    ) -> int:
        """Atomically migrate document path, chunks, outgoing links, and rewrite incoming links.

        Returns the number of incoming links rewritten.
        """
        old_norm = normalize_rel_path(old_path)
        new_norm = normalize_rel_path(new_path)
        if old_norm == new_norm:
            return 0
        zone = new_zone or infer_zone(new_norm)
        now = _utc_now()
        with self._tx():
            exists = self._conn.execute(
                "SELECT 1 FROM documents WHERE path = ?",
                (old_norm,),
            ).fetchone()
            if exists is None:
                return 0
            self._conn.execute(
                "UPDATE documents SET path = ?, zone = ?, updated_at = ? WHERE path = ?",
                (new_norm, zone, now, old_norm),
            )
            self._conn.execute(
                "UPDATE links SET src_path = ? WHERE src_path = ?",
                (new_norm, old_norm),
            )
            cur = self._conn.execute(
                "UPDATE links SET dst_path = ? WHERE dst_path = ?",
                (new_norm, old_norm),
            )
            return cur.rowcount

    # ---------- Chunks CRUD ----------

    def get_chunks(self, doc_path: str) -> list[dict[str, Any]]:
        norm_path = normalize_rel_path(doc_path)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM chunks WHERE doc_path = ? ORDER BY seq ASC",
                (norm_path,),
            ).fetchall()
            return [dict(r) for r in rows]

    def replace_chunks(self, doc_path: str, chunks: list[dict[str, Any]]) -> list[str]:
        """Atomically replace all chunks for doc_path. Returns assigned chunk_ids."""
        norm_path = normalize_rel_path(doc_path)
        now = _utc_now()
        assigned_ids: list[str] = []
        with self._tx():
            self._conn.execute("DELETE FROM chunks WHERE doc_path = ?", (norm_path,))
            for idx, ch in enumerate(chunks):
                cid = str(ch.get("chunk_id") or uuid.uuid4())
                pid = str(ch.get("qdrant_point_id") or cid)
                assigned_ids.append(cid)
                self._conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_path, h2_title, seq, norm_sha256,
                        anchor_text, struct_sig, qdrant_point_id, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        norm_path,
                        str(ch.get("h2_title") or "概述"),
                        int(ch.get("seq", idx)),
                        str(ch.get("norm_sha256") or ""),
                        str(ch.get("anchor_text") or ""),
                        str(ch.get("struct_sig") or ""),
                        pid,
                        str(ch.get("updated_at") or now),
                    ),
                )
        return assigned_ids

    def update_chunk_metadata(self, chunk_id: str, **fields: Any) -> bool:
        """Update specific metadata columns of a chunk without disturbing unspecified fields."""
        updates = {k: v for k, v in fields.items() if k in _ALLOWED_CHUNK_UPDATE_FIELDS}
        if not updates:
            return False
        updates.setdefault("updated_at", _utc_now())
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [chunk_id]
        with self._tx():
            cur = self._conn.execute(
                f"UPDATE chunks SET {set_clause} WHERE chunk_id = ?",
                params,
            )
            return cur.rowcount > 0

    # ---------- Links & Graph Consistency ----------

    def replace_doc_links(self, src_path: str, links: list[dict[str, Any]]) -> None:
        norm_src = normalize_rel_path(src_path)
        with self._tx():
            self._conn.execute("DELETE FROM links WHERE src_path = ?", (norm_src,))
            for lk in links:
                dst = lk.get("dst_path")
                dst_norm = normalize_rel_path(dst) if dst else None
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO links (
                        src_path, raw_target, dst_path, link_type, is_broken
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        norm_src,
                        str(lk["raw_target"]),
                        dst_norm,
                        str(lk["link_type"]),
                        int(lk.get("is_broken", 0 if dst_norm else 1)),
                    ),
                )

    def _build_doc_lookup(self) -> tuple[set[str], dict[str, str]]:
        """Build exact path set and case-insensitive alias/title/stem -> path lookup."""
        docs = self.list_documents()
        exact_paths: set[str] = set()
        name_map: dict[str, str] = {}
        for d in docs:
            p = d["path"]
            exact_paths.add(p)
            stem = Path(p).stem
            candidates = [p, p[:-3] if p.endswith(".md") else p, stem, d["title"]]
            candidates.extend(d.get("aliases") or [])
            for c in candidates:
                key = str(c).strip().lower()
                if key and key not in name_map:
                    name_map[key] = p
        return exact_paths, name_map

    def resolve_and_store_links(
        self,
        src_path: str,
        parsed_links: list[ParsedLink],
        docs_dir: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Resolve ParsedLinks against existing documents (and attachments on disk) and store them atomically."""
        norm_src = normalize_rel_path(src_path)
        with self._tx():
            exact_paths, name_map = self._build_doc_lookup()
            rows: list[dict[str, Any]] = []

            for lk in parsed_links:
                dst_path: str | None = None
                is_broken = 1

                if lk.link_type == "attachment":
                    resolved = resolve_relative_path(norm_src, lk.raw_target)
                    if resolved:
                        dst_path = resolved
                        if docs_dir is not None:
                            if (docs_dir / resolved).exists():
                                is_broken = 0
                            elif (docs_dir / "attachments").exists():
                                target_name = glob.escape(Path(lk.raw_target).name)
                                matches = list((docs_dir / "attachments").rglob(target_name))
                                if matches:
                                    dst_path = normalize_rel_path(str(matches[0].relative_to(docs_dir)))
                                    is_broken = 0
                        else:
                            is_broken = 0
                elif lk.link_type == "md_link":
                    resolved = resolve_relative_path(norm_src, lk.raw_target)
                    if resolved:
                        if resolved in exact_paths:
                            dst_path = resolved
                            is_broken = 0
                        elif f"{resolved}.md" in exact_paths:
                            dst_path = f"{resolved}.md"
                            is_broken = 0
                elif lk.link_type == "wikilink":
                    key = lk.raw_target.strip().lower()
                    if key in name_map:
                        dst_path = name_map[key]
                        is_broken = 0
                    elif key.endswith(".md") and key[:-3] in name_map:
                        dst_path = name_map[key[:-3]]
                        is_broken = 0

                rows.append(
                    {
                        "src_path": norm_src,
                        "raw_target": lk.raw_target,
                        "dst_path": dst_path,
                        "link_type": lk.link_type,
                        "is_broken": is_broken,
                    }
                )

            self._conn.execute("DELETE FROM links WHERE src_path = ?", (norm_src,))
            for lk_row in rows:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO links (
                        src_path, raw_target, dst_path, link_type, is_broken
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        norm_src,
                        str(lk_row["raw_target"]),
                        lk_row["dst_path"],
                        str(lk_row["link_type"]),
                        int(lk_row["is_broken"]),
                    ),
                )
            return rows

    def heal_broken_links(
        self,
        new_doc_path: str,
        title: str | None = None,
        aliases: list[str] | None = None,
    ) -> int:
        """Scan broken links (is_broken=1) and self-heal any matching new_doc_path, title, or aliases."""
        norm_new = normalize_rel_path(new_doc_path)
        healed = 0
        with self._tx():
            doc = self.get_document(norm_new)
            eff_title = title if title is not None else (doc["title"] if doc else "")
            eff_aliases = aliases if aliases is not None else (doc["aliases"] if doc else [])

            stem = Path(norm_new).stem
            no_ext = norm_new[:-3] if norm_new.endswith(".md") else norm_new
            match_keys = {
                k.strip().lower()
                for k in [norm_new, no_ext, stem, eff_title, *(eff_aliases or [])]
                if k and str(k).strip()
            }

            broken_rows = self._conn.execute(
                "SELECT src_path, raw_target, link_type FROM links WHERE is_broken = 1"
            ).fetchall()
            for row in broken_rows:
                src_path = row["src_path"]
                raw_target = row["raw_target"]
                link_type = row["link_type"]
                matched = False

                if link_type == "md_link":
                    resolved = resolve_relative_path(src_path, raw_target)
                    if resolved and (resolved in (norm_new, no_ext) or f"{resolved}.md" == norm_new):
                        matched = True
                elif link_type == "wikilink":
                    key = raw_target.strip().lower()
                    if key in match_keys or (key.endswith(".md") and key[:-3] in match_keys):
                        matched = True

                if matched:
                    self._conn.execute(
                        """
                        UPDATE links SET dst_path = ?, is_broken = 0
                        WHERE src_path = ? AND raw_target = ? AND link_type = ?
                        """,
                        (norm_new, src_path, raw_target, link_type),
                    )
                    healed += 1
        return healed

    def get_outlinks(self, src_path: str) -> list[dict[str, Any]]:
        """Return all outgoing link rows for `src_path`."""
        norm_src = normalize_rel_path(src_path)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM links WHERE src_path = ? ORDER BY raw_target ASC, link_type ASC",
                (norm_src,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_inlinks(self, dst_path: str, only_valid: bool = True) -> list[dict[str, Any]]:
        """Return incoming link rows pointing to `dst_path` (filtered to non-broken by default)."""
        norm_dst = normalize_rel_path(dst_path)
        sql = "SELECT * FROM links WHERE dst_path = ?"
        if only_valid:
            sql += " AND is_broken = 0"
        sql += " ORDER BY src_path ASC, raw_target ASC"
        with self._lock:
            rows = self._conn.execute(sql, (norm_dst,)).fetchall()
            return [dict(r) for r in rows]

    def mark_inlinks_broken(self, deleted_path: str) -> int:
        norm_path = normalize_rel_path(deleted_path)
        with self._tx():
            cur = self._conn.execute(
                "UPDATE links SET dst_path = NULL, is_broken = 1 WHERE dst_path = ?",
                (norm_path,),
            )
            return cur.rowcount

    def rewrite_inlinks(self, old_path: str, new_path: str) -> int:
        old_norm = normalize_rel_path(old_path)
        new_norm = normalize_rel_path(new_path)
        with self._tx():
            cur = self._conn.execute(
                "UPDATE links SET dst_path = ? WHERE dst_path = ?",
                (new_norm, old_norm),
            )
            return cur.rowcount

    def get_neighbors(
        self,
        path: str,
        hops: int = 1,
        direction: str = "both",
    ) -> dict[str, Any]:
        """Traverse knowledge graph edges up to `hops` from `path` (direction: both|out|in)."""
        start = normalize_rel_path(path)
        hops = max(1, int(hops))
        direction = direction if direction in ("both", "out", "in") else "both"

        visited: set[str] = {start}
        queue: deque[tuple[str, int]] = deque([(start, 0)])
        neighbor_info: dict[str, dict[str, Any]] = {}
        edges: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str, str]] = set()

        with self._lock:
            while queue:
                curr, depth = queue.popleft()
                if depth >= hops:
                    continue

                if direction in ("both", "out"):
                    out_rows = self._conn.execute(
                        "SELECT * FROM links WHERE src_path = ? AND dst_path IS NOT NULL AND is_broken = 0",
                        (curr,),
                    ).fetchall()
                    for r in out_rows:
                        dst = r["dst_path"]
                        ekey = (r["src_path"], dst, r["raw_target"], r["link_type"])
                        if ekey not in seen_edges:
                            seen_edges.add(ekey)
                            edges.append(dict(r))
                        if dst not in visited:
                            visited.add(dst)
                            doc = self.get_document(dst)
                            neighbor_info[dst] = {
                                "path": dst,
                                "zone": doc["zone"] if doc else infer_zone(dst),
                                "title": doc["title"] if doc else Path(dst).stem,
                                "status": doc["status"] if doc else "unknown",
                                "hop": depth + 1,
                                "direction": "out",
                            }
                            queue.append((dst, depth + 1))

                if direction in ("both", "in"):
                    in_rows = self._conn.execute(
                        "SELECT * FROM links WHERE dst_path = ? AND is_broken = 0",
                        (curr,),
                    ).fetchall()
                    for r in in_rows:
                        src = r["src_path"]
                        ekey = (src, r["dst_path"], r["raw_target"], r["link_type"])
                        if ekey not in seen_edges:
                            seen_edges.add(ekey)
                            edges.append(dict(r))
                        if src not in visited:
                            visited.add(src)
                            doc = self.get_document(src)
                            neighbor_info[src] = {
                                "path": src,
                                "zone": doc["zone"] if doc else infer_zone(src),
                                "title": doc["title"] if doc else Path(src).stem,
                                "status": doc["status"] if doc else "unknown",
                                "hop": depth + 1,
                                "direction": "in",
                            }
                            queue.append((src, depth + 1))

        neighbors = sorted(neighbor_info.values(), key=lambda x: (x["hop"], x["path"]))
        return {
            "path": start,
            "hops": hops,
            "direction": direction,
            "neighbors": neighbors,
            "edges": edges,
        }

    def get_known_entities(self) -> set[str]:
        """Load all non-empty document titles and aliases as the Vault dynamic entity dictionary."""
        entities: set[str] = set()
        with self._lock:
            rows = self._conn.execute("SELECT title, aliases_json FROM documents").fetchall()
            for r in rows:
                t = (r["title"] or "").strip()
                if t:
                    entities.add(t)
                try:
                    for a in json.loads(r["aliases_json"] or "[]"):
                        s = str(a).strip()
                        if s:
                            entities.add(s)
                except (TypeError, ValueError):
                    pass
        return entities

    def list_broken_links(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM links WHERE is_broken = 1 ORDER BY src_path ASC, raw_target ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def list_orphans(self, zone: str | None = None) -> list[dict[str, Any]]:
        """List documents with zero non-broken incoming links."""
        params: list[Any] = []
        zone_clause = ""
        if zone is not None:
            zone_clause = " AND d.zone = ?"
            params.append(zone)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT d.*
                FROM documents d
                LEFT JOIN links l
                    ON l.dst_path = d.path AND l.is_broken = 0 AND l.src_path != d.path
                WHERE l.src_path IS NULL{zone_clause}
                ORDER BY d.path ASC
                """,
                params,
            ).fetchall()
            return [_row_to_doc(r) for r in rows]

    # ---------- Sync Cursors & Pending Impacts ----------

    def get_cursor(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM sync_cursors WHERE key = ?",
                (key,),
            ).fetchone()
            return row["value"] if row is not None else None

    def set_cursor(self, key: str, value: str) -> None:
        now = _utc_now()
        with self._tx():
            self._conn.execute(
                """
                INSERT INTO sync_cursors (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, str(value), now),
            )

    def add_pending_impact(
        self,
        event_type: str,
        source_path: str,
        detail: dict[str, Any] | str,
    ) -> int:
        norm_src = normalize_rel_path(source_path)
        detail_json = detail if isinstance(detail, str) else _json_dumps(detail)
        now = _utc_now()
        with self._tx():
            cur = self._conn.execute(
                """
                INSERT INTO pending_impacts (event_type, source_path, detail_json, status, created_at)
                VALUES (?, ?, ?, 'pending', ?)
                """,
                (event_type, norm_src, detail_json, now),
            )
            return int(cur.lastrowid)

    def count_pending_impacts(self, status: str | None = "pending") -> int:
        """Return O(1) SQLite count of pending_impacts without loading or parsing detail_json blobs."""
        with self._lock:
            if status is None:
                row = self._conn.execute("SELECT COUNT(*) FROM pending_impacts").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM pending_impacts WHERE status = ?",
                    (status,),
                ).fetchone()
            return int(row[0]) if row is not None else 0

    def list_pending_impacts(self, status: str | None = "pending") -> list[dict[str, Any]]:
        with self._lock:
            if status is None:
                rows = self._conn.execute(
                    "SELECT * FROM pending_impacts ORDER BY id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM pending_impacts WHERE status = ? ORDER BY id ASC",
                    (status,),
                ).fetchall()
            result: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                try:
                    d["detail"] = json.loads(d["detail_json"])
                except (TypeError, ValueError):
                    d["detail"] = {}
                result.append(d)
            return result

    def update_pending_impact_status(self, impact_id: int, status: str) -> bool:
        with self._tx():
            cur = self._conn.execute(
                "UPDATE pending_impacts SET status = ? WHERE id = ?",
                (status, impact_id),
            )
            return cur.rowcount > 0
