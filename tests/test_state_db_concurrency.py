"""Multi-threaded concurrency & atomicity tests for StateDB (SQLite WAL + RLock)."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from aiwiki.parser import ParsedLink
from aiwiki.state_db import StateDB


def test_state_db_concurrent_mixed_workload(tmp_path: Path):
    """Hammer one StateDB from 10 concurrent threads with mixed CRUD, rename, delete, link heal, and cursors."""
    db = StateDB(tmp_path)
    errors: list[Exception] = []
    num_workers = 10
    rounds = 15

    # Pre-seed a hub note with broken links that workers will heal & break concurrently
    db.upsert_document(
        path="notes/hub.md",
        zone="notes",
        title="Hub Note",
        aliases=[],
        file_sha256="sha-hub",
        frontmatter={"title": "Hub Note"},
    )
    db.replace_doc_links(
        "notes/hub.md",
        [
            {
                "raw_target": f"Entity-{w}",
                "dst_path": None,
                "link_type": "wikilink",
                "is_broken": 1,
            }
            for w in range(num_workers)
        ],
    )

    barrier = threading.Barrier(num_workers)

    def worker(wid: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            base_path = f"wiki/entities/entity-{wid}.md"
            renamed_path = f"wiki/topics/entity-{wid}-moved.md"

            for r in range(rounds):
                # 1. Upsert document & replace chunks
                db.upsert_document(
                    path=base_path,
                    zone="wiki",
                    title=f"Entity-{wid}",
                    aliases=[f"E{wid}", f"Alias-{wid}-{r}"],
                    file_sha256=f"sha-{wid}-{r}",
                    frontmatter={"title": f"Entity-{wid}", "round": r},
                )
                cids = db.replace_chunks(
                    base_path,
                    [
                        {
                            "h2_title": "概述",
                            "seq": 0,
                            "norm_sha256": f"n-{wid}-{r}",
                            "anchor_text": f"anchor {wid} {r}",
                            "struct_sig": "{}",
                            "qdrant_point_id": f"pt-{wid}-{r}",
                        }
                    ],
                )
                db.update_chunk_metadata(cids[0], h2_title=f"概述-{r}")

                # 2. Resolve & store outgoing link + heal broken inlinks
                db.resolve_and_store_links(
                    base_path,
                    [ParsedLink(raw_target="Hub Note", link_type="wikilink")],
                )
                db.heal_broken_links(base_path)

                # 3. Read graph & entities concurrently
                db.get_neighbors(base_path, hops=1, direction="both")
                db.get_known_entities()
                db.list_orphans()

                # 4. Cursor & pending impact updates
                db.set_cursor(f"cursor-{wid}", str(r))
                imp_id = db.add_pending_impact("update_t2", base_path, {"round": r})
                assert db.count_pending_impacts(status=None) >= 1
                db.update_pending_impact_status(imp_id, "done")

                # 5. Rename then either keep (last round) or delete
                db.rename_document(base_path, renamed_path)
                if r < rounds - 1:
                    db.delete_document(renamed_path)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futs = [pool.submit(worker, w) for w in range(num_workers)]
        for f in as_completed(futs):
            f.result()

    assert errors == [], f"Concurrency errors occurred: {errors}"
    assert db.count_pending_impacts(status="pending") == 0
    assert db.count_pending_impacts(status="done") == num_workers * rounds
    assert db.count_pending_impacts(status=None) == num_workers * rounds

    # Verify DB structural integrity: no orphan chunks, consistent doc/chunk/cursor counts
    docs = db.list_documents()
    doc_paths = {d["path"] for d in docs}
    assert "notes/hub.md" in doc_paths
    for w in range(num_workers):
        assert f"wiki/topics/entity-{w}-moved.md" in doc_paths
        assert db.get_cursor(f"cursor-{w}") == str(rounds - 1)
        chunks = db.get_chunks(f"wiki/topics/entity-{w}-moved.md")
        assert len(chunks) == 1

    # Direct SQLite check: zero orphan chunks whose doc_path is missing from documents + index exists
    conn = sqlite3.connect(tmp_path / ".aiwiki" / "state.db")
    orphan_chunks = conn.execute(
        "SELECT COUNT(*) FROM chunks c LEFT JOIN documents d ON c.doc_path = d.path WHERE d.path IS NULL"
    ).fetchone()[0]
    fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    indexes = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
    }
    conn.close()

    assert orphan_chunks == 0
    assert fk_violations == []
    assert "idx_pending_impacts_status" in indexes

    # Idempotent close()
    db.close()
    db.close()


def test_count_pending_impacts_o1_index_and_matches_list(tmp_path: Path):
    """count_pending_impacts uses idx_pending_impacts_status and matches list_pending_impacts without JSON parsing."""
    with StateDB(tmp_path) as db:
        assert db.count_pending_impacts() == 0
        assert db.count_pending_impacts(status=None) == 0

        id1 = db.add_pending_impact("create", "notes/a.md", {"blob": "x" * 1024})
        id2 = db.add_pending_impact("update_t2", "notes/b.md", {"blob": "y" * 1024})
        db.add_pending_impact("delete", "notes/c.md", "{not-valid-json")

        db.update_pending_impact_status(id1, "done")
        db.update_pending_impact_status(id2, "skipped")

        assert db.count_pending_impacts("pending") == len(db.list_pending_impacts("pending")) == 1
        assert db.count_pending_impacts("done") == len(db.list_pending_impacts("done")) == 1
        assert db.count_pending_impacts("skipped") == len(db.list_pending_impacts("skipped")) == 1
        assert db.count_pending_impacts(None) == len(db.list_pending_impacts(None)) == 3

        # Verify SQLite query plan uses idx_pending_impacts_status
        plan_rows = db._conn.execute(
            "EXPLAIN QUERY PLAN SELECT COUNT(*) FROM pending_impacts WHERE status = ?",
            ("pending",),
        ).fetchall()
        plan_detail = " ".join(str(tuple(r)) for r in plan_rows)
        assert "idx_pending_impacts_status" in plan_detail

