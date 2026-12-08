"""Scenario 4 — watcher: a short debounce from `.aiwiki/config.yaml` makes a file saved directly on disk
searchable without any explicit `sync`."""

from __future__ import annotations

import time

import pytest

pytestmark = pytest.mark.e2e

WATCH_CONFIG = {"fast_debounce_seconds": 0.5}


def test_watcher_picks_up_disk_save_without_explicit_sync(vault_factory, helpers):
    vault = vault_factory(config=WATCH_CONFIG)

    started = vault.cli("daemon", "start")
    assert started["status"] == "ok"
    status = helpers.wait_until(
        lambda: (s := vault.daemon_status())["watcher_active"] and s, timeout=20, desc="watcher active"
    )
    assert status["watcher_backend"] in ("watchdog", "polling")
    assert status["last_fast_sync_at"] is None

    # A note saved straight to disk (as Obsidian would) — no CLI sync call.
    vault.write(
        "notes/watched-note.md",
        "---\ntitle: Watched Note\nzone: notes\n---\n\n# Watched Note\n\n"
        "## Finding\nZebraQuokkaToken appears only in this freshly saved note about rotary embeddings.\n",
    )

    hits = helpers.wait_until(
        lambda: vault.search("ZebraQuokkaToken", mode="keyword", scope="notes"),
        timeout=45,
        interval=0.5,
        desc="watcher-driven fast sync to index the new note",
    )
    assert [h["path"] for h in hits] == ["notes/watched-note.md"]
    assert vault.daemon_status()["last_fast_sync_at"] is not None
    rows = vault.query_db("SELECT path, zone FROM documents WHERE path = ?", ("notes/watched-note.md",))
    assert rows == [{"path": "notes/watched-note.md", "zone": "notes"}]

    # An edit on disk is picked up too (T2 number flip -> fresh content searchable).
    vault.write(
        "notes/watched-note.md",
        "---\ntitle: Watched Note\nzone: notes\n---\n\n# Watched Note\n\n"
        "## Finding\nZebraQuokkaToken appears only in this freshly saved note; RoPE base raised to 500000.\n",
    )
    helpers.wait_until(
        lambda: vault.search("500000", mode="keyword", scope="notes"),
        timeout=45,
        interval=0.5,
        desc="watcher-driven fast sync of an edit",
    )

    # Deleting on disk removes it from the index (no ghost hits), still without explicit sync.
    (vault.docs / "notes/watched-note.md").unlink()
    helpers.wait_until(
        lambda: vault.search("ZebraQuokkaToken", mode="keyword", scope="all") == [],
        timeout=45,
        interval=0.5,
        desc="watcher-driven delete",
    )

    # Files in ignored dirs never reach the index.
    (vault.docs / ".obsidian" / "scratch.md").write_text("# IgnoredTokenXyz\n", encoding="utf-8")
    vault.write("attachments/readme.md", "# IgnoredTokenXyz\n")
    time.sleep(2.0)
    assert vault.search("IgnoredTokenXyz", mode="keyword", scope="all") == []
    assert len(vault.daemon_processes()) == 1
