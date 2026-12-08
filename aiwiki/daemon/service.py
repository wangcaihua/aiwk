"""Production DaemonService owning SQLite StateDB, Qdrant index, and sync/fuse engines."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

from aiwiki.daemon.client import aiwiki_dir


def normalize_doc_rel_path(vault_root: Path, path: str) -> str:
    """Normalize a user-supplied doc path to a path relative to docs/."""
    p = path.strip().replace("\\", "/")
    if p.startswith("./"):
        p = p[2:]
    if p.startswith("docs/"):
        p = p[5:]
    try:
        cand = Path(path)
        if cand.is_absolute():
            docs_root = (vault_root / "docs").resolve()
            p = cand.resolve().relative_to(docs_root).as_posix()
    except (ValueError, OSError):
        pass
    return p


class DaemonService:
    """Production service owned exclusively by aiwiki-daemon.

    Lazily initializes StateDB, WikiSearchIndex, SyncEngine, SlowTrackEngine,
    Mem0SourceSyncer, and FeishuExporter so that Qdrant and SQLite write
    connections live solely inside this single daemon process.
    All mutating/index operations are serialized by `_write_lock`.
    """

    def __init__(self, vault_root: Path) -> None:
        self.vault_root = Path(vault_root).resolve()
        self._init_lock = threading.Lock()
        self._write_lock = threading.RLock()
        self._closed = False
        self._state_db: Any = None
        self._search_index: Any = None
        self._sync_engine: Any = None
        self._slow_track: Any = None
        self._mem0_syncer: Any = None
        self._feishu_exporter: Any = None

    def _get_state_db(self) -> Any:
        if self._state_db is None:
            with self._init_lock:
                if self._state_db is None:
                    from aiwiki.state_db import StateDB

                    db_path = aiwiki_dir(self.vault_root) / "state.db"
                    self._state_db = StateDB(db_path)
        return self._state_db

    def _get_search_index(self) -> Any:
        if self._search_index is None:
            with self._init_lock:
                if self._search_index is None:
                    from aiwiki.search_index import WikiSearchIndex

                    qdrant_path = os.environ.get("AIWIKI_QDRANT_PATH") or str(aiwiki_dir(self.vault_root) / "qdrant")
                    self._search_index = WikiSearchIndex(qdrant_path=qdrant_path)
        return self._search_index

    def _get_sync_engine(self) -> Any:
        if self._sync_engine is None:
            from aiwiki.sync_engine import SyncEngine

            self._sync_engine = SyncEngine(
                vault_root=self.vault_root,
                state_db=self._get_state_db(),
                search_index=self._get_search_index(),
            )
        return self._sync_engine

    def _get_slow_track(self) -> Any:
        if self._slow_track is None:
            from aiwiki.slow_track import SlowTrackEngine

            self._slow_track = SlowTrackEngine(
                vault_root=self.vault_root,
                state_db=self._get_state_db(),
                search_index=self._get_search_index(),
                sync_engine=self._get_sync_engine(),
            )
        return self._slow_track

    def _get_mem0_syncer(self) -> Any:
        if self._mem0_syncer is None:
            from aiwiki.mem0_source import Mem0SourceSyncer

            self._mem0_syncer = Mem0SourceSyncer(
                vault_root=self.vault_root,
                state_db=self._get_state_db(),
                search_index=self._get_search_index(),
                sync_engine=self._get_sync_engine(),
            )
        return self._mem0_syncer

    def _get_feishu_exporter(self) -> Any:
        if self._feishu_exporter is None:
            from aiwiki.feishu_export import FeishuExporter

            self._feishu_exporter = FeishuExporter(
                vault_root=self.vault_root,
                state_db=self._get_state_db(),
                search_index=self._get_search_index(),
            )
        return self._feishu_exporter

    def sync(self, full: bool = False, dry_run: bool = False, explain: bool = False) -> dict[str, Any]:
        with self._write_lock:
            return self._get_sync_engine().sync(full=full, dry_run=dry_run, explain=explain)

    def fuse(self, dry_run: bool = False, explain: bool = False) -> dict[str, Any]:
        with self._write_lock:
            return self._get_slow_track().process_pending(dry_run=dry_run, explain=explain)

    def sync_memory(self, dry_run: bool = False) -> dict[str, Any]:
        with self._write_lock:
            return self._get_mem0_syncer().sync_memories(dry_run=dry_run)

    def export_feishu(
        self,
        file_path: str | None = None,
        topic: str | None = None,
        top_k: int = 5,
        folder_token: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        if bool(file_path) == bool(topic):
            raise ValueError("Specify exactly one of file_path or topic")
        with self._write_lock:
            exporter = self._get_feishu_exporter()
            if file_path:
                return exporter.export_file(file_path, folder_token=folder_token, dry_run=dry_run)
            assert topic is not None
            return exporter.export_topic(topic, top_k=top_k, folder_token=folder_token, dry_run=dry_run)

    def pending_impacts_count(self) -> int:
        """Non-blocking pending impact count (never acquires _write_lock so /health never stalls)."""
        db = self._state_db
        if db is None:
            db_path = aiwiki_dir(self.vault_root) / "state.db"
            if not db_path.exists():
                return 0
            try:
                db = self._get_state_db()
            except Exception:
                return 0
        try:
            return len(db.list_pending_impacts(status="pending"))
        except Exception:
            return 0

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        scope: str = "all",
        top_k: int = 5,
        threshold: float = 0.35,
        explain: bool = False,
    ) -> dict[str, Any]:
        with self._write_lock:
            hits = self._get_search_index().search(
                query,
                mode=mode,
                scope=scope,
                top_k=top_k,
                threshold=threshold,
                explain=explain,
            )
            return {
                "query": query,
                "mode": mode,
                "scope": scope,
                "hits": hits,
            }

    def read(self, path: str, section: str | None = None) -> dict[str, Any]:
        from aiwiki.ingest_tools import read_markdown

        return read_markdown(self.vault_root, path=path, section=section)

    def links(self, path: str, hops: int = 1, direction: str = "both") -> dict[str, Any]:
        rel_path = normalize_doc_rel_path(self.vault_root, path)
        res = self._get_state_db().get_neighbors(rel_path, hops=hops, direction=direction)
        if isinstance(res, dict):
            return res
        return {
            "path": rel_path,
            "hops": hops,
            "direction": direction,
            "neighbors": res,
        }

    def write(
        self,
        zone: str,
        slug: str,
        content: str,
        frontmatter: dict[str, Any] | None = None,
        patch: bool = False,
        sync: bool = True,
    ) -> dict[str, Any]:
        from aiwiki.ingest_tools import write_markdown

        with self._write_lock:
            res = write_markdown(
                self.vault_root,
                zone=zone,
                slug=slug,
                content=content,
                frontmatter=frontmatter,
                patch=patch,
            )
            if sync:
                try:
                    res["sync"] = self._get_sync_engine().sync(full=False, dry_run=False, explain=False)
                except Exception as exc:
                    res["sync_error"] = str(exc)
            return res

    def lint(self, fix_links: bool = False, semantic: bool = False) -> dict[str, Any]:
        from aiwiki.ingest_tools import run_lint

        with self._write_lock:
            db = self._get_state_db()
            return run_lint(self.vault_root, state_db=db, fix_links=fix_links, semantic=semantic)

    def media_put(self, src_path_or_url: str, bucket: str) -> dict[str, Any]:
        from aiwiki.ingest_tools import put_media

        with self._write_lock:
            return put_media(self.vault_root, src_path_or_url=src_path_or_url, bucket=bucket)

    def parse_pdf(self, path_or_url: str, bucket: str | None = None) -> dict[str, Any]:
        from aiwiki.ingest_tools import parse_pdf

        with self._write_lock:
            return parse_pdf(self.vault_root, path_or_url=path_or_url, bucket=bucket)

    def weave(
        self,
        source_paths: list[str] | None = None,
        extract: bool = True,
        autolink: bool = True,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        from aiwiki.weaver import WikiWeaver

        with self._write_lock:
            weaver = WikiWeaver(
                self.vault_root,
                state_db=self._get_state_db(),
                search_index=self._get_search_index(),
                sync_engine=self._get_sync_engine(),
            )
            return weaver.weave(
                source_paths=source_paths,
                extract=extract,
                autolink=autolink,
                dry_run=dry_run,
            )

    def close(self) -> None:
        """Idempotently close Qdrant and SQLite handles exactly once."""
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            if self._search_index is not None:
                try:
                    self._search_index.close()
                except Exception:
                    pass
                self._search_index = None
            if self._state_db is not None:
                try:
                    self._state_db.close()
                except Exception:
                    pass
                self._state_db = None
