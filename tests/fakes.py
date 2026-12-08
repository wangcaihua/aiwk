"""Shared test doubles for AIWiki unit and integration tests (kept out of production code)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any


def fake_embed(text: str, dims: int = 16) -> list[float]:
    """Deterministic offline hash-based embedding vector."""
    vec = [0.0] * dims
    for idx, ch in enumerate(text.lower()):
        vec[(ord(ch) + idx) % dims] += 1.0
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


def fake_embed_batch(texts: list[str], dims: int = 16) -> list[list[float]]:
    return [fake_embed(t, dims=dims) for t in texts]


class MockDaemonService:
    """Lightweight in-memory service for daemon concurrency/recovery tests (zero external APIs)."""

    def __init__(self, vault_root: Path) -> None:
        self.vault_root = Path(vault_root).resolve()
        self._lock = threading.RLock()
        self._docs: dict[str, dict[str, Any]] = {}
        self._request_count = 0
        self.closed = False

    def sync(self, full: bool = False, dry_run: bool = False, explain: bool = False) -> dict[str, Any]:
        with self._lock:
            self._request_count += 1
            return {
                "status": "ok",
                "full": full,
                "dry_run": dry_run,
                "explain": explain,
                "created": 0,
                "updated": 0,
                "deleted": 0,
                "renamed": 0,
                "chunks_embedded": 0,
                "decisions": [],
            }

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        scope: str = "all",
        top_k: int = 5,
        threshold: float = 0.35,
        explain: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            self._request_count += 1
            hits = []
            q_lower = query.lower()
            for rel_path, doc in self._docs.items():
                if scope != "all" and doc.get("zone") != scope:
                    continue
                if q_lower in doc.get("content", "").lower() or q_lower in doc.get("title", "").lower():
                    hits.append(
                        {
                            "score": 0.9,
                            "payload": {
                                "doc_path": rel_path,
                                "slug": Path(rel_path).stem,
                                "title": doc.get("title", Path(rel_path).stem),
                                "section": "Overview",
                                "zone": doc.get("zone", "wiki"),
                                "text": doc.get("content", "")[:200],
                            },
                        }
                    )
            return {"query": query, "mode": mode, "scope": scope, "hits": hits[:top_k]}

    def read(self, path: str, section: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._request_count += 1
            doc = self._docs.get(path)
            if doc is None:
                raise FileNotFoundError(f"Document not found: {path}")
            return {
                "path": path,
                "title": doc.get("title", Path(path).stem),
                "frontmatter": doc.get("frontmatter", {}),
                "section": section,
                "content": doc.get("content", ""),
            }

    def links(self, path: str, hops: int = 1, direction: str = "both") -> dict[str, Any]:
        with self._lock:
            self._request_count += 1
            return {"path": path, "hops": hops, "direction": direction, "neighbors": []}

    def write(
        self,
        zone: str,
        slug: str,
        content: str,
        frontmatter: dict[str, Any] | None = None,
        patch: bool = False,
        sync: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            self._request_count += 1
            rel_path = f"{zone}/{slug}.md"
            self._docs[rel_path] = {
                "zone": zone,
                "slug": slug,
                "title": (frontmatter or {}).get("title", slug),
                "frontmatter": frontmatter or {},
                "content": content,
            }
            return {"path": rel_path, "zone": zone, "slug": slug, "written": True}

    def lint(self, fix_links: bool = False, semantic: bool = False) -> dict[str, Any]:
        with self._lock:
            self._request_count += 1
            res: dict[str, Any] = {
                "ok": True,
                "fix_links": fix_links,
                "issues": [],
                "fixed": [],
                "summary": {"total_issues": 0},
            }
            if semantic:
                res["semantic"] = {"stale_pages": [], "contradictions": []}
            return res

    def media_put(self, src_path_or_url: str, bucket: str) -> dict[str, Any]:
        return {"bucket": bucket, "source": src_path_or_url, "rel_path": f"attachments/{bucket}/mock.bin"}

    def parse_pdf(self, path_or_url: str, bucket: str | None = None) -> dict[str, Any]:
        return {"source": path_or_url, "bucket": bucket or "mock", "markdown": "", "images": []}

    def fuse(self, dry_run: bool = False, explain: bool = False) -> dict[str, Any]:
        with self._lock:
            self._request_count += 1
            return {
                "dry_run": dry_run,
                "explain": explain,
                "processed": 0,
                "updated_pages": [],
                "created_pages": [],
                "notes_warnings": [],
                "actions": [],
            }

    def pending_impacts_count(self) -> int:
        return 0

    def sync_memory(self, dry_run: bool = False) -> dict[str, Any]:
        with self._lock:
            self._request_count += 1
            return {
                "dry_run": dry_run,
                "total_memories": 0,
                "new_memories": 0,
                "created_entities": [],
                "updated_entities": [],
                "evolution_entries": 0,
                "commits": [],
                "events": [],
            }

    def export_feishu(
        self,
        file_path: str | None = None,
        topic: str | None = None,
        top_k: int = 5,
        folder_token: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            self._request_count += 1
            if bool(file_path) == bool(topic):
                raise ValueError("Specify exactly one of file_path or topic")
            if file_path:
                return {
                    "dry_run": dry_run,
                    "mode": "file",
                    "source_path": file_path,
                    "doc_token": "doxcn_mock",
                    "url": "https://feishu.cn/docx/doxcn_mock",
                    "action": "create",
                    "uploaded_images": [],
                    "grid_tables_converted": 0,
                }
            return {
                "dry_run": dry_run,
                "mode": "topic",
                "topic": topic,
                "source_pages": [],
                "doc_token": "doxcn_mock_topic",
                "url": "https://feishu.cn/docx/doxcn_mock_topic",
                "action": "create",
            }

    def close(self) -> None:
        self.closed = True
