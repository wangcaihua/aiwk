"""AIWiki CRUD Sync Engine: scans docs/**/*.md and executes DESIGN.md 5.3 update matrix."""

from __future__ import annotations

import stat
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

from aiwiki.diff_engine import DocChangePlan, classify_document_change
from aiwiki.parser import (
    IGNORED_DIRS,
    ParsedChunk,
    ParsedDoc,
    normalize_rel_path,
    parse_document,
    sha256_text,
)
from aiwiki.search_index import TOKENIZER_VERSION, WikiSearchIndex
from aiwiki.state_db import StateDB
from aiwiki.vault_ops import git_run


def _is_ignored_path(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts[:-1]:
        if part in IGNORED_DIRS or part.startswith("."):
            return True
    filename = rel_parts[-1]
    if filename.startswith("."):
        return True
    return False


def _git_cmd(vault_root: Path, args: list[str]) -> str | None:
    proc = git_run(vault_root, args, timeout=5)
    if proc is None or proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _detect_git_renames(
    vault_root: Path,
    last_commit: str | None,
) -> list[tuple[str, str]]:
    """Detect renamed docs/**/*.md via git diff --find-renames (committed or staged)."""
    renames: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    queries: list[list[str]] = []
    if last_commit:
        queries.append(["diff", "--find-renames", "--name-status", "-M", last_commit, "--", "docs"])
    queries.append(["diff", "--find-renames", "--name-status", "-M", "HEAD", "--", "docs"])
    queries.append(["diff", "--cached", "--find-renames", "--name-status", "-M", "--", "docs"])

    for q in queries:
        out = _git_cmd(vault_root, q)
        if not out:
            continue
        for line in out.splitlines():
            parts = line.split("\t")
            if len(parts) >= 3 and parts[0].startswith("R"):
                old_raw, new_raw = parts[1].strip(), parts[2].strip()
                if old_raw.startswith("docs/") and new_raw.startswith("docs/"):
                    old_rel = normalize_rel_path(old_raw[len("docs/") :])
                    new_rel = normalize_rel_path(new_raw[len("docs/") :])
                    pair = (old_rel, new_rel)
                    if pair not in seen:
                        seen.add(pair)
                        renames.append(pair)
    return renames


class SyncEngine:
    """Orchestrates Markdown CRUD detection, semantic diffing, SQLite state, and Qdrant index."""

    def __init__(
        self,
        vault_root: Path | str,
        state_db: StateDB,
        search_index: WikiSearchIndex,
        semantic_sim_fn: Callable[[str, str], float] | None = None,
    ) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.docs_dir = self.vault_root / "docs"
        self.state_db = state_db
        self.search_index = search_index
        self.semantic_sim_fn = semantic_sim_fn
        self._sync_lock = threading.RLock()
        self._stat_cache: dict[str, tuple[int, int, str, str]] = {}

    def _scan_docs(self) -> dict[str, tuple[Path, str, str]]:
        """Scan docs/**/*.md ignoring .obsidian/, attachments/, stylesheets/.

        Uses `(st_mtime_ns, st_size)` stat cache to skip reading and hashing unchanged files.
        Returns {rel_path: (abs_path, content, file_sha256)}.
        """
        if not self.docs_dir.is_dir():
            self._stat_cache.clear()
            return {}
        found: dict[str, tuple[Path, str, str]] = {}
        for md_file in sorted(self.docs_dir.rglob("*.md")):
            try:
                st = md_file.stat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            rel = md_file.relative_to(self.docs_dir)
            if _is_ignored_path(rel.parts):
                continue
            rel_path = normalize_rel_path(rel.as_posix())
            mtime_ns = st.st_mtime_ns
            size = st.st_size
            cached = self._stat_cache.get(rel_path)
            if cached is not None and cached[0] == mtime_ns and cached[1] == size:
                content, file_sha = cached[2], cached[3]
            else:
                content = md_file.read_text(encoding="utf-8")
                file_sha = sha256_text(content)
                self._stat_cache[rel_path] = (mtime_ns, size, content, file_sha)
            found[rel_path] = (md_file, content, file_sha)

        for cached_path in list(self._stat_cache):
            if cached_path not in found:
                del self._stat_cache[cached_path]
        return found

    @staticmethod
    def _record_doc_entities(known_entities: set[str], parsed: ParsedDoc) -> None:
        title = (parsed.title or "").strip()
        if title:
            known_entities.add(title)
        for alias in parsed.aliases:
            cleaned = str(alias).strip()
            if cleaned:
                known_entities.add(cleaned)

    def _get_doc_outlinks(self, src_path: str) -> list[dict[str, Any]]:
        return self.state_db.get_outlinks(src_path)

    def _get_doc_inlinks(self, dst_path: str) -> list[dict[str, Any]]:
        return self.state_db.get_inlinks(dst_path, only_valid=True)

    @staticmethod
    def _build_qdrant_payload(
        doc: ParsedDoc,
        chunk: ParsedChunk,
        chunk_id: str,
        point_id: str,
    ) -> dict[str, Any]:
        return {
            "chunk_id": chunk_id,
            "qdrant_point_id": point_id,
            "doc_path": doc.path,
            "zone": doc.zone,
            "slug": Path(doc.path).stem,
            "title": doc.title,
            "h2_title": chunk.h2_title,
            "section": chunk.h2_title,
            "seq": chunk.seq,
            "text": chunk.text,
            "status": doc.status,
            "aliases": doc.aliases,
            "tags": doc.frontmatter.get("tags") or [],
        }

    @staticmethod
    def _build_chunk_row(
        chunk_id: str,
        point_id: str,
        chunk: ParsedChunk,
        anchor_text: str,
    ) -> dict[str, Any]:
        return {
            "chunk_id": chunk_id,
            "qdrant_point_id": point_id,
            "h2_title": chunk.h2_title,
            "seq": chunk.seq,
            "norm_sha256": chunk.norm_sha256,
            "anchor_text": anchor_text,
            "struct_sig": chunk.struct_sig,
        }

    def _detect_renames(
        self,
        deleted_paths: set[str],
        created_paths: set[str],
        db_docs: dict[str, dict[str, Any]],
        disk_docs: dict[str, tuple[Path, str, str]],
    ) -> list[tuple[str, str]]:
        """Detect renames via git diff --find-renames first, then file_sha256 match for non-git/untracked."""
        if not deleted_paths or not created_paths:
            return []

        renames: list[tuple[str, str]] = []
        used_old: set[str] = set()
        used_new: set[str] = set()

        # 1. Git rename detection
        last_commit = self.state_db.get_cursor("last_git_commit")
        for old_rel, new_rel in _detect_git_renames(self.vault_root, last_commit):
            if (
                old_rel in deleted_paths
                and new_rel in created_paths
                and old_rel not in used_old
                and new_rel not in used_new
            ):
                renames.append((old_rel, new_rel))
                used_old.add(old_rel)
                used_new.add(new_rel)

        # 2. Content SHA-256 fallback (works for non-git vaults & unstaged moves)
        remaining_new_by_sha: dict[str, list[str]] = {}
        for new_rel in sorted(created_paths - used_new):
            _, _, new_sha = disk_docs[new_rel]
            remaining_new_by_sha.setdefault(new_sha, []).append(new_rel)

        for old_rel in sorted(deleted_paths - used_old):
            old_sha = db_docs[old_rel]["file_sha256"]
            candidates = remaining_new_by_sha.get(old_sha)
            if candidates:
                new_rel = candidates.pop(0)
                renames.append((old_rel, new_rel))
                used_old.add(old_rel)
                used_new.add(new_rel)

        return renames

    def _apply_create(
        self,
        parsed: ParsedDoc,
        dry_run: bool,
        explain: bool,
        last_ai_sha256: str | None = None,
    ) -> dict[str, Any]:
        healed = 0
        dense_count = len(parsed.chunks)

        if not dry_run:
            chunk_rows: list[dict[str, Any]] = []
            qdrant_chunks: list[dict[str, Any]] = []
            for ch in parsed.chunks:
                cid = str(uuid.uuid4())
                chunk_rows.append(self._build_chunk_row(cid, cid, ch, anchor_text=ch.text))
                qdrant_chunks.append(self._build_qdrant_payload(parsed, ch, cid, cid))

            # Write Qdrant BEFORE SQLite documents.file_sha256 so partial failures never permanently skip files
            if qdrant_chunks:
                self.search_index.upsert_chunks(qdrant_chunks)

            eff_ai_sha = last_ai_sha256
            if eff_ai_sha is None and parsed.zone == "wiki":
                pending_sha = self.state_db.get_cursor(f"pending_ai_sha:{parsed.path}")
                if pending_sha == parsed.file_sha256:
                    eff_ai_sha = pending_sha

            self.state_db.upsert_document(
                path=parsed.path,
                zone=parsed.zone,
                title=parsed.title,
                aliases=parsed.aliases,
                file_sha256=parsed.file_sha256,
                frontmatter=parsed.frontmatter,
                status=parsed.status,
                last_ai_sha256=eff_ai_sha,
            )
            self.state_db.replace_chunks(parsed.path, chunk_rows)
            self.state_db.resolve_and_store_links(
                parsed.path, parsed.links, docs_dir=self.docs_dir
            )
            healed = self.state_db.heal_broken_links(
                parsed.path, title=parsed.title, aliases=parsed.aliases
            )
            if parsed.zone in ("notes", "sources") and parsed.status == "active":
                self.state_db.add_pending_impact(
                    "create",
                    parsed.path,
                    {
                        "source_path": parsed.path,
                        "zone": parsed.zone,
                        "title": parsed.title,
                        "chunks": len(parsed.chunks),
                        "changed_h2": [c.h2_title for c in parsed.chunks],
                        "summary": parsed.body[:400].strip(),
                    },
                )

        event: dict[str, Any] = {
            "op": "create",
            "path": parsed.path,
            "zone": parsed.zone,
            "chunks": dense_count,
            "healed_links": healed,
        }
        if explain:
            event["reason"] = f"Create: 新建文档，全量嵌入 {dense_count} 个 Chunk"
        return event

    def _apply_delete(
        self,
        old_path: str,
        dry_run: bool,
        explain: bool,
    ) -> dict[str, Any]:
        broken_inlinks = 0
        deleted_points = 0
        if not dry_run:
            old_doc = self.state_db.get_document(old_path)
            inlinks = self._get_doc_inlinks(old_path)
            point_ids = [
                c["qdrant_point_id"]
                for c in self.state_db.get_chunks(old_path)
                if c.get("qdrant_point_id")
            ]
            # Delete from Qdrant FIRST so a Qdrant failure keeps the SQLite row intact for retry on next sync()
            self.search_index.delete_doc(old_path)
            if point_ids:
                self.search_index.delete_chunk_ids(point_ids)

            broken_inlinks = self.state_db.mark_inlinks_broken(old_path)
            self.state_db.delete_document(old_path)
            deleted_points = len(point_ids)
            self.state_db.add_pending_impact(
                "delete",
                old_path,
                {
                    "source_path": old_path,
                    "deleted_title": old_doc["title"] if old_doc else Path(old_path).stem,
                    "deleted_points": deleted_points,
                    "broken_inlinks": broken_inlinks,
                    "inlinks": inlinks,
                },
            )

        event: dict[str, Any] = {
            "op": "delete",
            "path": old_path,
            "deleted_points": deleted_points,
            "broken_inlinks": broken_inlinks,
        }
        if explain:
            event["reason"] = f"Delete: 清理 {deleted_points} 个向量切片并标断 {broken_inlinks} 条入边"
        return event

    def _apply_rename(
        self,
        old_path: str,
        new_path: str,
        parsed_new: ParsedDoc,
        old_doc: dict[str, Any],
        dry_run: bool,
        explain: bool,
    ) -> dict[str, Any]:
        rewritten_inlinks = 0
        healed = 0
        if not dry_run:
            inlinks = self._get_doc_inlinks(old_path)
            rewritten_inlinks = self.state_db.rename_document(
                old_path, new_path, new_zone=parsed_new.zone
            )
            self.search_index.update_doc_metadata_only(
                old_path,
                {
                    "doc_path": new_path,
                    "zone": parsed_new.zone,
                    "slug": Path(new_path).stem,
                },
            )
            self.state_db.resolve_and_store_links(
                new_path, parsed_new.links, docs_dir=self.docs_dir
            )
            healed = self.state_db.heal_broken_links(
                new_path, title=parsed_new.title, aliases=parsed_new.aliases
            )
            self.state_db.add_pending_impact(
                "rename",
                new_path,
                {
                    "old_path": old_path,
                    "new_path": new_path,
                    "old_zone": old_doc["zone"],
                    "new_zone": parsed_new.zone,
                    "rewritten_inlinks": rewritten_inlinks,
                    "inlinks": inlinks,
                },
            )

        event: dict[str, Any] = {
            "op": "rename",
            "old_path": old_path,
            "new_path": new_path,
            "old_zone": old_doc["zone"],
            "new_zone": parsed_new.zone,
            "rewritten_inlinks": rewritten_inlinks,
            "healed_links": healed,
        }
        if explain:
            event["reason"] = f"Rename: 0 嵌入迁移 {old_path} -> {new_path}"
        return event

    def _apply_update(
        self,
        old_doc: dict[str, Any],
        old_chunks: list[dict[str, Any]],
        parsed: ParsedDoc,
        plan: DocChangePlan,
        dry_run: bool,
        explain: bool,
    ) -> tuple[dict[str, Any], int, int, int]:
        """Execute T0 / M0 / T1a / T1b / T2 / T3 update plan.

        Returns (event_dict, dense_embedded_count, bm25_updated_count, healed_links_count).
        """
        level = plan.level
        dense_count = 0
        bm25_count = 0
        healed = 0

        if level == "T0":
            if not dry_run:
                self.state_db.upsert_document(
                    path=parsed.path,
                    zone=parsed.zone,
                    title=parsed.title,
                    aliases=parsed.aliases,
                    file_sha256=parsed.file_sha256,
                    frontmatter=parsed.frontmatter,
                    status=parsed.status,
                )
                for old_ch, new_ch in plan.chunks_unchanged:
                    if (
                        old_ch.get("h2_title") != new_ch.h2_title
                        or old_ch.get("seq") != new_ch.seq
                    ):
                        self.state_db.update_chunk_metadata(
                            old_ch["chunk_id"],
                            h2_title=new_ch.h2_title,
                            seq=new_ch.seq,
                        )

        elif level == "M0":
            if not dry_run:
                old_aliases = list(old_doc.get("aliases") or [])
                old_title = str(old_doc.get("title") or "")
                old_status = str(old_doc.get("status") or "active")

                if plan.metadata_changed:
                    self.search_index.update_doc_metadata_only(
                        parsed.path,
                        {
                            "title": parsed.title,
                            "zone": parsed.zone,
                            "status": parsed.status,
                            "aliases": parsed.aliases,
                            "tags": parsed.frontmatter.get("tags") or [],
                        },
                    )
                self.state_db.upsert_document(
                    path=parsed.path,
                    zone=parsed.zone,
                    title=parsed.title,
                    aliases=parsed.aliases,
                    file_sha256=parsed.file_sha256,
                    frontmatter=parsed.frontmatter,
                    status=parsed.status,
                )
                if plan.links_changed:
                    self.state_db.resolve_and_store_links(
                        parsed.path, parsed.links, docs_dir=self.docs_dir
                    )
                if old_aliases != parsed.aliases or old_title != parsed.title:
                    healed = self.state_db.heal_broken_links(
                        parsed.path, title=parsed.title, aliases=parsed.aliases
                    )
                if (
                    old_status == "draft"
                    and parsed.status == "active"
                    and parsed.zone in ("notes", "sources")
                ):
                    self.state_db.add_pending_impact(
                        "create",
                        parsed.path,
                        {
                            "source_path": parsed.path,
                            "transition": "draft->active",
                            "zone": parsed.zone,
                            "title": parsed.title,
                        },
                    )

        elif level in ("T1a", "T1b"):
            bm25_payloads: list[dict[str, Any]] = []
            for old_ch, new_ch in plan.chunks_to_update_bm25:
                assert isinstance(new_ch, ParsedChunk)
                bm25_payloads.append(
                    self._build_qdrant_payload(
                        parsed,
                        new_ch,
                        old_ch["chunk_id"],
                        old_ch["qdrant_point_id"],
                    )
                )
            bm25_count = len(bm25_payloads)

            if not dry_run:
                if bm25_payloads:
                    self.search_index.update_chunks_bm25_only(bm25_payloads)
                if plan.metadata_changed:
                    self.search_index.update_doc_metadata_only(
                        parsed.path,
                        {
                            "title": parsed.title,
                            "zone": parsed.zone,
                            "status": parsed.status,
                            "aliases": parsed.aliases,
                            "tags": parsed.frontmatter.get("tags") or [],
                        },
                    )
                self.state_db.upsert_document(
                    path=parsed.path,
                    zone=parsed.zone,
                    title=parsed.title,
                    aliases=parsed.aliases,
                    file_sha256=parsed.file_sha256,
                    frontmatter=parsed.frontmatter,
                    status=parsed.status,
                )
                if plan.links_changed:
                    self.state_db.resolve_and_store_links(
                        parsed.path, parsed.links, docs_dir=self.docs_dir
                    )
                for old_ch, new_ch in plan.chunks_to_update_bm25:
                    assert isinstance(new_ch, ParsedChunk)
                    # Keep anchor_text intact to prevent boiling-frog cumulative drift
                    self.state_db.update_chunk_metadata(
                        old_ch["chunk_id"],
                        h2_title=new_ch.h2_title,
                        seq=new_ch.seq,
                        norm_sha256=new_ch.norm_sha256,
                        struct_sig=new_ch.struct_sig,
                    )
                for old_ch, new_ch in plan.chunks_unchanged:
                    if (
                        old_ch.get("h2_title") != new_ch.h2_title
                        or old_ch.get("seq") != new_ch.seq
                    ):
                        self.state_db.update_chunk_metadata(
                            old_ch["chunk_id"],
                            h2_title=new_ch.h2_title,
                            seq=new_ch.seq,
                        )

        else:
            # T2 or T3: selective re-embed ONLY changed/added chunks; reuse unchanged vectors
            upsert_payloads: list[dict[str, Any]] = []
            bm25_payloads_t23: list[dict[str, Any]] = []
            delete_point_ids: list[str] = []
            final_chunk_rows: list[dict[str, Any]] = []
            changed_h2: list[str] = []

            for rec in plan.chunk_decisions:
                pair = rec.pair
                action = rec.action
                if action == "skip" and pair.old_chunk is not None and pair.new_chunk is not None:
                    new_ch = pair.new_chunk
                    assert isinstance(new_ch, ParsedChunk)
                    final_chunk_rows.append(
                        self._build_chunk_row(
                            pair.old_chunk["chunk_id"],
                            pair.old_chunk["qdrant_point_id"],
                            new_ch,
                            anchor_text=pair.old_chunk["anchor_text"],
                        )
                    )
                elif (
                    action == "bm25_only"
                    and pair.old_chunk is not None
                    and pair.new_chunk is not None
                ):
                    new_ch = pair.new_chunk
                    assert isinstance(new_ch, ParsedChunk)
                    bm25_payloads_t23.append(
                        self._build_qdrant_payload(
                            parsed,
                            new_ch,
                            pair.old_chunk["chunk_id"],
                            pair.old_chunk["qdrant_point_id"],
                        )
                    )
                    final_chunk_rows.append(
                        self._build_chunk_row(
                            pair.old_chunk["chunk_id"],
                            pair.old_chunk["qdrant_point_id"],
                            new_ch,
                            anchor_text=pair.old_chunk["anchor_text"],
                        )
                    )
                elif (
                    action == "reembed"
                    and pair.old_chunk is not None
                    and pair.new_chunk is not None
                ):
                    new_ch = pair.new_chunk
                    assert isinstance(new_ch, ParsedChunk)
                    cid = pair.old_chunk["chunk_id"]
                    old_pid = pair.old_chunk["qdrant_point_id"]
                    new_pid = str(uuid.uuid4())
                    upsert_payloads.append(
                        self._build_qdrant_payload(parsed, new_ch, cid, new_pid)
                    )
                    delete_point_ids.append(old_pid)
                    final_chunk_rows.append(
                        self._build_chunk_row(cid, new_pid, new_ch, anchor_text=new_ch.text)
                    )
                    changed_h2.append(new_ch.h2_title)
                elif action == "insert" and pair.new_chunk is not None:
                    new_ch = pair.new_chunk
                    assert isinstance(new_ch, ParsedChunk)
                    cid = str(uuid.uuid4())
                    upsert_payloads.append(
                        self._build_qdrant_payload(parsed, new_ch, cid, cid)
                    )
                    final_chunk_rows.append(
                        self._build_chunk_row(cid, cid, new_ch, anchor_text=new_ch.text)
                    )
                    changed_h2.append(new_ch.h2_title)
                elif action == "delete" and pair.old_chunk is not None:
                    delete_point_ids.append(pair.old_chunk["qdrant_point_id"])
                    changed_h2.append(str(pair.old_chunk.get("h2_title") or ""))

            dense_count = len(upsert_payloads)
            bm25_count = len(bm25_payloads_t23)

            if not dry_run:
                # Atomic visibility: write new points BEFORE deleting old points
                if upsert_payloads:
                    self.search_index.upsert_chunks(upsert_payloads)
                if bm25_payloads_t23:
                    self.search_index.update_chunks_bm25_only(bm25_payloads_t23)
                if delete_point_ids:
                    self.search_index.delete_chunk_ids(delete_point_ids)

                self.state_db.upsert_document(
                    path=parsed.path,
                    zone=parsed.zone,
                    title=parsed.title,
                    aliases=parsed.aliases,
                    file_sha256=parsed.file_sha256,
                    frontmatter=parsed.frontmatter,
                    status=parsed.status,
                )
                self.state_db.replace_chunks(parsed.path, final_chunk_rows)
                self.state_db.resolve_and_store_links(
                    parsed.path, parsed.links, docs_dir=self.docs_dir
                )
                if plan.metadata_changed:
                    self.search_index.update_doc_metadata_only(
                        parsed.path,
                        {
                            "title": parsed.title,
                            "zone": parsed.zone,
                            "status": parsed.status,
                            "aliases": parsed.aliases,
                            "tags": parsed.frontmatter.get("tags") or [],
                        },
                    )
                    healed = self.state_db.heal_broken_links(
                        parsed.path, title=parsed.title, aliases=parsed.aliases
                    )

                if level == "T3" and parsed.zone in ("notes", "sources") and parsed.status == "active":
                    self.state_db.add_pending_impact(
                        "update_t3",
                        parsed.path,
                        {
                            "source_path": parsed.path,
                            "zone": parsed.zone,
                            "title": parsed.title,
                            "reason": plan.reason,
                            "changed_h2": changed_h2,
                            "summary": parsed.body[:400].strip(),
                        },
                    )
                elif parsed.zone in ("notes", "sources") and parsed.status == "active":
                    self.state_db.add_pending_impact(
                        "update_t2",
                        parsed.path,
                        {
                            "source_path": parsed.path,
                            "zone": parsed.zone,
                            "title": parsed.title,
                            "reason": plan.reason,
                            "changed_h2": changed_h2,
                            "summary": parsed.body[:400].strip(),
                        },
                    )

        event: dict[str, Any] = {
            "op": "update",
            "path": parsed.path,
            "level": level,
            "reason": plan.reason,
            "dense_embedded_chunks": dense_count,
            "bm25_updated_chunks": bm25_count,
        }
        if explain:
            event["chunk_decisions"] = [
                {
                    "h2_title": (
                        r.pair.new_chunk.h2_title
                        if isinstance(r.pair.new_chunk, ParsedChunk)
                        else (r.pair.old_chunk or {}).get("h2_title", "")
                    ),
                    "match_type": r.pair.match_type,
                    "level": r.decision.level,
                    "action": r.action,
                    "jaccard": round(r.decision.jaccard, 4),
                    "reason": r.decision.reason,
                }
                for r in plan.chunk_decisions
            ]
        return event, dense_count, bm25_count, healed

    def sync(
        self,
        full: bool = False,
        dry_run: bool = False,
        explain: bool = False,
    ) -> dict[str, Any]:
        """Scan docs/**/*.md and synchronize SQLite + Qdrant according to DESIGN.md 5.3 (reentrancy-safe)."""
        with self._sync_lock:
            return self._sync_unlocked(full=full, dry_run=dry_run, explain=explain)

    def _sync_unlocked(
        self,
        full: bool = False,
        dry_run: bool = False,
        explain: bool = False,
    ) -> dict[str, Any]:
        if full:
            self._stat_cache.clear()
        disk_docs = self._scan_docs()
        db_docs = {d["path"]: d for d in self.state_db.list_documents()}

        created: list[str] = []
        updated: list[dict[str, Any]] = []
        deleted: list[str] = []
        renamed: list[dict[str, str]] = []
        events: list[dict[str, Any]] = []
        unchanged = 0
        total_healed = 0
        total_broken = 0
        total_dense = 0
        total_bm25 = 0

        saved_ai_shas: dict[str, str] = {}
        if full:
            saved_ai_shas = {
                p: str(d["last_ai_sha256"])
                for p, d in db_docs.items()
                if d.get("last_ai_sha256")
            }
            if not dry_run:
                self.search_index.recreate_collection()
                for old_path in list(db_docs.keys()):
                    self.state_db.delete_document(old_path)
            db_docs = {}

        deleted_paths = set(db_docs.keys()) - set(disk_docs.keys())
        created_paths = set(disk_docs.keys()) - set(db_docs.keys())
        common_paths = set(db_docs.keys()) & set(disk_docs.keys())

        # Load known_entities ONCE and maintain incrementally across creates/renames/updates
        known_entities = self.state_db.get_known_entities()

        # 1. Detect and apply Renames (0 embedding)
        rename_pairs = self._detect_renames(deleted_paths, created_paths, db_docs, disk_docs)
        renamed_edited_paths: list[str] = []

        for old_rel, new_rel in rename_pairs:
            deleted_paths.discard(old_rel)
            created_paths.discard(new_rel)
            _, content, new_sha = disk_docs[new_rel]
            parsed_new = parse_document(new_rel, content, known_entities=known_entities)
            ev = self._apply_rename(
                old_rel, new_rel, parsed_new, db_docs[old_rel], dry_run=dry_run, explain=explain
            )
            self._record_doc_entities(known_entities, parsed_new)
            renamed.append({"old_path": old_rel, "new_path": new_rel})
            events.append(ev)
            total_healed += ev.get("healed_links", 0)
            if db_docs[old_rel]["file_sha256"] != new_sha:
                renamed_edited_paths.append(new_rel)

        # 2. Apply Deletes (atomic Qdrant purge + mark inlinks broken)
        for old_rel in sorted(deleted_paths):
            ev = self._apply_delete(old_rel, dry_run=dry_run, explain=explain)
            deleted.append(old_rel)
            events.append(ev)
            total_broken += ev.get("broken_inlinks", 0)

        # 3. Apply Creates (full embed + reverse broken-link healing)
        for new_rel in sorted(created_paths):
            _, content, _ = disk_docs[new_rel]
            parsed = parse_document(new_rel, content, known_entities=known_entities)
            ev = self._apply_create(
                parsed,
                dry_run=dry_run,
                explain=explain,
                last_ai_sha256=saved_ai_shas.get(parsed.path),
            )
            self._record_doc_entities(known_entities, parsed)
            created.append(new_rel)
            events.append(ev)
            total_healed += ev.get("healed_links", 0)
            total_dense += ev.get("chunks", 0)

        # 4. Apply Updates (T0 / M0 / T1a / T1b / T2 / T3)
        update_targets = sorted(common_paths) + renamed_edited_paths
        for rel_path in update_targets:
            _, content, file_sha = disk_docs[rel_path]
            old_doc = self.state_db.get_document(rel_path) if not dry_run else db_docs.get(rel_path)
            if old_doc is None:
                continue
            if old_doc["file_sha256"] == file_sha:
                unchanged += 1
                continue

            parsed = parse_document(rel_path, content, known_entities=known_entities)
            old_chunks = self.state_db.get_chunks(rel_path)
            old_links = self._get_doc_outlinks(rel_path)
            plan = classify_document_change(
                old_doc=old_doc,
                old_chunks=old_chunks,
                new_doc=parsed,
                known_entities=known_entities,
                semantic_sim_fn=self.semantic_sim_fn,
                old_links=old_links,
            )
            ev, dense_n, bm25_n, healed_n = self._apply_update(
                old_doc=old_doc,
                old_chunks=old_chunks,
                parsed=parsed,
                plan=plan,
                dry_run=dry_run,
                explain=explain,
            )
            self._record_doc_entities(known_entities, parsed)
            updated.append({"path": rel_path, "level": plan.level, "reason": plan.reason})
            events.append(ev)
            total_dense += dense_n
            total_bm25 += bm25_n
            total_healed += healed_n

        # 5. Update sync cursors
        if not dry_run:
            self.state_db.set_cursor("tokenizer_version", str(TOKENIZER_VERSION))
            head = _git_cmd(self.vault_root, ["rev-parse", "HEAD"])
            if head:
                self.state_db.set_cursor("last_git_commit", head)

        return {
            "dry_run": dry_run,
            "full": full,
            "scanned": len(disk_docs),
            "created": created,
            "updated": updated,
            "deleted": deleted,
            "renamed": renamed,
            "unchanged": unchanged,
            "healed_links": total_healed,
            "broken_inlinks": total_broken,
            "dense_embedded_chunks": total_dense,
            "bm25_updated_chunks": total_bm25,
            "events": events,
        }
