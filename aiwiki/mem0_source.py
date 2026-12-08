"""AIWiki Phase 3 mem0 Input Source: incremental clustering into docs/wiki/entities/*.md with evolution log & human-edit protection."""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

from aiwiki.markdown import normalize_math
from aiwiki.parser import (
    normalize_rel_path,
    parse_document,
    render_frontmatter,
    sha256_text,
)
from aiwiki.search_index import WikiSearchIndex
from aiwiki.state_db import StateDB
from aiwiki.sync_engine import SyncEngine
from aiwiki.vault_ops import (
    HumanEditGuard,
    git_commit_scoped,
    make_slug,
    parse_llm_json,
    relative_md_link,
)

VALID_ENTITY_TYPES = frozenset({"project", "concept", "person", "decision"})
_H2_SPLIT_RE = re.compile(r"(?m)^## ")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize_memory_items(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        items = raw.get("results") or raw.get("memories") or []
    elif isinstance(raw, list):
        items = raw
    else:
        items = []

    normalized: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or "").strip()
        text = str(item.get("memory") or item.get("text") or "").strip()
        if not mid or not text:
            continue
        normalized.append(
            {
                "id": mid,
                "memory": text,
                "updated_at": str(item.get("updated_at") or item.get("created_at") or ""),
            }
        )
    return normalized


def _default_memory_provider() -> list[dict[str, Any]]:
    """Fetch memories from `AIWIKI_MEM0_FIXTURE` JSON file when set, else local mem0 via `memory_client`."""
    fixture_path = os.environ.get("AIWIKI_MEM0_FIXTURE", "").strip()
    if fixture_path:
        raw = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
        return _normalize_memory_items(raw)

    from memory_client import build_memory

    mem = build_memory()
    user_id = os.environ.get("MEM0_USER_ID", "default")
    raw = mem.get_all(top_k=500, filters={"user_id": user_id})
    return _normalize_memory_items(raw)


def _default_cluster_memories(memories: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic offline clustering fallback when llm_fn is None."""
    entities: list[dict[str, Any]] = []
    for mem in memories:
        text = mem["memory"]
        low = text.lower()
        if any(k in low for k in ("decision", "决定", "采用", "改用", "switched", "adopt")):
            etype = "decision"
        elif any(k in low for k in ("project", "项目", "repo", "engine")):
            etype = "project"
        elif any(k in low for k in ("leads", "负责", "team", "engineer")):
            etype = "person"
        else:
            etype = "concept"
        title = text.split(":", 1)[-1].strip()[:40].rstrip("。.!,，") or f"Memory {mem['id']}"
        slug = make_slug(f"{etype}-{mem['id']}")
        entities.append(
            {
                "slug": slug,
                "title": title,
                "entity_type": etype,
                "aliases": [],
                "memory_ids": [mem["id"]],
                "summary": text,
                "is_update_or_conflict": False,
                "evolution_note": "",
            }
        )
    return {"entities": entities}


def _merge_unique(existing: list[str], added: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in [*existing, *added]:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            result.append(s)
    return result


def _extract_section(body: str, heading: str) -> str:
    parts = _H2_SPLIT_RE.split(body)
    for part in parts[1:]:
        first_line, _, rest = part.partition("\n")
        if first_line.strip() == heading:
            return rest.strip()
    return ""


def _replace_or_append_section(body: str, heading: str, new_section_body: str) -> str:
    """Replace an existing `## <heading>` section body or append it cleanly."""
    parts = _H2_SPLIT_RE.split(body)
    rebuilt = [parts[0]]
    found = False
    for part in parts[1:]:
        first_line, _, _rest = part.partition("\n")
        if first_line.strip() == heading:
            found = True
            rebuilt.append(f"{heading}\n\n{new_section_body.strip()}\n\n")
        else:
            rebuilt.append(part)
    if found:
        return "## ".join(rebuilt).rstrip() + "\n"
    return body.rstrip() + f"\n\n## {heading}\n\n{new_section_body.strip()}\n"


def _append_evolution_entry(body: str, entry_line: str) -> str:
    """Append a dated entry under `## 演进记录`, preserving all existing entries."""
    existing = _extract_section(body, "演进记录")
    if existing:
        if entry_line.strip() in existing:
            return body
        updated_sec = existing.rstrip() + "\n" + entry_line.strip()
        return _replace_or_append_section(body, "演进记录", updated_sec)
    return body.rstrip() + f"\n\n## 演进记录\n\n{entry_line.strip()}\n"


class Mem0SourceSyncer:
    """Treats mem0 strictly as an external input source, abstracting memories into docs/wiki/entities/*.md."""

    def __init__(
        self,
        vault_root: Path | str,
        state_db: StateDB,
        search_index: WikiSearchIndex,
        sync_engine: SyncEngine | None = None,
        memory_provider: Callable[[], list[dict[str, Any]]] | None = None,
        llm_fn: Callable[[dict[str, Any]], dict[str, Any] | str] | None = None,
    ) -> None:
        self.vault_root = Path(vault_root).resolve()
        self.docs_dir = self.vault_root / "docs"
        self.entities_dir = self.docs_dir / "wiki" / "entities"
        self.state_db = state_db
        self.search_index = search_index
        self.sync_engine = sync_engine
        self.memory_provider = memory_provider or _default_memory_provider
        self.llm_fn = llm_fn
        self._guard = HumanEditGuard(self.vault_root, self.state_db)
        self._lock = threading.RLock()

    def _load_processed_map(self) -> dict[str, str]:
        """Load already-processed memory_id -> content_sha256 from StateDB cursor + entity frontmatter."""
        processed: dict[str, str] = {}
        raw_cursor = self.state_db.get_cursor("processed_mem0_ids")
        if raw_cursor:
            try:
                parsed = json.loads(raw_cursor)
                if isinstance(parsed, dict):
                    for k, v in parsed.items():
                        processed[str(k)] = str(v)
                elif isinstance(parsed, list):
                    for mid in parsed:
                        processed[str(mid)] = ""
            except (TypeError, ValueError):
                pass

        if self.entities_dir.is_dir():
            for md_file in sorted(self.entities_dir.glob("*.md")):
                rel = normalize_rel_path(md_file.relative_to(self.docs_dir).as_posix())
                pdoc = parse_document(rel, md_file.read_text(encoding="utf-8"))
                for mid in pdoc.frontmatter.get("memory_ids") or []:
                    s = str(mid).strip()
                    if s and s not in processed:
                        processed[s] = ""
        return processed

    def _list_existing_entities(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        if not self.entities_dir.is_dir():
            return result
        for md_file in sorted(self.entities_dir.glob("*.md")):
            rel = normalize_rel_path(md_file.relative_to(self.docs_dir).as_posix())
            pdoc = parse_document(rel, md_file.read_text(encoding="utf-8"))
            result.append(
                {
                    "path": rel,
                    "slug": md_file.stem,
                    "title": pdoc.title,
                    "entity_type": str(pdoc.frontmatter.get("entity_type") or "concept"),
                    "aliases": list(pdoc.aliases),
                    "memory_ids": [str(m) for m in (pdoc.frontmatter.get("memory_ids") or [])],
                    "summary": pdoc.body[:300].strip(),
                }
            )
        return result

    def _find_related_topics(self, title: str, summary: str, self_rel_path: str) -> list[tuple[str, str]]:
        """Query WikiSearchIndex(scope='wiki', top_k=3) for related wiki/topics/ pages."""
        query = f"{title} {summary[:300]}".strip()
        hits = self.search_index.search(
            query, mode="hybrid", scope="wiki", top_k=6, threshold=0.0
        )
        topics: list[tuple[str, str]] = []
        seen: set[str] = set()
        for hit in hits:
            payload = hit.get("payload") or {}
            doc_path = normalize_rel_path(str(payload.get("doc_path") or ""))
            if not doc_path or doc_path == self_rel_path or doc_path in seen:
                continue
            if not doc_path.startswith("wiki/topics/"):
                continue
            seen.add(doc_path)
            topic_title = str(payload.get("title") or Path(doc_path).stem)
            topics.append((doc_path, topic_title))
            if len(topics) >= 3:
                break
        return topics

    def _resolve_entity_path(
        self,
        slug: str,
        title: str,
        mem_ids: list[str],
        existing_entities: list[dict[str, Any]],
    ) -> str:
        clean_slug = make_slug(slug or title)
        exact = f"wiki/entities/{clean_slug}.md"
        if (self.docs_dir / exact).is_file():
            return exact
        # Match by overlapping memory_ids first (prevents duplicate files if memory changes category)
        incoming_ids = {str(m).strip() for m in mem_ids if str(m).strip()}
        if incoming_ids:
            for ent in existing_entities:
                ent_ids = {str(m).strip() for m in (ent.get("memory_ids") or []) if str(m).strip()}
                if incoming_ids & ent_ids:
                    return ent["path"]
        low_title = title.strip().lower()
        for ent in existing_entities:
            names = {ent["slug"].lower(), ent["title"].strip().lower()} | {
                a.strip().lower() for a in ent.get("aliases") or []
            }
            if clean_slug in names or (low_title and low_title in names):
                return ent["path"]
        return exact

    def sync_memories(self, dry_run: bool = False) -> dict[str, Any]:
        """Pull memories from mem0, cluster incrementally into docs/wiki/entities/*.md (thread-safe)."""
        with self._lock:
            return self._sync_memories_unlocked(dry_run=dry_run)

    def _sync_memories_unlocked(self, dry_run: bool = False) -> dict[str, Any]:
        all_memories = _normalize_memory_items(self.memory_provider() or [])
        last_sync = self.state_db.get_cursor("last_mem0_sync_at")
        processed_map = self._load_processed_map()

        new_memories: list[dict[str, Any]] = []
        for mem in all_memories:
            mid = mem["id"]
            mem_sha = sha256_text(mem["memory"])
            if last_sync is None:
                if mid not in processed_map:
                    new_memories.append(mem)
            else:
                if mid not in processed_map:
                    new_memories.append(mem)
                elif processed_map[mid] and processed_map[mid] != mem_sha:
                    new_memories.append(mem)

        if not new_memories:
            if not dry_run:
                self.state_db.set_cursor("last_mem0_sync_at", _utc_now())
            return {
                "dry_run": dry_run,
                "total_memories": len(all_memories),
                "new_memories": 0,
                "created_entities": [],
                "updated_entities": [],
                "evolution_entries": 0,
                "commits": [],
                "events": [],
            }

        existing_entities = self._list_existing_entities()
        if self.llm_fn is not None:
            task = {
                "mode": "cluster_memories",
                "memories": new_memories,
                "existing_entities": existing_entities,
            }
            clustered = parse_llm_json(
                self.llm_fn(task),
                default={"entities": []},
                list_key="entities",
            )
        else:
            clustered = _default_cluster_memories(new_memories)

        entity_specs = clustered.get("entities") or []
        today = date.today().isoformat()

        created_entities: list[str] = []
        updated_entities: list[str] = []
        evolution_entries = 0
        commits: list[str] = []
        events: list[dict[str, Any]] = []
        ai_touched_files: list[str] = []
        ai_written_hashes: dict[str, str] = {}

        for spec in entity_specs:
            if not isinstance(spec, dict):
                continue
            title = str(spec.get("title") or spec.get("slug") or "").strip()
            if not title:
                continue
            etype = str(spec.get("entity_type") or "concept").strip().lower()
            if etype not in VALID_ENTITY_TYPES:
                etype = "concept"
            slug = str(spec.get("slug") or make_slug(title))
            aliases = [str(a).strip() for a in (spec.get("aliases") or []) if str(a).strip()]
            mem_ids = [str(m).strip() for m in (spec.get("memory_ids") or []) if str(m).strip()]
            summary = str(spec.get("summary") or "").strip()
            is_conflict = bool(spec.get("is_update_or_conflict"))
            evo_note = str(spec.get("evolution_note") or "").strip()

            rel_path = self._resolve_entity_path(slug, title, mem_ids, existing_entities)
            ent_file = self.docs_dir / rel_path
            related_topics = self._find_related_topics(title, summary, rel_path)
            topic_lines = [
                f"- [{t_title}]({relative_md_link(rel_path, t_path)})"
                for t_path, t_title in related_topics
            ]

            if not ent_file.is_file():
                fm: dict[str, Any] = {
                    "title": title,
                    "zone": "wiki",
                    "kind": "entity",
                    "entity_type": etype,
                    "aliases": aliases,
                    "memory_ids": _merge_unique([], mem_ids),
                    "status": "active",
                    "updated_at": today,
                }
                body_parts = [
                    f"# {title}",
                    f"## 概述\n\n{summary}",
                ]
                if topic_lines:
                    body_parts.append("## 相关专题\n\n" + "\n".join(topic_lines))
                mem_ref = ", ".join(fm["memory_ids"]) if fm["memory_ids"] else "mem0"
                body_parts.append(f"## 演进记录\n\n- {today}：初始抽象自 mem0 记忆（{mem_ref}）。")
                new_content = normalize_math(
                    f"{render_frontmatter(fm)}\n" + "\n\n".join(body_parts) + "\n"
                )

                if not dry_run:
                    ent_file.parent.mkdir(parents=True, exist_ok=True)
                    ent_file.write_text(new_content, encoding="utf-8")
                    ai_written_hashes[rel_path] = sha256_text(new_content)
                    ai_touched_files.append(f"docs/{rel_path}")
                created_entities.append(rel_path)
                events.append(
                    {"op": "create_entity", "path": rel_path, "entity_type": etype, "memory_ids": mem_ids}
                )
            else:
                current = ent_file.read_text(encoding="utf-8")
                parsed_old = parse_document(rel_path, current)
                human_edited = self._guard.is_human_edited(rel_path, current)

                merged_fm = dict(parsed_old.frontmatter)
                merged_fm["title"] = merged_fm.get("title") or title
                merged_fm["zone"] = "wiki"
                merged_fm["kind"] = "entity"
                merged_fm["entity_type"] = merged_fm.get("entity_type") or etype
                merged_fm["aliases"] = _merge_unique(parsed_old.aliases, aliases)
                merged_fm["memory_ids"] = _merge_unique(
                    [str(m) for m in (parsed_old.frontmatter.get("memory_ids") or [])],
                    mem_ids,
                )
                merged_fm["status"] = merged_fm.get("status") or "active"
                merged_fm["updated_at"] = today

                mem_ref = ", ".join(mem_ids) if mem_ids else "mem0"
                note_text = evo_note or summary or "更新来自 mem0 的新记忆"
                evo_line = f"- {today}：{note_text}（来源：{mem_ref}）"

                if human_edited:
                    if not dry_run:
                        self._guard.snapshot_if_human_edited(
                            rel_path,
                            current,
                            commits=commits,
                            reason_prefix="mem0 merge",
                        )
                    updated_body = _append_evolution_entry(parsed_old.body, evo_line)
                    if is_conflict:
                        callout = (
                            "\n\n> [!WARNING] 待合并冲突\n"
                            f"> 来源：mem0（{mem_ref}）\n"
                            f"> 最新结论：{summary or note_text}\n"
                        )
                        updated_body = updated_body.rstrip() + callout
                else:
                    updated_body = parsed_old.body
                    if summary:
                        updated_body = _replace_or_append_section(updated_body, "概述", summary)
                    if topic_lines:
                        existing_topics = _extract_section(updated_body, "相关专题")
                        merged_topic_lines = _merge_unique(
                            [ln.strip() for ln in existing_topics.splitlines() if ln.strip()],
                            topic_lines,
                        )
                        updated_body = _replace_or_append_section(
                            updated_body, "相关专题", "\n".join(merged_topic_lines)
                        )
                    updated_body = _append_evolution_entry(updated_body, evo_line)

                final_content = normalize_math(
                    f"{render_frontmatter(merged_fm)}\n{updated_body.lstrip()}"
                )
                if not dry_run:
                    ent_file.write_text(final_content, encoding="utf-8")
                    ai_written_hashes[rel_path] = sha256_text(final_content)
                    ai_touched_files.append(f"docs/{rel_path}")
                updated_entities.append(rel_path)
                evolution_entries += 1
                events.append(
                    {
                        "op": "update_entity",
                        "path": rel_path,
                        "entity_type": merged_fm["entity_type"],
                        "human_edited": human_edited,
                        "is_conflict": is_conflict,
                        "memory_ids": mem_ids,
                    }
                )

        if not dry_run:
            if ai_touched_files:
                commit_sha = git_commit_scoped(
                    self.vault_root,
                    ai_touched_files,
                    f"chore(wiki): mem0 entity sync ({len(set(ai_touched_files))} files)",
                )
                if commit_sha:
                    commits.append(commit_sha)

                if self.sync_engine is not None:
                    self.sync_engine.sync()

                for rel_path, new_sha in ai_written_hashes.items():
                    self._guard.record_ai_write(rel_path, new_sha, is_sha=True)

            for mem in new_memories:
                processed_map[mem["id"]] = sha256_text(mem["memory"])
            self.state_db.set_cursor(
                "processed_mem0_ids",
                json.dumps(processed_map, ensure_ascii=False, sort_keys=True),
            )
            self.state_db.set_cursor("last_mem0_sync_at", _utc_now())

        return {
            "dry_run": dry_run,
            "total_memories": len(all_memories),
            "new_memories": len(new_memories),
            "created_entities": created_entities,
            "updated_entities": updated_entities,
            "evolution_entries": evolution_entries,
            "commits": commits,
            "events": events,
        }
