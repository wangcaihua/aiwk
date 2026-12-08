# Reference: Import `mem0` Long-Term Memories (`import-mem0`)

> Portable, runtime-agnostic procedure for periodically importing and abstracting `mem0` memories into `docs/wiki/entities/`.
> **Core Principle**: `mem0` is an external input source on equal footing with Feishu, PDFs, and web pages — NOT a parallel source of truth. Obsidian Vault Markdown is the sole Single Source of Truth.

## Prerequisites
- Access to the `mem0` memory store (via CLI, Python SDK, or MCP `get_all_memories` / `search_memories`).
- AIWiki CLI (`aiwiki`) or MCP (`wiki_*`) pointing at the target Vault.
- Full format contract: [specs/markdown-spec.md](../specs/markdown-spec.md).

---

## Step-by-Step Procedure

### 1. Fetch Incremental Memories
Retrieve memories created or updated since the last sync timestamp (cursor `last_mem0_sync_at`):
- Retain each memory's `id`, text content, metadata, and timestamp.
- Discard trivial ephemeral chatter that carries no lasting knowledge value.

### 2. Cluster by Entity
Group durable memories by canonical entity and assign `entity_type`:
- `project`: codebases, services, initiatives, milestones
- `concept`: technical patterns, architectures, domain terms
- `person`: collaborators, owners, contacts, preferences
- `decision`: architectural choices, trade-offs, conventions

### 3. Check Existing Vault Pages (Avoid Duplicates)
For each candidate entity, search the Vault before creating a new page:
```bash
aiwiki search "<entity-name>" --scope wiki --json
```
If a matching entity page exists (by title or `aliases`), inspect it first:
```bash
aiwiki read wiki/entities/<slug>.md --json
```

### 4. Merge & Resolve Fact Conflicts
- **Consistent new facts**: Integrate cleanly into the appropriate `## H2` section and append new IDs to frontmatter `memory_ids`.
- **Contradicting / superseded facts**: Update the main body to reflect the **latest conclusion**, and append the superseded conclusion, date, and memory ID / source under a trailing `## 演进记录` section. Never silently erase decision history.
- **Human-edit protection**: Never blindly overwrite a `wiki/` page that a human edited in Obsidian. Use `--patch` / targeted edits that preserve manual notes; if an irreconcilable conflict arises, preserve both versions inside a `> [!WARNING] 待合并冲突` callout.

### 5. Write Entity Page
Prepare frontmatter:
```yaml
---
title: <Entity Name>
zone: wiki
kind: entity
entity_type: project   # project | concept | person | decision
aliases: [<Alias 1>, <Alias 2>]
tags: [<relevant-tags>]
memory_ids: [mem_001, mem_002]
skill: import-mem0
status: active
updated_at: <YYYY-MM-DD>
---
```
Write via `aiwiki write`:
```bash
aiwiki write --zone wiki --slug entities/<slug> --file <prepared.md> --patch --json
```

### 6. Verify Graph & Consistency
```bash
aiwiki lint --json
aiwiki links wiki/entities/<slug>.md --hops 1 --json
```
- Confirm zero duplicate entity titles/aliases and zero broken links.
- Verify the entity appears linked to related `wiki/topics/` or `sources/` pages.
