---
name: aiwiki-import-mem0
description: >
  Import and abstract incremental long-term memories from mem0 into AIWiki entity pages
  under docs/wiki/entities/. Clusters durable facts by canonical entity_type
  (concept|method|model|project|person|decision|paper), checks existing Vault pages with
  aiwiki search/read to prevent duplicates, resolves conflicts with ## 演进记录 and
  human-edit protection, writes via aiwiki write --zone wiki/entities --patch, and
  validates with aiwiki lint. Use whenever the user asks to sync, import, or distill
  mem0 memories into AIWiki.
---

# AIWiki Import `mem0` Long-Term Memories (`aiwiki-import-mem0`)

Portable, runtime-agnostic skill for periodically importing and abstracting `mem0` long-term memories into `docs/wiki/entities/`.

> **Core Principle**: `mem0` is an external input source on equal footing with Feishu, PDFs, and web pages — **NOT** a parallel source of truth. Obsidian Vault Markdown is the sole Single Source of Truth.

Works in any Agent runtime (Antigravity, Claude Code, Codex, Cursor, OpenCode) using any `mem0` client and core `aiwiki` CLI primitives.

## Bundled References

- Format contract: `references/markdown-spec.md` (symlink to `skills/markdown-spec.md`)

Always consult `references/markdown-spec.md` before writing if you are unsure about any frontmatter, `entity_type` enum, math, or link rule.

## Prerequisites

- Access to the `mem0` memory store (via CLI, Python SDK, or MCP `get_all_memories` / `search_memories`).
- AIWiki CLI (`aiwiki`) or MCP (`wiki_*`) pointing at the target Vault.

---

## Workflow

### Step 1: Fetch Incremental Memories

Retrieve memories created or updated since the last sync cursor (`last_mem0_sync_at`), or fetch the requested user/agent scope:
1. Retain each memory's `id`, text content, metadata, and timestamp.
2. Discard trivial ephemeral chatter (greetings, one-off reminders, transient debug noise) that carries no lasting knowledge value.

### Step 2: Cluster Durable Facts by Canonical Entity

Group durable memories by canonical entity and assign a valid `entity_type` from `references/markdown-spec.md`:
- `concept`: technical patterns, domain terminology, theoretical ideas
- `method`: algorithms, optimization techniques, workflows, procedures
- `model`: foundation models, architectures, checkpoints, model families
- `project`: codebases, services, initiatives, milestones
- `person`: collaborators, owners, contacts, working preferences
- `decision`: architectural choices, trade-offs, conventions, policies
- `paper`: landmark publications tracked as entity nodes

### Step 3: Check Existing Vault Pages (Prevent Duplicates)

Before creating any new entity page, search the Vault to avoid duplicate titles or colliding aliases:

```bash
aiwiki search "<entity-name>" --scope wiki --json
```

If a matching entity page exists (by title or `aliases`), inspect its current content and frontmatter first:

```bash
aiwiki read wiki/entities/<slug>.md --json
```

### Step 4: Merge Facts, Preserve History & Protect Human Edits

- **Consistent new facts**: Integrate cleanly into the appropriate `## H2` section and append new provenance IDs to frontmatter `memory_ids` (deduplicated).
- **Contradicting / superseded facts**: Update the main body to reflect the **latest conclusion**, and append the superseded conclusion, date, and memory ID / source under a trailing `## 演进记录` section. Never silently erase decision history.
- **Human-edit protection**: Never blindly overwrite a `wiki/` page that a human edited in Obsidian. Always use `--patch` / targeted section updates that preserve manual notes and structure. If an irreconcilable factual conflict arises against human-authored text, preserve both versions inside a `> [!WARNING] 待合并冲突` callout for human review.

### Step 5: Write Entity Page

Prepare the Markdown content with compliant frontmatter:

```yaml
---
title: <Entity Name>
zone: wiki
kind: entity
entity_type: project   # concept | method | model | project | person | decision | paper
aliases: [<Alias 1>, <Alias 2>]
tags: [<lowercase-kebab-case-tags>]
memory_ids: [mem_001, mem_002]
skill: aiwiki-import-mem0
status: active
updated_at: <YYYY-MM-DD>
---
```

Write using `--zone wiki/entities` with `--patch` (preserves existing frontmatter fields and unmodified `## H2` sections):

```bash
aiwiki write --zone wiki/entities --slug <slug> --file <prepared.md> --patch --json
```

Use standard relative Markdown links (e.g., `[Related Topic](../topics/<topic-slug>.md)` or `[Source Paper](../../sources/paper-xxx.md)`) to connect the entity into the knowledge graph.

### Step 6: Verify Graph & Consistency

Run deterministic validation and check 1-hop graph connectivity:

```bash
aiwiki lint --json
aiwiki links wiki/entities/<slug>.md --hops 1 --json
```

- Confirm **0 lint errors** (no duplicate entity titles/aliases, valid `entity_type`, zero broken links).
- Verify the entity connects cleanly to related `wiki/topics/` or `sources/` pages.
