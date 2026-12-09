---
name: aiwiki-read
description: >
  Query and read an AIWiki Obsidian knowledge base using 3-level progressive disclosure
  (Level 1: aiwiki catalog or aiwiki search over SQLite document summaries; Level 2:
  aiwiki outline showing full heading tree + H3 summaries + char/line budgets; Level 3:
  aiwiki read --section "H2 > H3" or --lines for raw Markdown). Use whenever answering
  questions from, researching across, or navigating an AIWiki Vault with minimal context tokens.
---

# AIWiki Progressive Disclosure Reader (`aiwiki-read`)

Portable skill for querying and reading an AIWiki Obsidian Vault without dumping full long Markdown files into the LLM context window upfront.

## 3-Level Progressive Disclosure Protocol

Always follow **L1 → L2 → L3** so you load only the sections actually needed to answer the user's question:

### Level 1 — Global Document Discovery (`aiwiki search` or `aiwiki catalog`)

- **Targeted query (recommended)**: Run hybrid (Dense + BM25) search strictly over L1 document summaries in SQLite:
  ```bash
  aiwiki search "<natural-language or keyword query>" -k 5 --json
  ```
  - Optional filters: `-m hybrid|semantic|keyword`, `-p <folder-prefix>` (e.g. `-p papers`).
- **Broad browse (small vaults or overview requests)**: View the global L1 summary catalog directly from SQLite:
  ```bash
  aiwiki catalog --markdown
  ```

### Level 2 — Document Structure & H3 Summaries (`aiwiki outline`)

Before reading a long raw document, inspect its Level-2 progressive outline:

```bash
aiwiki outline <rel-path>
```

What Level 2 gives you:
- Complete heading skeleton (`# H1` → `## H2` → `### H3`, plus folded `H4+` child title hints).
- Short sections (`< 250` chars) shown inline verbatim.
- Long `### H3` subtrees (and long `## H2` direct blocks without `H3`) folded into dense 1–3 sentence technical summaries.
- Exact **unique section address**, **line span**, and **character budget** on every heading, e.g.:
  `### 内层计算 [section: "Forward计算 > 内层计算" | L66-L164 | 1630 chars]`

### Level 3 — On-Demand Raw Text (`aiwiki read`)

Load only the specific raw section(s) or line ranges you need from the original Markdown file:

```bash
# Read a specific H2 or H3 subtree by unambiguous breadcrumb path
aiwiki read <rel-path> --section "Forward计算 > 内层计算"

# Or read an exact 1-based line range
aiwiki read <rel-path> --lines 66-164

# Read the entire raw document ONLY when the file is short or full-text inspection is required
aiwiki read <rel-path>
```
