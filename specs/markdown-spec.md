# AIWiki Unified Markdown Specification

> Single Source of Truth contract for all documents stored in an AIWiki Obsidian Vault.
> All Import/Export references, Agents, and CLI tools MUST produce Markdown conforming to this spec. Compliance is verified deterministically by `aiwiki lint`.

---

## 1. Vault Topology & Zone Ownership

```text
docs/
├── index.md
├── wiki/
│   ├── topics/       # zone: wiki, kind: topic   (AI-assisted synthesis, human-edit protected)
│   └── entities/     # zone: wiki, kind: entity  (projects, concepts, people, decisions)
├── notes/            # zone: notes, kind: note   (human-authored; AI is strictly read-only)
├── sources/          # zone: sources             (imported papers, Feishu docs, web pages, raw dumps)
└── attachments/
    └── <bucket-id>/  # localized images, original PDFs, whiteboards
```

| Zone | Directory | Default Write Policy | Obsidian Graph Color |
|---|---|---|---|
| `wiki` (entity) | `docs/wiki/entities/` | AI-assisted (`last_ai_sha256` protected) | Purple (`path:wiki/entities/`) |
| `wiki` (topic) | `docs/wiki/topics/` | AI-assisted (`last_ai_sha256` protected) | Blue (`path:wiki/`) |
| `notes` | `docs/notes/` | **Human only** (AI must never overwrite) | Green (`path:notes/`) |
| `sources` | `docs/sources/` | Import references / CLI `aiwiki write` | Orange (`path:sources/`) |

---

## 2. Frontmatter Schema

Every Markdown file MUST begin with a YAML frontmatter block (`--- ... ---`).

```yaml
---
title: Page Title
zone: wiki                 # Required: wiki | notes | sources
kind: topic                # Required: topic | entity | note | paper | feishu | web | memory
entity_type: concept       # Optional (only when kind=entity): concept | method | model | project | person | decision | paper
aliases: [Alias 1, Alias 2]
tags: [llm-infra, attention]
source_url: https://...    # Optional: original external URL
pdf_path: ./attachments/paper-xxx/paper.pdf
skill: import-pdf          # Optional: reference/skill that produced this document
feishu_doc_token: doxcnXXX # Optional: bound Feishu document token for in-place export updates
memory_ids: [mem_1, mem_2] # Optional: provenance IDs when sourced from mem0
status: active             # Required: active | draft | archived (draft is skipped by sync)
updated_at: 2026-12-07     # Required: ISO date YYYY-MM-DD
---
```

### Field Rules
- **`title`** *(required, string)*: Canonical human-readable title; should match the document's single `# H1` heading.
- **`zone`** *(required, enum)*: Must match the directory (`wiki`, `notes`, or `sources`). Legacy files directly under `docs/` default to `wiki`.
- **`kind`** *(required, enum)*: One of `topic`, `entity`, `note`, `paper`, `feishu`, `web`, `memory`.
- **`entity_type`** *(optional, enum)*: Only valid when `kind: entity`. One of `concept`, `method`, `model`, `project`, `person`, `decision`, `paper`.
- **`aliases`** *(optional, list of strings)*: Alternative names, acronyms, or bilingual names used for wikilink resolution, entity deduplication, and broken-link self-healing.
- **`tags`** *(optional, list of strings)*: Lowercase kebab-case topic tags (no leading `#`).
- **`source_url`** *(optional, URL)*: Canonical upstream URL for imported content.
- **`pdf_path`** *(optional, relative path)*: Relative path to the archived original PDF under `docs/attachments/`.
- **`skill`** *(optional, string)*: Name of the reference/workflow that generated the document (e.g., `import-feishu`, `import-pdf`, `import-web`, `import-mem0`).
- **`feishu_doc_token`** *(optional, string)*: Bound Feishu document token enabling idempotent in-place export updates.
- **`memory_ids`** *(optional, list of strings)*: Source memory IDs for traceability when abstracted from `mem0`.
- **`status`** *(required, enum)*: `active` (indexed & synced), `draft` (ignored by incremental sync), or `archived` (retained for history).
- **`updated_at`** *(required, `YYYY-MM-DD`)*: Last substantive update date.

---

## 3. Document Structure & Chunking

- Use **exactly one `# H1`** at the top of the body matching frontmatter `title`.
- Organize content into clear **`## H2` sections**. The consistency engine aligns chunks by `## H2` heading and supports targeted reads via `aiwiki read <path> --section "<H2>"`.
- Keep sections focused and self-contained; avoid dumping unrelated topics into a single oversized H2 block.
- When updating facts that supersede earlier conclusions in `wiki/` pages, update the main section to the latest truth and record the superseded claim, date, and source link under a trailing `## 演进记录` (or `## Evolution Log`) section.

---

## 4. Math Formulas (Obsidian + MkDocs Compatible)

- **Inline math**: Enclose tightly with single `$` — no leading/trailing spaces inside delimiters.
  - Good: `$\text{Attention}(Q,K,V)$`
  - Bad: `$ QK^T $`
- **Display math**: Place `$$` on its own opening and closing lines, **immediately adjacent** to surrounding text (no extra blank lines required; MkDocs `_aiwiki_math.py` hook injects block boundaries at build time).
  ```markdown
  Scaled dot-product attention is defined as:
  $$
  \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
  $$
  where $d_k$ is the key dimension.
  ```

---

## 5. Multi-Image Layout & Attachments

- **Localization**: Never rely on ephemeral remote image URLs. Archive all images and PDFs locally via:
  ```bash
  aiwiki media put <path-or-url> --bucket <bucket-id> --json
  ```
- **Single image**: Standard Markdown image `![caption](../attachments/<bucket-id>/fig1.png)`.
- **Multi-image layout (2–4+ side-by-side images or Feishu multi-column figures)**:
  Use a standard Markdown table — images in the header row, `:---:` centered alignment, captions in the second row:
  ```markdown
  | ![Figure A](../attachments/paper-xyz/fig1.png) | ![Figure B](../attachments/paper-xyz/fig2.png) |
  | :---: | :---: |
  | Fig 1: Architecture overview | Fig 2: Throughput comparison |
  ```
  - Shared `image-layout.css` (installed in both `docs/stylesheets/` and `docs/.obsidian/snippets/`) automatically scales rows to equal height by column count without cropping.
  - **STRICTLY FORBIDDEN inside image tables**: Obsidian width overrides (`![alt|500](...)`) and raw HTML `<img>` tags.

---

## 6. Internal Links

- **`wiki/` and `sources/`**: MUST use standard **relative-path Markdown links** so both Obsidian and MkDocs resolve them identically:
  ```markdown
  See [FlashAttention](../wiki/topics/flash-attention.md) and [Original Paper](../sources/paper-flash-attention.md).
  ```
- **`notes/`**: Humans may freely use Obsidian `[[wikilink]]` or `[[Page|Display Text]]`. The parser resolves wikilinks against `documents.title` and `documents.aliases` into SQLite `links`.
- Avoid absolute filesystem paths and broken relative links.

---

## 7. Validation Checklist

Before finalizing any document write, run:
```bash
aiwiki lint --json
```
Verify zero errors for:
1. Required frontmatter fields (`title`, `zone`, `kind`, `status`, `updated_at`) and valid enum values.
2. No broken internal links or missing attachment files.
3. No forbidden `![alt|width](...)` or inline `<img>` inside Markdown tables.
4. No duplicate titles or conflicting `aliases` across Vault pages.
