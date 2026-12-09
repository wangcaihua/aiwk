# AIWiki Unified Markdown Specification

> Single Source of Truth contract for all documents stored in an AIWiki Obsidian Vault (`docs/`).
> All Import/Export skills, Agents, and CLI tools MUST produce Markdown conforming to this spec. Compliance is verified deterministically by `aiwiki lint`.

---

## 1. Free-Form Vault Topology

`docs/` is a pure Obsidian Vault with **no rigid zone/entity partitioning**. Documents can be organized freely under any subdirectory (e.g., `docs/papers/`, `docs/feishu/`, `docs/web/`, `docs/notes/`, or root `docs/*.md`).

```text
<vault-root>/
├── .aiwiki/
│   └── index.db          # Derived SQLite cache (L1 catalog/vectors/BM25 + L2 section summaries; gitignored)
└── docs/                 # Obsidian Vault root (100% pure user Markdown — zero generated .md files)
    ├── <any-folder>/     # Free-form Markdown notes & imported documents (*.md)
    └── attachments/
        └── <bucket-id>/  # Localized images, archived PDFs, trimmed whiteboards
```

- **Zero Obsidian clutter**: All L1 & L2 summary data lives inside `.aiwiki/index.db` and is inspected via `aiwiki catalog`, `aiwiki search`, and `aiwiki outline`.

---

## 2. Lean Frontmatter Schema

Every content Markdown file SHOULD begin with a clean YAML frontmatter block (`--- ... ---`):

```yaml
---
title: Document Title
aliases: [Alias 1, Short Name]
tags: [llm-infra, attention]
source_url: https://...
pdf_path: ../attachments/paper-xxx/paper.pdf
feishu_doc_token: doxcnXXX
skill: aiwiki-import-pdf
updated_at: 2026-12-09
---
```

### Field Rules
- **`title`** *(required, string)*: Canonical human-readable title; should match the document's top `# H1` heading.
- **`updated_at`** *(required, `YYYY-MM-DD`)*: Last update date (auto-populated by `aiwiki write` if omitted).
- **`tags`** *(optional, list of strings)*: Lowercase kebab-case topic tags (weighted 2.2x in L1 BM25 search).
- **`aliases`** *(optional, list of strings)*: Alternative names, acronyms, or bilingual names (weighted 2.5x in L1 BM25 search and used for link resolution).
- **`source_url`** *(optional, URL)*: Canonical upstream URL for imported content.
- **`pdf_path`** *(optional, relative path)*: Relative path to the archived original PDF under `docs/attachments/`.
- **`feishu_doc_token`** *(optional, string)*: Bound Feishu document token enabling idempotent in-place export updates.
- **`skill`** *(optional, string)*: Name of the skill that produced the document.

---

## 3. Heading Hierarchy for 3-Level Progressive Disclosure

AIWiki exposes documents to LLMs via 3 levels of progressive disclosure:
- **Level 1 (`aiwiki catalog` & `aiwiki search`)**: Document-level summary + H2 section list (stored in SQLite, never polluting Obsidian).
- **Level 2 (`aiwiki outline <path>`)**: Preserves the entire heading tree (`# H1` → `## H2` → `### H3`), folding `### H3` subtrees (including `H4+`) and long direct `## H2` bodies into concise cached summaries with line/character budgets.
- **Level 3 (`aiwiki read <path> --section "H2 > H3"`)**: Loads raw Markdown for a specific section path or line range on demand.

To maximize progressive disclosure quality:
1. Use **one `# H1`** at the top of the body matching `title`.
2. Organize major themes into **`## H2`** sections, and detailed mechanisms/derivations/experiments into **`### H3`** subsections.
3. Always close fenced code blocks (`` ``` `` or `~~~`) properly so `#` comments inside code are never confused with Markdown headings.

---

## 4. Math Formulas (Obsidian Compatible)

- **Inline math**: Enclose tightly with single `$` — no leading/trailing spaces inside delimiters (`$\mathrm{Attention}(Q,K,V)$`, never `$ QK^T $`).
- **Display math**: Place `$$` on standalone opening and closing lines, immediately adjacent to surrounding text:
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
- **Single image**: Relative Markdown image path from the document to `docs/attachments/` (e.g., `![caption](../attachments/<bucket-id>/fig1.png)` for documents inside a 1-level subfolder like `docs/papers/`).
- **Multi-image layout (2–4+ side-by-side images)**:
  Use a standard Markdown table — images in the header row, `:---:` centered alignment, captions in the second row:
  ```markdown
  | ![Figure A](../attachments/paper-xyz/fig1.png) | ![Figure B](../attachments/paper-xyz/fig2.png) |
  | :---: | :---: |
  | Fig 1: Architecture overview | Fig 2: Throughput comparison |
  ```
  - **STRICTLY FORBIDDEN inside image tables**: Obsidian width overrides (`![alt|500](...)`) and raw HTML `<img>` tags.

---

## 6. Internal Links & Validation

- Prefer standard relative Markdown links (`[FlashAttention](../papers/paper-flash-attention.md)`); Obsidian `[[wikilinks]]` are also supported for personal notes.
- Validate before finishing:
  ```bash
  aiwiki lint --json
  ```
  Confirm `0` errors for broken internal links, missing attachments, or illegal table image syntax.
