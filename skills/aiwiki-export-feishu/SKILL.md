---
name: aiwiki-export-feishu
description: >
  Export AIWiki Vault Markdown pages to Feishu / Lark Docs in two modes: Mode A
  single-page high-fidelity export and Mode B topic-synthesized export across the Vault
  via 3-level progressive disclosure (aiwiki search -> outline -> read --section).
  Uploads local attachments, converts multi-image Markdown tables into Feishu <grid>
  multi-column layouts, creates or updates Feishu docs in place via any Feishu writer/skill,
  and binds feishu_doc_token back into frontmatter via aiwiki write --patch. Use whenever
  the user asks to export, publish, or sync AIWiki pages or topics to Feishu / Lark Docs.
---

# AIWiki Export to Feishu / Lark Document (`aiwiki-export-feishu`)

Portable, runtime-agnostic skill for exporting AIWiki Markdown to Feishu / Lark Docs — supporting both **single-page high-fidelity export (Mode A)** and **topic-synthesized export (Mode B)** with idempotent in-place updates via `feishu_doc_token`.

Works in any Agent runtime (Antigravity, Claude Code, Codex, Cursor, OpenCode) using any Feishu writer and core `aiwiki` CLI primitives.

## Bundled References

- Format contract: `references/markdown-spec.md` (symlink to `skills/markdown-spec.md`)

## Prerequisites

- Any Feishu / Lark writer capable of creating/updating Docx documents and uploading images (e.g., `lark-cli`, `lark-doc` / `lark-wiki` skills, or Feishu OpenAPI).
- AIWiki CLI (`aiwiki`) pointing at the target Vault.

---

## Mode A: Single-Page High-Fidelity Export

### Step 1: Read Target Page & Inspect Frontmatter

```bash
aiwiki read <rel-path> --json
```

Inspect the returned frontmatter and body:
- Check whether `feishu_doc_token` is already present (determines **update in place** vs **create new**).
- Note `title`, `zone`, `slug`, and every local attachment path (`../attachments/...` or `../../attachments/...`) referenced in the body.

### Step 2: Convert Assets, Layout & Links for Feishu

- **Local images**: Resolve every relative attachment path to its local file under `docs/attachments/` and upload each image to Feishu.
- **Multi-image Markdown tables → Feishu `<grid>`**: Restore side-by-side image tables (row 1 images, row 2 `:---:` alignment, row 3 captions) as Feishu `<grid>` multi-column layouts (`<grid cols="N"><column>...</column></grid>`) with each caption placed beneath its corresponding image.
- **Math & Code**: Preserve display `$$` equations, tight inline `$...$` equations, and fenced code blocks with language identifiers.
- **Internal Vault links**:
  - If the linked Vault page has a `feishu_doc_token` in its frontmatter (check via `aiwiki read <linked-path> --json`), rewrite the link to the corresponding Feishu document URL.
  - Otherwise, render cleanly as bold/plain text or a footnote reference so Feishu readers never hit broken local `.md` paths.

### Step 3: Create or Update Feishu Document

- If `feishu_doc_token` exists in frontmatter: **update the existing Feishu document in place** (no duplicate documents).
- If `feishu_doc_token` is absent: **create a new Feishu document** (in the requested folder/wiki node if specified) and capture the returned `doc_token` and URL.

### Step 4: Bind `feishu_doc_token` Back to Vault Frontmatter

If a new document was created (or the token changed), persist `feishu_doc_token` in the source Markdown's frontmatter so future exports update in place:

```bash
aiwiki write <rel-path> --file <updated.md> --patch --json
```

*(Alternatively, pass `--frontmatter-json '{"feishu_doc_token":"<doc-token>"}'` with `--patch`.)*

Run `aiwiki lint --json` to confirm the Vault remains error-free.

---

## Mode B: Topic-Synthesized Export (via Progressive Disclosure)

### Step 1: Gather Context Across the Vault (L1 → L2 → L3)

1. **Level 1 (Locate relevant docs)**: Search L1 document summaries (or read `docs/catalog.md`):
   ```bash
   aiwiki search "<topic>" -k 10 --json
   ```
2. **Level 2 (Inspect structure & H3 summaries)**: View the heading tree and section summaries of top candidate documents:
   ```bash
   aiwiki outline <rel-path>
   ```
3. **Level 3 (Read targeted sections)**: Load only the relevant `H2` or `H2 > H3` raw sections into context:
   ```bash
   aiwiki read <rel-path> --section "<H2 > H3>" --json
   ```

### Step 2: Synthesize, Convert & Publish

1. Compose a cohesive, reader-friendly Feishu document synthesizing the selected sections.
2. Follow **Mode A, Step 2** for uploading local attachments, converting multi-image Markdown tables to Feishu `<grid>` multi-column layouts, preserving math/code blocks, and rewriting internal links.
3. Create or update the target Feishu document via your Feishu writer/skill.
4. If the topic maps to a canonical Vault Markdown file, bind the resulting `feishu_doc_token` back to its frontmatter via:
   ```bash
   aiwiki write <rel-path> --file <updated.md> --patch --json
   ```
   and confirm `aiwiki lint --json` passes with 0 errors.
