# Reference: Import Feishu / Lark Document (`import-feishu`)

> Portable, runtime-agnostic procedure for importing a Feishu / Lark document (Docx or Wiki page) into an AIWiki Vault as compliant Markdown.

## Prerequisites
- Any Feishu / Lark reader capable of fetching document content, metadata, and embedded media (e.g., `lark-cli` or Feishu OpenAPI).
- AIWiki CLI (`aiwiki`) or MCP (`wiki_*`) pointing at the target Vault.
- Full format contract: [specs/markdown-spec.md](../specs/markdown-spec.md).

---

## Step-by-Step Procedure

### 1. Fetch Document & Metadata
Retrieve the Feishu document by URL or token (`doc_token` / `wiki_token`):
- Record `title`, canonical `source_url`, `feishu_doc_token`, and last updated date.
- Extract body blocks (headings, paragraphs, lists, code blocks, callouts, tables, equations, images, and whiteboards).

### 2. Localize All Media Assets
For every embedded image or exported whiteboard preview, download and archive it into a dedicated attachment bucket:
```bash
aiwiki media put <local-image-path> --bucket feishu-<token> --json
```
Use the returned relative path (e.g. `../attachments/feishu-<token>/<hash>.png`) in the Markdown. Never leave temporary Feishu image tokens or expiring URLs in the final file.

### 3. Normalize Layout to `markdown-spec.md`
- **Multi-column / side-by-side images**: Convert Feishu multi-column image layouts into standard Markdown image tables (images on row 1, `:---:` alignment, captions on row 2). Do NOT use `![alt|500](...)` or raw `<img>` tags.
- **Equations**: Convert to inline `$...$` (tight delimiters) or display `$$` on standalone lines adjacent to surrounding text.
- **Headings**: Ensure a single `# H1` matching `title`, with logical `## H2` sections for chunk alignment.
- **Cross-links**: If the document references another Feishu doc already imported in the Vault (check via `aiwiki search <title> --scope all --json`), link it with a relative Markdown path `[Title](../sources/feishu-xxx.md)`.

### 4. Write to Vault
Prepare frontmatter:
```yaml
---
title: <Document Title>
zone: sources
kind: feishu
aliases: []
tags: [<relevant-tags>]
source_url: <feishu-url>
feishu_doc_token: <doc-token>
skill: import-feishu
status: active
updated_at: <YYYY-MM-DD>
---
```
Write through the standardized CLI primitive (auto-normalizes math, validates format, and triggers incremental sync):
```bash
aiwiki write --zone sources --slug feishu-<slug> --file <prepared.md> --json
```

### 5. Verify & Cross-Link
```bash
aiwiki lint --json
```
- Confirm zero broken links, missing attachments, or frontmatter errors.
- Optionally run `aiwiki search "<key concepts>" --scope wiki --json` to identify existing `wiki/` pages that should reference this new source.
