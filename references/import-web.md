# Reference: Import Web Page (`import-web`)

> Portable, runtime-agnostic procedure for clipping and importing a web article, blog post, or documentation page into an AIWiki Vault.

## Prerequisites
- Any web fetcher / reader capable of extracting clean article HTML or Markdown from a URL.
- AIWiki CLI (`aiwiki`) or MCP (`wiki_*`) pointing at the target Vault.
- Full format contract: [specs/markdown-spec.md](../specs/markdown-spec.md).

---

## Step-by-Step Procedure

### 1. Fetch & Clean Main Content
Fetch the target URL and strip navigation bars, footers, ads, cookie banners, and comment sections:
- Retain the article title, author/publish date (if available), headings, code blocks with language tags, tables, and substantive body text.
- Preserve canonical `source_url`.

### 2. Localize Essential Images
For every informative diagram, chart, or screenshot (skip decorative icons/avatars), download and deduplicate it locally:
```bash
aiwiki media put <image-url> --bucket web-<slug> --json
```
Replace remote image URLs with the returned relative attachment paths. Group 2–4 side-by-side figures into a standard Markdown image table (no `|width` or `<img>`).

### 3. Normalize to `markdown-spec.md`
- Ensure a single `# H1` matching frontmatter `title` and clean `## H2` sections.
- Convert any LaTeX/MathJax markup to tight inline `$...$` and standalone-line `$$` display math.
- Keep external hyperlinks intact; for concepts already covered in the Vault (check via `aiwiki search <term> --scope wiki --json`), add relative Markdown links `[Concept](../wiki/entities/<slug>.md)`.

### 4. Write to Vault
Prepare frontmatter:
```yaml
---
title: <Article Title>
zone: sources
kind: web
aliases: []
tags: [<relevant-tags>]
source_url: <canonical-url>
skill: import-web
status: active
updated_at: <YYYY-MM-DD>
---
```
Write via `aiwiki write`:
```bash
aiwiki write --zone sources --slug web-<slug> --file <prepared.md> --json
```

### 5. Verify
```bash
aiwiki lint --json
```
Ensure all frontmatter fields, localized attachments, and relative links pass validation.
