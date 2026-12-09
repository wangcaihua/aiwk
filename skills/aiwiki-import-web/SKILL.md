---
name: aiwiki-import-web
description: >
  Clip, clean, distill, and import a web article, blog post, or documentation page URL
  into an AIWiki Obsidian Vault as compliant Markdown. Fetches main content, localizes
  informative diagrams via aiwiki media put, normalizes structure and LaTeX math per
  markdown-spec.md, writes via aiwiki write, and validates 0 errors with aiwiki lint.
  Use whenever the user asks to import, clip, save, or archive a web page or blog URL
  into AIWiki.
---

# AIWiki Import Web Page (`aiwiki-import-web`)

Portable, runtime-agnostic skill for clipping, cleaning, distilling, and importing a web article, technical blog post, or documentation page into an AIWiki Obsidian Vault (e.g. `docs/web/` or `docs/sources/`).

Works in any Agent runtime (Antigravity, Claude Code, Codex, Cursor, OpenCode) using any web fetcher and core `aiwiki` CLI primitives.

## Bundled References

- Format contract: `references/markdown-spec.md` (symlink to `skills/markdown-spec.md`)

Always consult `references/markdown-spec.md` before writing if you are unsure about any frontmatter, math, multi-image table, or internal link rule.

## Prerequisites

- Any web fetcher / reader capable of extracting clean article HTML or Markdown from a URL.
- AIWiki CLI (`aiwiki`) pointing at the target Vault.

---

## Workflow

### Step 1: Fetch & Clean Main Content

Fetch the target URL and strip non-article clutter (navigation bars, footers, ads, cookie banners, subscribe prompts, and comment sections):
1. Retain the canonical article title, author/publish date (if available), headings, fenced code blocks with language tags, tables, formulas, and substantive body text.
2. Record the canonical `source_url`.
3. Choose a clean lowercase kebab-case slug `web-<slug>`.

### Step 2: Localize Informative Images & Diagrams

For every informative diagram, architecture chart, benchmark plot, or screenshot (skip decorative icons, tracking pixels, and user avatars), localize and deduplicate it via:

```bash
aiwiki media put <image-url-or-local-path> --bucket web-<slug> --json
```

- Replace remote image URLs with the returned relative attachment paths (e.g., `../attachments/web-<slug>/<hash>.png`).
- Group 2–4 side-by-side related figures into a standard Markdown image table (images on row 1, `:---:` alignment on row 2, captions on row 3). **Never** use Obsidian width syntax (`![alt|500](...)`) or raw HTML `<img>` tags inside tables.

### Step 3: Distill & Normalize to `references/markdown-spec.md`

- **Structure**: Ensure a single `# H1` matching frontmatter `title` and clean, focused `## H2` sections. Distill verbose filler while preserving all technical details, code, data, and key arguments.
- **Math equations (Obsidian + MkDocs compatible)**:
  - Convert LaTeX/MathJax markup to tight inline `$...$` (no leading/trailing spaces inside `$`).
  - Place display math `$$` on standalone opening and closing lines immediately adjacent to surrounding text.
- **Hyperlinks & Vault cross-links**:
  - Keep external reference hyperlinks intact.
  - Check whether key concepts are already covered in the Vault:
    ```bash
    aiwiki search "<term>" --json
    ```
    Add standard relative Markdown links `[Related Doc](../papers/<slug>.md)` where helpful.

### Step 4: Write to Vault

Prepare the complete Markdown file with lean frontmatter:

```yaml
---
title: <Article Title>
aliases: []
tags: [<lowercase-kebab-case-tags>]
source_url: <canonical-url>
skill: aiwiki-import-web
updated_at: <YYYY-MM-DD>
---
```

Write through the standardized CLI primitive (auto-normalizes math, validates table syntax, and updates L1/L2 summaries + `docs/catalog.md`):

```bash
aiwiki write web/web-<slug>.md --file <prepared.md> --json
```

### Step 5: Verify

Run deterministic validation and confirm **0 errors**:

```bash
aiwiki lint --json
```

Verify all frontmatter fields, localized attachments, math/table syntax, and relative links pass validation. Fix any reported errors and re-run `aiwiki write` + `aiwiki lint --json` until passing.
