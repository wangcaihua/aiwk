---
name: aiwiki-import-feishu
description: >
  Import Feishu / Lark documents, Drive folders, or Wiki node trees (Docx / Wiki URLs or tokens)
  into an AIWiki Obsidian Vault as compliant Markdown. Supports single-doc fast-path conversion
  via scripts/import_feishu.py and parallel directory/tree import (1 worker per document with
  --no-index followed by a single aiwiki index). Use whenever the user asks to import, archive,
  or batch-ingest Feishu / Lark docs, folders, or Wiki trees into AIWiki.
---

# AIWiki Import Feishu / Lark Document (`aiwiki-import-feishu`)

Portable, runtime-agnostic skill for importing a Feishu / Lark document (Docx or Wiki page) into an AIWiki Obsidian Vault (defaulting to a 1-level directory such as `docs/feishu/` or `docs/sources/`) as compliant Markdown.

Works in any Agent runtime (Antigravity, Claude Code, Codex, Cursor, OpenCode) using any available Feishu reader and core `aiwiki` CLI primitives.

## Bundled Assets

- Helper script: `scripts/import_feishu.py` (standalone CLI; fetches Feishu doc with `LARK_CLI_NO_PROXY=1`, concurrently downloads & caches/deduplicates images/whiteboards into `docs/attachments/feishu-<token>/`, automatically crops excessive blank canvas whitespace on Feishu `<whiteboard>` preview images down to a tight 24px uniform margin, supports `--trim-whiteboards --vault <vault_root> --json` for batch-trimming existing Vault whiteboards and `--reimport-vault --vault <vault_root> --workers 6 --json` for concurrently re-importing all `kind: feishu` Vault source docs while preserving non-empty `tags`/`aliases`, converts `<pre>` / `<code-block>` / multi-line `<code>` into fenced ` ```<lang>\n<code>\n``` ` blocks with normalized GFM language tags and smart language inference, preserves rich intra-table line breaks (`<br>`), lists (`• ` / `1. ` / `☑ ` with `&nbsp;&nbsp;` nesting), nested tables, and `<pre><code class="language-...">` table code blocks, and emits compliant `prepared.md` in one shot)
- Format contract: `references/markdown-spec.md` (symlink to `skills/markdown-spec.md`)

Always consult `references/markdown-spec.md` before writing if you are unsure about any frontmatter, math, multi-image table, or internal link rule.

## Prerequisites

- Any Feishu / Lark reader capable of fetching document content, metadata, and embedded media (e.g., `lark-cli` with `--as user`, Feishu MCP/skill such as `lark-doc` / `lark-wiki` / `lark-whiteboard`, or Feishu OpenAPI).
- AIWiki CLI (`aiwiki`) pointing at the target Vault.

---

## Fast-Path Workflow (Recommended, 1-Command Conversion)

Run the bundled deterministic script to fetch the Feishu doc, concurrently download, auto-crop `<whiteboard>` preview whitespace (Feishu exports whiteboard previews onto huge ~2000x2000 white canvases with 60–70% empty space; `import_feishu.py` trims them deterministically to tight content + 24px margin while preserving subtle light-gray outer card borders), SHA-256 deduplicate all media, and emit a `markdown-spec.md`-compliant `prepared.md`:

```bash
python scripts/import_feishu.py <feishu-url-or-token> \
  --vault <vault_root> \
  --json
```

To batch-crop excessive whitespace on existing whiteboard images already archived in a Vault (updating `-[0-9a-f]{8}` SHA-256 filenames and relative Markdown links in place), or to concurrently re-import all existing `kind: feishu` documents under `docs/sources/` (hitting local attachment caches and preserving non-empty frontmatter `tags` / `aliases`):

```bash
python scripts/import_feishu.py --trim-whiteboards --vault <vault_root> --json
python scripts/import_feishu.py --reimport-vault --vault <vault_root> --workers 6 --json
```

Then optionally search existing Vault pages to add relevant cross-links, write to the Vault (which auto-updates L1/L2 summaries and `docs/catalog.md`), and validate:

```bash
aiwiki search "<title-or-key-concepts>" --json
aiwiki write sources/<slug-from-json>.md --file <prepared_md_path> --json
aiwiki lint --json
```

---

## Batch / Directory & Wiki-Tree Import (Parallel Multi-Agent Strategy)

When the user provides a **Feishu Drive folder** (`drive/folder/...`) or a **Wiki parent node / space** (`wiki/...` with child pages), **MUST NOT** process dozens of documents serially in a single context. Fan out **1 worker per document** in parallel:

### 1. Discover & Assign Unique Slugs (Main Agent / Coordinator)
Enumerate all target documents in the folder or Wiki subtree first:
- **Drive folder**: list child `docx` / `wiki` files via `lark-drive` (`lark-cli drive ...`) or Feishu Drive API.
- **Wiki subtree**: traverse child nodes via `lark-wiki` (`lark-cli wiki ...`) or Feishu Wiki API.
- Assign each document a **unique semantic slug** (`feishu-<semantic-slug>`) upfront so parallel workers never collide on output filenames.

### 2. Parallel Execution (1 Worker / Subagent per Document)
Choose the parallelization primitive supported by your Agent runtime:
- **Antigravity (with `/swarm`)**:
  - Spawn a Swarm with **1 worker per document** (or a sharded worker pool via `tasks` if > 8 docs), each owning its assigned `(doc_url_or_token, slug)`.
  - Each worker runs:
    ```bash
    python scripts/import_feishu.py <doc_url_or_token> --vault <vault_root> --slug <assigned_slug> --json
    aiwiki write sources/<assigned_slug>.md --file <prepared_md_path> --no-index --json
    ```
  - **Important**: Pass `--no-index` on parallel worker writes so workers write raw Markdown files concurrently without contending on SQLite / `catalog.md`.
- **Other Agent Runtimes without Swarm (Claude Code, Codex, Cursor, OpenCode, etc.)**:
  - Launch parallel **Subagents** (`Agent` / `invoke_subagent` / parallel tool calls), **1 subagent per document**, executing the exact same `import_feishu.py` + `aiwiki write --no-index` commands with its assigned unique slug.
- **Single-Agent Fallback**: If neither Swarm nor Subagents are available, loop sequentially with `--no-index`.

### 3. Single Batch Index & Lint (Coordinator)
After all workers/subagents complete, run **one** batch incremental index (generating L2/L1 summaries, L1 hybrid vectors/BM25, and `docs/catalog.md`) and **one** validation pass:
```bash
aiwiki index --json
aiwiki lint --json
```

---

## Manual Fallback Workflow (Without `lark-cli`)

### Step 1: Fetch Document & Metadata

Retrieve the Feishu document by URL or token (`doc_token` / `wiki_token`):
1. Record `title`, canonical `source_url`, `feishu_doc_token`, and last updated date (`YYYY-MM-DD`).
2. Extract all body blocks: headings, paragraphs, lists, code blocks (with language tags), callouts, tables, equations, embedded images, and whiteboards (exported as preview images).
3. Choose a clean lowercase kebab-case slug `feishu-<slug>` (derived from title or token).

### Step 2: Localize All Media Assets

For every embedded image or exported whiteboard preview, download it locally and archive it into a dedicated attachment bucket with SHA-256 deduplication:

- **Whiteboard auto-crop requirement**: Feishu whiteboard preview images (`<whiteboard>`) carry huge blank canvas margins (often ~2000x2000 canvases with 60–70% empty white space) and **MUST** be auto-cropped down to their tight diagram bounding box + 24px uniform padding before or immediately after archiving. When not using `import_feishu.py`'s automatic single-doc pipeline, run the idempotent batch trimmer across the Vault so whiteboard files and their SHA-256 filenames / Markdown references stay clean:
  ```bash
  python scripts/import_feishu.py --trim-whiteboards --vault <vault_root> --json
  ```

```bash
aiwiki media put <local-image-path> --bucket feishu-<token> --json
```

- Use the returned relative path (e.g., `../attachments/feishu-<token>/<hash>.png`) in the Markdown.
- **Never** leave temporary Feishu image tokens, local `/tmp` paths, or expiring remote URLs in the final document.

### Step 3: Normalize Layout to `references/markdown-spec.md`

- **Headings**: Ensure a single `# H1` matching frontmatter `title`, followed by logical `## H2` sections for clean chunk alignment and `aiwiki read --section` support.
- **Code blocks**: All standalone code blocks (`<pre>`, `<code-block>`, and multi-line `<p><code>...</code></p>`, including those nested inside callouts, blockquotes, columns, or list items) MUST use fenced Markdown code blocks (` ```<lang>\n<code>\n``` `, or ` ````<lang> ` if the code itself contains triple backticks) with normalized lowercase GFM language tags (e.g., `cpp`, `cuda`, `python`, `ptx`, `bash`, or fallback `text`). Never emit multi-line single-backtick code spans, trailing double spaces (`  \n`) inside code, or inline `**bold**` / `*italic*` markers inside code.
- **Rich GFM tables (intra-cell line breaks, lists, code blocks & nested tables)**:
  - **Line breaks & multiple blocks**: Join multiple paragraphs/blocks and `<br/>` inside `<td>`/`<th>` with `<br>` on a single physical table row line (no double spaces before `<br>`, zero raw `\n` inside cells).
  - **Intra-cell lists**: Do NOT wrap cell lists in raw HTML `<ul><li>...</li></ul>` (which disables CommonMark inline Markdown parsing for `**bold**`, `` `code` ``, `$math$`, and `[link](url)`). Render depth-0 unordered items as `• <item>`, ordered items as `1. <item>`, `2. <item>`, ..., checkboxes as `☑ <item>` / `☐ <item>`, and nested `depth >= 1` items prefixed with `"&nbsp;&nbsp;" * depth` + (`◦ <item>` or `1) <item>`), joined by `<br>`.
  - **Intra-cell code blocks**: Render `<pre>`, `<code-block>`, and multi-line `<p><code>...</code></p>` inside table cells as single-line `<pre><code class="language-<lang>">...</code></pre>` with `<br>` for newlines (preserving 4-space indentation and blank lines `<br><br>`), HTML-escaping `&`, `<`, `>`, escaping `|` as `&#124;` (so GFM pipe splitters never split on `|` and code displays clean `|` without `\|`), and escaping `$` as `&#36;` (so math parsers never corrupt `$1` / `$PATH`). Escape unescaped `|` outside `<pre><code>` as `\|`.
  - **Colspan & nested tables**: Expand `colspan="k"` (`k > 1`) with `k - 1` trailing empty cells using `max(len(row))` across `<thead>`/`<tbody>`/`<tfoot>`/direct `<tr>` rows so data columns are never truncated, and preserve `<table>` blocks nested inside `<callout>`, `<blockquote>`, `<grid>/<column>`, or `<li>`.
- **Multi-column / side-by-side images**: Convert Feishu multi-column `<grid>` / side-by-side image layouts into standard Markdown image tables (images on row 1, `:---:` centered alignment on row 2, captions on row 3):
  ```markdown
  | ![图 1：左图说明](../attachments/feishu-<token>/img1.png) | ![图 2：右图说明](../attachments/feishu-<token>/img2.png) |
  | :---: | :---: |
  | 图 1：左图说明 | 图 2：右图说明 |
  ```
  **STRICTLY FORBIDDEN** inside image tables: Obsidian width overrides (`![alt|500](...)`) and raw HTML `<img>` tags.
- **Math equations (Obsidian + MkDocs compatible)**:
  - Inline math: tight delimiters `$...$` with no leading/trailing spaces inside `$`.
  - Display math: `$$` on standalone opening and closing lines immediately adjacent to surrounding text.
- **Cross-links**: If the document references another doc already in the Vault, check first:
  ```bash
  aiwiki search "<title-or-concept>" --json
  ```
  Link matching Vault pages using standard relative Markdown paths (e.g., `[Title](./feishu-xxx.md)`).

### Step 4: Write to Vault

Prepare the complete Markdown file with lean frontmatter:

```yaml
---
title: <Document Title>
aliases: []
tags: [<lowercase-kebab-case-tags>]
source_url: <feishu-url>
feishu_doc_token: <doc-token>
skill: aiwiki-import-feishu
updated_at: <YYYY-MM-DD>
---
```

Write through the standardized CLI primitive (auto-normalizes math, validates table syntax, and updates L1/L2 summaries + `docs/catalog.md`):

```bash
aiwiki write sources/feishu-<slug>.md --file <prepared.md> --json
```

### Step 5: Verify

Run deterministic validation and confirm **0 errors**:

```bash
aiwiki lint --json
```

- Fix any broken links, missing attachments, or invalid image-table syntax and re-run `aiwiki write` + `aiwiki lint --json` until passing.
