---
name: aiwiki-import-feishu
description: >
  Import Feishu / Lark documents, Drive folders, or Wiki node trees (Docx / Wiki URLs or tokens)
  into an AIWiki Obsidian Vault under docs/sources/ as compliant Markdown. Supports single-doc
  fast-path conversion via scripts/import_feishu.py and parallel directory/tree import (using
  Swarm in Antigravity or parallel Subagents in other runtimes, 1 worker per document).
  Use whenever the user asks to import, archive, or batch-ingest Feishu / Lark docs, folders,
  or Wiki trees into AIWiki.
---

# AIWiki Import Feishu / Lark Document (`aiwiki-import-feishu`)

Portable, runtime-agnostic skill for importing a Feishu / Lark document (Docx or Wiki page) into an AIWiki Obsidian Vault (`docs/sources/`) as compliant Markdown.

Works in any Agent runtime (Antigravity, Claude Code, Codex, Cursor, OpenCode) using any available Feishu reader and core `aiwiki` CLI primitives.

## Bundled Assets

- Helper script: `scripts/import_feishu.py` (standalone CLI; fetches Feishu doc with `LARK_CLI_NO_PROXY=1`, concurrently downloads & caches/deduplicates images/whiteboards into `docs/attachments/feishu-<token>/`, automatically crops excessive blank canvas whitespace on Feishu `<whiteboard>` preview images down to a tight 24px uniform margin, supports `--trim-whiteboards --vault <vault_root> --json` for batch-trimming existing Vault whiteboards, converts `<pre>` / `<code-block>` / multi-line `<code>` into fenced ` ```<lang>\n<code>\n``` ` blocks with normalized GFM language tags and smart language inference, and emits compliant `prepared.md` in one shot)
- Format contract: `references/markdown-spec.md` (symlink to `skills/markdown-spec.md`)

Always consult `references/markdown-spec.md` before writing if you are unsure about any frontmatter, math, multi-image table, or internal link rule.

## Prerequisites

- Any Feishu / Lark reader capable of fetching document content, metadata, and embedded media (e.g., `lark-cli` with `--as user`, Feishu MCP/skill such as `lark-doc` / `lark-wiki` / `lark-whiteboard`, or Feishu OpenAPI).
- AIWiki CLI (`aiwiki`) or MCP (`wiki_*`) pointing at the target Vault.

---

## Fast-Path Workflow (Recommended, 1-Command Conversion)

Run the bundled deterministic script to fetch the Feishu doc, concurrently download, auto-crop `<whiteboard>` preview whitespace (Feishu exports whiteboard previews onto huge ~2000x2000 white canvases with 60–70% empty space; `import_feishu.py` trims them deterministically to tight content + 24px margin while preserving subtle light-gray outer card borders), SHA-256 deduplicate all media, and emit a `markdown-spec.md`-compliant `prepared.md`:

```bash
python scripts/import_feishu.py <feishu-url-or-token> \
  --vault <vault_root> \
  --json
```

To batch-crop excessive whitespace on existing whiteboard images already archived in a Vault (updating `-[0-9a-f]{8}` SHA-256 filenames and relative Markdown links in place):

```bash
python scripts/import_feishu.py --trim-whiteboards --vault <vault_root> --json
```

Then optionally search existing `wiki/` pages to add relevant cross-links, write to the Vault, and validate:

```bash
aiwiki search "<title-or-key-concepts>" --scope wiki --json
aiwiki write --zone sources --slug <slug-from-json> --file <prepared_md_path> --json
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
    aiwiki write --zone sources --slug <assigned_slug> --file <prepared_md_path> --no-sync --json
    ```
  - **Important**: Pass `--no-sync` on parallel worker writes so workers never contend on `aiwiki-daemon`'s embedding lock; all files land atomically in `docs/sources/`.
- **Other Agent Runtimes without Swarm (Claude Code, Codex, Cursor, OpenCode, etc.)**:
  - Launch parallel **Subagents** (`Agent` / `invoke_subagent` / parallel tool calls), **1 subagent per document**, executing the exact same `import_feishu.py` + `aiwiki write --no-sync` commands with its assigned unique `--slug`.
- **Single-Agent Fallback**: If neither Swarm nor Subagents are available, loop sequentially with `--no-sync`.

### 3. Single Batch Sync & Lint (Coordinator)
After all workers/subagents complete, run **one** batch incremental sync (leveraging concurrent embeddings) and **one** validation pass:
```bash
aiwiki sync --json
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
- **Code blocks**: All code blocks (`<pre>`, `<code-block>`, and multi-line `<p><code>...</code></p>`, including those nested inside callouts, blockquotes, columns, or list items) MUST use fenced Markdown code blocks (` ```<lang>\n<code>\n``` `, or ` ````<lang> ` if the code itself contains triple backticks) with normalized lowercase GFM language tags (e.g., `cpp`, `cuda`, `python`, `ptx`, `bash`, or fallback `text`). Never emit multi-line single-backtick code spans, trailing double spaces (`  \n`) inside code, or inline `**bold**` / `*italic*` markers inside code.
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
- **Cross-links**: If the document references another Feishu doc or concept already in the Vault, check first:
  ```bash
  aiwiki search "<title-or-concept>" --scope all --json
  ```
  Link matching Vault pages using standard relative Markdown paths (e.g., `[Title](../sources/feishu-xxx.md)` or `[Concept](../wiki/entities/<slug>.md)`). Never use absolute paths or `[[wikilink]]` in `sources/`.

### Step 4: Write to Vault

Prepare the complete Markdown file with required frontmatter:

```yaml
---
title: <Document Title>
zone: sources
kind: feishu
aliases: []
tags: [<lowercase-kebab-case-tags>]
source_url: <feishu-url>
feishu_doc_token: <doc-token>
skill: aiwiki-import-feishu
status: active
updated_at: <YYYY-MM-DD>
---
```

Write through the standardized CLI primitive (auto-normalizes math, validates format, and triggers incremental sync):

```bash
aiwiki write --zone sources --slug feishu-<slug> --file <prepared.md> --json
```

### Step 5: Verify & Cross-Link

Run deterministic validation and confirm **0 errors**:

```bash
aiwiki lint --json
```

- Fix any broken links, missing attachments, invalid image-table syntax, or frontmatter errors and re-run `aiwiki write` + `aiwiki lint --json` until passing.
- Optionally search existing knowledge pages to identify `wiki/` pages that should connect to this imported source:
  ```bash
  aiwiki search "<key concepts>" --scope wiki --json
  ```
