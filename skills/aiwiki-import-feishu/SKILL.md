---
name: aiwiki-import-feishu
description: >
  Import Feishu / Lark documents, Drive folders, or Wiki node trees (Docx / Wiki URLs or tokens)
  into an AIWiki Obsidian Vault as compliant Markdown. Supports single-doc fast-path conversion
  via scripts/import_feishu.py and parallel directory/tree import (1 worker per document with
  --no-index followed by a single aiwk index). Use whenever the user asks to import, archive,
  or batch-ingest Feishu / Lark docs, folders, or Wiki trees into AIWiki.
---

# AIWiki Import Feishu / Lark Document (`aiwiki-import-feishu`)

Portable, runtime-agnostic skill for importing a Feishu / Lark document (Docx or Wiki page) into an AIWiki Obsidian Vault (defaulting to a 1-level directory such as `docs/feishu/` or `docs/sources/`) as compliant Markdown.

Works in any Agent runtime (Antigravity, Claude Code, Codex, Cursor, OpenCode) using any available Feishu reader and core `aiwk` CLI primitives.

## Bundled Assets

- Helper script: `scripts/import_feishu.py` (standalone CLI; fetches Feishu doc + metadata with `LARK_CLI_NO_PROXY=1`, concurrently downloads & caches/deduplicates images, whiteboards, and `<file>`/`<attachment>` files into `docs/attachments/feishu-<token>/`, automatically crops excessive blank canvas whitespace on `<whiteboard>` previews to a tight 24px margin, supports `--write` for direct Vault write + indexing + `run_lint`, `--no-index` to skip indexing, `--force` to bypass incremental revision/mtime skip, auto-detects `/drive/folder/...` URLs and Wiki subtrees (`has_child=True`, override with `--single` or force with `--recursive`), performs idempotent in-place updates preserving existing `rel_path`/`tags`/`aliases`/custom frontmatter, rewrites internal Feishu `/docx/` & `/wiki/` links to relative Markdown links, supports `--trim-whiteboards` and `--reimport-vault`, and converts `<pre>`/`<code-block>`, `<toggle>`/`<details>`, `<mention-doc>`/`<mention-user>`, `<sheet>`/`<bitable>`, `<callout>`, `<latex>`, and rich GFM tables into compliant Markdown)
- Format contract: `references/markdown-spec.md` (symlink to `skills/markdown-spec.md`)

Always consult `references/markdown-spec.md` before writing if you are unsure about any frontmatter, math, multi-image table, or internal link rule.

## Prerequisites

- Any Feishu / Lark reader capable of fetching document content, metadata, and embedded media (e.g., `lark-cli` with `--as user`, Feishu MCP/skill such as `lark-doc` / `lark-wiki` / `lark-whiteboard`, or Feishu OpenAPI).
- AIWiki CLI (`aiwk`) pointing at the target Vault.

---

## Fast-Path Workflow (Recommended, 1-Command Conversion)

Run `scripts/import_feishu.py` with `--write` to fetch the Feishu doc + metadata, localize images/whiteboards/file attachments (auto-cropping `<whiteboard>` whitespace), update matching Vault notes idempotently (skipping unchanged revisions unless `--force` is passed), rewrite internal Feishu cross-links to relative Markdown paths, write via `write_markdown`, index, and run `run_lint` in one shot:

```bash
# Single doc (auto-detects Wiki leaf vs subtree): write directly, index, and lint
python scripts/import_feishu.py <feishu-url-or-token> \
  --vault <vault_root> \
  [--dir <subdir>] \
  --write [--no-index] [--force] --json
```

When `<feishu-url-or-token>` is a **Drive folder** (`.../drive/folder/...`) or a **Wiki node with children** (auto-detected via `wiki +node-get`, or forced via `--recursive`), `import_feishu.py` creates `<vault_root>/docs/<folder-slug>/` (or `--dir <subdir>`), imports all documents concurrently with cross-link rewriting across the batch and existing Vault notes, and runs one batch index + `run_lint`. Pass `--single` to import a Wiki parent node as a single page (using its `obj_token` while persisting `feishu_wiki_token`):

```bash
# Drive folder (auto-detected) — creates docs/<folder-slug>/...
python scripts/import_feishu.py https://feishu.cn/drive/folder/<folder_token> --vault <vault_root> --json

# Wiki node with children (auto-detected, or forced with --recursive)
python scripts/import_feishu.py https://feishu.cn/wiki/<wiki_token> --vault <vault_root> [--recursive] [--no-index] --json

# Wiki parent node imported as a single page (ignores child subtree)
python scripts/import_feishu.py https://feishu.cn/wiki/<wiki_token> --single --write --vault <vault_root> --json
```

### Idempotent Sync, Cross-Links & Incremental Skip

- **Idempotent in-place updates**: Matching an existing Vault note by `feishu_doc_token`, `feishu_wiki_token`, or `source_url` preserves its existing `rel_path` (unless `--dir` or `--slug` is explicitly passed), plus existing `tags`, `aliases`, and custom frontmatter fields.
- **Incremental skip**: When `feishu_revision_id` or `feishu_modified_time` matches the existing Vault note, media download and overwriting are skipped (`"status": "skipped_unchanged"`). Pass `--force` to re-import unconditionally.
- **Internal cross-link rewriting**: Feishu `/docx/` and `/wiki/` links (inline links, reference links, autolinks, and bare URLs) targeting existing Vault notes or sibling pages in the same batch are rewritten to relative `.md` links (preserving `#anchor`s and skipping code blocks/inline code).

To batch-crop whitespace on existing whiteboard images or concurrently re-import all existing Feishu documents in the Vault (respecting incremental skip unless `--force` is passed):

```bash
python scripts/import_feishu.py --trim-whiteboards --vault <vault_root> --json
python scripts/import_feishu.py --reimport-vault --vault <vault_root> [--force] --workers 6 --json
```

If you omit `--write` (preview mode), the script emits `prepared.md` and you can inspect or write it manually with `aiwk write`:

```bash
aiwk search "<title-or-key-concepts>" --json
aiwk write sources/<slug-from-json>.md --file <prepared_md_path> --json
aiwk lint --json
```

---

## Batch / Directory & Wiki-Tree Import (Directory Mirroring + Parallel Strategy)

When the user provides a **Feishu Drive folder** (`drive/folder/...`) or a **Wiki parent node / space** (`wiki/...` with child pages), **MUST create a matching directory `<vault_root>/docs/<folder-slug>/` in the Vault** (mirroring nested subfolders `<folder-slug>/<subfolder>/`) instead of dumping files flat into `docs/sources/`.

### Option A: 1-Command Directory / Wiki-Tree Import (Recommended)
Run `import_feishu.py` directly on the Drive folder URL or Wiki node URL (auto-detects `has_child=True`; pass `--recursive` to force tree import, `--no-index` to skip indexing, `--force` to bypass incremental skip, or `--dir <dir_name>` to override the directory):
```bash
# Drive folder -> creates <vault>/docs/<folder-slug>/
python scripts/import_feishu.py <drive-folder-url> --vault <vault_root> --workers 6 --json

# Wiki subtree (auto-detected when has_child=True) -> creates <vault>/docs/<wiki-node-slug>/
python scripts/import_feishu.py <wiki-node-url> --vault <vault_root> --workers 6 --json
```
The command automatically runs `run_lint(fix_links=True)` at the end of the batch and includes the `lint` summary in JSON output.

### Option B: Parallel Multi-Agent Strategy (For Very Large Trees / Custom Slugs)
When orchestrating dozens of documents across parallel agents, fan out **1 worker per document** while preserving the target directory `<target_dir>`:

#### 1. Discover & Assign Directory + Unique Slugs (Main Agent / Coordinator)
- Enumerate all target documents in the folder or Wiki subtree via `lark-drive` (`lark-cli drive files list`) or `lark-wiki` (`lark-cli wiki +node-list`).
- Derive a root directory `<dir_slug>` from the Feishu folder/node title (e.g., `triton`, `cuda-notes`, mirroring nested subfolders as `<dir_slug>/<sub_slug>`), create `<vault_root>/docs/<dir_slug>/`, and assign each document a **unique semantic slug** (`feishu-<semantic-slug>`) inside its `<target_dir>`.

#### 2. Parallel Execution (1 Worker / Subagent per Document)
Choose the parallelization primitive supported by your Agent runtime:
- **Antigravity (with `/swarm`)**:
  - Spawn a Swarm with **1 worker per document** (or a sharded worker pool via `tasks` if > 8 docs), each owning its assigned `(doc_url_or_token, target_dir, slug)`.
  - Each worker passes `--dir <target_dir>` so attachment links automatically use the exact `../` depth, and writes with `--no-index`:
    ```bash
    python scripts/import_feishu.py <doc_url_or_token> --vault <vault_root> --dir <target_dir> --slug <assigned_slug> --json
    aiwk write <target_dir>/<assigned_slug>.md --file <prepared_md_path> --no-index --json
    ```
  - **Important**: Pass `--no-index` on parallel worker writes so workers write raw Markdown files concurrently without contending on SQLite.
- **Other Agent Runtimes without Swarm (Claude Code, Codex, Cursor, OpenCode, etc.)**:
  - Launch parallel **Subagents** (`Agent` / `invoke_subagent` / parallel tool calls), **1 subagent per document**, executing the exact same `import_feishu.py --dir <target_dir>` + `aiwk write <target_dir>/<assigned_slug>.md --no-index --json` commands.
- **Single-Agent Fallback**: If neither Swarm nor Subagents are available, loop sequentially with `--no-index`.

#### 3. Single Batch Index & Lint (Coordinator)
After all workers/subagents complete, run **one** batch incremental index (generating L2/L1 summaries and L1 hybrid vectors/BM25) and **one** validation pass:
```bash
aiwk index --json
aiwk lint --json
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
aiwk media put <local-image-path> --bucket feishu-<token> --json
```

- Use the returned relative path (e.g., `../attachments/feishu-<token>/<hash>.png`) in the Markdown.
- **Never** leave temporary Feishu image tokens, local `/tmp` paths, or expiring remote URLs in the final document.

### Step 3: Normalize Layout to `references/markdown-spec.md`

- **Headings**: Ensure a single `# H1` matching frontmatter `title`, followed by logical `## H2` sections for clean chunk alignment and `aiwk read --section` support.
- **Code blocks**: All standalone code blocks (`<pre>`, `<code-block>`, and multi-line `<p><code>...</code></p>`, including those nested inside callouts, blockquotes, columns, or list items) MUST use fenced Markdown code blocks (` ```<lang>\n<code>\n``` `, or ` ````<lang> ` if the code itself contains triple backticks) with normalized lowercase GFM language tags (e.g., `cpp`, `cuda`, `python`, `ptx`, `bash`, or fallback `text`). Never emit multi-line single-backtick code spans, trailing double spaces (`  \n`) inside code, or inline `**bold**` / `*italic*` markers inside code.
- **Rich GFM tables (intra-cell line breaks, lists, code blocks, spans & nested containers)**:
  - **Line breaks & multiple blocks**: Join multiple paragraphs/blocks and `<br/>` inside `<td>`/`<th>` with `<br>` on a single physical table row line (no double spaces before `<br>`, zero raw `\n` inside cells). Trim leading/trailing whitespace outside `**bold**` / `*italic*` / `~~strike~~` markers so `<b>word </b>` becomes `**word** ` instead of broken `**word **`.
  - **Intra-cell lists**: Do NOT wrap cell lists in raw HTML `<ul><li>...</li></ul>` (which disables CommonMark inline Markdown parsing for `**bold**`, `` `code` ``, `$math$`, and `[link](url)`). Render depth-0 unordered items as `• <item>`, ordered items honoring `<ol start>` / `<li seq>` as `1. <item>`, `2. <item>`, ..., checkboxes as `☑ <item>` / `☐ <item>`, and nested `depth >= 1` items prefixed with `"&nbsp;&nbsp;" * depth` + (`◦ <item>` or `1) <item>`), joined by `<br>`.
  - **Intra-cell code blocks**: Render `<pre>`, `<code-block>`, and multi-line `<p><code>...</code></p>` inside table cells as single-line `<pre><code class="language-<lang>">...</code></pre>` with `<br>` for newlines (preserving indentation and blank lines `<br><br>`). Because CommonMark/GFM still parses inline Markdown inside HTML spans on pipe-table rows, escape `&`, `<`, `>`, `|` (`&#124;`), `$` (`&#36;`), `\` (`&#92;`), `*` (`&#42;`), `` ` `` (`&#96;`), `~` (`&#126;`), boundary `_` (`&#95;`), and `](` (`]&#40;`). Escape unescaped `|` outside `<pre><code>` as `\|`.
  - **Rowspan, Colspan, Blockquotes & Nested Tables**: Expand `colspan="k"` (`k > 1`) with `k - 1` trailing empty cells and track `rowspan="r"` (`r > 1`) across subsequent rows so cells never shift left. Prefix cell `<blockquote>` lines with `▎ `, convert `<latex>` line breaks to spaces (`$...$`), and preserve `<table>` blocks nested inside `<callout>`, `<blockquote>`, `<grid>/<column>`, or `<li>`.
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
- **Rich XML blocks (`<file>`, `<toggle>`, `<mention-doc>`, `<mention-user>`, `<sheet>`, `<bitable>`)**:
  - `<file>` / `<attachment>`: localized into `docs/attachments/feishu-<token>/` preserving sanitized filenames/extensions and rendered as `[📎 name](../attachments/feishu-<token>/...)`.
  - `<toggle>` / `<details>`: converted to Obsidian/GFM `<details>\n<summary>...</summary>\n\n...\n\n</details>` blocks (and single-line `<details><summary>...</summary>...</details>` inside table cells).
  - `<mention-doc>` / `<mention-user>`: rendered as `[title](url)` (auto-rewritten to relative Vault links when imported) and `@Name`.
  - `<sheet>` / `<bitable>` / `<embedded-*>`: rendered as `> [!info] 飞书表格` / `> [!info] 飞书多维表格` callouts at block level and `📊` / `📋` links inline.
- **Cross-links**: If the document references another doc already in the Vault, `--write` / directory import rewrites Feishu `/docx/` and `/wiki/` links automatically; for manual fallback, search first:
  ```bash
  aiwk search "<title-or-concept>" --json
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
aiwk write sources/feishu-<slug>.md --file <prepared.md> --json
```

### Step 5: Verify

Run deterministic validation and confirm **0 errors**:

```bash
aiwk lint --json
```

- Fix any broken links, missing attachments, or invalid image-table syntax and re-run `aiwk write` + `aiwk lint --json` until passing.
