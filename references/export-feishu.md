# Reference: Export to Feishu / Lark Document (`export-feishu`)

> Portable, runtime-agnostic procedure for exporting AIWiki Markdown to Feishu / Lark Docs — supporting both single-page high-fidelity export and topic-synthesized export with in-place updates via `feishu_doc_token`.

## Prerequisites
- Any Feishu / Lark writer capable of creating/updating Docx documents and uploading images (e.g., `lark-cli` or Feishu OpenAPI).
- AIWiki CLI (`aiwiki`) or MCP (`wiki_*`) pointing at the target Vault.
- Full format contract: [specs/markdown-spec.md](../specs/markdown-spec.md).

---

## Mode A: Single-Page High-Fidelity Export

### 1. Read Target Page
```bash
aiwiki read <rel-path> --json
```
Inspect frontmatter:
- Check whether `feishu_doc_token` is already present (determines **update in place** vs **create new**).
- Note `title` and any local attachment paths referenced in the body.

### 2. Convert Assets & Layout for Feishu
- **Images**: Resolve every relative path (`../attachments/...`) to its local file under `docs/attachments/` and upload to Feishu.
- **Multi-image Markdown tables**: Restore side-by-side image tables (row 1 images, row 2 captions) as Feishu multi-column / grid blocks with captions beneath each image.
- **Math & Code**: Preserve display `$$` equations, inline `$...$` equations, and fenced code blocks with language identifiers.
- **Internal Vault links**:
  - If the linked Vault page has a `feishu_doc_token` in its frontmatter, rewrite the link to the corresponding Feishu doc URL.
  - Otherwise, render cleanly as bold/plain text or a footnote reference so readers never hit dead local `.md` links.

### 3. Create or Update Feishu Document
- If `feishu_doc_token` exists in frontmatter: update the existing Feishu document in place (no duplicate copies).
- If `feishu_doc_token` is absent: create a new Feishu document and capture the returned `doc_token`.

### 4. Bind `feishu_doc_token` Back to Frontmatter
If a new document was created, persist `feishu_doc_token` in the source Markdown's frontmatter so future exports update in place (triggers an `M0` metadata-only sync with **0 embedding cost**):
```bash
aiwiki write --zone <zone> --slug <slug> --file <updated.md> --patch --json
```

---

## Mode B: Topic-Synthesized Export

### 1. Gather Context Across the Vault
Use hybrid search and 1-hop graph traversal to collect all relevant pages for `<topic>`:
```bash
aiwiki search "<topic>" --scope all -k 10 --json
aiwiki links <primary-wiki-page> --hops 1 --direction both --json
```
Read targeted sections to stay concise:
```bash
aiwiki read <rel-path> --section "<H2-title>" --json
```

### 2. Synthesize & Export
- Compose a cohesive Feishu document prioritizing distilled `wiki/` pages and citing `notes/` / `sources/` where appropriate.
- Follow Steps 2–3 of Mode A for image uploads, multi-image layouts, equations, and links.
- If the topic maps to a canonical `wiki/topics/<slug>.md` page, bind the resulting `feishu_doc_token` to that page's frontmatter.
