# Reference: Import PDF / Paper (`import-pdf`)

> Portable, runtime-agnostic procedure for importing a local PDF or PDF URL (e.g., arXiv paper, technical report) into an AIWiki Vault.

## Prerequisites
- AIWiki CLI (`aiwiki`) or MCP (`wiki_*`) pointing at the target Vault.
- Optional: any higher-precision PDF/OCR parser if the document has dense multi-column math or scanned figures (still archive original PDF & images via `aiwiki media put`).
- Full format contract: [specs/markdown-spec.md](../specs/markdown-spec.md).

---

## Step-by-Step Procedure

### 1. Archive & Parse the PDF
Run the built-in PDF parsing primitive (handles both local file paths and HTTP(S) URLs, archives the original PDF and extracted figures into `docs/attachments/<bucket>/`):
```bash
aiwiki parse-pdf <local-path-or-url> --bucket paper-<slug> --json
```
Capture from the JSON output:
- `pdf_path`: relative path to the archived PDF (e.g. `../attachments/paper-<slug>/paper.pdf`)
- `markdown`: extracted raw text/markdown
- `images`: list of extracted image relative paths

*(If using an external parser such as MinerU/Nougat/Mathpix, archive the original PDF and extracted figures with `aiwiki media put <file> --bucket paper-<slug> --json`.)*

### 2. Distill & Structure Markdown
Transform the raw extraction into a clean, readable, spec-compliant Markdown note:
- Single `# H1` matching the paper/document title.
- Recommended `## H2` sections:
  - `## 核心结论与动机` (Motivation & Key Takeaways)
  - `## 方法与架构` (Method & Architecture, including key formulas in compact `$$`)
  - `## 实验结果` (Key Benchmarks & Ablations)
  - `## 局限与启发` (Limitations & Follow-up Notes)
- **Figures**: Embed key figures using the localized relative paths. Place 2–4 related figures side by side in a standard Markdown image table (images row 1, `:---:`, captions row 2; no `|width` or `<img>`).
- **Math**: Fix OCR artifacts; enforce tight `$...$` inline math and standalone-line `$$` display math.

### 3. Write to Vault
Prepare frontmatter:
```yaml
---
title: <Paper or Document Title>
zone: sources
kind: paper
aliases: [<Short Name>, <Acronym>]
tags: [<domain-tags>]
source_url: <arxiv-or-source-url>
pdf_path: ../attachments/paper-<slug>/<filename>.pdf
skill: import-pdf
status: active
updated_at: <YYYY-MM-DD>
---
```
Write via `aiwiki write`:
```bash
aiwiki write --zone sources --slug paper-<slug> --file <prepared.md> --json
```

### 4. Verify & Connect to Knowledge Graph
```bash
aiwiki lint --json
aiwiki search "<paper-title-or-topic>" --scope wiki --json
```
- Confirm zero lint errors.
- Check related `wiki/topics/` and `wiki/entities/` pages; link them with relative paths `[Topic](../wiki/topics/<slug>.md)` where helpful.
