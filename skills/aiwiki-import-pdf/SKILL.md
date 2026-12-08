---
name: aiwiki-import-pdf
description: >
  Deeply read, understand, and distill academic or technical PDF papers (local files or
  HTTP/arXiv URLs) into structured, undergraduate-friendly Chinese AIWiki notes under
  docs/sources/. Strips references/appendices deterministically to save context tokens,
  archives the original PDF and key figures locally, enforces the 4-section deep-reading
  structure (摘要 / 方法 / 实验 / 讨论) and AIWiki Markdown spec, writes via aiwiki write,
  and validates 0 errors with aiwiki lint. Use whenever the user asks to import, read,
  summarize, or distill a PDF paper, technical report, or arXiv link into AIWiki.
---

# AIWiki Import PDF (`aiwiki-import-pdf`)

Portable, runtime-agnostic skill for turning an academic or technical PDF paper (local path or HTTP(S)/arXiv URL) into a deeply understood, cleanly structured Chinese note in an AIWiki Obsidian Vault (`docs/sources/`).

Works in any Agent runtime (Antigravity, Claude Code, Codex, Cursor, OpenCode) with zero daemon dependency during parsing.

## Bundled Assets

- Parser script: `scripts/parse_pdf.py` (standalone CLI; archives PDF, strips trailing References/Appendix/Acknowledgments, extracts filtered figures + nearby captions)
- Format contract: `references/markdown-spec.md` (symlink to `skills/markdown-spec.md`)

Always read `references/markdown-spec.md` before writing if you are unsure about any frontmatter, math, image-table, or link rule.

---

## Workflow

### Step 1: Parse, Archive & Strip Noise (Deterministic, Token-Saving)

Choose a clean, **semantic** lowercase kebab-case slug `paper-<semantic-slug>` derived from the paper's title or core topic (e.g., `paper-context-language-models`, `paper-flash-attention-2`). **NEVER use opaque numeric or arXiv IDs (such as `paper-2609-37725`) as the final `--slug`.**

*(Tip: if you only have an arXiv URL and don't know the paper's title before running Step 1, you can pass a temporary `--bucket` or inspect `manifest.json["title"]` right after Step 1, and ensure the final note written in Step 5 uses the semantic `--slug paper-<semantic-slug>`.)*

Run the bundled standalone script:

```bash
python scripts/parse_pdf.py <pdf_path_or_url> \
  --vault <vault_root> \
  --bucket paper-<slug> \
  --json
```

What this script does deterministically before you spend any LLM tokens:
1. Downloads (if URL) and archives the original PDF into `<vault_root>/docs/attachments/paper-<slug>/` with SHA-256 deduplication.
2. Extracts Markdown via `pymupdf4llm` (gracefully falling back to `pymupdf` page text).
3. Strips trailing **References / Bibliography / 参考文献**, **Appendix / Supplementary Material / 附录**, and trailing **Acknowledgments / 致谢** (typically saving 30%–50% of context tokens). Pass `--keep-appendix` only if the user explicitly asks to inspect an appendix.
4. Extracts embedded images, deduplicates by SHA-256, filters out tiny decorative icons (`< 120x80` by default, tunable via `--min-width` / `--min-height`), and attaches `nearby_captions` (`Figure N` / `Table N` / `图 N`) found on the same page.
5. Writes cleaned `body.md` and `manifest.json` to `<vault_root>/.aiwiki/tmp/paper-<slug>/` (or `--out-dir`) and prints a compact JSON summary to stdout.

### Step 2: Read `manifest.json`, `body.md`, and Key Figures

1. Inspect the JSON output (or `manifest.json`) to record:
   - `title`, `pdf_rel_path` (already relative to `docs/sources/*.md`, e.g. `../attachments/paper-<slug>/<file>.pdf`), `page_count`, `saved_pct`, `stripped_sections`.
   - `images`: review `page`, `rel_path`, `width x height`, and `nearby_captions` to identify the paper's key architecture diagrams, pipeline figures, and main result plots.
2. Read `body.md` completely.
3. If the runtime supports image viewing and a key architecture/method figure has dense visual details, inspect only the 1–3 most informative figure files (`abs_path`) rather than opening every extracted image.

### Step 3: Deeply Understand & Distill into Chinese (4-Section Structure)

**核心原则：绝非直译或原文搬运。** 必须先深度理解、消化、重构论文逻辑，以**清晰流畅的中文**重写；彻底去除参考文献与附录内容（正文中也不要堆砌 `[12, 13]` 式的纯引用编号，改为直接点出具体方法名）。

正文必须严格使用**单一 `# H1` 标题**（与 Frontmatter `title` 完全一致，直接使用 PDF 文档原标题）及以下**四大核心 `## H2` 章节**：

#### 1. `## 摘要`
用精炼、信息密度高的中文讲清三件事：
- **研究动机**：论文到底要解决什么核心问题？现有方法存在哪些根本痛点或瓶颈？
- **核心改进**：本文提出的关键创新、核心设计或最核心的卖点是什么？
- **关键结果**：最具代表性的量化收益（精度提升、加速比、显存/成本降低、关键 benchmark 表现）。

#### 2. `## 方法`
借助**公式、图表、步骤拆解**把算法或系统过程讲透：
- **可读性标准**：做到**详细、简洁、重点突出**——以**一个大学本科生不翻原文也能看懂核心机制**为准绳。
- **结构拆解**：先给整体流程/架构鸟瞰，再按核心模块或执行步骤逐一拆解；避免大段无结构长文。
- **公式规范**：只保留真正定义核心机制的关键公式；修复 PDF 提取造成的 OCR/符号乱码；**每个公式下方必须解释关键符号的直觉与物理/几何意义**。
- **图文配合**：
  - 优先嵌入论文原生架构图/流程图（使用 `manifest.json` 中的 `rel_path`，例如 `../attachments/paper-<slug>/fig-p3-1-xxxx.png`）。
  - 2–4 张同主题图使用标准 Markdown 表格并排排版（见下方格式契约）。
  - 若论文缺少直观总览图或流程复杂，补充一张简洁的 Mermaid 流程图（`flowchart LR` / `flowchart TD`）辅助理解。

#### 3. `## 实验`
先用简洁段落或小表交代**数据集、基线方法与评测指标**，随后对主实验与关键消融实验严格按以下三个维度展开：
- **假设 / 实验目的**：这组实验想要验证什么核心假设或回答什么研究问题？
- **关键数据**：用简洁的 Markdown 表格或清晰的量化对比列出核心数字（标注最优项与关键差值，不必照搬原文全部冗余行）。
- **核心结论**：数据证明了什么？有哪些反直觉现象或边界条件？

#### 4. `## 讨论`
客观、克制地提炼作者在文中明确指出的反思（如原文未明说则如实注明，不凭空编造）：
- **本文不足 / 局限性 / 适用边界**：方法在什么场景下会退化、有哪些计算/数据/假设前提限制？
- **下一步方向（Future Work）**：作者提出或自然延伸出的后续研究方向与工程改进空间。

---

### Step 4: Enforce AIWiki Markdown Spec (`references/markdown-spec.md`)

1. **Frontmatter（必填字段与固定值）**：
   ```yaml
   ---
   title: <PDF 文档原标题，优先采用 manifest.json 中的 title 或论文首页真实标题>
   zone: sources
   kind: paper
   aliases: [<简称或缩写>, <可选中文译名>]
   tags: [<lowercase-kebab-case-tags>]
   source_url: <原始 arXiv 或网页链接，本地文件无 URL 时可省略>
   pdf_path: ../attachments/paper-<slug>/<archived-filename>.pdf
   skill: aiwiki-import-pdf
   status: active
   updated_at: <YYYY-MM-DD>
   ---
   ```
2. **数学公式（Obsidian + MkDocs 兼容）**：
   - 行内公式紧贴 `$`：`$\mathrm{Attention}(Q,K,V)$`（禁止 `$ QK^T $` 前后留空格）。
   - 行间公式 `$$` 独占起止行，紧贴上下文：
     ```markdown
     核心目标函数定义为：
     $$
     \mathcal{L} = \mathcal{L}_{\text{task}} + \lambda \mathcal{L}_{\text{reg}}
     $$
     其中 $\lambda$ 控制正则项权重。
     ```
3. **图片与多图并排表格**：
   - 单图：`![图 1：系统整体架构](../attachments/paper-<slug>/fig-p3-1-xxxx.png)`
   - 多图并排（2–4 张）：使用标准 Markdown 表格，第一行放图片，第二行 `:---:` 居中对齐，第三行放中文图注：
     ```markdown
     | ![图 1：架构总览](../attachments/paper-<slug>/fig1.png) | ![图 2：吞吐量对比](../attachments/paper-<slug>/fig2.png) |
     | :---: | :---: |
     | 图 1：系统整体架构 | 图 2：不同序列长度下的吞吐量对比 |
     ```
   - **严禁**在图片表格中使用 Obsidian 宽度语法 `![alt|500](...)` 或原始 HTML `<img>` 标签。
4. **站内相对链接**：
   - `sources/` 中引用其他页面必须使用相对路径 Markdown 链接（如 `[FlashAttention](../wiki/topics/flash-attention.md)`），禁止使用绝对路径或 `[[wikilink]]`。

---

### Step 5: Write to Vault & Validate (0 Errors)

1. 将整理好的完整 Markdown 写入临时文件（例如 `<vault_root>/.aiwiki/tmp/paper-<semantic-slug>/note.md`），然后通过 CLI 写入 Vault（确保 `--slug` 为基于论文标题生成的语义化 slug，如 `paper-context-language-models`，绝不使用 `paper-2609-37725` 这类无意义编号）：
   ```bash
   aiwiki write --zone sources --slug paper-<semantic-slug> --file <prepared.md> --json
   ```
2. 执行确定性校验，确认 **0 Error**：
   ```bash
   aiwiki lint --json
   ```
   若存在任何 lint 错误（缺失必填 frontmatter、断链、缺失附件、非法图片表格语法、重复标题/别名），立即修复并重新 `aiwiki write` + `aiwiki lint --json` 直至通过。
3. （可选）检索相关知识库页面，建立知识图谱关联：
   ```bash
   aiwiki search "<论文主题或核心方法>" --scope wiki --json
   ```
   若存在相关 `wiki/topics/` 或 `wiki/entities/` 页面，可在笔记合适位置用相对路径链接 `[主题名](../wiki/topics/<slug>.md)` 串联。
