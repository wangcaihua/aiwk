# AIWiki

**AIWiki** 是一个以 **Obsidian Markdown 为唯一事实源** 的极简 Agent-Native 本地知识库。通过 **三级渐进式披露（Progressive Disclosure）**，让大语言模型自己决定按需加载哪一层信息，彻底告别沉重的切片式 Chunk RAG、复杂一致性状态机、Qdrant 文件锁与常驻守护进程。

## 核心设计：三级渐进式披露

1. **一级（L1 · 文档级摘要，存 SQLite 零 Obsidian 污染）**：
   - 所有 L1 全文摘要、原文相对路径、章节概览与混合检索索引统一保存在 `.aiwiki/index.db` 中，**不在 Obsidian `docs/` 目录下生成任何衍生 `.md` 文件**；
   - 提供 `aiwiki catalog`（随时在终端或以 `--markdown` / `--json` 查看全局摘要目录）与 `aiwiki search`（仅针对 L1 全文摘要做单文件 SQLite 向量余弦 + `jieba` BM25 混合检索）。
2. **二级（L2 · 文档骨架 + H3 折叠摘要）**：
   - `aiwiki outline <path>` 保留文档完整标题层级（跳过代码块内伪标题），将 **`H3` 及以下内容**（以及无 `H3` 的超长 `H2` 直属正文）折叠为缓存摘要，短小节直接内联原文；
   - 每个标题旁自动标注**唯一寻址路径、起止行号与原文字数**（如 `[section: "Forward计算 > 内层计算" | L66-L164 | 1630 chars]`），方便 LLM 预估上下文预算。
3. **三级（L3 · 按需章节原文）**：
   - `aiwiki read <path> --section "Forward计算 > 内层计算"` 或 `--lines 66-164` 直接从原始 Markdown 文件按需读取原文。

## 并行级联摘要（`L3 → L2 → L1`）与 Git 自动触发

- **单文档独立并行级联**：每篇 `.md` 文档独立运行 `L3 变更 → smart 防抖判断是否更新 L2 → 一旦 L2（或大纲/短节）更新则无条件级联更新 L1`，多篇文档变更时通过线程池并行处理，最后一次性写入 SQLite。
- **Git 零侵入联动**：`aiwiki init` 自动安装 `post-commit` / `post-merge` / `post-checkout` 钩子，在 Commit 或 Pull 后自动刷新本地 `.aiwiki/index.db`，绝不污染 Git 提交记录或 Obsidian 目录。

## 文档导航

- 架构与防抖算法设计：[DESIGN.md](docs/DESIGN.md)
- 安装、CLI 命令与 Skills 使用手册：[AIWIKI_GUIDE.md](docs/AIWIKI_GUIDE.md)
- Markdown 格式规范：[skills/markdown-spec.md](skills/markdown-spec.md)
