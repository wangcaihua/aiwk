# AIWiki 使用手册（渐进式披露版）

**AIWiki** 是一个以 **Obsidian 自由目录 Markdown 为唯一数据源** 的本地知识库工具，采用 **三级渐进式披露（L1 全局摘要 / L2 文档骨架与 H3 摘要 / L3 按需章节原文）+ Git 自动触发**，无需常驻守护进程、无需外部向量数据库、无需预设 `wiki/zone` 分区。

---

## 1. 安装与配置

```bash
cd /Users/bytedance/code/mem0
# 核心安装（如需 PDF 解析导入脚本，附加 [pdf]）
pip install -e ".[pdf]"
aiwiki --help

# 软链便携 Skills 到 Agent 技能目录（按需）
ln -sf /Users/bytedance/code/mem0/skills/aiwiki-* ~/.agents/skills/
```

在 `.env` 中配置 OpenAI 兼容模型与向量端点：
```dotenv
BASE_URL=https://...
API_KEY=sk-...
LLM_MODEL=...
EMBED_MODEL=...
EMBED_DIMS=2048
```

设置默认 Vault 路径（设置后所有命令无需传 `-o`；未设置时也会自动向上探测含 `.aiwiki/` 的目录）：
```bash
export AIWIKI_VAULT=~/my_vault
```
> 离线测试模式：`AIWIKI_LLM_PROVIDER=echo`、`AIWIKI_EMBED_PROVIDER=hash`。

开启 Shell 自动补全（纯 Shell 原生实现、零 Python 启动开销、毫秒级响应；支持子命令与 `outline` / `read` / `write` / `index -p` 从 `<vault>/docs/` 开始的路径 Tab 补全，兼容 macOS Bash 3.2+ 与 Zsh）：
```bash
# 持久化安装（自动写入 ~/.bashrc 或 ~/.zshrc）
aiwiki completion install --shell bash   # 或 --shell zsh

# 或仅在当前会话临时加载
eval "$(aiwiki completion bash)"         # zsh: source <(aiwiki completion zsh)
```

---

## 2. 快速上手：三级渐进式披露工作流

```bash
# 1. 初始化 Obsidian Vault（自动配置附件目录、多图 CSS、.gitignore 与 Git Hooks）
aiwiki init -o ~/my_vault

# 2. 写入任意自由路径的 Markdown（默认增量生成 L2/L1 摘要存入 SQLite，不污染 docs/）
aiwiki media put ./arch.png --bucket flash-attn --json
aiwiki write papers/flash-attention.md --file ./note.md --json

# 3. 手改 Obsidian 笔记后：直接 git commit（post-commit 钩子会自动并行增量更新 SQLite 摘要库）
#    或手动运行并行增量索引：
aiwiki index -w 6

# 4. 查看与渐进式披露三步读取：
#    [一级 L1] 查看全局摘要目录或执行向量 + BM25 混合检索
aiwiki catalog
aiwiki search "FlashAttention 分块 softmax 与 HBM 访存" -k 5

#    [二级 L2] 查看目标文档完整标题树 + H3 折叠摘要 + 各节行号与字数预算
aiwiki outline papers/flash-attention.md

#    [三级 L3] 按唯一章节路径或行号区间精读原始 Markdown
aiwiki read papers/flash-attention.md --section "Forward计算 > 内层计算"
aiwiki read papers/flash-attention.md --lines 42-108
```

---

## 3. 核心 CLI 命令一览

| 命令 | 用法示例 | 说明 |
|---|---|---|
| **初始化** | `aiwiki init [-o <vault>] [--no-hooks]` | 初始化 `docs/`、`docs/attachments/`、SQLite 摘要库、Obsidian 多图 CSS 与 Git Hooks |
| **并行索引** | `aiwiki index [-w 6] [--full] [-p <path>] [--dry-run] [--json]` | 按文档并行执行 `L3 → smart L2 → L1` 级联更新，摘要与向量存入 `.aiwiki/index.db` |
| **全局目录 (L1)** | `aiwiki catalog [-p <dir>] [--markdown] [--json]` | 从 SQLite 查看全部文档的 L1 摘要、路径与章节规模（不在 `docs/` 下生成冗余文件） |
| **一级检索 (L1)** | `aiwiki search <query> [-m hybrid\|semantic\|keyword] [-p <dir>] [-k 5] [--json]` | 仅对 SQLite 中的 L1 全文摘要执行向量 + BM25 混合检索，快速定位目标文档路径 |
| **二级大纲 (L2)** | `aiwiki outline <path> [--auto-index] [--json]` | 输出文档完整标题结构，H3 及以下（与超长无 H3 章节）折叠为摘要并标注寻址路径与字数 |
| **三级精读 (L3)** | `aiwiki read <path> [-s "H2 > H3"] [-l START-END] [--json]` | 按层级路径、行号区间或整篇读取原始 `.md` 内容（重名小节自动提示候选路径） |
| **规范写入** | `aiwiki write <path> [-f <file> \| --content "..."] [--patch] [--no-index] [--json]` | 写入/局部更新任意相对路径 Markdown，自动规范化公式并增量刷新摘要 |
| **附件归档** | `aiwiki media put <path-or-url> -b <bucket> [--json]` | 下载或复制图片/PDF 至 `docs/attachments/<bucket>/`（SHA-256 去重） |
| **健康检查** | `aiwiki lint [--fix-links] [--json]` | 检查断链、缺失附件与表格非法图片语法（`--fix-links` 自动修复唯一匹配断链） |
| **Git 钩子** | `aiwiki hooks <install\|uninstall\|status>` | 管理 `post-commit` / `post-merge` / `post-checkout` 零侵入自动索引钩子 |
| **会话启动注入** | `aiwiki hooks install-agent -o <vault> [-t agy-global\|claude-global]`<br>`aiwiki session-start -o <vault> [-f agy\|claude\|plain]` | 在 Agent 新会话启动（`SessionStart`）时动态注入知识库路径、馆藏标签雷达与 L1/L2/L3 命令用法 |
| **Shell 补全** | `aiwiki completion <bash\|zsh\|install> [--shell bash\|zsh]` | 输出或安装 Bash / Zsh 自动补全脚本，支持从 `<vault>/docs/` 起始的 `<path>` 补全 |
| **打开知识库** | `aiwiki vault` | 在 Obsidian 中直接打开 `docs/` 目录 |

---

## 4. SessionStart 自动提醒配置（解决仅靠 Skill 触发率不足）

仅靠 `SKILL.md` 的静态描述时，LLM 不知道你的知识库里具体有哪些主题，遇到专业问题容易直接凭自身记忆作答而不去查库。通过安装 **`SessionStart` 生命周期钩子**，每次开启新会话时会自动从 `.aiwiki/index.db` 毫秒级提取 ~200 tokens 的**馆藏雷达（目录分布 + 高频标签 + 代表标题）+ 绑定绝对路径的 L1/L2/L3 调用命令**注入上下文：

```bash
# Antigravity 本机全局生效（写入 ~/.gemini/config/hooks.json，任意项目目录开新对话都会自动感知知识库）
aiwiki hooks install-agent -o ~/my_vault --target agy-global

# Claude Code 本机全局生效（写入 ~/.claude/settings.json）
aiwiki hooks install-agent -o ~/my_vault --target claude-global

# 若使用不支持 SessionStart Hook 的工具（如 Codex / Cursor），可导出纯文本贴入全局 AGENTS.md：
aiwiki session-start -o ~/my_vault --format plain
```

---

## 5. 便携 Skills 一览（`skills/`）

- `aiwiki-read`：引导 Agent 按 **L1 (`search` / `catalog.md`) → L2 (`outline`) → L3 (`read --section`)** 按需加载知识库；
- `aiwiki-import-pdf`：PDF 论文去噪解析（剥离参考文献/附录、提取配图）与中文四段式深度精读导入；
- `aiwiki-import-feishu`：飞书文档/云空间目录单篇高速转换（白板自动裁边、富表格保留）与多 Agent 并行批量导入（`--no-index` + 汇总 `aiwiki index`）；
- `aiwiki-import-web`：网页技术文章清洗、配图本地化与规范导入；
- `aiwiki-export-feishu`：单篇高保真导出或基于渐进式披露的多篇主题合成导出至飞书文档（回写 `feishu_doc_token` 支持原地更新）。
