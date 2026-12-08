# AIWiki 使用说明

**AIWiki** 是一个以 **Obsidian 为 UI**、**本地 Markdown + Git 为唯一事实源** 的 **Agent-Native 本地 Wiki / 知识库 / 笔记系统**。核心包仅提供极简纯核心原语（CLI + 9 工具薄 MCP + 幂等守护进程）；所有外部导入/导出工作流统一收敛于 `skills/` 目录下的单一便携 Skill 实现。

---

## 1. 安装与环境准备

### 1.1 安装 `aiwiki` 命令

安装后可直接在终端使用 `aiwiki` 和 `aiwiki-mcp` 命令（无需再敲 `python -m aiwiki.cli`）：

```bash
cd /Users/bytedance/code/mem0
# 核心轻量安装；如需运行 PDF Skill，加装可选依赖 [pdf]
pip install -e ".[watch,docs,pdf]"
aiwiki --help

# 安装便携 Import/Export Skills（软链到 ~/.agents/skills/ 或 ~/.claude/skills/）
ln -s /Users/bytedance/code/mem0/skills/aiwiki-* ~/.agents/skills/
```

### 1.2 配置 `.env` 与默认 Vault

1. 项目根目录 `.env` 配置 OpenAI 兼容对话与嵌入模型：`BASE_URL`、`API_KEY`、`LLM_MODEL`、`EMBED_MODEL`、`EMBED_DIMS`。
2. 设置默认 Vault 路径（设置后**所有命令均不必每次传 `-o`**，需要切换时仍可用 `-o <path>` 覆盖；若未设置环境变量，也会自动向上探测包含 `.aiwiki/` 的目录）：

```bash
export AIWIKI_VAULT=~/my_vault
```

> 离线开发/测试开关（可选）：`AIWIKI_EMBED_PROVIDER=hash`、`AIWIKI_LLM_PROVIDER=echo`、`AIWIKI_QDRANT_PATH`。

---

## 2. 快速开始

```bash
# 1. 初始化 Vault（目录、Obsidian 四色图谱、多图等高 CSS、Git）并自动拉起后台守护进程
aiwiki init

# 2. 写入文档与归档附件（PDF / 飞书 / 网页 / Mem0 导入由 skills/ 中对应便携 Skill 编排调用以下原语）
aiwiki media put ./diagram.png --bucket flash-attn --json
aiwiki write --zone notes --slug flash-attn-note --file ./note.md --json

# 3. 搜索与读取（支持 CLI --json 与 MCP，只读检索不阻塞于后台写任务）
aiwiki search "FlashAttention 如何减少 HBM 访存" -m hybrid --scope all --json
aiwiki read wiki/topics/attention.md --section "分块 softmax" --json
aiwiki links wiki/topics/attention.md --hops 1 --json

# 4. 知识沉淀、健康体检与视频分镜渲染
aiwiki sync --explain
aiwiki fuse --explain
aiwiki weave
aiwiki lint --fix-links
aiwiki video lint docs/exports/video/demo.md --json

# 5. Obsidian 本地阅读（四色 Graph View）或 MkDocs 静态站预览
aiwiki vault
aiwiki serve
```

---

## 3. 对外接口一览

### 3.1 核心 CLI 命令一览

| 命令 | 常用写法 | 说明 |
|---|---|---|
| **初始化与浏览** | `aiwiki init [-o <vault>] [--no-daemon]`<br>`aiwiki vault` / `aiwiki serve` | 初始化统一 Vault（自动拉起 `aiwiki-daemon`）、在 Obsidian 打开或启动 MkDocs 预览 |
| **搜索与读取** | `aiwiki search <query> [-m hybrid\|semantic\|keyword] [--scope wiki\|notes\|sources\|all] [-k 5] [--json]`<br>`aiwiki read <path> [--section <h2-title>] [--json]`<br>`aiwiki links <path> [--hops 1] [--direction both\|out\|in] [--json]` | 混合 RAG 检索（`all` 模式 `wiki/` 默认 `1.15x` 加权）、按章节精读与 1-hop 邻域展开 |
| **写入与归档原语** | `aiwiki write -z <zone> -s <slug> [-f <file> \| --content "..."] [--patch] [--json]`<br>`aiwiki media put <path-or-url> -b <bucket> [--json]` | 规范化写入/Patch Markdown、SHA-256 去重归档附件（供所有便携 Skills 统一调用） |
| **一致性与沉淀** | `aiwiki sync [--full] [--dry-run] [--explain] [--json]`<br>`aiwiki fuse [--dry-run] [--explain] [--json]`<br>`aiwiki weave [--no-extract] [--no-autolink] [--dry-run] [--json]`<br>`aiwiki lint [--fix-links] [--semantic] [--json]` | 快轨四级同步、慢轨专题融合、五阶段词条织网与健康审计 |
| **视频分镜渲染** | `aiwiki video <lint\|compile\|preview\|render> <script.md>` | 视频分镜脚本确定性校验、Remotion 资源包编译、Studio 预览与 MP4 渲染 |
| **守护进程运维** | `aiwiki daemon <status\|start\|stop\|restart\|logs>` | 查看/管理后台幂等守护进程（PID、Watchdog 状态、`pending_impacts`、日志） |

### 3.2 便携 Import / Export Skills（`skills/` 单一实现）

全部导入/导出工作流收敛在仓库 `skills/` 目录下，通过软链接共享 `skills/markdown-spec.md`：

- **导入**：`aiwiki-import-pdf`（内置 `scripts/parse_pdf.py`，需 `pip install -e ".[pdf]"`）、`aiwiki-import-feishu`、`aiwiki-import-web`、`aiwiki-import-mem0`
- **导出**：`aiwiki-export-feishu`、`aiwiki-export-video`

安装方式：`ln -s <repo>/skills/aiwiki-* ~/.agents/skills/`（或 `~/.claude/skills/`）。

---

## 4. MCP Server 接入

安装后直接运行 `aiwiki-mcp`（stdio 协议，默认读取 `AIWIKI_VAULT` / `AIWIKI_VAULT_ROOT`）：

```bash
AIWIKI_VAULT=~/my_vault aiwiki-mcp
```

暴露 9 个纯核心薄封装工具（全部经 `ensure_daemon()` 转发至本地 `aiwiki-daemon`，外部源导入导出彻底收敛至 `skills/` 便携 Skill）：
`wiki_search`、`wiki_read`、`wiki_links`、`wiki_write`、`wiki_media_put`、`wiki_sync`、`wiki_fuse`、`wiki_weave`、`wiki_lint`。

---

## 5. 测试与开发验证

```bash
# 核心单元与集成测试（全部离线零网络）
/Users/bytedance/miniconda3/bin/python -m pytest tests/ --ignore=tests/e2e --ignore=tests/test_video_export.py --ignore=tests/test_cli_video_export.py --cov=aiwiki --cov-report=term-missing

# 端到端测试（真实 CLI + 自动拉起 Daemon + 真实 Qdrant/SQLite，零网络）
/Users/bytedance/miniconda3/bin/python -m pytest tests/e2e -m e2e -v
```
