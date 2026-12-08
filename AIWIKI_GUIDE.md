# AIWiki 使用说明

**AIWiki** 是一个以 **Obsidian 为 UI**、**本地 Markdown + Git 为唯一事实源** 的 **Agent-Native 本地 Wiki / 知识库 / 笔记系统**，对外接口高度收敛为 **4 大主入口（`init` / `import` / `export` / `search|read|links`）+ 运维接口 + 薄封装 MCP**。

---

## 1. 安装与环境准备

### 1.1 安装 `aiwiki` 命令

安装后可直接在终端使用 `aiwiki` 和 `aiwiki-mcp` 命令（无需再敲 `python -m aiwiki.cli`）：

```bash
cd /Users/bytedance/code/mem0
/Users/bytedance/miniconda3/bin/pip install -e . --no-deps
aiwiki --help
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

# 2. 统一导入（pdf/md 内置确定性管线；web/feishu/mem0 与 --show-ref 输出便携规范给任意 Agent）
aiwiki import -t pdf https://arxiv.org/pdf/2205.14135.pdf --bucket flash-attn --json
aiwiki import -t md ./note.md --zone notes --json
aiwiki import -t feishu --show-ref      # 任意 Agent 读取便携规范即可按标准写入
aiwiki import -t mem0 --show-ref        # mem0 同样作为纯便携 Skill/Reference 入口

# 3. 搜索与读取（支持 CLI --json 与 MCP，只读检索不阻塞于后台写任务）
aiwiki search "FlashAttention 如何减少 HBM 访存" -m hybrid --scope all --json
aiwiki read wiki/topics/attention.md --section "分块 softmax" --json
aiwiki links wiki/topics/attention.md --hops 1 --json

# 4. 导出（飞书导出作为便携规范入口供任意 Agent 执行；另支持 export video 分镜校验与渲染）
aiwiki export feishu --show-ref
aiwiki export ref feishu

# 5. Obsidian 本地阅读（四色 Graph View）或 MkDocs 静态站预览
aiwiki vault
aiwiki serve
```

---

## 3. 对外接口一览

### 3.1 四大主入口（面向用户与任意 Agent）

| 入口 | 常用写法 | 说明 |
|---|---|---|
| **初始化** | `aiwiki init [-o <vault>] [--no-daemon]` | 初始化统一 Vault 并**默认自动启动后台 `aiwiki-daemon`** |
| **导入** | `aiwiki import -t <pdf\|md\|web\|feishu\|mem0> [source] [--zone] [--slug] [--bucket] [--show-ref] [--json]` | 统一导入入口（Agent 无关）：`pdf`/`md` 内置确定性管线；`web`/`feishu`/`mem0` 及 `--show-ref` 输出便携 Skill/Reference 规范供任意 Agent 配合 `aiwiki write` 执行 |
| **导出** | `aiwiki export feishu [--show-ref] [--json]`<br>`aiwiki export ref <feishu\|video>`<br>`aiwiki export video <lint\|compile\|preview\|render>` | 导出到外部平台：`export feishu` 与 `export ref` 返回/打印便携导出规范（与 Daemon 彻底解耦）；`export video` 提供确定性分镜校验与编译渲染 |
| **搜索与读取** | `aiwiki search <query> [-m hybrid\|semantic\|keyword] [--scope wiki\|notes\|sources\|all] [-k 5] [--json]`<br>`aiwiki read <path> [--section <h2-title>] [--json]`<br>`aiwiki links <path> [--hops 1] [--direction both\|out\|in] [--json]` | 混合 RAG 检索（`all` 模式 `wiki/` 默认 `1.15x` 加权）、按章节精读与 1-hop 邻域展开 |

### 3.2 运维与内部数据构建接口

| 命令 | 说明 |
|---|---|
| `aiwiki daemon <status\|start\|stop\|restart\|logs>` | 查看/管理后台幂等守护进程（PID、Watchdog 状态、`pending_impacts`、日志） |
| `aiwiki sync [--full] [--dry-run] [--explain] [--json]` | 手动触发快轨四级过滤同步（`--dry-run --explain` 诊断每个 Chunk 命中的闸门） |
| `aiwiki fuse [--dry-run] [--explain] [--json]` | 手动触发慢轨专题页融合、新主题建页、`wiki/` 断链修复与隔离式 `git commit` |
| `aiwiki weave [--no-extract] [--no-autolink] [--dry-run] [--json]` | 手动触发细粒度词条抽取去重与 0 LLM 确定性自动织网 |
| `aiwiki lint [--fix-links] [--semantic] [--json]` | 一致性健康审计（断链、孤岛、缺附件、规范校验；`--semantic` 追加陈旧页与矛盾检测） |
| `aiwiki write` / `aiwiki media put` / `aiwiki parse-pdf` | 供外部 Agent/Skill 编排调用的底层确定性原子原语 |
| `aiwiki vault` / `aiwiki serve` | 在 Obsidian 打开 Vault 或启动 MkDocs Material 预览 |

---

## 4. MCP Server 接入

安装后直接运行 `aiwiki-mcp`（stdio 协议，默认读取 `AIWIKI_VAULT` / `AIWIKI_VAULT_ROOT`）：

```bash
AIWIKI_VAULT=~/my_vault aiwiki-mcp
```

暴露 10 个纯核心薄封装工具（全部经 `ensure_daemon()` 转发至本地 `aiwiki-daemon`，外部源导入导出彻底解耦至便携 Skill/Reference）：
`wiki_search`、`wiki_read`、`wiki_links`、`wiki_write`、`wiki_media_put`、`wiki_parse_pdf`、`wiki_sync`、`wiki_fuse`、`wiki_weave`、`wiki_lint`。

---

## 5. 测试与开发验证

```bash
# 核心单元与集成测试（全部离线零网络）
/Users/bytedance/miniconda3/bin/python -m pytest tests/ --ignore=tests/e2e --ignore=tests/test_video_export.py --ignore=tests/test_cli_video_export.py --cov=aiwiki --cov-report=term-missing

# 端到端测试（真实 CLI + 自动拉起 Daemon + 真实 Qdrant/SQLite，零网络）
/Users/bytedance/miniconda3/bin/python -m pytest tests/e2e -m e2e -v
```
