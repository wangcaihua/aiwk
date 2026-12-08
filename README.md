# AIWiki

**以 Obsidian 为 UI、本地 Markdown + Git 为唯一事实源（Single Source of Truth）的 Agent-Native 本地知识库与混合 RAG 引擎。**

AIWiki 将你的个人手写笔记、外部导入文献（PDF / 飞书 / 网页 / 记忆库）与 AI 持续提炼的专题综述、细粒度词条统一沉淀在同一个本地 Obsidian Vault 中。所有向量索引、知识图谱与静态站点均为可随时重建的纯衍生数据；无论是人类在 Obsidian 中可视化漫游，还是任意 AI Agent 通过 CLI 或 MCP 检索与写回，都共享同一份干净、规范、受版本保护的 Markdown 事实源。

---

## 目录

- [核心特性](#核心特性)
- [环境要求与安装指南](#环境要求与安装指南)
- [配置说明（`.env` 与默认 Vault）](#配置说明env-与默认-vault)
- [5 分钟快速上手（完整闭环）](#5-分钟快速上手完整闭环)
- [接入 AI Agent（MCP Server 与便携 Skills）](#接入-ai-agentmcp-server-与便携-skills)
- [常用命令速查表](#常用命令速查表)
- [后台守护进程运维与常见问题排查](#后台守护进程运维与常见问题排查)
- [进阶文档与测试](#进阶文档与测试)

---

## 核心特性

```mermaid
flowchart LR
    subgraph Input["外部输入与人类创作"]
        H["Obsidian 手写笔记<br/>(docs/notes/ · AI 只读)"]
        S["PDF / 飞书 / 网页 / Mem0 / 导出<br/>(便携 skills/ 单一实现)"]
    end

    subgraph Vault["唯一事实源: Obsidian Vault (Markdown + Git)"]
        RAW["notes/ · sources/ · attachments/"]
        WIKI["wiki/topics/ (专题页)<br/>wiki/entities/ (词条网)"]
    end

    subgraph Daemon["单一幂等守护进程 (aiwiki-daemon)"]
        E1["智能四级 Diff 增量同步<br/>断链自愈 · 人机手改保护"]
        E2["慢轨专题融合 (fuse)<br/>五阶段词条织网 (weave)"]
        E3["本地 Qdrant 稠密 + jieba BM25<br/>混合检索 · 章节精读 · 图谱邻域"]
    end

    subgraph Consumers["阅读与 Agent 消费"]
        UI["Obsidian 四色图谱 / MkDocs"]
        AG["任意 AI Agent<br/>(aiwiki CLI / aiwiki-mcp)"]
    end

    H --> RAW
    S --> RAW
    RAW --> E1
    WIKI --> E1
    E1 -- "T2/T3 实质变更" --> E2
    E2 -- "隔离 Git Commit" --> WIKI
    E1 --> E3
    E3 <--> AG
    WIKI -.-> UI
```

1. **Markdown 单一事实源，衍生数据 100% 无损重建**
   所有笔记、原始资料、专题综述与词条全部以纯文本 Markdown 落在 `docs/` 目录下。SQLite 状态与有向图谱库（`.aiwiki/state.db`）、本地 Qdrant 向量与稀疏索引（`.aiwiki/qdrant/`）均为纯衍生数据，任意时刻删除均可从 Markdown 一键无损重建，彻底告别黑盒数据库锁定。
2. **智能四级 Diff 增量同步 + 人机手改保护**
   围绕 Markdown 的增、改、删、重命名（CRUD），内置 `T0 / M0 / T1 / T2 / T3` 四级变更过滤漏斗，精准识别排版微调、Frontmatter/链接变更、同义改写与实质事实新增，避免无效重嵌入：
   - **`docs/notes/` 绝对只读**：人类手写笔记区仅参与索引与知识抽取，AI 永不覆盖或改写；
   - **`docs/wiki/` 手改保护**：AI 更新专题或词条页前自动比对 `last_ai_sha256`，检测到人工编辑时先对该文件单独创建 pre-AI Git 快照，再执行局部保留合并，绝不触碰未提交的笔记草稿；
   - **图谱断链双向自愈**：重命名零嵌入迁移路径，新建文档或新增 `aliases` 自动反向治愈历史断链。
3. **慢轨专题融合 + 工业级五阶段词条自动织网**
   - **专题融合（`fuse`）**：后台聚合实质变更，自动增量更新相关 `wiki/topics/` 专题页或创建新专题，并在推翻旧结论时自动维护页尾 `## 演进记录`；
   - **词条织网（`weave`）**：采用「H2 证据引文反幻觉抽取 → 收录门控与候选观察池（`entity_candidates`）→ 别名+向量双阶段实体消歧 → Aho-Corasick `O(L)` 线性时间上下文感知织网（**0 LLM 成本** + 多义词消歧 + Link Budget 密度控制）」，构建高信噪比的 `wiki/entities/` 知识网络。
4. **本地 Qdrant 稠密语义 + `jieba` 中文增强 BM25 混合检索**
   内置中英混合分词器（解决中文整句坍缩导致的关键词漏召回，同时完整保留 `FP8`、`FlashAttention-2` 等代码/术语 token），结合稠密向量与 BM25 双路并集准入、自适应 Sigmoid 归一化与 RRF 融合排序（`all` 分区下 `wiki/` 沉淀页默认享 `1.15x` 权威加权）。只读检索与后台写任务锁分离，全程毫秒级非阻塞响应。
5. **Import / Export 全部收敛于 `skills/` 单一实现，核心零耦合**
   核心 `aiwiki` 包仅保留纯数据原语与知识引擎（CLI + 9 工具薄 MCP），不耦合任何外部源解析或平台导出逻辑；所有导入/导出工作流（`aiwiki-import-pdf`、`aiwiki-import-feishu`、`aiwiki-import-web`、`aiwiki-import-mem0`、`aiwiki-export-feishu`、`aiwiki-export-video`）全部作为便携 Agent Skill 收敛在 `skills/` 目录中，统一通过软链接共享 [`skills/markdown-spec.md`](skills/markdown-spec.md) 契约，并调用核心原语（`write` / `media put` / `lint` / `video`）入库或渲染。

---

## 环境要求与安装指南

### 1. 环境要求

- **Python**：`>= 3.11`
- **Git**：建议安装（用于 Vault 局部快照、重命名识别与人工修改回滚保护）
- **可选阅读工具**：
  - [Obsidian](https://obsidian.md/)（推荐，直接打开 `<vault>/docs` 即可获得预置四色关系图谱与多图等高排版）
  - `mkdocs` + `mkdocs-material`（可选，用于浏览器本地静态站点预览）

### 2. 安装 AIWiki

克隆或进入仓库根目录后，推荐使用可编辑模式安装（安装后终端直接可用 `aiwiki` 与 `aiwiki-mcp` 两个命令）：

```bash
# 方式 A：轻量核心安装（包含核心 CLI、守护进程、本地 Qdrant+BM25 与 MCP Server）
pip install -e .

# 方式 B：推荐完整安装（额外包含 watchdog 实时监听、MkDocs 预览以及 PDF Skill 解析依赖 pymupdf/pymupdf4llm）
pip install -e ".[watch,docs,pdf]"

# 方式 C：开发者全量安装（额外包含 pytest / pytest-cov 测试套件）
pip install -e ".[watch,docs,pdf,dev]"
```

如果你使用 [`uv`](https://github.com/astral-sh/uv)，同样可以一键安装：

```bash
uv pip install -e ".[watch,docs,pdf]"
```

> **提示**：
> - 未安装可选依赖 `watchdog` 时，`aiwiki-daemon` 会自动平滑降级为轻量文件快照轮询（`polling`），不影响任何核心功能；
> - `pymupdf` / `pymupdf4llm` 已移至可选依赖 `pdf`（仅在使用 `skills/aiwiki-import-pdf` 解析论文 PDF 时需要），保持核心 `aiwiki` 包极简轻量。

### 3. 验证安装

```bash
# 查看 CLI 帮助与全部子命令
aiwiki --help

# 验证 MCP Server 入口已就绪（aiwiki-mcp 为 stdio 协议服务，传入 EOF 会干净退出）
which aiwiki-mcp
aiwiki-mcp < /dev/null
```

---

## 配置说明（`.env` 与默认 Vault）

### 1. 模型与环境变量配置（`.env`）

AIWiki 会优先加载**当前工作目录**下的 `.env`，其次回退加载**代码仓根目录**下的 `.env`。在仓库根目录创建 `.env`：

```dotenv
# ================= 模型端点与密钥 =================
# OpenAI 兼容端点（如火山方舟 Ark API v3）
BASE_URL=https://ark.cn-beijing.volces.com/api/v3
API_KEY=your_api_key_here

# 对话模型（用于 fuse 专题融合、weave 词条抽取、lint --semantic 语义审计）
LLM_MODEL=ep-xxxxxxxxxxxxxxxx

# 嵌入模型与向量维度（默认使用多模态文本嵌入接口，默认维度 2048）
EMBED_MODEL=ep-yyyyyyyyyyyyyyyy
EMBED_DIMS=2048
```

#### 纯离线 / 零 API Key 测试模式

如果你希望在**无网络或尚未配置 API Key** 的环境下立即体验完整闭环（包括建库、导入、BM25+哈希混合检索、确定性织网、MCP 调用），只需设置以下两个环境变量：

```bash
export AIWIKI_EMBED_PROVIDER=hash   # 使用本地确定性中英特征哈希向量替代远程 Embedding
export AIWIKI_LLM_PROVIDER=echo     # 使用本地结构化回显替代远程 LLM
```

> 仅设置 `AIWIKI_EMBED_PROVIDER=hash` 或仅使用 `aiwiki search -m keyword`、`aiwiki weave --no-extract`、`aiwiki lint` 等确定性命令时，全程无需消耗任何大模型 Token。

### 2. 默认 Vault 路径解析规则

配置一次 `AIWIKI_VAULT` 环境变量后，**所有命令均无需重复传入 `-o`**（可将其加入 `~/.zshrc` 或 `~/.bashrc`）：

```bash
export AIWIKI_VAULT=~/my_vault
```

AIWiki（含 `aiwiki` CLI 与 `aiwiki-mcp`）按以下优先级解析目标知识库根目录：

1. **命令行显式参数**：`-o <path>` / `--output <path>`（或 MCP 工具调用时的 `vault_root` 参数）
2. **环境变量**：`$AIWIKI_VAULT`（兼容别名 `$AIWIKI_VAULT_ROOT`）
3. **目录向上自动探测**：从当前终端所在目录逐级向上查找包含 `.aiwiki/` 的父目录（在 Vault 任意子目录内敲命令自动生效）
4. **默认兜底路径**：当前目录下的 `./wiki_out`

### 3. Vault 运行参数（`<vault>/.aiwiki/config.yaml`）

`aiwiki init` 会在 `<vault>/.aiwiki/config.yaml` 生成守护进程调度配置，可按需调整（修改后执行 `aiwiki daemon restart` 生效）：

```yaml
# AIWiki Vault 运行配置
fast_debounce_seconds: 20.0   # 文件保存后的快轨增量同步防抖窗口（秒，默认 20s）
slow_interval_seconds: 900.0  # 后台自动执行慢轨专题融合 (fuse) 的周期（秒，默认 900s = 15 分钟；设为 0 可关闭定时慢轨）
```

---

## 5 分钟快速上手（完整闭环）

下面通过 5 个步骤走完「初始化 → 写笔记与导入资料 → 混合检索与精读 → 知识融合织网 → 可视化浏览」的完整工作流。

### Step 1：初始化统一 Vault

```bash
export AIWIKI_VAULT=~/my_vault
aiwiki init
```

`aiwiki init` 会幂等完成三件事：
1. 创建标准目录结构、`.gitignore`（自动忽略 `.aiwiki/state.db*`、`.aiwiki/qdrant/` 等衍生文件）与 Git 仓库；
2. 预置 Obsidian 四色关系图谱配置（`docs/.obsidian/graph.json`）与多图等高排版样式（`image-layout.css`）；
3. 自动在后台拉起单实例幂等守护进程 `aiwiki-daemon`（独占管理 SQLite WAL 与本地 Qdrant 文件锁）。

生成的目录结构与四大分区职责如下：

```text
~/my_vault/
├── .aiwiki/                     # 纯衍生数据与守护进程运行态（Git 自动忽略，可随时重建）
│   ├── config.yaml              # 防抖窗口与慢轨周期配置
│   ├── state.db                 # SQLite 状态库（文档哈希、H2 Chunks、有向图谱边、词条观察池）
│   ├── qdrant/                  # 本地 Qdrant 向量与 jieba BM25 稀疏索引
│   └── daemon.sock / daemon.pid / daemon.log
└── docs/                        # Obsidian Vault 根目录（唯一事实源）
    ├── .obsidian/               # 预置四色图谱分组与自动启用的 image-layout CSS snippet
    ├── index.md                 # 知识库总览导航页
    ├── notes/                   # 【绿色】人工手写笔记区（AI 严格只读，自由使用 [[wikilink]]）
    ├── sources/                 # 【橙色】外部导入资料区（PDF 论文、飞书文档、网页归档等）
    ├── wiki/                    # AI 协助提炼的知识网络（受 last_ai_sha256 人机手改保护）
    │   ├── topics/              # 【蓝色】宏观专题综述页
    │   └── entities/            # 【紫色】细粒度概念/方法/模型/项目词条页
    └── attachments/<bucket>/    # 本地化归档的图片与原始 PDF（SHA-256 去重，永不失效）
```

### Step 2：写手写笔记 & 导入外部资料

#### 1) 在 `docs/notes/` 中自由写笔记
你可以直接用 Obsidian 或任意编辑器在 `~/my_vault/docs/notes/` 下新建 Markdown 笔记（支持 Obsidian 原生 `[[wikilink]]` 双链语法）：

```bash
cat << 'EOF' > ~/my_vault/docs/notes/kv-cache-thoughts.md
---
title: KV Cache 显存瓶颈随记
zone: notes
kind: note
tags: [llm-infra, attention]
status: active
updated_at: 2026-12-08
---

# KV Cache 显存瓶颈随记

## 推理显存占用观察

长上下文推理时，[[FlashAttention]] 解决了计算期间 $O(N^2)$ 中间激活显存，但解码阶段的 KV Cache 仍随序列长度线性增长，需要结合 [[GQA]] 或 [[MLA]] 进一步压缩。
EOF
```

#### 2) 使用核心原语写入或通过便携 Skills 导入外部资料
你可以直接用 `aiwiki write` / `aiwiki media put` 写入 Markdown 与归档附件；对于 PDF 论文、飞书文档、网页或 Mem0 记忆库，推荐安装 `skills/` 中的便携 Skill 由任意 Agent 编排入库：

```bash
# 直接写入本地 Markdown 文档（自动规范化公式、补全 Frontmatter 并触发快轨同步）
aiwiki write --zone sources --slug flash-attn-notes --file ./my-draft.md --json

# 归档本地图片或附件（SHA-256 去重）
aiwiki media put ./arch-diagram.png --bucket flash-attn --json

# 安装全部便携 Import/Export Skills（软链到 ~/.agents/skills/ 或 ~/.claude/skills/）
ln -s "$(pwd)"/skills/aiwiki-* ~/.agents/skills/
```

### Step 3：混合检索、H2 章节精读与图谱邻域展开

守护进程监听到文件变更后会自动增量更新索引（也可随时执行 `aiwiki sync` 立即同步）：

```bash
# 1. 混合检索（支持 -m hybrid|semantic|keyword，--scope all|wiki|notes|sources，--explain 查看语义/BM25 分项得分）
aiwiki search "FlashAttention 如何减少 HBM 显存访问" -m hybrid --scope all --explain

# 2. 按 H2 章节精准读取（避免整篇长文档塞满上下文，Agent 调用推荐加 --json）
aiwiki read notes/kv-cache-thoughts.md --section "推理显存占用观察"

# 3. 查询知识图谱 1-hop / 多跳邻接节点（支持 --direction both|out|in）
aiwiki links notes/kv-cache-thoughts.md --hops 1 --direction both
```

### Step 4：知识沉淀（同步、专题融合、词条织网）与健康检查

除了等待后台守护进程按周期自动运行，你也可以随时手动触发完整的知识沉淀与体检流水线：

```bash
# 1. 快轨增量同步（加 --dry-run --explain 可预览每个 H2 切片命中的变更级别 T0~T3）
aiwiki sync --explain

# 2. 慢轨专题融合（消费实质变更队列 pending_impacts，自动新建/更新 wiki/topics/ 专题页并隔离式 git commit）
aiwiki fuse --explain

# 3. 细粒度词条抽取与自动织网（构建 wiki/entities/ 并以 0 LLM 成本为 wiki/ 正文自动补齐相对链接）
#    若只想对现有词条做纯本地 0 LLM 自动加链，可加 --no-extract
aiwiki weave

# 4. 知识库健康检查（校验 Frontmatter、断链、孤岛页、缺失附件、图片表格规范；--fix-links 自动修复可唯一解析的失效链接）
aiwiki lint --fix-links
```

### Step 5：在 Obsidian 或浏览器中浏览四色知识图谱

```bash
# 一键将 <vault>/docs 作为 Obsidian Vault 唤起打开
aiwiki vault
```

在 Obsidian 中按下 `Cmd + G`（macOS）或 `Ctrl + G`（Windows/Linux）打开 **Graph View（关系图谱）**，即可看到预置好的四色知识网络：**紫色词条节点**将**蓝色专题页**、**绿色个人笔记**与**橙色外部文献**紧密编织在一起。

若已安装 `docs` 可选依赖且生成了 `mkdocs.yml`，也可启动本地静态网页预览：

```bash
aiwiki serve
```

---

## 接入 AI Agent（MCP Server 与便携 Skills）

AIWiki 原生面向 AI Agent 设计：核心读写检索通过**薄封装 MCP Server（`aiwiki-mcp`）**暴露 9 个纯核心工具；所有外部平台导入与导出工作流（PDF、飞书、网页、Mem0、视频）全部收敛在 **`skills/` 目录下的单一实现便携 Skill** 中，绝不把外部源解析逻辑或第三方 SDK 凭证耦合进核心包与后台守护进程。

### 1. 配置 MCP Server（`aiwiki-mcp`）

将以下 JSON 加入 **Claude Desktop**（`claude_desktop_config.json`）、**Cursor**（`.cursor/mcp.json`）或 **Antigravity** 的 `mcpServers` 配置中：

```json
{
  "mcpServers": {
    "aiwiki": {
      "command": "aiwiki-mcp",
      "env": {
        "AIWIKI_VAULT": "/absolute/path/to/my_vault"
      }
    }
  }
}
```

> **提示**：
> - 如果 `aiwiki` 安装在 Conda 或虚拟环境中（尚未加入全局 GUI PATH），请将 `"command"` 写为虚拟环境中的绝对路径（例如 `"/Users/yourname/miniconda3/bin/aiwiki-mcp"`，可通过 `which aiwiki-mcp` 查看）。
> - 在 **Claude Code** 中也可通过一行命令注册：
>   ```bash
>   claude mcp add aiwiki -e AIWIKI_VAULT=/absolute/path/to/my_vault -- $(which aiwiki-mcp)
>   ```

#### 9 个核心 MCP 工具清单

所有 MCP 工具均自动通过 `ensure_daemon()` 幂等唤醒并转发至本地 `aiwiki-daemon`，支持与终端 CLI 及 Obsidian 编辑器安全并发：

| MCP 工具名 | 核心参数 | 用途说明 |
|---|---|---|
| `wiki_search` | `query`, `mode="hybrid"`, `scope="all"`, `top_k=5`, `threshold=0.35`, `explain=False` | 执行混合 / 纯语义 / 纯关键词（BM25）检索 |
| `wiki_read` | `path`, `section=None` | 读取指定文档全文或单个 `## H2` 章节正文与 Frontmatter |
| `wiki_links` | `path`, `hops=1`, `direction="both"` | 查询文档在知识图谱中的 1~3 跳入链/出链邻居节点 |
| `wiki_write` | `zone`, `slug`, `content`, `frontmatter=None`, `patch=False` | 按统一规范写入或局部 Patch 更新文档，自动规范化公式并触发快轨同步 |
| `wiki_media_put` | `src_path_or_url`, `bucket` | 下载或归档本地图片/PDF 至 `docs/attachments/<bucket>/`（按 SHA-256 去重） |
| `wiki_lint` | `fix_links=False`, `semantic=False` | 运行一致性健康审计（断链、缺附件、Schema 校验；可选跨页矛盾语义检查） |
| `wiki_sync` | `full=False`, `dry_run=False`, `explain=False` | 手动触发快轨增量或全量索引同步 |
| `wiki_fuse` | `dry_run=False`, `explain=False` | 手动触发慢轨专题页融合与 `wiki/` 断链修复 |
| `wiki_weave` | `source_paths=None`, `extract=True`, `autolink=True`, `dry_run=False` | 触发细粒度词条抽取消歧与确定性自动织网 |

### 2. 安装与使用便携 Import / Export Skills（`skills/` 单一实现）

所有外部导入与导出能力严格只有**一份实现**，统一存放在仓库 [`skills/`](skills/) 目录中，各 Skill 通过软链接共享唯一的 [`skills/markdown-spec.md`](skills/markdown-spec.md)：

| Skill 目录 | 方向 | 说明 |
|---|---|---|
| `skills/aiwiki-import-pdf` | 导入 | 深度精读学术/技术 PDF（内置 `scripts/parse_pdf.py` 确定性剥离参考文献/附录、归档 PDF 与插图；需安装 `.[pdf]`） |
| `skills/aiwiki-import-feishu` | 导入 | 飞书云文档导入（本地化图片与多图分栏表格还原，遵循统一 Markdown 契约） |
| `skills/aiwiki-import-web` | 导入 | 网页文章抓取、去噪、图片本地化与规范化落盘 |
| `skills/aiwiki-import-mem0` | 导入 | Mem0 记忆库同步导入至 `docs/sources/` |
| `skills/aiwiki-export-feishu` | 导出 | 单页或按主题综合导出至飞书文档，支持 `feishu_doc_token` 原位无损更新（0 向量重嵌入） |
| `skills/aiwiki-export-video` | 导出 | 将知识库专题编排为分镜脚本并调用 `aiwiki video <lint\|compile\|preview\|render>` 渲染 1080p MP4 |

#### 一键安装 Skills 到 Agent 环境

```bash
# 安装到 Antigravity / Codex / 通用 Agent 目录
mkdir -p ~/.agents/skills
ln -s /path/to/mem0/skills/aiwiki-* ~/.agents/skills/

# 或安装到 Claude Code 目录
mkdir -p ~/.claude/skills
ln -s /path/to/mem0/skills/aiwiki-* ~/.claude/skills/
```

安装完成后，任意 Agent 只需按对应 Skill 的 `SKILL.md` 指引抓取或编排内容，并调用核心原子原语即可完成高保真入库与校验：

```bash
# 本地化图片/附件 -> 规范化写入 Vault -> 零错误体检
aiwiki media put ./downloaded-diagram.png --bucket feishu-doxcnXXX --json
aiwiki write --zone sources --slug feishu-arch-design --file ./prepared.md --json
aiwiki lint --json
```

---

## 常用命令速查表

> 所有读写与运维命令均支持 `-o/--output <vault>` 临时指定知识库目录，绝大多数命令支持 `--json` 输出结构化 JSON 供脚本或 Agent 解析。

| 类别 | 命令示例 | 说明 |
|---|---|---|
| **初始化** | `aiwiki init [-o <vault>] [--no-daemon]` | 初始化统一 Vault、Obsidian 四色图谱、多图 CSS、Git 并拉起守护进程 |
| **混合检索** | `aiwiki search "<query>" [-m hybrid\|semantic\|keyword] [-s all\|wiki\|notes\|sources] [-k 5] [--threshold 0.35] [--explain]` | 按页面聚合展示最佳命中切片，`--explain` 可查看稠密语义与 BM25 分项得分 |
| **章节精读** | `aiwiki read <rel-path> [--section "<H2标题>"] [--json]` | 读取 `docs/` 下指定文档全文或单个 H2 章节（如 `wiki/topics/attention.md`） |
| **图谱邻域** | `aiwiki links <rel-path> [--hops 1..3] [-d both\|out\|in]` | 查询文档在 SQLite 图谱表中的多跳入边与出边邻接页面 |
| **规范写入** | `aiwiki write -z <zone> -s <slug> [-f <file> \| --content "..."] [--patch]` | 原子写入或局部 Patch Markdown，自动规范化公式并触发快轨同步 |
| **附件归档** | `aiwiki media put <path-or-url> -b <bucket>` | 下载/复制图片或附件至 `docs/attachments/<bucket>/`（SHA-256 去重） |
| **快轨同步** | `aiwiki sync [--full] [--dry-run] [--explain]` | 触发增量同步（`--full` 清空重建衍生索引；`--dry-run --explain` 诊断变更分级） |
| **慢轨融合** | `aiwiki fuse [--dry-run] [--explain]` | 消费 `pending_impacts` 队列，融合/新建 `wiki/topics/` 专题页并隔离提交 Git |
| **词条织网** | `aiwiki weave [--no-extract] [--no-autolink] [--dry-run]` | 细粒度词条抽取消歧与 `wiki/` 0 LLM 自动内链织网 |
| **健康检查** | `aiwiki lint [--fix-links] [--semantic]` | 检查 Frontmatter、断链、缺附件、图片表格规范；`--semantic` 审计陈旧页与跨页矛盾 |
| **视频渲染** | `aiwiki video <lint\|compile\|preview\|render> <script.md>` | 视频分镜脚本确定性校验、Remotion 资源编译、本地预览与 MP4 渲染 |
| **本地浏览** | `aiwiki vault` / `aiwiki serve` | 在 Obsidian 中打开 Vault，或启动 MkDocs Material 本地网页预览 |
| **守护进程** | `aiwiki daemon <status\|start\|stop\|restart\|logs>` | 查看和管理当前 Vault 的 `aiwiki-daemon` 后台进程 |

---

## 后台守护进程运维与常见问题排查

### 1. 后台守护进程（`aiwiki-daemon`）日常运维

每个 Vault 拥有一个独立的轻量后台守护进程（通过 `<vault>/.aiwiki/daemon.sock` Unix Socket 通信，使用 `flock` 排他锁保证并发调用严格单实例幂等启动）：

```bash
# 查看运行状态（PID、版本号、监听后端 watchdog/polling、待融合队列 pending_impacts 数量）
aiwiki daemon status

# 查看守护进程最新日志（默认末尾 50 行，可通过 -n 调整）
aiwiki daemon logs -n 100

# 修改 .env 或 .aiwiki/config.yaml 后重启守护进程使新配置生效
aiwiki daemon restart

# 手动停止守护进程（下次执行任意 aiwiki / MCP 命令时会自动重新唤醒）
aiwiki daemon stop
```

### 2. 常见问题排查（FAQ）

#### Q1：修改了 `.env` 中的 `EMBED_MODEL` 或 `EMBED_DIMS`（向量维度变更），检索报错怎么办？
后台 `aiwiki-daemon` 在启动时加载 `.env` 并初始化 Qdrant 向量集合维度。更换 Embedding 模型或调整 `EMBED_DIMS` 后，请先重启守护进程再执行一次全量重建：

```bash
aiwiki daemon restart
aiwiki sync --full
```

`aiwiki sync --full` 会自动重建 Qdrant 双槽集合并从 `docs/` 下的 Markdown 重新生成全部索引，同时**完整保留各页面的 `last_ai_sha256` 人机手改保护指纹**，不会丢失任何数据。

#### Q2：为什么不要在外部脚本中直接用 `QdrantClient(path=".aiwiki/qdrant")` 打开索引目录？
本地文件模式下的 Qdrant 具有单进程排他文件锁。AIWiki 通过 `aiwiki-daemon` 统一持有该连接，所有并发检索与写入请统一通过 `aiwiki search/write/... --json` 或 `aiwiki-mcp` 调用，彻底避免文件锁冲突。

#### Q3：`aiwiki search` 提示“未检索到满足阈值的结果”怎么办？
- 检查文件 Frontmatter 中的 `status` 是否为 `active`（`status: draft` 的草稿文件默认跳过同步入库）；
- 尝试执行一次 `aiwiki sync` 确保最新落盘的文档已完成索引；
- 混合检索默认语义准入阈值为 `0.35`，在离线哈希嵌入模式（`AIWIKI_EMBED_PROVIDER=hash`）或精确术语检索场景下，可调低阈值（如 `--threshold 0.1`）或切换关键词模式（`-m keyword`）。

#### Q4：如何在 Markdown 中排版并排多张图片，使 Obsidian 和 MkDocs 同时等高美观显示？
按照 [`skills/markdown-spec.md`](skills/markdown-spec.md) 规范，2~4 张并排图片请使用标准 Markdown 表格（首行放图片，第二行 `:---:` 居中对齐，第三行写图注），切勿在表格内使用 `![alt|500](...)` 或原生 `<img>` 标签：

```markdown
| ![架构总览](../attachments/demo/fig1.png) | ![吞吐对比](../attachments/demo/fig2.png) |
| :---: | :---: |
| 图 1：系统架构总览 | 图 2：不同序列长度下的吞吐对比 |
```

`aiwiki init` 自动安装的 `image-layout.css` 会在 Obsidian 与 MkDocs 中按列数自适应等高缩放且不裁切图片。

---

## 进阶文档与测试

- **架构设计单一事实源**：[`DESIGN.md`](DESIGN.md)（四级变更分类器、五阶段词条织网算法、SQLite 表结构与守护进程并发模型详解）
- **统一 Markdown 格式契约**：[`skills/markdown-spec.md`](skills/markdown-spec.md)（Frontmatter 字段枚举、数学公式、多图表格与内链规范，各 Skill 通过软链接共享）
- **便携导入/导出 Skills（单一实现）**：[`skills/`](skills/)（`aiwiki-import-pdf`、`aiwiki-import-feishu`、`aiwiki-import-web`、`aiwiki-import-mem0`、`aiwiki-export-feishu`、`aiwiki-export-video`）

运行全量离线自动化测试套件（零外部网络依赖）：

```bash
# 核心单元与集成测试
pytest tests/ --ignore=tests/e2e --ignore=tests/test_video_export.py --ignore=tests/test_cli_video_export.py -q

# 端到端测试（真实 CLI + 自动拉起 Daemon + 真实 SQLite/Qdrant 闭环）
pytest tests/e2e -m e2e -v
```
