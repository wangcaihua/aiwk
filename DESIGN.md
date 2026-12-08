# AIWiki 架构设计文档（Agent-Native 本地知识库与笔记系统）

> 本文档固定系统的核心架构、单一事实源原则、三大核心引擎设计（一致性维护 / 知识抽取与词条织网 / 混合 RAG）、目录结构与接口契约，作为后续重构与迭代的单一事实源（Single Source of Truth）。

---

## 1. 产品定位与核心原则

**核心定位**：一个以 **Obsidian 为 UI** 的 **Agent-Native 本地 Wiki / 知识库 / 笔记系统**。

### 核心原则
1. **Obsidian 中的 Markdown 是唯一的数据存储（Single Source of Truth）**：
   - 所有知识、笔记、外部导入、专题页与细粒度词条页最终都以纯文本 Markdown 落在 Vault 中；
   - 其他一切数据（SQLite 状态与图谱表、Qdrant 向量与 BM25 索引、MkDocs 静态站）均为纯衍生数据（Derived Data），任意时刻清空均可从 Markdown 100% 无损重建。
2. **Import / Export 全部收敛于 `skills/` 单一实现，与核心彻底解耦**：
   - 每种外部源/导出目标（PDF、飞书、网页、记忆库、视频）严格只在 `skills/` 目录保留一份便携 Agent Skill 实现（通过软链接共享 `specs/markdown-spec.md`，单一实现、零重复）；
   - 核心 `aiwiki` 包不绑定任何特定 Agent 运行时或外部源解析依赖，只提供**统一 Markdown 规范（Spec）+ 确定性原子工具（核心 CLI / 9 工具薄 MCP）+ 校验器（Lint）**。
3. **三大核心能力（高内聚、Markdown 原生、拒绝过度复杂）**：
   - **Core #1 — 智能数据一致性维护引擎**：围绕 Markdown 的 **CRUD（增/改/删/重命名）**，通过四级过滤漏斗精准区分「同义变更」与「异动变更」，执行差异化索引更新、图谱边增删自愈与人工编辑保护。
   - **Core #2 — 知识抽取、Wiki 生成与细粒度词条织网引擎**：从各类输入源（手写笔记、PDF/飞书/网页导入等）持续抽取高价值信息，增量生成/融合专题页（`wiki/topics/`），并通过**工业级五阶段词条流水线**（证据锚定抽取 → 收录门控 → 混合实体消歧 → 上下文感知线性时间织网 → 生命周期维护）构建致密的细粒度词条网络（`wiki/entities/`）。
   - **Core #3 — Agent-Native 混合 RAG 引擎**：基于本地 Qdrant（稠密语义槽 + `fastembed` BM25/`jieba` 稀疏槽）提供 Dense / Sparse / Hybrid 检索、分区过滤与加权、章节精读及 1-hop 邻域展开。

---

## 2. 整体系统架构

```mermaid
flowchart TB
    subgraph L1["1. 外部输入与消费端 (与 Agent/Harness 解耦)"]
        IN["外部输入源<br/>Obsidian 笔记 · PDF · 飞书 · 网页 · 可选记忆源"]
        OUT["消费与导出<br/>Obsidian UI · MkDocs · Agent (CLI / MCP) · 飞书导出"]
    end

    subgraph L2["2. 唯一数据存储: Obsidian Vault (Markdown + Git)"]
        RAW["原始与手写区<br/>docs/notes/ (只读不改) · docs/sources/ · attachments/"]
        WIKI["知识网区 (受手改保护)<br/>docs/wiki/topics/ (专题页) · docs/wiki/entities/ (词条页)"]
    end

    subgraph L3["3. 单一幂等守护进程 (aiwiki-daemon · Unix Socket + flock)"]
        C1["Core #1: 智能一致性引擎<br/>Watchdog/Git Diff → 四级过滤漏斗 → CRUD 同步与断链自愈"]
        C2["Core #2: 知识抽取与织网引擎<br/>专题融合建页 → 证据锚定词条抽取/消歧 → 自动织网"]
        C3["Core #3: Agent-Native 混合 RAG<br/>Dense + BM25 + 分区加权 · 章节精读 · 1-hop 邻域"]
    end

    subgraph L4["4. 纯衍生数据层 (Daemon 独占写，可随时从 Markdown 重建)"]
        SQLITE[".aiwiki/state.db (SQLite WAL)<br/>文档/锚点 Chunk · 图谱有向边 · 词条观察池 · 游标"]
        QDRANT[".aiwiki/qdrant/<br/>Dense 语义槽 + jieba BM25 稀疏槽"]
    end

    IN -- "便携 Skill / write" --> RAW
    RAW --> C1
    WIKI --> C1
    C1 -- "T2/T3 实质变更" --> C2
    C2 -- "隔离 Commit 写回" --> WIKI
    C1 -- "快轨局部更新" --> SQLITE
    C1 -- "快轨局部更新" --> QDRANT
    SQLITE --> C3
    QDRANT --> C3
    C3 <--> OUT
    WIKI -. "直接阅读 / 图谱可视化" .-> OUT
```

---

## 3. 目录结构规范

### 3.1 代码仓目录结构（高内聚、低耦合）

```text
<repo-root>/
├── DESIGN.md                    # 架构设计单一事实源
├── AIWIKI_GUIDE.md              # 使用与运维手册
├── envcfg.py                    # 兼容重导出垫片（核心配置位于 aiwiki/config.py）
├── pytest.ini / .coveragerc     # 测试与覆盖率配置
├── specs/
│   └── markdown-spec.md         # 统一 Markdown 格式契约（各 Skill 通过软链接共享）
├── skills/                      # 便携 Import/Export Skills 单一实现（软链至 ~/.agents/skills/ 或 ~/.claude/skills/）
│   ├── aiwiki-import-pdf/       # PDF 深度精读 Skill（含 scripts/parse_pdf.py）
│   ├── aiwiki-import-feishu/    # 飞书云文档导入 Skill
│   ├── aiwiki-import-web/       # 网页抓取导入 Skill
│   ├── aiwiki-import-mem0/      # Mem0 记忆库导入 Skill
│   ├── aiwiki-export-feishu/    # 飞书文档导出 Skill
│   └── aiwiki-export-video/     # 视频分镜导出 Skill
├── aiwiki/
│   ├── __init__.py / __main__.py
│   ├── config.py / llm.py / embeddings.py # 基础模型与嵌入原语（支持离线 hash/echo 模式）
│   ├── parser.py / markdown.py / mkdocs_math.py / image_layout.css  # Markdown 解析与双端渲染
│   ├── state_db.py / vault_ops.py        # SQLite 状态库、Git 隔离提交、手改守卫、配置工具
│   ├── diff_engine.py / sync_engine.py   # Core #1: 四级变更分类与快轨 CRUD 同步
│   ├── slow_track.py / weaver.py         # Core #2: 专题页融合 + 工业级词条构建与自动织网
│   ├── search_index.py                   # Core #3: 本地 Qdrant Dense + BM25 混合检索引擎
│   ├── ingest_tools.py / video_export.py # 确定性读写/媒体/Lint 与视频分镜编译原语
│   ├── builder.py                        # Vault 脚手架与 MkDocs 装配
│   ├── daemon/                           # 幂等后台守护进程（client/server/service/watcher）
│   ├── cli.py / mcp_server.py            # 核心 CLI 与 9 工具薄封装 MCP 入口
└── tests/                                # 单元测试 + tests/e2e/ 端到端套件
```

### 3.2 单一统一 Vault 目录结构

```text
<vault-root>/                    # Git 仓库根（权威变更历史与回滚底座）
├── .aiwiki/
│   ├── state.db                 # 衍生：SQLite 状态库（WAL 模式，可重建）
│   ├── qdrant/                  # 衍生：本地 Qdrant 向量与 BM25 索引（可重建）
│   ├── daemon.lock / daemon.sock / daemon.pid / daemon.log
│   └── config.yaml              # 防抖窗口、同义阈值、词条收录阈值等配置
├── mkdocs.yml                   # MkDocs Material 配置
├── _aiwiki_math.py              # MkDocs 紧凑公式适配 hook
└── docs/                        # Obsidian Vault 根目录（唯一数据存储）
    ├── .obsidian/
    │   ├── graph.json           # 预置按目录/实体四色分组（紫/蓝/绿/橙）
    │   ├── appearance.json      # 自动启用 image-layout CSS snippet
    │   └── snippets/image-layout.css
    ├── stylesheets/image-layout.css
    ├── index.md                 # 全局导航与知识总览
    ├── notes/                   # 人工手写笔记（AI 只读不改）
    ├── sources/                 # PDF / 飞书 / 网页等原始导入
    ├── wiki/                    # AI 协助维护的知识网（受手改保护）
    │   ├── topics/              # 专题综述页
    │   └── entities/            # 细粒度词条页
    └── attachments/<bucket-id>/ # 本地化图片、PDF 原件、白板缩略图
```

---

## 4. 统一 Markdown 格式规范（Import / Export 契约）

所有进入 Vault 的文档均遵循以下规范（由 `aiwiki lint` 自动校验）：

1. **Frontmatter Schema**：
   ```yaml
   ---
   title: 页面标题
   zone: wiki | notes | sources
   kind: topic | entity | note | paper | feishu | web | memory
   entity_type: concept | method | model | project | person | decision | paper
   aliases: [别名1, 别名2]
   tags: [llm-infra, attention]
   source_url: https://...
   pdf_path: ./attachments/paper-xxx/paper.pdf
   skill: import-pdf
   feishu_doc_token: doxcnXXXX
   status: active | draft | archived
   updated_at: 2026-12-08
   ---
   ```
2. **公式**：行内 `$公式$` 紧贴定界符；行间 `$$` 独占首尾行且紧接上下文（Obsidian + MkDocs 双端兼容）。
3. **多图布局**：2–4 张同主题图/飞书分栏图使用标准 Markdown 表格（首行图片、`:---:` 居中、次行图注），由共享 `image-layout.css` 按列数等高放缩；表格内禁止 `![alt|500](...)` 和内联 `<img>`。
4. **链接**：`wiki/` 与 `sources/` 统一用相对路径 Markdown 链接 `[标题](../entities/xxx.md)`；`notes/` 允许自由使用 `[[wikilink]]`，由解析器统一映射进 SQLite `links` 表。

---

## 5. Core #1：智能数据一致性维护引擎（Markdown CRUD 驱动）

### 5.1 衍生状态表结构（`.aiwiki/state.db`）

```sql
-- 1. 文档节点表
CREATE TABLE documents (
    path             TEXT PRIMARY KEY,
    zone             TEXT NOT NULL,     -- wiki | notes | sources
    title            TEXT NOT NULL,
    aliases_json     TEXT NOT NULL,
    file_sha256      TEXT NOT NULL,
    last_ai_sha256   TEXT,              -- AI 最近一次写入哈希（手改保护依据）
    frontmatter_json TEXT NOT NULL,
    status           TEXT NOT NULL,     -- active | draft | archived
    updated_at       TEXT NOT NULL
);

-- 2. Chunk 切片状态表（稳定 UUID + 锚点原文防温水煮青蛙）
CREATE TABLE chunks (
    chunk_id         TEXT PRIMARY KEY,
    doc_path         TEXT NOT NULL REFERENCES documents(path) ON DELETE CASCADE,
    h2_title         TEXT NOT NULL,
    seq              INTEGER NOT NULL,
    norm_sha256      TEXT NOT NULL,
    anchor_text      TEXT NOT NULL,     -- 上次 Dense 嵌入时的锚点原文
    struct_sig       TEXT NOT NULL,     -- 4 类结构与实体红线指纹
    qdrant_point_id  TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

-- 3. 知识图谱有向边表
CREATE TABLE links (
    src_path         TEXT NOT NULL,
    raw_target       TEXT NOT NULL,
    dst_path         TEXT,
    link_type        TEXT NOT NULL,     -- md_link | wikilink | attachment
    is_broken        INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (src_path, raw_target, link_type)
);

-- 4. 词条候选观察池（支撑 Core #2 收录门控，纯衍生可重建）
CREATE TABLE entity_candidates (
    norm_key         TEXT PRIMARY KEY,  -- 归一化候选词条键
    canonical_name   TEXT NOT NULL,
    entity_type      TEXT NOT NULL,
    aliases_json     TEXT NOT NULL,
    evidence_json    TEXT NOT NULL,     -- [{source_path, quote, summary, key_points}]
    mention_count    INTEGER NOT NULL DEFAULT 1,
    status           TEXT NOT NULL DEFAULT 'watching', -- watching | promoted | rejected
    updated_at       TEXT NOT NULL
);

-- 5. 同步游标与慢轨队列
CREATE TABLE sync_cursors (
    key              TEXT PRIMARY KEY,
    value            TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE TABLE pending_impacts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type       TEXT NOT NULL,     -- create | update_t2 | update_t3 | delete | rename
    source_path      TEXT NOT NULL,
    detail_json      TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'pending',
    created_at       TEXT NOT NULL
);
```

### 5.2 四级智能变更分类器（Change Taxonomy）

1. **三步 Chunk 对齐**：① `h2_title` 精确匹配 → ② `norm_sha256` 精确匹配（0 成本识别纯改标题/章节移动）→ ③ `2-gram` 最大重合度二分匹配。
2. **Stage 0（`T0` / `M0`）**：归一化文本（去尾空格、折叠空行、忽略表格对齐空格、剥离链接 URL、统一标点）后 `norm_sha256` 一致 → `T0` 跳过；仅 frontmatter 或链接目标变化 → `M0`（仅刷新 SQLite 与 Qdrant payload，0 嵌入）。
3. **句子级局部 Diff + `anchor_text` 锚点对比**：始终与上次 Dense 嵌入的 `anchor_text` 做句级 diff，只抽取变动子句（`old_delta` vs `new_delta`），根除长 Chunk 稀释与“温水煮青蛙”累积漂移。
4. **Stage 1（结构与实体红线）**：对变动子句抽取 4 类硬触发器（公式/数值/版本号、代码标识符/关系符、否定与情态词、SQLite 动态加载的 Vault 实体词典），任一变化或改动比例 > 25% / 净增 > 120 字直接判 `T2`（整篇变动 > 40% 或大纲重组判 `T3`）。
5. **Stage 2（`1-gram + 2-gram` 词序敏感判定）**：`jieba` `1/2-gram` 混合相似度 `>= 0.90`（或单字错字守卫）→ `T1a`（仅更新 BM25 与文本 payload，0 Dense 嵌入）。
6. **Stage 3（同义不同形灰区）**：快轨保守升 `T2`（仅重嵌 1 块，不额外调远程 API）；慢轨触发多页融合前可选跑一次极短 LLM 二分类（`PARAPHRASE` vs `SUBSTANTIVE`）。

### 5.3 Markdown CRUD 更新矩阵与图谱边自愈

- **`Create`**：嵌入全部 Chunks → 写入 SQLite + 解析出边 → **反向自愈历史断链**（命中新文档路径/标题/别名则 `is_broken=0`）→ `notes/`/`sources/` 入队慢轨。
- **`Update`**：按 `T0` / `M0` / `T1a` / `T1b` / `T2` / `T3` 差异化执行；多 Chunk 更新采用**写先于删**（先 Upsert 新 Chunk 再 Delete 旧 Point ID）。
- **`Delete`**：原子删除 Qdrant 全部 points（杜绝幽灵召回）→ 级联删 SQLite 文档/Chunks/出边 → 将全部入边标为 `is_broken=1` → 慢轨自动清理/降级 `wiki/` 内断链，**绝不修改 `notes/`**（仅在 `lint` 报警）。
- **`Rename / Move`**：Git `--find-renames`（或哈希兜底）识别后，SQLite 与 Qdrant 0 嵌入迁移 `doc_path` → 慢轨重写 `wiki/` 内相对链接文本，`notes/` 保持只读并提供 `lint --fix-links`。
- **人机手改保护**：更新任意 `wiki/` 页面前比对 `file_sha256` 与 `last_ai_sha256`；若已被人工修改，先对该单文件提交 pre-AI Git 快照，再以保留人工段落的局部 Patch 模式更新（冲突时追加 `> [!WARNING] 待合并冲突` Callout），每次 AI 写入仅 `git add`/`commit` 本次触及的 `wiki/` 文件，绝不碰 `notes/` 未提交草稿。

---

## 6. Core #2：知识抽取、Wiki 生成与细粒度词条织网引擎

Core #2 负责把离散的输入源持续沉淀为**宏观专题页（`wiki/topics/`）+ 细粒度词条网（`wiki/entities/`）**，全部原生落地为标准 Markdown。

### 6.1 专题页增量生成与融合（`SlowTrackEngine`）
1. **净 Diff 合并**：将 `pending_impacts` 中同一 `source_path` 的多次变动合并为单次净变更；
2. **Impact Mapping**：通过 Core #3 混合检索（`scope="wiki"`）定位 Top-K（1–5 页）受影响专题页；
3. **局部融合或自动建页**：命中高相关页时执行保留手改内容的局部融合；无高相关页时自动在 `docs/wiki/topics/<slug>.md` 新建专题页并挂载至 `docs/index.md`；
4. **演进记录**：当新事实推翻旧结论时，正文采用最新结论，页尾 `## 演进记录` 追加旧结论、日期与来源链接。

### 6.2 工业级细粒度词条构建与自动织网（`WikiWeaver` 五阶段流水线）

拒绝“整篇扔给 LLM 吐几个关键词 + 简单正则替换”的玩具实现，采用业界成熟的 **Evidence-Grounded Extraction + Notability Gate + Two-Stage Entity Resolution + Aho-Corasick Context-Aware Linking** 五阶段流水线：

```mermaid
flowchart LR
    DOC["通过 T2/T3 的文档<br/>(notes / sources / topics)"] --> S1["Stage 1: 章节级证据锚定抽取<br/>按 H2 窗口抽取 + 本地校验 evidence_quote"]
    S1 --> S2{"Stage 2: 收录门控<br/>(Notability Gate)<br/>主讲定义 or 跨≥2篇提及?"}
    S2 -- 暂未达标 --> POOL["SQLite entity_candidates<br/>观察池 (mention_count++)"]
    S2 -- 达标晋升 --> S3["Stage 3: 双阶段混合实体消歧<br/>Blocking (别名+向量Top-K) → Resolution (合并/互链/新建)"]
    S3 --> ENT["docs/wiki/entities/*.md<br/>标准词条 Markdown"]
    ENT --> S4["Stage 4: 上下文感知织网 (0 LLM)<br/>Aho-Corasick O(L) 扫描 · 多义消歧 · Link Budget"]
    S4 --> WIKI["docs/wiki/**/*.md<br/>致密互链知识网 (Obsidian Graph View)"]
    WIKI --> S5["Stage 5: 生命周期维护<br/>来源失效清理 · 重复词条合并 --merge"]
```

1. **Stage 1 — 章节级证据锚定抽取（Evidence-Grounded Extraction）**：
   - 按 H2 章节切窗抽取候选词条，强制要求结构化输出：`canonical_name`、`entity_type`、`aliases`、`summary`（一句话定义）、`key_points`、`salience`（`primary` 核心讲解 vs `mention` 顺口提及）、以及 **`evidence_quote`（原文逐字引文）**；
   - **本地反幻觉校验**：抽出的每条候选必须在源文档正文中通过子串/归一化匹配验证 `evidence_quote` 真实存在，校验失败直接丢弃，杜绝 LLM 凭空造词。

2. **Stage 2 — 收录门控与候选观察池（Notability & Salience Gate）**：
   - 参考 Wikipedia 收录标准，内置泛词黑名单与最小长度过滤（排除“方法/实验/结果/系统/模型”等无独立价值的泛词）；
   - **晋升条件（二选一）**：① 本篇深度讲解（`salience == "primary"` 且具备清晰定义与 ≥ 1 条事实要点）；② 跨 **≥ 2 篇独立文档**被提及；
   - 暂未达标的 `mention` 候选写入 SQLite `entity_candidates` 观察池；当后续另一篇文档再次提到该术语时，`mention_count` 达到阈值自动晋升建页，保证词条“既足够丰富、又不泛滥成垃圾碎页”。

3. **Stage 3 — 双阶段混合实体消歧（Two-Stage Entity Resolution: Blocking + Rerank）**：
   - **Blocking（双路召回候选）**：
     1. 确定性精确/别名匹配（归一化去空白/连字符/大小写，如 `Flash Attention` ↔ `FlashAttention`）；
     2. **语义向量近邻召回**：利用 Core #3 现有 Qdrant 索引查询已有词条 Top-5（把中英文互译与缩写召回在一起，如 `低秩潜在注意力` ↔ `MLA`、`Grouped Query Attention` ↔ `GQA`）。
   - **Resolution（分级裁决）**：
     - 精确/别名命中或向量余弦 `>= 0.92` → 直接 **`MERGE`**（合并新别名、新要点与出处链接至现有词条）；
     - 向量余弦 `< 0.72` → 直接 **`NEW`**（新建独立词条页）；
     - 灰区（`0.72 ~ 0.92`）→ 调轻 LLM 做三分类：`SAME_ENTITY`（合并+追加 alias）、`DISTINCT_RELATED`（建独立词条并在双方 `## 相关词条` 建立互链，例如 `FlashAttention-2` 与 `FlashAttention`）、`DIFFERENT`（纯新建）。

4. **Stage 4 — 上下文感知的线性时间织网（0 LLM，Context-Aware Auto-Linking）**：
   - **线性时间扫描（`O(L)`）**：将全库词条的 `title + aliases` 编译为 **Aho-Corasick 自动机 / 单遍联合前缀树**（不再对 N 个词条跑 N 遍正则），按 **Leftmost-Longest（最左最长）** 匹配并强制 ASCII 词边界（`DP` 绝不误命中 `DDP`/`UDP`），千级词条下毫秒级完成全库扫描；
   - **多义词/冲突别名上下文消歧（Contextual Disambiguation）**：当同一缩写/别名对应多个词条（如 `SP` 同时是 `Sequence Parallel` 和 `SentencePiece` 的别名）时，计算当前段落与各候选词条定义/标签的 `jieba` 词频余弦相似度，选出显著胜出的目标（若领先优势不足则**跳过不链，宁缺毋滥**）；
   - **阅读密度控制（Link Budget）**：参考 Wikipedia 风格指南——每 H2 节同一目标最多加链 1 次、单句最多 3 个内链（超限时按词条显著度/长度优先保留），避免满屏蓝字；严格跳过 frontmatter、标题、代码块、行内代码、数学公式 `$...$`、`$$...$$`、图片、已有链接、自链以及 `notes/`/`sources/`，并保证重复运行 100% 幂等。

5. **Stage 5 — 词条生命周期维护**：
   - 上游源文档删除时，自动从受影响词条的 `## 来源` 清理失效链接（若某词条所有出处均被删除，`lint` 标为“无出处待复核”）；
   - 提供 `aiwiki weave --merge <src> <dst>`：将重复词条内容与别名并入主词条、重定向全库 `wiki/` 入链、删除冗余文件并隔离式 `git commit`。

---

## 7. 幂等后台守护进程（`aiwiki-daemon`）

为保证数据持续自动维护并彻底避免本地 Qdrant 单进程排他文件锁冲突，所有读写检索与后台调度统一收口至单一常驻进程 `aiwiki-daemon`：
- **全命令前置检查（`ensure_daemon`）**：探测 `.aiwiki/daemon.sock` 的 `GET /health`（200ms 超时）；未运行或残留僵尸 socket 时，通过 `.aiwiki/daemon.lock`（`fcntl.flock` 排他锁）+ 双检 `/health` + `setsid` 脱离终端拉起，并发多调用严格幂等仅起 1 个实例；
- **非阻塞读取与健康检查**：`/health`、`search`、`read`、`links`、`media_put` 不争抢 `_write_lock`，避免长耗时 `fuse`/`weave`/`sync` 阻塞并发检索与探活；
- **后台调度**：Watchdog 实时监听 `docs/`（无依赖时自动降级轮询）→ 快轨防抖（20s）→ 慢轨批处理（15min）；所有外部源导入/导出（PDF、飞书、网页、mem0、视频）与 Daemon/MCP 彻底解耦，收敛为 `skills/` 下的单一便携 Skill 实现。

---

## 8. Core #3：对外接口与运维接口（`aiwiki` CLI + `aiwiki-mcp`）

通过 `pyproject.toml` 安装后直接提供 `aiwiki` 与 `aiwiki-mcp` 命令；Vault 路径默认按 `-o/--output` > `$AIWIKI_VAULT` > `$AIWIKI_VAULT_ROOT` > 向上自动探测 `.aiwiki/` 解析，无需每次传 `-o`。

### 8.1 核心 CLI 原语与 MCP 接口（零 Import/Export 冗余）
- **初始化与阅读**：`aiwiki init [-o <vault>] [--no-daemon]`、`aiwiki vault`、`aiwiki serve`
- **检索与图谱**：`aiwiki search`、`aiwiki read`、`aiwiki links`
- **写入与媒体原语**：`aiwiki write`、`aiwiki media put`（供 `skills/` 中所有导入/导出 Skill 编排调用）
- **一致性与知识沉淀**：`aiwiki sync`、`aiwiki fuse`、`aiwiki weave`、`aiwiki lint [--fix-links] [--semantic]`
- **视频分镜编译与渲染**：`aiwiki video <lint|compile|preview|render>`（供 `skills/aiwiki-export-video` 调用）
- **守护进程运维**：`aiwiki daemon <status|start|stop|restart|logs>`
- **薄封装 MCP（`aiwiki-mcp`）**：暴露 9 个纯核心工具：`wiki_search` / `wiki_read` / `wiki_links` / `wiki_write` / `wiki_media_put` / `wiki_lint` / `wiki_sync` / `wiki_fuse` / `wiki_weave`（纯核心数据原语，不含外部导入/导出）

### 8.2 便携 Import / Export 工作流（`skills/` 单一实现）
所有外部导入导出统一通过 `ln -s <repo>/skills/* ~/.agents/skills/`（或 `~/.claude/skills/`）安装，涵盖 `aiwiki-import-pdf`（内置 `scripts/parse_pdf.py`，需可选依赖 `.[pdf]`）、`aiwiki-import-feishu`、`aiwiki-import-web`、`aiwiki-import-mem0`、`aiwiki-export-feishu`、`aiwiki-export-video`，全部通过软链接共享 `specs/markdown-spec.md`。

---

## 9. 演进里程碑

- **Phase 1 – 3（已完成）**：统一 Vault 脚手架、幂等 Daemon、SQLite 状态库、四级变更漏斗、CRUD 同步与断链自愈、Watchdog + 慢轨融合与手改保护、可选记忆源导入、飞书 `<grid>` 绑定导出、Agent CLI/MCP、全仓 Review 微重构（97% 覆盖率）与 10 场景 E2E 套件。
- **Phase 4（进行中 / 已清理遗留耦合）**：
  1. 已移除早期一次性生成流水线（`outline/review/generator/sources`）及与 Daemon/MCP 强耦合的 `mem0_source`、`feishu_export` 与 24h 定时器，配置收口至 `aiwiki/config.py`，并解除 `DaemonService.search()` 对 `_write_lock` 的锁竞争；
  2. 将 [weaver.py](file:///Users/bytedance/code/mem0/aiwiki/weaver.py) 升级为第 6.2 节完整的**工业级五阶段词条与织网流水线**（`evidence_quote` 校验、`entity_candidates` 观察池与收录门控、Blocking+Rerank 双阶段混合实体消歧、Aho-Corasick 线性扫描 + 多义词上下文消歧 + Link Budget、`--merge` 合并命令）。
