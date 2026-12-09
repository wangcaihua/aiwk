# AIWiki 架构设计文档（三级渐进式披露本地知识库）

> **单一事实源（Single Source of Truth）**：本文档固化重构后的 AIWiki 极简架构、三级渐进式披露模型（L1 / L2 / L3）、单文档并行级联防抖算法（`L3 → Smart L2 → L1`）、SQLite 存储契约，以及“定时 Git Commit → Git Hook 自动增量索引 → SessionStart 动态馆藏雷达注入”的全生命周期自动化闭环。

---

## 1. 设计背景与核心原则

### 1.1 为什么要推倒重来？
早期传统的“预切片 Chunk RAG + 后台重型一致性状态机 + 自动专题/词条织网”架构存在三个根本痛点：
1. **切片丢失全局拓扑**：把长文档切成几百字的碎片塞进向量库，LLM 只能看到局部片段，丢失了章节层级与上下文关系；
2. **衍生状态维护成本极高**：为了避免切片漂移、幽灵向量、Qdrant 单进程文件锁冲突，被迫引入复杂的四级分类器、常驻守护进程（Daemon）与多表状态同步；
3. **预设分区过重**：强制区分 `wiki/topics`、`wiki/entities`、`notes`、`sources` 与 `zone/kind/entity_type` 元数据，束缚了日常在 Obsidian 中自由记笔记的体验。

### 1.2 四大核心原则
1. **Obsidian 自由目录 Markdown 为唯一事实源（100% 纯净，零衍生文件污染）**：
   - `docs/` 下取消一切强制 `zone / wiki` 分层，用户与导入 Skill 可按任意目录层级自由存放 `.md` 文件（仅保留 `docs/attachments/<bucket>/` 存放图片与 PDF 附件）；
   - **绝不在 `docs/` 下生成任何衍生摘要 `.md` 文件**，确保 Obsidian 的全局搜索、快速切换、关系图谱与文件树不被衍生文件干扰。
2. **三级渐进式披露（Progressive Disclosure）取代切片式 RAG**：
   - 让 LLM 像人类查书一样自主决定加载粒度：**一级看全局目录/搜全文摘要（L1）→ 二级看文档完整标题树与 H3 折叠摘要（L2）→ 三级按章节路径精准读原文（L3）**；
   - 所有 L1 与 L2 摘要数据、单文档向量及 BM25 词频统一存放在本地单文件 SQLite（`.aiwiki/index.db`，Git 忽略，删掉随时可从 Markdown 100% 重建）。
3. **单文档独立并行的级联更新（`L3 → Smart L2 → L1`）**：
   - 每篇 `.md` 文档的摘要计算完全独立：通过 `Smart` 防抖判断避免少量修改就重算 L2；一旦 L2（或标题大纲/短节）发生实质更新，无条件级联合成 L1，多篇文档变更时通过线程池并行更新。
4. **无常驻进程，全靠生命周期事件驱动**：
   - 彻底移除 Qdrant、FastEmbed、常驻 Daemon 与 MCP Server；
   - 依托 **Agent 每小时定时任务（自动 `git commit`）→ Git `post-commit` 钩子（自动并行更新 SQLite 索引）→ Agent `SessionStart` 钩子（新会话动态注入馆藏雷达与用法）** 形成零驻留闭环。

---

## 2. 全景架构与生命周期闭环

```mermaid
flowchart TB
    subgraph L1_Vault["1. 唯一数据源: Obsidian Vault (Git 仓库 · 纯净用户 Markdown)"]
        MD["L3 原始文档: docs/**/*.md<br/>(任意自由子目录 · 零自动生成文件)"]
        ATT["本地化附件: docs/attachments/<bucket>/"]
        GHOOK[".git/hooks/<br/>post-commit · post-merge · post-checkout"]
    end

    subgraph L2_Auto["2. 生命周期自动化触发层 (零常驻守护进程)"]
        CRON["Agent 定时任务 (Scheduled Automation · Hourly)<br/>巡检 docs/ 未提交变更 → 生成语义化 git commit"]
        SSTART["Agent SessionStart 钩子 (aiwiki session-start)<br/>毫秒级读取 SQLite → 注入馆藏雷达 + L1/L2/L3 命令"]
    end

    subgraph L3_Core["3. 无状态渐进式披露引擎 (aiwiki CLI)"]
        IDX["aiwiki index (Map-Reduce 多文档并行级联)<br/>SHA256 短路 → L3 Smart 防抖更 L2 → 级联合成 L1"]
        CAT["一级 (L1): aiwiki catalog / aiwiki search<br/>全文摘要目录浏览 + 单文档向量余弦 & jieba BM25 混合检索"]
        OUT["二级 (L2): aiwiki outline <path><br/>保留完整标题树 + H3/长H2 折叠摘要 + 行号/字数预算"]
        READ["三级 (L3): aiwiki read <path> --section / --lines<br/>按 'H2 > H3' 唯一路径或行号区间按需读取原文"]
        IO["写入与校验原语: write · media put · lint"]
    end

    subgraph L4_DB["4. 纯衍生本地缓存 (.aiwiki/index.db · Git 忽略)"]
        SQLITE["SQLite (WAL 模式)<br/>doc_index (L1 全文摘要 + 原文路径 + float32 向量 + BM25 词频)<br/>section_summaries (L2 小节摘要 + 锁定防抖锚点文本)"]
    end

    CRON -- "有变更时 git add & commit" --> MD
    MD -- "触发钩子" --> GHOOK
    IO -- "单篇写入自动触发 / 批量后触发" --> IDX
    GHOOK -- "后台增量调用" --> IDX
    IDX <--> SQLITE
    SQLITE --> SSTART
    SQLITE --> CAT
    MD & SQLITE --> OUT
    MD --> READ
```

---

## 3. 三级渐进式披露详细设计

### 3.1 一级（L1）：文档级全文摘要与轻量混合检索
- **存储与查看**：所有文档的全文摘要、原文相对路径（`doc_path`）、顶层目录、字数规模与 `H2` 章节列表均保存在 SQLite `doc_index` 表中。人类与 Agent 可随时通过 `aiwiki catalog [--markdown] [--json] [-p <目录前缀>]` 查看，无需把大文件读入上下文。
- **仅针对 L1 摘要的轻量混合检索（`aiwiki search`）**：
  - **Dense 语义检索**：每篇文档仅编码 **1 条**紧凑文本（`标题 + 别名 + 标签 + H2章节列表 + L1全文摘要`），单位化后以 `float32` 紧凑二进制（`array('f')`）存入 `embedding_blob`；千篇文档仅数 MB，内存余弦点积耗时 `< 5ms`，彻底摆脱外部向量库。
  - **BM25 关键词检索**：使用 `jieba` 搜索引擎分词 + 停用词过滤，对标题/文件名/别名赋予 `2.5x` 权重、标签 `2.2x`、`H2` 标题 `1.5x`、全文摘要 `1.0x`，执行标准 Okapi BM25（`k1=1.5, b=0.75`）。
  - **Hybrid 融合**：结合语义余弦分、饱和归一化 BM25 分与倒数排名融合（RRF），支持 `-m hybrid|semantic|keyword` 与 `-p <目录前缀>` 过滤，返回命中文档路径、规模、`H2` 概览、L1 摘要及下一步推荐命令 `aiwiki outline <path>`。

### 3.2 二级（L2）：文档完整骨架 + H3 折叠摘要（`aiwiki outline`）
实时解析磁盘最新 Markdown 标题树（严格识别 ```` ``` ```` 与 `~~~` 围栏代码块，跳过代码内的 `#` 注释），拼装 SQLite 缓存中的小节摘要：
1. **折叠粒度与边界兜底**：
   - **保持标题结构完整**：完整输出 `H1` → `H2` → `H3` 骨架；若 `H3` 内还包含 `H4+` 子标题，自动附带一行提示 `> *(含子节: H4_a, H4_b)*`；
   - **`H3` 子树折叠**：每个 `H3`（含其下所有正文与 `H4+` 子树）作为一个独立摘要单元；
   - **无 `H3` 的长 `H2` 兜底**：若某个 `H2` 下没有 `H3`（或首个 `H3` 之前的直属引导正文）有效字符数 `>= 350` 字，同样将该直属正文块折叠为摘要，防止无 `H3` 的长文在 L2 退化为全文；
   - **短小节免摘要直出**：若 `H3` 子树正文 `< 250` 字（或 `H2`/导语直属正文 `< 350` 字），L2 直接内联展示原文，不调用 LLM（避免摘要比原文更长及无效开销）。
2. **唯一寻址与上下文预算标注**：
   - 同文档内可能出现同名 `H3`（例如 `Forward计算` 和 `Backward计算` 下都有 `### 内层计算`）；
   - L2 在每个标题后自动标注**唯一层级路径 `section`、1-based 起止行号与原文字数**：
     ```markdown
     ## Forward计算 [section: "Forward计算" | L28-L164 | 2450 chars]
     ### 内层计算 [section: "Forward计算 > 内层计算" | L66-L164 | 1630 chars]
     > *(含子节: Mask with TS, Skip Connection)*
     > [摘要] 在 K/V 分块循环内融合时间戳因果条件构建复合 Mask，处理全掩码行 Skip Connection 防 NaN，并流式更新 m_i、l_i 写回输出张量 O。
     ```
   - LLM 可直观根据 `chars` 预算决定是只读某一个 `H3`、读整个 `H2`，还是直接读全文。

### 3.3 三级（L3）：按需精准读取原文（`aiwiki read`）
直接切片读取原始 `.md` 文件：
- **按章节路径读取**：`aiwiki read <path> --section "Forward计算 > 内层计算"`（支持唯一短标题自动匹配；若传入重名短标题如 `--section "内层计算"`，自动拒绝盲猜并返回所有候选完整路径 `["Forward计算 > 内层计算", "Backward计算 > 内层计算"]`）；
- **按行号区间读取**：`aiwiki read <path> --lines 66-164`（与 L2 标注的 1-based 文件行号严格对应）；
- **全文读取**：`aiwiki read <path>`。

---

## 4. 数据存储与并行级联防抖算法（`L3 → Smart L2 → L1`）

### 4.1 SQLite 衍生库表结构（`.aiwiki/index.db`）

```sql
-- 1. L1 文档级摘要与混合检索表
CREATE TABLE doc_index (
    doc_path          TEXT PRIMARY KEY,  -- 相对 docs/ 的规范路径，如 "papers/flash-attention.md"
    top_dir           TEXT NOT NULL,     -- 顶层子目录（根目录文档为 ""）
    title             TEXT NOT NULL,
    frontmatter_json  TEXT NOT NULL,
    h2_titles_json    TEXT NOT NULL,     -- H2 标题列表 JSON
    file_sha256       TEXT NOT NULL,     -- 原文整文件 SHA-256（第一道短路凭据）
    structure_sig     TEXT NOT NULL,     -- 文档标题 + H1/H2 标题序列哈希
    char_count        INTEGER NOT NULL,
    doc_summary       TEXT NOT NULL,     -- L1 全文摘要
    embedding_blob    BLOB,              -- 单位化 float32 向量字节流（1 篇仅 1 条向量）
    bm25_profile_json TEXT NOT NULL,     -- 加权 jieba 分词词频表 {"tf": {...}, "dl": ...}
    updated_at        TEXT NOT NULL
);

-- 2. L2 小节级摘要与防抖锚点缓存表
CREATE TABLE section_summaries (
    doc_path          TEXT NOT NULL REFERENCES doc_index(doc_path) ON DELETE CASCADE,
    section_key       TEXT NOT NULL,     -- 稳定小节键，如 "h3:Forward计算 > 内层计算"
    heading_path      TEXT NOT NULL,     -- 可寻址层级路径 "Forward计算 > 内层计算"
    level             INTEGER NOT NULL,  -- 1 | 2 | 3
    anchor_norm_sha   TEXT NOT NULL,     -- 上次生成摘要时的归一化文本 SHA-256
    anchor_norm_text  TEXT NOT NULL,     -- 上次生成摘要时的归一化基准文本（锁定防漂移）
    char_count        INTEGER NOT NULL,
    is_summarized     INTEGER NOT NULL,  -- 0=短文本直出, 1=LLM 摘要
    summary           TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    PRIMARY KEY (doc_path, section_key)
);
```

### 4.2 Map-Reduce 单文档并行级联与 Smart L2 完整判定流程（`aiwiki index`）

由于每篇 `.md` 文档的 `L3 → L2 → L1` 完全独立，`index_vault` 先通过主线程 `file_sha256` 快速过滤未变文件，再通过 `ThreadPoolExecutor` **按文档并行执行**全本地、零额外 API 的 **Smart L2 双重防误报 + 防漏报流水线**，最后由主线程单事务批量写回 SQLite：

```mermaid
flowchart TD
    A["输入: 单篇 Markdown (L3 原文)"] --> B{"0. 整文件 SHA-256 未变?"}
    B -- "是" --> Z0["整篇短路跳过 (0 解析 · 0 API)"]
    B -- "否" --> C["1. 代码块感知解析标题树 -> 切分 H3 子树与 H2/导语直属块"]
    C --> D{"2. 短节免摘要门控 (H3 < 250字 / 直属块 < 350字)?"}
    D -- "是" --> Z1["L2 原文直出内联 + 认领同路径旧节 (0 LLM)"]
    D -- "否" --> E["3. 防误报 L0 噪音剥离: 去注释/空白/链接与图片URL哈希/散文加粗符/表格空格/全半角标点"]

    E --> F{"4. Pass 1a: 同路径 anchor_norm_sha 完全一致?"}
    F -- "是" --> Z2["认领旧节 + 精确复用旧 L2 摘要 (0 LLM)"]
    F -- "否" --> G{"5. Pass 1b: 命中未认领旧小节哈希? (纯改标题/换顺序)"}
    G -- "是" --> Z3["认领该旧节 + 迁移复用旧 L2 摘要 (0 LLM)"]

    G -- "否" --> H["6. Pass 2 候选配对: 优先配对同路径未认领旧节; 若路径也变了, 在未认领旧节池中找最高文本相似度候选 (防改名+微改双重失配)"]
    H --> I{"7. 剥离公共前后缀相似度 >= 0.88 且字数变化 <= 15%?"}
    I -- "否 (大幅增删改或全新小节)" --> K["进入本篇脏小节队列"]
    I -- "是 (落入微改容忍区间)" --> J{"8. 防漏报: 四类语义红线守卫触发?"}

    J -- "未触发 (纯措辞/错字/代码注释润色)" --> Z4["认领旧节 + 沿用旧摘要 + 保持原 anchor_norm_text 锁定防累积漂移 (0 LLM)"]
    J -- "触发红线! (否定极性翻转 / 数值指标变更 / 公式变更 / 代码与比较符变更)" --> K

    K --> L["按文档打包脏小节 JSON 调 LLM 重算 L2 摘要 -> 刷新 anchor_norm_text"]
    Z1 & Z2 & Z3 & Z4 & L --> M{"9. L2->L1 级联门控: 有脏小节重算 or 有未认领旧节被删 or H1/H2结构变 or 短节实质变更?"}
    M -- "否 (纯排版/错字/H3小节改名)" --> Z5["直接复用旧 L1 全文摘要与向量 (0 LLM · 0 Embedding)"]
    M -- "是" --> N["由 标题树 + L2 各节摘要 无条件合成最新 L1 全文摘要 + 更新单条向量"]
```

#### Smart L2 核心防误报（省调用）与防漏报（保准确）设计要点

1. **三道防误报机制（把无效重摘要压到最低）**：
   - **L0 非语义噪音免疫**：除空白、空行、标点全半角、表格对齐空格外，自动剥离普通链接与图片路径（`![图注](path-hash.png)` → `![图注]`，白板裁边或附件重命名不重算）、剥离散文加粗高亮符（Obsidian 阅读时随手给句子加 `**重点**` 不重算）、忽略围栏代码块内的纯注释行修改（`# ...` / `// ...`）。
   - **两阶段认领与模糊搬移对齐（Two-Pass Claiming & Fuzzy Move Match）**：
     - **Pass 1** 先认领同路径精确匹配和跨路径精确哈希匹配；
     - **Pass 2** 对既改了 `H3` 标题/顺序、又顺手改了几个错字的小节，在**尚未被认领的旧小节池**中按剥离公共前后缀后的精确相似度寻找最佳配对（`>= 0.88`），避免“路径变 + 哈希变”双重失配，且被认领的旧小节不会被误判为“小节删除”去惊动 L1。
   - **成语白名单防假阴性否定**：在检测中文否定词前，先掩码过滤 `非常 / 非凡 / 不同 / 不少 / 不断 / 不过 / 不仅 / 不论 / 不妨 / 不得不 / 无论 / 无数` 等非否定高频固定搭配，避免把“非常稳定 → 十分稳定”误判为极性翻转。

2. **四类语义红线守卫（一票否决微改容忍，杜绝关键结论漏更）**：
   当新旧文本相似度 `>= 0.88` 时，对比四类硬核语义指纹（`has_redline_change`），任一变化立即强制重算：
   - **极性与否定词（`polarity`）**：`不 / 并非 / 不再 / 不能 / 禁止 / 无需 / 未 / 没有` 及 `not / never / True / False / enable / disable / must / only` 增删或翻转；
   - **数值与指标（`numbers`）**：数字、百分比、加速比倍数（`3.2x`）、科学计数法、版本号（`v2.1`）、精度标识（`FP8` / `BF16` / `INT8`）变化；
   - **数学公式（`math`）**：行内 `$...$` 与行间 `$$...$$` 公式主体变化；
   - **代码逻辑与关系算符（`code_and_ops`）**：围栏代码非注释语句、行内代码 `` `identifier` ``、比较/推导符号（`>=` / `<=` / `!=` / `->`）变化。

3. **锁定锚点防“温水煮青蛙”累积漂移**：
   所有走微改容忍复用的小节，一律保持 `anchor_norm_text` 锁定为上次真正调 LLM 生成摘要时的基准文本；若连续多次各改 3% 累计偏离超过 12%，下次自动越过 `0.88` 阈值触发重算。

---

## 5. 全生命周期自动化闭环设计

系统不保留任何自定义后台守护进程，完全借助成熟的 **Agent 定时任务 + Git Hooks + Agent SessionStart Hook** 协同运转：

### 5.1 周期性自动归档提交（Agent Scheduled Automation）
- **机制**：使用 Agent 内置的定时任务（`sidecar.json` / `"builtin": "schedule"`，例如 `Hourly` 每小时巡检）；
- **职责**：定时检查知识库 Vault 的 `git status --porcelain -- docs/`：
  - 若无未提交变更，静默结束；
  - 若用户在 Obsidian 中新增、编辑或删除了笔记/附件，Agent 自动阅读变更概览，生成清晰的语义化 Commit Message 并执行 `git add` + `git commit`（可选推送到远端备份）。

### 5.2 零侵入自动增量索引（Git `post-commit` / `post-merge` / `post-checkout`）
- **机制**：`aiwiki init`（或 `aiwiki hooks install`）在 `.git/hooks/` 中幂等安装三枚钩子；
- **职责**：每当手动提交或上述定时任务完成 `git commit`（以及 `git pull` / 切分支）且触及 `docs/**/*.md` 时，`post-commit` 自动执行 `aiwiki index -o <vault> --quiet`；
- **零污染特性**：由于输出仅写入被 `.gitignore` 忽略的 `.aiwiki/index.db`，钩子完全不需要反向修改工作区文件或追加二次 Commit，离线或 API 异常时仅告警放行（设 `AIWIKI_HOOK_STRICT=1` 可改为严格阻断）。

### 5.3 会话启动动态馆藏雷达（Agent `SessionStart` Hook）
- **痛点**：仅靠 `SKILL.md` 的静态描述时，LLM 不知道知识库路径，也不知道库内有哪些领域笔记，跨工程提问时往往想不到去查知识库。
- **机制**：通过 `aiwiki hooks install-agent -o <vault> --target agy-global`（或 `claude-global`）挂载 `SessionStart` 钩子，每次新会话启动时运行 `aiwiki session-start`：
  - 直接查 SQLite（`< 10ms`、零网络），生成一段严格控制在 **~200 tokens 内**的系统提示；
  - 动态包含：**知识库路径 + 文档总数 + 目录分布 + Top 高频 `tags` + 代表文档标题**（提供足够的“馆藏嗅觉”，上千篇文档也不膨胀），以及绑定了 `-o <vault>` 的 **L1 / L2 / L3 三步 CLI 调用指令**。

---

## 6. 代码仓结构、接口契约与便携 Skills

### 6.1 代码仓目录结构
```text
<repo-root>/
├── DESIGN.md                    # 架构设计单一事实源（本文档）
├── AIWIKI_GUIDE.md              # 安装、CLI 与自动化配置手册
├── pyproject.toml               # 极简依赖：typer, rich, pyyaml, python-dotenv, jieba, openai
├── aiwiki/
│   ├── errors.py / settings.py / fs_utils.py # 领域异常、配置分层、路径校验与 O(1) 媒体去重/文件锁
│   ├── parsing/                              # 代码块感知标题树解析、L0 归一化、红线守卫与章节寻址
│   ├── providers/                            # LLM 与向量嵌入 Protocol 注册表（重试、并发限流、echo/flaky/hash）
│   ├── storage/                              # SQLite WAL 持久化存储与 Schema 版本迁移（v2 + index_meta）
│   ├── search/                               # jieba BM25 与向量余弦/RRF 混合检索（可选 numpy 加速）
│   ├── indexing/                             # 并行级联更新、防抖匹配器与单篇失败隔离流水线
│   ├── views/                                # L1 catalog、L2 outline、L3 section/line read 视图
│   ├── vault/                                # Vault 初始化、媒体归档、写入/Patch、确定性 Lint、Git/SessionStart 钩子
│   └── cli/                                  # 无状态 CLI 统一入口（支持 --vault/-V 与 --output/-o）
├── skills/                      # 便携 Agent Skills（共享 skills/markdown-spec.md，复用 aiwiki 核心库）
│   ├── markdown-spec.md         # 极简自由目录 Markdown 规范契约
│   ├── aiwiki-read/             # 渐进式披露（L1 -> L2 -> L3）阅读 Skill
│   ├── aiwiki-import-pdf/       # PDF 去噪解析（剥离参考文献/附录、提取配图）与四段式精读导入 Skill
│   ├── aiwiki-import-feishu/    # 飞书文档高速导入（feishu_lib 模块化，白板裁边、富表格保留）与批量重导 Skill
│   ├── aiwiki-import-web/       # 网页文章清洗、配图本地化与规范导入 Skill
│   └── aiwiki-export-feishu/    # 单篇高保真 / 多篇渐进式检索合成导出飞书文档 Skill
└── tests/                       # 单元与 subprocess E2E 测试套件（目标 >=95% 分支+语句覆盖率）
```

### 6.2 CLI 核心命令契约
| 层级 / 类别 | 命令 | 作用说明 |
|---|---|---|
| **L1 全局目录** | `aiwiki catalog [-p <dir>] [--markdown] [--json]` | 从 SQLite 查看全部文档的 L1 摘要、原文路径、字数与 H2 结构 |
| **L1 混合检索** | `aiwiki search <query> [-m hybrid\|semantic\|keyword] [-p <dir>] [-k N] [--json]` | 仅对 L1 全文摘要做向量 + BM25 混合检索，定位目标文档路径 |
| **L2 结构披露** | `aiwiki outline <path> [--auto-index] [--json]` | 输出文档完整标题骨架 + H3/长H2 摘要 + 各节唯一路径、行号与字数 |
| **L3 原文精读** | `aiwiki read <path> [-s "H2 > H3"] [-l START-END] [--json]` | 按层级路径、行号区间或整篇读取原始 Markdown |
| **并行增量索引** | `aiwiki index [-w 6] [--full] [-p <path>] [--dry-run] [--quiet] [--json]` | 按文档并行执行 `L3 → Smart L2 → L1` 级联更新并写入 SQLite |
| **写入与媒体** | `aiwiki write <path> [-f <file> \| --content "..."] [--patch] [--no-index]`<br>`aiwiki media put <path-or-url> -b <bucket>` | 自由路径规范化写入（默认单篇联动 `index`；批量导入传 `--no-index`）、附件去重归档 |
| **校验与初始化** | `aiwiki init [-o <vault>] [--no-hooks]`<br>`aiwiki lint [--fix-links]` / `aiwiki vault` | 初始化 Vault、检查/自动修复断链与缺失附件、唤起 Obsidian |
| **生命周期钩子** | `aiwiki hooks <install\|uninstall\|status>`<br>`aiwiki hooks <install-agent\|uninstall-agent> [-t agy-global\|claude-global]`<br>`aiwiki session-start [-f agy\|claude\|plain]` | 管理 Git 自动索引钩子与 Agent `SessionStart` 动态馆藏雷达钩子 |

---

## 7. 当前进度与后续迭代路线（Step-by-Step Roadmap）

- [x] **里程碑 1 — 核心瘦身与三级渐进式披露底座**：移除旧一致性引擎、Qdrant、Daemon、MCP 及 `zone/wiki` 预设分区；落地 SQLite 存储、`catalog / search / outline / read` 与 47 项自动化测试。
- [x] **里程碑 2 — 并行级联防抖与双端钩子**：落地单文档并行 `L3 → Smart L2 → L1` 级联更新、零侵入 Git `post-commit` 钩子与 `SessionStart` 动态馆藏雷达钩子。
- [ ] **下一步迭代 1 — 真实 Vault 迁移与摘要 Prompt 调优**：在真实知识库（如 `wiki-llm-infra` 或日常 Obsidian Vault）上跑通首次全量 `aiwiki index`，检验并微调 L2/L1 摘要密度、折叠字数阈值（`250 / 350` 字）与 `SessionStart` 雷达展示效果。
- [ ] **下一步迭代 2 — 落地每小时自动 Git Commit 定时任务**：确定目标 Vault 路径与具体触发时间点后，配置并测试运行 Agent Scheduled Automation（自动提交笔记变更 → 联动 `post-commit` 更新 SQLite 摘要库）。
- [ ] **下一步迭代 3 — 按实际使用反馈微调体验**：例如检索权重调优、大文档子章节展开体验、导入/导出 Skills 实战打磨等。
