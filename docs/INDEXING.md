# `aiwiki/indexing` 模块架构与执行流文档

> 说明：用户在命令行中使用的 `aiwk index` 入口，对应的实际 Python 包目录为 [`aiwiki/indexing/`](file:///Users/bytedance/code/mem0/aiwiki/indexing/__init__.py)。本文档以仓库源码为唯一信源，系统梳理该模块的代码结构、架构设计、主要执行流、文档生命周期状态流转以及复杂分支逻辑。

---

## 1. 模块简介

[`aiwiki/indexing`](file:///Users/bytedance/code/mem0/aiwiki/indexing/__init__.py) 是 AIWiki 的**并行增量索引引擎**，负责将磁盘上的 Markdown 文档（L3 原文）逐级提取、防抖匹配并持久化为 SQLite（`.aiwiki/index.db`，常量 [`INDEX_DB_REL_PATH`](file:///Users/bytedance/code/mem0/aiwiki/storage/sqlite_store.py#L15)）中的 **L2 章节摘要/向量** 与 **L1 全文摘要/向量/BM25 画像**，从而支持渐进式披露阅读（`catalog` / `outline` / `read`）与混合检索（`search`）。

### 核心特性

1. **四阶段锁分离管线（[`pipeline.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/pipeline.py)）**：
   - **Phase 1（`_phase1_snapshot`）**：在短暂文件锁 `.aiwiki/index.lock`（`dry_run` 或库尚不存在时不加锁）下扫描磁盘与 SQLite 状态，构建内存快照。
   - **Phase 2（`_phase2_compute`）**：完全**无锁**的多线程并行计算（LLM 摘要与 Embedding 向量生成），避免长耗时网络请求阻塞其他读取或写入操作。
   - **Phase 3（`commit_phase3`）**：重新获取短暂 `.aiwiki/index.lock`，基于 Phase 1 记录的 `file_sha` 执行乐观并发校验（`read_live_doc_sha`）后原子落盘。
   - **Phase 4（`reconcile_vault_index`）**：仅在全库模式（`paths is None`）下运行，用于清理并发删除、孤立章节/FTS 记录、发现并发新增或变更文档并完成保底对齐。
2. **L2 章节防抖与语义红线否决（[`antichurn.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/antichurn.py) + [`redline.py`](file:///Users/bytedance/code/mem0/aiwiki/parsing/redline.py)）**：
   - 通过四遍匹配（`Pass 1 / 1a / 1b / 2`）识别未改写、短节直出、精确搬移、微改防抖和跨路径模糊搬移。
   - 对通过三层文本相似度剪枝（默认相似度阈值 `0.88`、长度变化上限 `0.15`）的章节，进一步进行四类**语义红线检测**（`polarity` 极性词、`numbers` 数值/精度/版本、`math` 公式、`code_and_ops` 代码块/行内代码/关系运算符），任一类别变化即否决防抖并强制重算摘要。
3. **两阶段文档搬移/重命名/覆盖检测（[`moves.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/moves.py)）**：
   - 先通过整篇 `file_sha256` 精确匹配搬移与覆盖搬移，再通过 L2 小节签名重叠率（`_MIN_OVERLAP_RATIO = 0.6`）贪心匹配修改后搬移的文档，保留历史章节与全文缓存。
4. **Skipped 文档向量自愈（[`healing.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/healing.py)）**：
   - 对内容 SHA 未变因而跳过摘要重算的文档，自动检测 Embedding Provider/Model/维度签名（`embed_sig`）或向量字节长度（`4 * sig_dims`）是否漂移，并对 L1 文档及 L2 章节向量执行增量补算。
5. **多级降级摘要（[`summarizers.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/summarizers.py)）**：
   - L2 采用「分批 JSON 摘要 → 缺失项单节同步文本摘要 → 确定性抽取摘要（`fallback_extractive_summary`）」三级降级；L1 采用「超短文档直出 → JSON 摘要 → 同步文本摘要 → 抽取摘要」降级，并计算 `summary_sig` 检测模型/Prompt 漂移。
6. **灵活执行模式与错误隔离（[`models.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/models.py)）**：
   - 支持 `full`（强制全量）、`dry_run`（只读诊断不落盘）、`paths`（指定路径增量）、`workers`（线程池并发度）、`on_progress`（进度回调），并通过 `map_isolated` 实现单文档异常隔离。

### 对外导出与外部调用方

- **对外统一导出**（[`aiwiki/indexing/__init__.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/__init__.py#L8-L47)）：通过 `_EXPORTS` 与 `__getattr__` 实现**惰性导入**，共暴露 14 个符号：`DocWorkResult`、`IndexStats`、`SectionMatcher`、`check_similarity_threshold`、`clean_one_line_summary`、`default_batch_section_summarizer`、`default_doc_summarizer`、`fallback_extractive_summary`、`get_summary_signature`、`index_vault`、`is_minor_text_edit`、`process_single_document`、`render_index_output`、`text_similarity`。
- **外部调用入口**：
  - [`aiwiki/cli/write_cmds.py`](file:///Users/bytedance/code/mem0/aiwiki/cli/write_cmds.py#L140-L201)：Typer `aiwk index` 命令，带 Rich 进度条（TTY 且非 `quiet`/`json`/`dry_run` 时）及 `render_index_output` 结果渲染。
  - [`aiwiki/entry.py`](file:///Users/bytedance/code/mem0/aiwiki/entry.py#L364-L384)：`_run_index_fast` 快速路径，在非 TTY、`-q`、`--json` 或 `--dry-run` 等场景下绕过 Typer 直接调用 `index_vault` 与 `render_index_output`。
  - [`aiwiki/vault/writer.py`](file:///Users/bytedance/code/mem0/aiwiki/vault/writer.py#L228-L230)：写入文档后自动触发单文档增量索引 `index_vault(vault, paths=[rel_path])`。
  - [`aiwiki/views/outline.py`](file:///Users/bytedance/code/mem0/aiwiki/views/outline.py#L32-L162)：查看大纲时按需调用 `index_vault(vault, paths=[rel_path])` 并复用 `fallback_extractive_summary`。

---

## 2. 代码结构

[`aiwiki/indexing/`](file:///Users/bytedance/code/mem0/aiwiki/indexing/__init__.py) 目录共包含 **12 个 Python 源文件**：

```text
aiwiki/indexing/
├── __init__.py       # 惰性导出门面（14 个公共符号）
├── models.py         # 管线数据模型、上下文、隔离并发工具与纯函数
├── pipeline.py       # 顶层四阶段编排器（index_vault）
├── discovery.py      # Phase 1 目标发现、SHA 比对与 WorkItem 构建
├── moves.py          # 两阶段文档搬移/重命名/覆盖匹配器
├── runner.py         # 并行错误隔离的任务调度封装
├── doc_processor.py  # 单文档 L3 -> 防抖 -> L2 -> L1 级联处理
├── antichurn.py      # L2 章节四遍防抖匹配、三层相似度剪枝与统计计数器
├── summarizers.py    # L2/L1 多级降级摘要器与 Prompt/模型签名计算
├── healing.py        # Skipped 文档 L1/L2 过期或缺失向量自愈
├── commit.py         # Phase 3 乐观校验提交、index_meta 持久化与 Rich 渲染
└── reconcile.py      # Phase 4 全库保底对齐与修复
```

### 文件职责明细表

| 文件路径 | 核心类 / 函数 | 作用说明 |
| :--- | :--- | :--- |
| [`aiwiki/indexing/__init__.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/__init__.py) | `_EXPORTS`、`__all__`、`__getattr__` | 对外暴露 14 个公共 API，按需动态 `import_module`，避免 CLI/轻量路径过早加载重量级依赖。 |
| [`aiwiki/indexing/models.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/models.py) | `DocWorkResult`、`WorkItem`、`IndexRunContext`、`ReconcileSummary`、`empty_reconciled_payload`、`map_isolated`、`read_live_doc_sha`、`is_doc_summary_stale`、`build_section_embed_input` | 定义管线内部与输出数据结构，并提供线程隔离映射（`map_isolated`）、精确大小写磁盘 SHA 读取、摘要签名陈旧判断、L2 向量输入拼接等基础工具。 |
| [`aiwiki/indexing/pipeline.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/pipeline.py) | `index_vault`、`_Phase1`、`_Outcome`、`_build_context`、`_phase1_snapshot`、`_phase2_compute`、`_finalize_dry_run`、`_finalize_commit`、`embed_text`、`embed_texts` | 整个索引管线总控入口：组装 `IndexRunContext`，串起 Phase 1~4，按 `max_w` 与文档长度降序（LPT）调度工作项，汇总并输出最终结构化字典；惰性封装 `providers.embeddings`。 |
| [`aiwiki/indexing/discovery.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/discovery.py) | `discover_targets`、`prepare_work_items`、`read_fresh_work_items` | 负责 Phase 1 扫描（指定 `paths` 或全库 `iter_indexable_docs` 与 `list_catalog_items` 差集）、CRLF 归一化读取、SHA-256 计算、跳过未变文档、过滤进入待处理的 `WorkItem`（含 Phase 4 `read_fresh_work_items`）。 |
| [`aiwiki/indexing/moves.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/moves.py) | `match_moved_docs`、`_SigOpts`、`_move_rank`、`_bind_move`、`_match_exact_sha_group`、`_doc_section_profile`、`_build_deleted_section_profiles`、`_overlap_ratio`、`_score_overlap_pairs`、`_match_section_overlap_moves`、`_index_by_sha` | 两阶段文档搬移检测：第一阶段基于整篇 `file_sha256` 匹配新增及覆盖目标；第二阶段解析新文档为 `FoldUnit` 并计算与已删除文档 L2 小节的重叠字符比（`>= 0.6`），按全局最优贪心绑定 `moved_from`。 |
| [`aiwiki/indexing/runner.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/runner.py) | `run_work_items` | 将待处理 `WorkItem` 列表与历史 `old_secs` 绑定，通过 `map_isolated` 在多线程或串行模式下安全调用 `process_single_document`。 |
| [`aiwiki/indexing/doc_processor.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/doc_processor.py) | `process_single_document`、`_read_normalized`、`_summarize_dirty_units`、`_compute_l1`、`_populate_section_embeddings`、`_run_l1_and_sections`、`_build_doc_record` | 单文档无锁级联流水线：解析文档树 → 调用 `SectionMatcher` → 摘要脏小节 → 计算 L1 摘要/向量（与 L2 章节向量并发重叠）→ 构建 `bm25_profile` 与 `DocRecord`。 |
| [`aiwiki/indexing/antichurn.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/antichurn.py) | `SectionMatcher`、`IndexStats`、`text_similarity`、`check_similarity_threshold`、`is_minor_text_edit`、`_strip_common_affixes` | L2 章节防抖核心：执行 Pass 1/1a/1b/2 四遍匹配、前后缀剥离 + `SequenceMatcher` 三级上界剪枝、调用 `has_redline_change` 否决关键语义变更，维护原始锚点文本防止渐进漂移。 |
| [`aiwiki/indexing/summarizers.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/summarizers.py) | `default_batch_section_summarizer`、`_summarize_section_batch`、`_summarize_single_section`、`_build_section_batches`、`default_doc_summarizer`、`get_summary_signature`、`clean_one_line_summary`、`fallback_extractive_summary`、`_truncate_head_tail`、`chat_json`、`chat_text_sync` | L2 批量/单节与 L1 全文摘要器；包含基于字符预算的批次切分、头尾截断（65%/35%）、多级 LLM 降级兜底、前缀清洗以及 `summary_sig` 签名生成；惰性封装 `providers.llm`。 |
| [`aiwiki/indexing/healing.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/healing.py) | `compute_auto_heal_updates`、`_select_stale_doc_targets`、`_select_stale_section_jobs`、`_heal_doc_embeddings`、`_heal_section_embeddings` | 针对 Phase 1 中被跳过（SHA 未变）但 Embedding 签名、元数据或向量字节长度不匹配的文档与章节，并行重新生成 L1 与 L2 向量（按文档维度隔离错误）。 |
| [`aiwiki/indexing/commit.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/commit.py) | `commit_phase3`、`_commit_computed`、`commit_doc_result`、`_apply_heal_updates`、`commit_index_meta_if_clean`、`render_index_output` | Phase 3 SQLite 写事务提交：清理实时已删文档、逐篇检查实时磁盘 SHA 后调用 `move_doc` 或 `upsert_doc`、批量写入自愈向量、在安全条件满足时写入 `index_meta`，并负责 CLI 的 Rich 输出格式化。 |
| [`aiwiki/indexing/reconcile.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/reconcile.py) | `reconcile_vault_index`、`_Phase4Scan`、`_scan_and_prune_phase4`、`_pair_missing_with_extra`、`_detect_sha_mismatches`、`_collect_rebuild_items`、`_commit_reconciled_results` | Phase 4 全库保底对齐：处理 Phase 2 期间外部新增、删除、改名或修改导致的索引不一致，清理孤立章节与 FTS 行，并在彻底干净时更新 `index_meta`。 |

### 核心配置参数与返回结构

#### 配置项（源自 [`aiwiki/settings.py`](file:///Users/bytedance/code/mem0/aiwiki/settings.py#L192-L230)）

- **`IndexingSettings` 默认值**：
  - `min_h3_summary_chars = 250`（H3 子树需摘要字符阈值）
  - `min_direct_summary_chars = 350`（H2 直属正文需摘要字符阈值）
  - `short_doc_direct_summary_chars = 180`（超短文档跳过 LLM 摘要字符阈值）
  - `minor_edit_similarity_min = 0.88`（防抖最小文本相似度）
  - `minor_edit_len_delta_max = 0.15`（防抖允许最大长度变化比）
  - `section_batch_max_chars = 6000`（单批章节摘要最大字符预算）
  - `section_batch_max_items = 3`（单批章节摘要最大小节数）
  - `default_workers = 12`（默认并发文档线程数）
- **`ProviderSettings` 关联字段**：`llm_provider`、`llm_model`、`llm_concurrency = 16`、`embed_provider`、`embed_model`、`embed_dims = 2048`。

#### `index_vault` 返回字典结构（[`pipeline.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/pipeline.py#L263-L274)）

| 字段 | 类型 | 含义 |
| :--- | :--- | :--- |
| `vault_root` / `db_path` | `str` | Vault 绝对路径与 `.aiwiki/index.db` 路径 |
| `dry_run` / `full` / `workers` | `bool` / `bool` / `int` | 运行模式与实际使用的工作线程数（无任务时为 `0`） |
| `created` / `updated` / `deleted` / `skipped` | `list[str]` | 各类状态文档的有序相对路径列表 |
| `moved` | `list[dict[str, str]]` | 搬移记录列表，每项为 `{"from": ..., "to": ...}` |
| `reembedded` | `list[str]` | Phase 2 向量自愈更新了 L1 向量的 skipped 文档路径 |
| `reconciled` | `dict[str, Any]` | `ReconcileSummary.to_dict()`（`deleted`、`created`、`moved`、`rebuilt`、`orphan_sections_purged`、`orphan_fts_purged`） |
| `failed` | `list[dict[str, str]]` | 失败记录列表，每项为 `{"path": ..., "error": ...}` |
| `warnings` | `list[str]` | 乐观并发校验发现磁盘变更而跳过落盘的告警列表 |
| `l1_refreshed` / `l1_reused` | `list[str]` | L1 摘要被重新生成 vs 被复用的文档路径列表 |
| `stats` | `dict[str, int]` | `IndexStats.to_dict()` 统计计数器 |

---

## 3. 模块架构图与各子模块简介

```mermaid
flowchart TD
    Caller["外部调用方: cli/write_cmds, entry, vault/writer, views/outline"] --> Init["__init__.py (惰性导出门面)"]
    Init --> Pipeline["pipeline.py: index_vault 总控编排"]

    subgraph P1["Phase 1: 快照发现与搬移绑定"]
        Discovery["discovery.py: discover_targets / prepare_work_items"]
        Moves["moves.py: match_moved_docs"]
        Discovery --> Moves
    end

    subgraph P2["Phase 2: 无锁并行计算"]
        Runner["runner.py: run_work_items"]
        DocProc["doc_processor.py: process_single_document"]
        AntiChurn["antichurn.py: SectionMatcher / IndexStats"]
        Summarizers["summarizers.py: L2 与 L1 多级降级摘要"]
        Healing["healing.py: compute_auto_heal_updates"]
        Runner --> DocProc
        DocProc --> AntiChurn
        DocProc --> Summarizers
    end

    subgraph P34["Phase 3 & 4: 提交与保底对齐"]
        Commit["commit.py: commit_phase3 / commit_index_meta_if_clean / render_index_output"]
        Reconcile["reconcile.py: reconcile_vault_index"]
        Reconcile --> Commit
        Reconcile --> Discovery
        Reconcile --> Moves
        Reconcile --> Runner
    end

    Models["models.py: WorkItem / DocWorkResult / IndexRunContext / map_isolated"]

    Pipeline --> P1
    Pipeline --> P2
    Pipeline --> P34
    P1 -.-> Models
    P2 -.-> Models
    P34 -.-> Models

    subgraph Ext["外部基础模块"]
        Parsing["aiwiki.parsing: parse_document_tree / has_redline_change"]
        Search["aiwiki.search: build_bm25_profile / build_l1_embed_input / pack_embedding"]
        Providers["aiwiki.providers: chat_json / chat_text_sync / embed_text / embed_texts"]
        Storage["aiwiki.storage: IndexStore (.aiwiki/index.db)"]
        FsUtils["aiwiki.fs_utils: file_lock / iter_indexable_docs / sha256_text"]
        Settings["aiwiki.settings: Settings / IndexingSettings / ProviderSettings"]
    end

    Pipeline --> FsUtils
    Pipeline --> Settings
    Pipeline --> Storage
    Moves --> Parsing
    DocProc --> Parsing
    DocProc --> Search
    AntiChurn --> Parsing
    Summarizers --> Providers
    Pipeline -. "embed_text / embed_texts" .-> Providers
    Healing --> Search
    Commit --> Storage
    Commit --> FsUtils
    Reconcile --> Storage
    Reconcile --> FsUtils
```

### 各子模块与架构关键设计简介

- **门面与编排层（`__init__.py`、`pipeline.py`）**：
  - `__init__.py` 以及 `pipeline.py`（`embed_text` / `embed_texts`）和 `summarizers.py`（`chat_json` / `chat_text_sync`）均采用**惰性导入**设计，确保 `aiwk` CLI 启动或执行 `--dry-run`/非默认函数注入测试时不触发 `openai` 等重型客户端模块的导入。
  - **锁分离原则**：`.aiwiki/index.lock` 仅在 Phase 1 读取快照（`dry_run` 或数据库未创建时跳过）、Phase 3 写提交、Phase 4a 扫描清理、Phase 4c 对齐提交四个极短窗口内持有；Phase 2 与 Phase 4b 的全部网络/CPU 密集计算均无锁执行。
  - **LPT 任务调度**：当 `max_w > 1` 且待处理项超过 1 篇时，Phase 2 在提交线程池前按 `normalized_raw` 长度降序排列（`-len(it.normalized_raw)`），优先处理长文档以减少线程池长尾等待。
- **发现与搬移层（`discovery.py`、`moves.py`）**：
  - 将“全库扫盘 vs 指定路径”“新增/修改判定”“基于 SHA 与小节重叠率的跨路径搬移绑定”完全留在 Phase 1 内存快照阶段完成，保证 Phase 2 各工作线程只面对自包含的不可变 `WorkItem`。
- **单文档处理与防抖层（`runner.py`、`doc_processor.py`、`antichurn.py`、`summarizers.py`）**：
  - `runner.py` 复用 `models.map_isolated` 提供单文档错误隔离与进度回调；`doc_processor.py` 负责 L3 → L2 → L1 级联编排，并在真实执行批量向量化时用 1 个子线程将 L1 摘要/向量与 L2 章节批量向量重叠执行；`antichurn.py` 负责小节级复用与红线否决；`summarizers.py` 封装重试降级链。
- **自愈、提交与对齐层（`healing.py`、`commit.py`、`reconcile.py`）**：
  - `healing.py` 补全被跳过文档因模型配置切换产生的陈旧向量；`commit.py` 实现盘面二次校验落盘和 `index_meta` 安全提交；`reconcile.py` 为全库扫描兜底，消除并发读写窗口产生的遗漏或孤立数据。

---

## 4. 主要执行流、状态流转与复杂分支详解

### 4.1 主执行流：`index_vault` 四阶段管线时序图

```mermaid
sequenceDiagram
    autonumber
    actor Caller as "调用方 (CLI / Writer / Outline)"
    participant Pipe as "pipeline.index_vault"
    participant Disc as "discovery / moves"
    participant Lock as "file_lock + IndexStore"
    participant Proc as "runner -> doc_processor"
    participant Heal as "healing"
    participant Commit as "commit"
    participant Rec as "reconcile"

    Caller->>Pipe: "index_vault(vault_root, paths, full, dry_run, workers, ...)"
    Pipe->>Pipe: "_build_context(): 解析 Settings, 构造函数与 embed_sig/summary_sig"

    rect rgb(240, 248, 255)
        Note over Pipe,Lock: "Phase 1: 短暂锁读快照 (dry_run 或 DB 不存在时不加锁)"
        Pipe->>Lock: "进入 read_lock + IndexStore(create_if_missing=False)"
        Pipe->>Disc: "discover_targets(vault, store, paths)"
        Lock-->>Disc: "existing_docs, meta = store.get_meta()"
        Pipe->>Disc: "prepare_work_items() -> work_items, skipped_docs, dirty_failed, phase1_shas"
        Pipe->>Disc: "match_moved_docs() -> 绑定 moved_from, claimed_deleted"
        Lock-->>Pipe: "查询 old_secs 与 skipped_secs (若需要自愈), 释放 read_lock"
    end

    rect rgb(245, 255, 245)
        Note over Pipe,Heal: "Phase 2: 无锁并行计算 (按文档长度降序 LPT 调度)"
        Pipe->>Proc: "run_work_items(ctx, work_items, old_secs, max_w, failed, on_progress)"
        Proc-->>Pipe: "computed: list[(WorkItem, DocWorkResult)]"
        opt "not dry_run and use_default_embed and skipped_docs"
            Pipe->>Heal: "compute_auto_heal_updates(ctx, skipped_docs, skipped_secs, meta)"
            Heal-->>Pipe: "heal_doc_updates, heal_sec_updates, heal_failed"
        end
    end

    alt "dry_run == True"
        Pipe->>Pipe: "_finalize_dry_run(): 仅聚合内存统计与 empty_reconciled_payload()"
    else "dry_run == False"
        rect rgb(255, 248, 240)
            Note over Pipe,Commit: "Phase 3: 短暂锁写提交"
            Pipe->>Commit: "commit_phase3(...)"
            Commit->>Lock: "进入 index.lock + IndexStore(create_if_missing=True)"
            Commit->>Lock: "校验 live_deleted 后 delete_docs()"
            loop "遍历 computed_results"
                Commit->>Commit: "read_live_doc_sha() 乐观并发校验"
                alt "disk_sha == None 或 != item.file_sha"
                    Commit->>Commit: "记录 stale_paths 与 stale_warnings (跳过落盘)"
                else "校验通过"
                    Commit->>Lock: "commit_doc_result(): move_doc 或 upsert_doc"
                end
            end
            Commit->>Lock: "_apply_heal_updates(): 批量写入自愈 L1/L2 向量"
            opt "paths is not None and 无 dirty/heal_failed and 无 stale_warnings"
                Commit->>Lock: "commit_index_meta_if_clean(paths=paths)"
            end
            Commit-->>Pipe: "释放写锁, 返回 deleted, moved, reembedded, warnings, stale_paths"
        end

        opt "paths is None (全库模式)"
            rect rgb(253, 245, 255)
                Note over Pipe,Rec: "Phase 4: 全库保底对齐"
                Pipe->>Rec: "reconcile_vault_index(protected = already_failed | stale_paths)"
                Rec->>Lock: "Step 4a: _scan_and_prune_phase4() (加锁扫描/删多余/清孤立/检SHA)"
        opt "not early_done"
            Rec->>Proc: "Step 4b: run_work_items() 无锁重建缺失或SHA不一致文档"
            Rec->>Lock: "Step 4c: _commit_reconciled_results() 二次校验SHA并落盘"
        end
                Rec-->>Pipe: "ReconcileSummary, rec_failed"
            end
        end
    end

    Pipe-->>Caller: "返回结构化索引结果字典"
```

#### `index_meta` 安全提交规则（[`commit_index_meta_if_clean`](file:///Users/bytedance/code/mem0/aiwiki/indexing/commit.py#L14-L52)）

`index_meta` 表用于持久化全局 `embed_provider` / `embed_model` / `embed_dims` 与 `summary_sig`，其写入受到严格保护，避免局部运行或失败污染全局基线：
1. **指定路径增量（`paths is not None`）**：仅当 `dirty_failed + heal_failed` 为空且无 `stale_warnings` 时，才在 Phase 3 尝试检查并提交：
   - **Embedding 元数据**：需全库 `list_search_records()` 中所有文档均满足 `d.embed_sig == ctx.embed_sig` 且 `embedding_blob` 为 `None` 或长度等于 `4 * sig_dims`。
   - **Summary 元数据**：仅当 `prev_meta_summary_sig` 为空或与本次相同，或全库所有文档的 `d.summary_sig == ctx.summary_sig` 时才写入。
2. **全库运行（`paths is None`）**：Phase 3 不提交 `index_meta`，而是推迟到 Phase 4（`_scan_and_prune_phase4` 的 `early_done` 分支或 `_commit_reconciled_results` 结尾），且必须满足 `not prior_failed and not rec_failed and not stale_warnings` 才以 `paths=None` 提交。

---

### 4.2 文档索引生命周期与状态流转

> 说明：源码中并未显式定义状态机类（FSM），以下状态图严格依据文档在 Phase 1 → Phase 2 → Phase 3 → Phase 4 中的条件分支、保护集合与最终输出桶归类（`skipped` / `created` / `updated` / `moved` / `deleted` / `reembedded` / `failed` / `warnings` / `reconciled`）建模。

```mermaid
stateDiagram-v2
    [*] --> Discovered: "Phase 1: discover_targets() 发现磁盘路径或库中已删路径"

    Discovered --> DeletedQueued: "磁盘不存在且库中存在 (deleted_paths)"
    DeletedQueued --> Deleted: "Phase 3: exact_case_doc_exists() == False -> store.delete_docs()"
    DeletedQueued --> ReclaimedMove: "Phase 1: match_moved_docs() 匹配到新增/覆盖目标"

    Discovered --> Failed: "Phase 1: read_text() 异常 -> dirty_failed"
    Discovered --> Skipped: "not full and not doc_summary_stale and file_sha 未变"

    Skipped --> Reembedded: "Phase 2 (non-dry-run & default_embed): healing 更新 L1/L2 向量"
    Skipped --> Failed: "healing 过程中发生异常 -> heal_failed"

    Discovered --> QueuedWorkItem: "新增 / SHA 变化 / full=True / summary_sig 漂移"
    ReclaimedMove --> QueuedWorkItem: "绑定 existing_doc 与 moved_from"

    QueuedWorkItem --> Failed: "Phase 2: run_work_items() 抛出异常 -> dirty_failed"
    QueuedWorkItem --> ComputedResult: "Phase 2: process_single_document() 成功返回 DocWorkResult"

    ComputedResult --> StaleSkipped: "Phase 3: read_live_doc_sha() 缺失或 != file_sha"
    ComputedResult --> Moved: "Phase 3: moved_from != None 且旧路径磁盘已不存在 -> move_doc()"
    ComputedResult --> Created: "Phase 3: existing_doc == None, 或 moved_from 旧路径仍在磁盘 -> upsert_doc()"
    ComputedResult --> Updated: "Phase 3: existing_doc != None 且非搬移 -> upsert_doc()"

    StaleSkipped --> ProtectedPhase4: "加入 protected = already_failed_paths | stale_paths"
    Failed --> ProtectedPhase4: "同时通过 preserved_moved_from 保护搬移源行不被删"
    ProtectedPhase4 --> [*]

    Deleted --> [*]
    Reembedded --> [*]
    Moved --> [*]
    Created --> [*]
    Updated --> [*]
```

#### 关键状态流转说明与边界保护

| 流转路径 | 触发条件 / 守卫逻辑 | 关键代码位置 |
| :--- | :--- | :--- |
| `Discovered` → `Skipped` | `!full && !is_doc_summary_stale(...) && existing_doc != None && existing_doc.file_sha256 == file_sha` | [`discovery.py#L64-L72`](file:///Users/bytedance/code/mem0/aiwiki/indexing/discovery.py#L64-L72) |
| `Skipped` → `Reembedded` | `!dry_run && use_default_embed`，且 `embed_sig` / `meta` / `len(embedding_blob) != 4 * sig_dims` 任一漂移 | [`healing.py#L11-L58`](file:///Users/bytedance/code/mem0/aiwiki/indexing/healing.py#L11-L58) |
| `ComputedResult` → `StaleSkipped` | Phase 3 提交前 `read_live_doc_sha` 返回 `None` 或与 Phase 1 快照 `item.file_sha` 不等；跳过写入并发出 warning | [`commit.py#L92-L99`](file:///Users/bytedance/code/mem0/aiwiki/indexing/commit.py#L92-L99) |
| `ComputedResult` → `Moved` vs `Created` | 若 `res.moved_from` 在磁盘上已不存在（`not exact_case_doc_exists`），调 `store.move_doc` 归类 `moved`；若旧文件在 Phase 2 期间又被写回磁盘，则降级为 `store.upsert_doc` 并归类为 `created`，保留原路径记录 | [`commit.py#L70-L78`](file:///Users/bytedance/code/mem0/aiwiki/indexing/commit.py#L70-L78) |
| `Failed` / `StaleSkipped` → `ProtectedPhase4` | Phase 4 构建 `protected = already_failed_paths \| stale_paths` 与 `preserved_moved_from`，避免保底对齐阶段重复报错、误删未完成搬移的源索引行或覆盖刚发生并发修改的文档 | [`reconcile.py#L102-L116`](file:///Users/bytedance/code/mem0/aiwiki/indexing/reconcile.py#L102-L116) |

---

### 4.3 单文档级联处理流（`process_single_document`）

[`process_single_document`](file:///Users/bytedance/code/mem0/aiwiki/indexing/doc_processor.py#L201-L250) 是单篇文档的核心无锁计算函数，按 **L3 解析 → 防抖匹配 → L2 脏节摘要 → L1 摘要与 L2 向量并行计算 → BM25 与记录构建** 顺序执行：

```mermaid
flowchart TD
    Start(["process_single_document 入口"]) --> ReadSha["_read_normalized() + sha256_text()"]
    ReadSha --> CheckSkip{"!full and existing_doc != None and !is_relocated and SHA 一致?"}
    CheckSkip -- "是" --> RetSkip(["返回 status='skipped'"])
    CheckSkip -- "否" --> Parse["parse_document_tree(): 解析结构与 FoldUnits"]
    Parse --> Match["SectionMatcher(old_sections, has_existing_doc).match(fold_units)"]
    Match --> SumDirty["_summarize_dirty_units(): dry_run 填占位, 否则调 sec_sum_fn + fallback"]
    SumDirty --> CheckL1{"need_l1 = full or existing_doc==None or !doc_summary or dirty_units or deleted_keys or inline_substantive_changed?"}

    CheckL1 -- "是 (需要重算 L1)" --> L1Mode{"dry_run?"}
    L1Mode -- "是" --> L1Dry["返回 '[dry-run document summary]'"]
    L1Mode -- "否" --> L1Gen["doc_sum_fn() 生成 L1 摘要 + build_l1_embed_input() + emb_fn()"]

    CheckL1 -- "否 (尝试复用 L1)" --> L1Text{"短文档且 use_default_llm, 或空正文仅改标题?"}
    L1Text -- "是" --> L1RefreshTxt["更新为截断正文摘要或新标题"]
    L1Text -- "否" --> L1ReuseTxt["复用 existing_doc.doc_summary"]
    L1RefreshTxt --> L1EmbCheck{"dry_run? 或 embed_sig 匹配且 blob 长度有效?"}
    L1ReuseTxt --> L1EmbCheck
    L1EmbCheck -- "是" --> L1KeepBlob["复用 existing_doc.embedding_blob"]
    L1EmbCheck -- "否" --> L1ReEmb["调用 emb_fn() 重新生成 L1 向量"]

    SumDirty --> SecEmbCheck{"!dry_run and batch_emb_fn != None and ordered_sections 非空?"}
    SecEmbCheck -- "是 (并发重叠)" --> ParSec["ThreadPoolExecutor(1) 并行执行 _populate_section_embeddings()"]
    SecEmbCheck -- "否 (串行/跳过)" --> SeqSec["主线程执行 _populate_section_embeddings()"]

    L1Dry --> Join["汇总 L1 摘要/向量与 L2 章节列表"]
    L1Gen --> Join
    L1KeepBlob --> Join
    L1ReEmb --> Join
    ParSec --> Join
    SeqSec --> Join

    Join --> BuildRec["_build_doc_record(): build_bm25_profile() + 构造 DocRecord"]
    BuildRec --> Status{"is_relocated ? 'moved' : (existing_doc==None ? 'created' : 'updated')"}
    Status --> RetDoc(["返回 DocWorkResult"])
```

#### 关键细节
- **L1 与 L2 向量并行重叠（[`_run_l1_and_sections`](file:///Users/bytedance/code/mem0/aiwiki/indexing/doc_processor.py#L132-L176)）**：当非 `dry_run`、提供 `batch_emb_fn` 且存在章节时，会在 1 个 worker 的 `ThreadPoolExecutor` 中异步执行 `_populate_section_embeddings`，主线程同时执行 `_compute_l1`（可能调用 LLM 和 L1 embedding）；若主线程抛出异常，会取消 `sec_fut` 并向上抛出。
- **L2 章节向量复用条件（[`_populate_section_embeddings`](file:///Users/bytedance/code/mem0/aiwiki/indexing/doc_processor.py#L20-L50)）**：仅当 `not full and existing_doc is not None and existing_doc.embed_sig == embed_sig` 时，才允许复用章节已有非空 `embedding_blob`；需要重算的章节使用 `build_section_embed_input`（拼接 `heading_path`、摘要/原文以及最多 1200 字符原文片段）。
- **L1 复用时的短文档与空正文刷新（[`_compute_l1`](file:///Users/bytedance/code/mem0/aiwiki/indexing/doc_processor.py#L90-L100)）**：即使 `need_l1_refresh` 为 `False`，若 `use_default_llm and tree.char_count <= short_doc_max_chars` 会同步重新抽取短文摘要；若正文为空且旧摘要等于旧标题，会同步更新为新 `tree.title`。

---

### 4.4 L2 小节防抖四遍匹配与语义红线否决（`SectionMatcher.match`）

[`SectionMatcher.match`](file:///Users/bytedance/code/mem0/aiwiki/indexing/antichurn.py#L179-L350) 将当前文档切分出的 `FoldUnit` 与历史 `SectionRecord` 逐层比对，尽量复用未实质变更的摘要与向量，同时防止语义关键点被漏过：

```mermaid
flowchart TD
    Units(["输入: tree.fold_units"]) --> P1["Pass 1: _pass1_inline_and_exact_same_path()"]

    P1 -- "!unit.needs_summary (短节)" --> P1Short{"同 section_key 未被认领, 旧记录为短节, 且 anchor_norm_sha == norm_sha256?"}
    P1Short -- "是" --> ReuseShort["原地复用短节与 embedding_blob"]
    P1Short -- "否" --> PendingInline["加入 pending_inline"]

    P1 -- "unit.needs_summary (长节)" --> P1Long{"同 section_key 未被认领, 旧记录已摘要, 且 anchor_norm_sha == norm_sha256?"}
    P1Long -- "是" --> ReuseExact1["复用摘要与向量 (sections_reused_exact += 1)"]
    P1Long -- "否" --> PendingLong["加入 pending_long"]

    PendingInline --> P1a["Pass 1a: _pass1a_inline_exact_sha_moves()"]
    P1a --> P1aMatch{"未认领短节中存在相同 anchor_norm_sha?"}
    P1aMatch -- "是" --> ReuseInlineMove["跨路径复用短节与向量"]
    P1aMatch -- "否" --> P1aSubst{"同 key 旧记录存在且未认领?"}
    P1aSubst -- "是" --> P1aMinor{"has_existing_doc and !is_minor_text_edit()?"}
    P1aMinor -- "是" --> FlagInline1["inline_substantive_changed = True"]
    P1aMinor -- "否" --> KeepInline1["直接更新短节 (不触发 L1)"]
    P1aSubst -- "否 (全新短节)" --> P1aNew{"has_existing_doc?"}
    P1aNew -- "是" --> FlagInline2["inline_substantive_changed = True"]

    PendingLong --> P1b["Pass 1b: _pass1b_exact_sha_moves()"]
    P1b --> P1bMatch{"未认领已摘要旧节中存在相同 anchor_norm_sha 且 summary 非空?"}
    P1bMatch -- "是" --> ReuseExactMove["跨路径复用摘要与向量 (sections_reused_exact += 1)"]
    P1bMatch -- "否" --> StillPending["加入 still_pending"]

    StillPending --> P2["Pass 2: _pass2_minor_and_fuzzy_moves()"]
    P2 --> P2Same{"同 section_key 存在未认领已摘要旧节且有 anchor_norm_text?"}
    P2Same -- "是" --> SimSame{"check_similarity_threshold() >= 0.88 且长度差 <= 0.15?"}
    SimSame -- "是" --> Cand["选定同 key 候选 (is_fuzzy_move=False)"]
    SimSame -- "否" --> ClaimOld["标记旧 key 已占用 (防误匹配给其他节) -> 加入 dirty_units"]
    P2Same -- "否" --> Fuzzy["_find_best_fuzzy_move(): 全局扫描最佳未认领旧节"]
    Fuzzy -- "找到候选" --> CandFuzzy["选定跨路径候选 (is_fuzzy_move=True)"]
    Fuzzy -- "无候选" --> DirtyNoCand["加入 dirty_units"]

    Cand --> Redline{"has_redline_change(anchor_norm_text, unit.norm_text)?"}
    CandFuzzy --> Redline
    Redline -- "触发红线" --> Veto["sections_redline_vetoed += 1 -> 加入 dirty_units"]
    Redline -- "未触发" --> ReuseMinor["复用旧摘要与向量 (sections_reused_minor 或 fuzzy_move += 1), 保持原锚点!"]
```

#### 三层剪枝与语义红线机制
1. **三层相似度剪枝（[`check_similarity_threshold`](file:///Users/bytedance/code/mem0/aiwiki/indexing/antichurn.py#L37-L68)）**：
   - 第 0 关：若两文本完全相等直接返回 `1.0`；若任一为空或长度差比例 `abs(lb - la) / max(la, 1) > max_len_delta`（默认 `0.15`）直接剪枝返回 `None`。
   - 第 1 关：先通过 `_strip_common_affixes` 剥离公共前后缀，对中间子串构建 `SequenceMatcher(autojunk=False)`，用 `real_quick_ratio()` 计算上界，低于 `min_similarity`（默认 `0.88`）立即返回 `None`。
   - 第 2 关：用 `quick_ratio()` 计算更紧的上界，低于阈值立即返回 `None`。
   - 第 3 关：最后才调用 `get_matching_blocks()` 精确计算相似度。
2. **四类语义红线（[`extract_redline_signature` / `has_redline_change`](file:///Users/bytedance/code/mem0/aiwiki/parsing/redline.py#L54-L109)）**：
   - 忽略 HTML 注释，按四类提取有序签名序列，只要任意类别旧新序列不等即否决微改复用：
     - `code_and_ops`：围栏代码块（去除空行和 `#`/`//` 注释行）、行内代码 `` `...` ``、关系运算符（`>=`、`<=`、`!=`、`==`、`->`、`≥` 等）。
     - `math`：块级公式 `$$...$$` 与行内公式 `$...$`（去空白）。
     - `numbers`：精度/类型标记（`fp16`、`bf16`、`fp8`、`fp32`、`int8`、`int4`、`tf32`）、版本号（`v1.2`）及带单位/科学计数法数值。
     - `polarity`：屏蔽常见非否定中文成语（如“非常”“不断”“无论”等 `_ZH_SAFE_IDIOMS_RE`）后的中文否定/限定词与英文极性词（`not`、`never`、`disable`、`must`、`true`/`false` 等）。
3. **锚点锁定原则（[`_reused_record`](file:///Users/bytedance/code/mem0/aiwiki/indexing/antichurn.py#L140-L152)）**：微改复用时，新 `SectionRecord` 保留**最初生成该摘要时的 `old.anchor_norm_sha` 与 `old.anchor_norm_text`**，而不是更新为本次微改后的文本，从而避免连续多次小修改累计导致摘要完全失真（anti-drift）。

---

### 4.5 两阶段文档搬移/重命名/覆盖检测（`match_moved_docs`）

[`match_moved_docs`](file:///Users/bytedance/code/mem0/aiwiki/indexing/moves.py#L162-L197) 在 Phase 1（以及 Phase 4a 补齐阶段）运行，将孤立的“已删除旧路径”与“新增或被覆盖的目标文档”配对：

```mermaid
flowchart TD
    Start(["match_moved_docs(work_items, deleted_paths, store, ...)"]) --> Guard{"full == True 或 deleted_paths 为空 或 work_items 为空?"}
    Guard -- "是" --> RetEmpty(["直接返回原 work_items 与 empty set"])
    Guard -- "否" --> LoadDel["store.get_docs_map(deleted_paths)"]
    LoadDel --> HasDel{"deleted_docs 非空?"}
    HasDel -- "否" --> RetEmpty
    HasDel -- "是" --> S1a["Stage 1a: new_indices (existing_doc == None) 按 rel_path 排序"]
    S1a --> S1aMatch["按整篇 file_sha256 查找未认领 deleted_docs, 用 _move_rank 择优绑定 moved_from"]
    S1aMatch --> S1b["Stage 1b: overwrite_indices (已有 DocRecord 但 file_sha 已变且未绑定搬移)"]
    S1b --> S1bMatch["按新文件 file_sha256 匹配未认领 deleted_docs (识别覆盖式搬移)"]
    S1bMatch --> RemCheck{"仍有未匹配新文档 (rem_new) 且有未认领已删文档 (rem_del)?"}
    RemCheck -- "否" --> RetDone(["返回 updated, claimed"])
    RemCheck -- "是" --> S2["Stage 2: 加载 rem_del 的旧 sections, 构建字符 Profile"]
    S2 --> ParseNew["对 rem_new 逐篇 parse_document_tree() 提取 (norm_sha256, char_count)"]
    ParseNew --> Score["计算 _overlap_ratio = matched_chars / max(new_total, old_total)"]
    Score --> Filter{"ratio >= 0.6 (_MIN_OVERLAP_RATIO)?"}
    Filter -- "是" --> SortPair["按 (-ratio, _move_rank, new_rel_path) 全局排序并 1-to-1 贪心绑定"]
    Filter -- "否" --> IgnorePair["舍弃该候选对"]
    SortPair --> RetDone
```

- **候选优先级打分（`_move_rank`）**：当多个旧路径匹配同一个新文档时，依次比较：`是否同文件名 (0/1)` → `是否同父目录 (0/1)` → `old_path 字典序`。
- **绑定效果（`_bind_move`）**：将目标 `WorkItem` 的 `existing_doc` 替换为旧文档记录，设置 `moved_from=old_path`，并依据 `is_doc_summary_stale(old_doc, ...)` 判断是否需要设置 `force_full=True`。

---

### 4.6 多级降级摘要生成流（`summarizers.py`）

[`summarizers.py`](file:///Users/bytedance/code/mem0/aiwiki/indexing/summarizers.py) 为 L2 脏章节和 L1 全文提供了内置的批量并发与多级降级策略：

```mermaid
flowchart TD
    L2Start(["default_batch_section_summarizer(doc_title, units)"]) --> Batch["_build_section_batches(): 按 max_items=3 与 max_chars=6000 分批"]
    Batch --> Dispatch{"batches<=1 或 llm_concurrency<=1?"}
    Dispatch -- "是" --> SeqB["逐批执行 _summarize_section_batch()"]
    Dispatch -- "否" --> ParB["ThreadPoolExecutor 并行执行各批次"]
    SeqB --> CallBatch["头尾截断单节至 4000 字, 调 chat_json(max_tokens=2048)"]
    ParB --> CallBatch
    CallBatch --> ParseJson{"成功返回且含有效 summaries[key]?"}
    ParseJson -- "命中" --> CleanL2["clean_one_line_summary() 清洗前缀并收集"]
    ParseJson -- "ProviderResponseError 或部分缺失" --> Missing{"missing 列表非空?"}
    Missing -- "是" --> SingleFallback["串行或并行调 _summarize_single_section() -> chat_text_sync(max_tokens=320)"]
    SingleFallback --> EmptySingle{"结果经清洗后为空?"}
    EmptySingle -- "是" --> ExtL2["fallback_extractive_summary(raw_text, max_chars=180)"]
    EmptySingle -- "否" --> CleanL2

    L1Start(["default_doc_summarizer(tree, section_summary_map)"]) --> ShortCheck{"tree.char_count <= short_doc_direct_summary_chars (180)?"}
    ShortCheck -- "是" --> ShortExt["fallback_extractive_summary(tree.body, 200) or tree.title"]
    ShortCheck -- "否" --> Digest["拼接标题/标签/别名/H2/各小节要点, _truncate_head_tail(8000)"]
    Digest --> L1Json["chat_json(max_tokens=600)"]
    L1Json --> L1Ok{"捕获 ProviderResponseError 或 summary 字段为空?"}
    L1Ok -- "否" --> L1Clean["clean_one_line_summary(resp['summary'])"]
    L1Ok -- "是" --> L1Text["降级 chat_text_sync(max_tokens=400)"]
    L1Text --> L1Ext{"结果清洗后仍为空?"}
    L1Ext -- "是" --> ExtL1["fallback_extractive_summary(tree.body, 200)"]
    L1Ext -- "否" --> L1Done(["返回 L1 摘要"])
    L1Clean --> L1Done
    ShortExt --> L1Done
```

- **摘要签名漂移检测（`get_summary_signature` & `is_doc_summary_stale`）**：通过 `prov`、`model` 与三个内置 System Prompt 拼接计算 SHA-256 前 12 位生成 `f"{prov}:{model}:{prompt_hash}"`。当使用默认 LLM 时，若 `existing_doc.summary_sig` 与当前签名不一致（或历史文档无 `summary_sig` 但 `index_meta.summary_sig` 与当前不一致），Phase 1 会强制将其标记为 `force_full=True` 重新生成摘要。

---

### 4.7 Skipped 文档向量自愈流（`compute_auto_heal_updates`）

当满足 `not dry_run and use_default_embed and skipped_docs` 时，Phase 2 会执行 [`compute_auto_heal_updates`](file:///Users/bytedance/code/mem0/aiwiki/indexing/healing.py#L94-L125)：

1. **计算漂移基准**：检查 `index_meta` 中 `embed_provider` / `embed_model` / `embed_dims` 是否同时存在且与当前 `ctx` 不等（`meta_differs`），并计算期望字节长度 `expected_bytes = 4 * ctx.sig_dims`。
2. **Step 1 — L1 文档向量自愈（`_select_stale_doc_targets` → `_heal_doc_embeddings`）**：
   - 筛选 `doc_summary` 非空的 skipped 文档，若满足以下任一条件则选中：`meta_differs and not doc.embed_sig`、`bool(doc.embed_sig) and doc.embed_sig != embed_sig`、`embedding_blob is None` 或 `len(embedding_blob) != expected_bytes`。
   - 通过 `map_isolated` 并行调用 `ctx.emb_fn` 生成新向量。
3. **Step 2 — L2 章节向量自愈（`_select_stale_section_jobs` → `_heal_section_embeddings`）**：
   - **自动跳过在 Step 1 中失败的文档路径**（`failed_heal_paths`），避免同一损坏文档/服务异常在章节级重复失败。
   - 筛选出因文档级元数据/签名漂移，或自身 `embedding_blob` 缺失/字节数不匹配 `expected_bytes` 的章节，按文档分组通过 `map_isolated` 批量调用 `ctx.batch_emb_fn`。
4. **Phase 3 落盘**：分别调用 `store.update_embeddings_batch(heal_doc_updates, embed_sig=ctx.embed_sig)` 与 `store.update_section_embeddings_batch(heal_sec_updates)`，并将成功更新 L1 向量的路径写入结果 `reembedded` 列表。

---

### 4.8 Phase 4 全库保底对齐流（`reconcile_vault_index`）

[`reconcile_vault_index`](file:///Users/bytedance/code/mem0/aiwiki/indexing/reconcile.py#L200-L244) 仅在 `dry_run == False` 且 `paths is None`（全库索引）时运行，确保长时间 Phase 2 期间磁盘上的任何并发改动都不会导致 SQLite 与磁盘脱节：

```mermaid
flowchart TD
    Start(["reconcile_vault_index 入口"]) --> Prot["protected = already_failed_paths | stale_paths; 计算 preserved_moved_from"]
    Prot --> S4a["Step 4a (持有 index.lock): _scan_and_prune_phase4()"]
    S4a --> DiffSet["计算 extra_db_docs (库多出且未受保护) 与 missing_paths (盘多出且未受保护)"]
    DiffSet --> PairCheck{"missing_paths 和 extra_db_docs 均非空?"}
    PairCheck -- "是" --> Pair["_pair_missing_with_extra(): 读盘并用 match_moved_docs 认领并发搬移"]
    PairCheck -- "否" --> DelExtra
    Pair --> DelExtra{"仍有 extra_db_docs?"}
    DelExtra -- "是" --> DoDel["store.delete_docs(extra_db_docs)"]
    DelExtra -- "否" --> Purge
    DoDel --> Purge["store.purge_orphan_sections() 清理孤立章节与 FTS"]
    Purge --> ShaCheck["_detect_sha_mismatches(): 优先比对 db_shas 与 phase1_shas, 仅分歧时读盘"]
    ShaCheck --> Early{"early_done: 无 missing, 无 sha_mismatch, 无 rec_failed?"}

    Early -- "是" --> MetaEarly{"!prior_failed and !stale_warnings?"}
    MetaEarly -- "是" --> CommitMeta1["立即 commit_index_meta_if_clean(paths=None)"]
    MetaEarly -- "否" --> RetEarly(["返回 summary, []"])
    CommitMeta1 --> RetEarly

    Early -- "否" --> S4b["Step 4b (无锁): _collect_rebuild_items() + run_work_items()"]
    S4b --> CleanSkipped["从 buckets['skipped'] 移除重建失败的路径"]
    CleanSkipped --> S4c["Step 4c (持有 index.lock): _commit_reconciled_results()"]
    S4c --> LiveChk["逐篇 read_live_doc_sha() 二次校验, 失效则记 warning"]
    LiveChk --> UpsertRec["commit_doc_result(): 分类记录 rec_created, rec_moved, rec_rebuilt"]
    UpsertRec --> MetaLate{"!prior_failed and !rec_failed and !stale_warnings?"}
    MetaLate -- "是" --> CommitMeta2["commit_index_meta_if_clean(paths=None)"]
    MetaLate -- "否" --> RetFull(["返回 summary, rec_failed"])
    CommitMeta2 --> RetFull
```

- **I/O 优化（[`_detect_sha_mismatches`](file:///Users/bytedance/code/mem0/aiwiki/indexing/reconcile.py#L39-L59)）**：对于既在磁盘又在数据库且不受保护的文档，优先将数据库记录的 SHA 与 Phase 1 内存快照 `phase1_shas` 比对；仅当两者不一致（或 Phase 1 未读取过）时才重读磁盘文件内容校验，避免无意义的重复磁盘读取。
- **二次搬移防重复读取（`_collect_rebuild_items`）**：若 Step 4a 已经为了并发搬移配对而把 `missing_paths` 读取为 `rec_missing_items`，Step 4b 会直接复用这些内存快照并仅补充读取 `sha_mismatch_paths`。
