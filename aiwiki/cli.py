"""aiwiki 命令行入口：init / outline / sample / generate / index / search / serve / vault。

两道关卡均为「LLM 评审团分流 + 反思重做 + 例外人工审批」：
3 个独立 judge 各输出结论、置信度（0~1）与三条证据；
自动通过（全票或低置信异议）即放行；未自动通过先回灌证据自动反思重做，
最多 max_redos 次（默认 3）；重做耗尽仍未通过才升级人工，
人工拒绝则带反馈重做后重回评审团，人工轮次受 max_rounds 约束。
"""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import typer
from rich.console import Console
from rich.table import Table

from aiwiki.daemon.client import (
    DaemonError,
    daemon_logs,
    daemon_request,
    daemon_restart,
    daemon_status,
    daemon_stop,
    ensure_daemon,
)

# Lightweight defaults mirrored here so thin CLI commands avoid importing
# heavy legacy modules (openai / mem0 / qdrant_client / fastembed) at startup.
DEFAULT_JUDGES = 3
DEFAULT_CONFIDENCE_THRESHOLD = 0.6
DEFAULT_THRESHOLD = 0.35
AUTO_APPROVE = "auto_approve"


def _make_snippet(text: str, query: str, max_len: int = 160) -> str:
    """Lightweight excerpt builder for search hits without importing qdrant/fastembed."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    lower = cleaned.lower()
    idx = lower.find(query.lower().strip()) if query.strip() else -1
    if idx < 0:
        return cleaned[: max_len - 1] + "…"
    start = max(0, idx - 40)
    end = min(len(cleaned), start + max_len)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(cleaned) else ""
    return f"{prefix}{cleaned[start:end]}{suffix}"

app = typer.Typer(help="AI wiki 工具：Agent-Native 本地知识库、幂等守护进程、混合检索与 MkDocs 站点。")
media_app = typer.Typer(help="媒体与附件归档工具。")
daemon_app = typer.Typer(help="管理 aiwiki-daemon 后台守护进程。")
export_app = typer.Typer(help="导出知识库页面到外部平台。")
video_app = typer.Typer(help="视频分镜脚本校验、编译、Remotion 预览与 MP4 渲染。")
app.add_typer(media_app, name="media")
app.add_typer(daemon_app, name="daemon")
app.add_typer(export_app, name="export")
export_app.add_typer(video_app, name="video")
console = Console()


def _default_vault() -> Path:
    """解析默认 Vault 路径：环境变量 AIWIKI_VAULT / AIWIKI_VAULT_ROOT > 向上探测 .aiwiki/ > ./wiki_out。"""
    for env_key in ("AIWIKI_VAULT", "AIWIKI_VAULT_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return Path(val).expanduser()
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if (parent / ".aiwiki").is_dir():
            return parent
    return Path("wiki_out")


def _reference_doc_path(direction: str, kind: str) -> Path:
    """定位便携规范文件 references/<direction>-<kind>.md。"""
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "references" / f"{direction}-{kind}.md"


def _should_auto_start(ctx: typer.Context, no_auto_start: bool = False) -> bool:
    ctx_flag = bool((ctx.obj or {}).get("no_auto_start", False))
    return not (ctx_flag or no_auto_start)


def _echo_json(data: Any) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2))


def _count(val: Any) -> int:
    return len(val) if isinstance(val, (list, tuple, set)) else int(val or 0)


def _daemon_call(
    output: Path,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    auto_start: bool = True,
) -> dict[str, Any]:
    try:
        if auto_start:
            ensure_daemon(output)
        return daemon_request(output, method, path, payload=payload, auto_start=False)
    except DaemonError as exc:
        console.print(f"[red]Daemon 请求失败 ({exc.status})：[/red]{exc}")
        raise typer.Exit(code=1) from exc


def _run_daemon_command(
    ctx: typer.Context,
    output: Path,
    endpoint: str,
    payload: dict[str, Any],
    *,
    json_out: bool,
    no_auto_start: bool,
) -> dict[str, Any] | None:
    """Invoke a daemon POST endpoint; emit JSON and return None if --json is set."""
    res = _daemon_call(
        output,
        "POST",
        endpoint,
        payload,
        auto_start=_should_auto_start(ctx, no_auto_start),
    )
    if json_out:
        _echo_json(res)
        return None
    return res


def _load_bundle(out_dir: Path) -> Any:
    from aiwiki.builder import context_path
    from aiwiki.sources import ContextBundle

    path = context_path(out_dir)
    if not path.exists():
        raise typer.BadParameter(f"缺少素材文件 {path}，请先运行 outline 命令。")
    return ContextBundle.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _print_review(result: Any, confidence_threshold: float) -> str:
    """展示每个 judge 的结论/置信度/证据，并返回分流结论。"""
    table = Table(title=f"LLM 评审团 · {result.stage} 第 {result.round_index + 1} 轮")
    table.add_column("评审视角", style="cyan", no_wrap=True)
    table.add_column("结论", justify="center")
    table.add_column("置信度", justify="center")
    table.add_column("三条证据")
    for verdict in result.verdicts:
        vote = "[green]通过[/green]" if verdict.approve else "[red]反对[/red]"
        evidence = "\n".join(f"{i + 1}. {item}" for i, item in enumerate(verdict.evidence)) or "—"
        table.add_row(
            verdict.persona[:8],
            vote,
            f"{verdict.confidence:.2f}",
            evidence,
        )
    console.print(table)

    decision = result.decision(confidence_threshold)
    if decision == AUTO_APPROVE:
        console.print(
            f"[green]分流结论：自动通过，跳过人工审批[/green]（{result.reason(confidence_threshold)}）"
        )
    else:
        console.print(
            f"[yellow]分流结论：未自动通过[/yellow]（{result.reason(confidence_threshold)}）"
        )
    return decision


def _review_gate(
    *,
    stage_label: str,
    panel_review: Callable[[int], Any],
    redo: Callable[[Any], None],
    human_review: Callable[[], bool],
    max_redos: int,
    max_human_rounds: int,
    confidence_threshold: float,
    out_dir: Path,
) -> str:
    """评审门控状态机，outline 与 sample 共用。

    流程：面板评审 → 自动通过即返回；未通过且重做次数未耗尽 → 反思重做后重评；
    重做耗尽 → 升级人工；人工拒绝 → 带反馈重做后重回面板，人工轮次达上限则终止。
    返回 "auto"（评审团自动通过）或 "human"（人工确认通过）。
    """
    from aiwiki.review import append_review_log

    redos = 0
    human_rounds = 0
    round_index = 0

    while True:
        review = panel_review(round_index)
        append_review_log(out_dir, review, confidence_threshold)
        if _print_review(review, confidence_threshold) == AUTO_APPROVE:
            return "auto"

        if redos < max_redos:
            console.print(
                f"[cyan]未自动通过，进入第 {redos + 1}/{max_redos} 次反思重做...[/cyan]"
            )
            redo(review)
            redos += 1
            round_index += 1
            continue

        console.print("[yellow]自动反思重做次数已耗尽，升级人工审批。[/yellow]")
        human_rounds += 1
        if human_review():
            return "human"
        if human_rounds >= max_human_rounds:
            raise typer.Exit(
                f"{stage_label}：人工审批已达 {max_human_rounds} 次上限仍未通过，流程终止，"
                "请手动修订后重跑本命令。"
            )
        console.print("[cyan]人工未通过，按评审证据重做后重新提交评审团...[/cyan]")
        redo(review)
        round_index += 1


def _lock_sample(out_dir: Path, slug: str) -> None:
    from aiwiki.generator import load_state, save_state

    state = load_state(out_dir)
    state["sample_approved"] = True
    state.setdefault("pages", {})[slug] = "done"
    save_state(out_dir, state)


DEFAULT_MAX_REDOS = 3
DEFAULT_MAX_ROUNDS = 2


@app.command()
def init(
    ctx: typer.Context,
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
    no_daemon: bool = typer.Option(
        False, "--no-daemon", help="仅初始化目录结构，不启动后台 aiwiki-daemon"
    ),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """初始化统一 Vault（目录、Obsidian 四色图谱、共享 CSS、Git）并自动启动后台守护进程。"""
    from aiwiki.builder import scaffold

    scaffold(output)
    daemon_info: dict[str, Any] | None = None
    if not no_daemon and _should_auto_start(ctx, False):
        try:
            daemon_info = ensure_daemon(output)
        except DaemonError as exc:
            console.print(f"[yellow]目录已初始化，但后台守护进程启动失败：[/yellow]{exc}")

    if json_out:
        _echo_json({"vault": str(output), "daemon": daemon_info})
        return
    console.print(f"[green]已初始化 Vault：[/green]{output}")
    if daemon_info:
        console.print(
            f"[green]后台守护进程已就绪：[/green]pid={daemon_info.get('pid')} "
            f"(watcher={daemon_info.get('watcher_backend', 'unknown')})"
        )


@app.command("import")
def import_cmd(
    ctx: typer.Context,
    source_type: str = typer.Option(
        ...,
        "--type",
        "-t",
        help="导入源类型：pdf / md / web / feishu / mem0",
    ),
    source: str | None = typer.Argument(
        None, help="本地文件路径或 URL（mem0 或 --show-ref 时可省略）"
    ),
    slug: str | None = typer.Option(None, "--slug", "-s", help="目标文档 slug（默认自动推导）"),
    bucket: str | None = typer.Option(None, "--bucket", "-b", help="附件归档子目录（PDF 等适用）"),
    zone: str = typer.Option("sources", "--zone", "-z", help="落盘分区：sources / notes / wiki"),
    show_ref: bool = typer.Option(
        False, "--show-ref", help="打印该源对应的便携 Skill/Reference 规范供任意 Agent 使用"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="仅预览，不写入文件"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """统一外部源导入入口（Agent 无关：支持确定性导入原语 + 便携 Skill/Reference 规范）。"""
    kind = source_type.strip().lower()
    valid_types = ("pdf", "md", "web", "feishu", "mem0")
    if kind not in valid_types:
        raise typer.BadParameter(f"-t/--type 仅支持 {' / '.join(valid_types)}")

    if show_ref:
        ref_path = _reference_doc_path("import", kind)
        if not ref_path.is_file():
            raise typer.BadParameter(f"未找到便携规范文件：{ref_path}")
        text = ref_path.read_text(encoding="utf-8")
        if json_out:
            _echo_json({"type": kind, "reference_path": str(ref_path), "content": text})
        else:
            typer.echo(text)
        return

    if kind == "mem0":
        res = _run_daemon_command(
            ctx,
            output,
            "/sync-memory",
            {"dry_run": dry_run},
            json_out=json_out,
            no_auto_start=no_auto_start,
        )
        if res is not None:
            console.print(
                f"[green]mem0 导入完成：[/green]new_memories={res.get('new_memories', 0)}, "
                f"created={_count(res.get('created_entities'))}, "
                f"updated={_count(res.get('updated_entities'))}"
            )
        return

    if kind == "pdf":
        if not source:
            raise typer.BadParameter("导入 PDF 必须提供本地路径或 PDF URL。")
        parsed = _daemon_call(
            output,
            "POST",
            "/parse-pdf",
            {"path_or_url": source, "bucket": bucket},
            auto_start=_should_auto_start(ctx, no_auto_start),
        )
        if dry_run:
            if json_out:
                _echo_json({"dry_run": True, "type": "pdf", "parsed": parsed})
            else:
                console.print(
                    f"[green]PDF 解析预览：[/green]pdf={parsed.get('pdf_path')}, "
                    f"images={len(parsed.get('images') or [])}"
                )
            return
        from aiwiki.vault_ops import make_slug

        target_slug = slug or make_slug(Path(source.split("?", 1)[0]).stem, default="paper")
        write_res = _run_daemon_command(
            ctx,
            output,
            "/write",
            {
                "zone": zone,
                "slug": target_slug,
                "content": parsed.get("markdown", ""),
                "frontmatter": {
                    "kind": "paper",
                    "source_url": source if source.startswith(("http://", "https://")) else None,
                    "pdf_path": parsed.get("pdf_path"),
                    "skill": "import-pdf",
                },
                "patch": False,
                "sync": True,
            },
            json_out=json_out,
            no_auto_start=no_auto_start,
        )
        if write_res is not None:
            console.print(
                f"[green]PDF 导入完成：[/green]{write_res.get('path')} "
                f"(images={len(parsed.get('images') or [])})"
            )
        return

    if kind == "md":
        if source:
            src_path = Path(source)
            if not src_path.is_file():
                raise typer.BadParameter(f"Markdown 文件不存在：{src_path}")
            body = src_path.read_text(encoding="utf-8")
            default_slug = src_path.stem
        else:
            body = sys.stdin.read()
            default_slug = "imported-note"
        from aiwiki.vault_ops import make_slug

        target_slug = slug or make_slug(default_slug, default="imported-note")
        if dry_run:
            payload = {"dry_run": True, "type": "md", "zone": zone, "slug": target_slug}
            if json_out:
                _echo_json(payload)
            else:
                console.print(f"[green]Markdown 导入预览：[/green]{zone}/{target_slug}.md")
            return
        res = _run_daemon_command(
            ctx,
            output,
            "/write",
            {"zone": zone, "slug": target_slug, "content": body, "patch": False, "sync": True},
            json_out=json_out,
            no_auto_start=no_auto_start,
        )
        if res is not None:
            console.print(f"[green]Markdown 导入完成：[/green]{res.get('path')}")
        return

    # web / feishu：由外部任意 Agent 配合便携 Reference 规范执行（完全 Agent 无关）
    ref_path = _reference_doc_path("import", kind)
    info = {
        "type": kind,
        "source": source,
        "vault": str(output),
        "reference_path": str(ref_path),
        "hint": f"请由任意 Agent/Skill 按 {ref_path} 规范抓取并调用 `aiwiki write --zone {zone}` 入库。",
    }
    if json_out:
        _echo_json(info)
    else:
        console.print(f"[cyan]导入规范 ({kind})：[/cyan]{ref_path}")
        console.print(info["hint"])


@app.command()
def outline(
    topic: str = typer.Option(..., "--topic", "-t", help="wiki 主题与需求描述"),
    docs: list[Path] = typer.Option(
        None, "--docs", "-d", help="本地文档文件或目录，可多次传入"
    ),
    mem0: bool = typer.Option(True, "--mem0/--no-mem0", help="是否检索本地 mem0 记忆"),
    llm_review: bool = typer.Option(
        True, "--llm-review/--no-llm-review", help="关卡 1 是否启用评审团分流（关闭则直接走人工）"
    ),
    judges: int = typer.Option(DEFAULT_JUDGES, "--judges", min=1, max=7, help="独立评审员数量"),
    confidence_threshold: float = typer.Option(
        DEFAULT_CONFIDENCE_THRESHOLD,
        "--confidence-threshold",
        min=0.0,
        max=1.0,
        help="反对者置信度低于该值视为低置信异议，不阻断自动通过",
    ),
    max_redos: int = typer.Option(
        DEFAULT_MAX_REDOS,
        "--max-redos",
        min=0,
        max=5,
        help="升级人工前的自动反思重做次数上限（0 表示立即升级人工）",
    ),
    max_rounds: int = typer.Option(
        DEFAULT_MAX_ROUNDS, "--max-rounds", min=1, max=5, help="人工审批升级次数上限"
    ),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """聚合素材并生成大纲；评审团自动通过或反思重做通过则跳过人工，重做耗尽才人工审批。"""
    from aiwiki.builder import context_path, scaffold
    from aiwiki.outline import (
        OUTLINE_FILENAME,
        generate_outline,
        load_outline,
        revise_outline,
        review_outline as human_review_outline,
        save_outline,
    )
    from aiwiki.review import review_outline as panel_review_outline
    from aiwiki.sources import build_bundle

    scaffold(output)
    with console.status("正在聚合素材（本地文档 + mem0 记忆）..."):
        bundle = build_bundle(topic, doc_paths=docs or [], use_mem0=mem0)
    context_path(output).write_text(
        json.dumps(bundle.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    console.print(
        f"素材就绪：文档 {len(bundle.docs)} 篇，记忆 {len(bundle.memories)} 条，"
        f"已缓存到 {context_path(output)}"
    )

    outline_file = output / OUTLINE_FILENAME
    holder = {"outline": generate_outline(bundle)}

    if not llm_review:
        save_outline(holder["outline"], outline_file)
        while not human_review_outline(outline_file):
            holder["outline"] = load_outline(outline_file)  # 人工已在编辑器中直接修改
        return

    def panel_review(round_index: int) -> Any:
        with console.status(
            f"评审团第 {round_index + 1} 轮独立评审中（{judges} 名 judge 并发）..."
        ):
            return asyncio.run(
                panel_review_outline(bundle, holder["outline"], round_index, judges)
            )

    def redo(review: Any) -> None:
        with console.status("正在反思评审根因并修订大纲..."):
            holder["outline"] = revise_outline(
                bundle, holder["outline"], review.feedback_text()
            )

    def human_gate() -> bool:
        save_outline(holder["outline"], outline_file)
        approved = human_review_outline(outline_file)
        if not approved:
            holder["outline"] = load_outline(outline_file)  # 采纳人工在编辑器中的修改
        return approved

    outcome = _review_gate(
        stage_label="大纲关卡",
        panel_review=panel_review,
        redo=redo,
        human_review=human_gate,
        max_redos=max_redos,
        max_human_rounds=max_rounds,
        confidence_threshold=confidence_threshold,
        out_dir=output,
    )
    save_outline(holder["outline"], outline_file)
    console.print(
        f"[green]大纲已锁定（{'评审团自动通过' if outcome == 'auto' else '人工确认通过'}）：[/green]"
        f"{outline_file}"
    )


@app.command()
def sample(
    llm_review: bool = typer.Option(
        True, "--llm-review/--no-llm-review", help="关卡 2 是否启用评审团分流（关闭则直接走人工）"
    ),
    judges: int = typer.Option(DEFAULT_JUDGES, "--judges", min=1, max=7, help="独立评审员数量"),
    confidence_threshold: float = typer.Option(
        DEFAULT_CONFIDENCE_THRESHOLD,
        "--confidence-threshold",
        min=0.0,
        max=1.0,
        help="反对者置信度低于该值视为低置信异议，不阻断自动通过",
    ),
    max_redos: int = typer.Option(
        DEFAULT_MAX_REDOS,
        "--max-redos",
        min=0,
        max=5,
        help="升级人工前的自动反思重做次数上限（0 表示立即升级人工）",
    ),
    max_rounds: int = typer.Option(
        DEFAULT_MAX_ROUNDS, "--max-rounds", min=1, max=5, help="人工审批升级次数上限"
    ),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """生成首页样片；评审团自动通过或反思重做通过则跳过人工，重做耗尽才人工确认。"""
    from aiwiki.generator import generate_sample, make_link_map
    from aiwiki.outline import OUTLINE_FILENAME, load_outline
    from aiwiki.review import review_sample

    outline_file = output / OUTLINE_FILENAME
    outline_data = load_outline(outline_file)
    bundle = _load_bundle(output)
    first_page = outline_data["pages"][0]
    holder: dict = {"feedback": None, "path": None}

    if not llm_review:
        while True:
            with console.status("正在调用 LLM 生成样片..."):
                path = asyncio.run(generate_sample(outline_data, bundle, output))
            console.print(f"[green]样片已生成：[/green]{path}")
            if typer.confirm("样片风格是否通过，通过后将锁定风格？", default=True):
                _lock_sample(output, first_page["slug"])
                console.print("[green]样片已确认，可以运行 generate 批量生成。[/green]")
                return

    def panel_review(round_index: int) -> Any:
        with console.status("正在调用 LLM 生成/重写样片..."):
            holder["path"] = asyncio.run(
                generate_sample(outline_data, bundle, output, holder["feedback"])
            )
        content = holder["path"].read_text(encoding="utf-8")
        with console.status(
            f"评审团第 {round_index + 1} 轮独立评审中（{judges} 名 judge 并发）..."
        ):
            return asyncio.run(
                review_sample(
                    bundle, first_page, content, round_index, judges,
                    link_map=make_link_map(outline_data),
                )
            )

    def redo(review: Any) -> None:
        holder["feedback"] = review.feedback_text()  # 下一轮 panel_review 顶部据此重写

    def human_gate() -> bool:
        console.print(f"样片文件：{holder['path']}")
        return typer.confirm("评审团升级人工审批，样片是否通过？", default=True)

    outcome = _review_gate(
        stage_label="样片关卡",
        panel_review=panel_review,
        redo=redo,
        human_review=human_gate,
        max_redos=max_redos,
        max_human_rounds=max_rounds,
        confidence_threshold=confidence_threshold,
        out_dir=output,
    )
    _lock_sample(output, first_page["slug"])
    console.print(
        f"[green]样片已锁定（{'评审团自动通过' if outcome == 'auto' else '人工确认通过'}），"
        "可以运行 generate 批量生成。[/green]"
    )


@app.command()
def generate(
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
    concurrency: int = typer.Option(4, "--concurrency", "-c", min=1, max=8, help="并发请求数"),
) -> None:
    """按大纲并发生成剩余页面（断点续跑），并写入 mkdocs.yml。"""
    from aiwiki.builder import write_mkdocs_yml
    from aiwiki.generator import generate_rest, load_state
    from aiwiki.outline import OUTLINE_FILENAME, load_outline

    state = load_state(output)
    if not state.get("sample_approved"):
        raise typer.BadParameter("样片尚未确认，请先运行 sample 命令完成评审流程。")

    outline_data = load_outline(output / OUTLINE_FILENAME)
    bundle = _load_bundle(output)
    asyncio.run(generate_rest(outline_data, bundle, output, concurrency))
    config_path = write_mkdocs_yml(output, bundle.topic, outline_data)
    console.print(f"[green]全部页面生成完毕，MkDocs 配置：[/green]{config_path}")
    console.print(f"预览命令：python -m aiwiki.cli serve --output {output}")


@app.command()
def serve(
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """启动 mkdocs 本地预览服务。"""
    from aiwiki.builder import serve as mkdocs_serve

    if not (output / "mkdocs.yml").exists():
        raise typer.BadParameter(f"{output} 下缺少 mkdocs.yml，请先运行 generate。")
    mkdocs_serve(output)


@app.command()
def vault(
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """把 docs 目录作为 Obsidian vault 打开（本地阅读路线，无需发布）。"""
    docs_dir = (output / "docs").resolve()
    if not docs_dir.is_dir():
        raise typer.BadParameter(f"{docs_dir} 不存在，请先运行 outline / generate 生成页面。")

    # 优先直接让 Obsidian 打开目录；失败时回退到 obsidian:// URI 协议
    try:
        subprocess.run(["open", "-a", "Obsidian", str(docs_dir)], check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        uri = "obsidian://open?path=" + quote(str(docs_dir))
        try:
            subprocess.run(["open", uri], check=True)
        except subprocess.CalledProcessError:
            raise typer.BadParameter(
                "未能唤起 Obsidian，请手动打开 Obsidian 后选择 'Open folder as vault'："
                f"{docs_dir}"
            )
    console.print(f"[green]已在 Obsidian 中打开 vault：[/green]{docs_dir}")
    console.print("提示：左侧关系图谱（Ctrl/Cmd+G）与反向链接面板可直接查看页面互链。")


@app.command()
def index(
    ctx: typer.Context,
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
    rebuild: bool = typer.Option(
        False, "--rebuild", help="清空 collection 全量重建（分词规则升级后使用）"
    ),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
) -> None:
    """构建/增量更新混合检索索引（经 aiwiki-daemon 代理至 POST /sync，避免 Qdrant 锁冲突）。"""
    res = _run_daemon_command(
        ctx,
        output,
        "/sync",
        {"full": rebuild, "dry_run": False, "explain": False},
        json_out=False,
        no_auto_start=no_auto_start,
    )
    if res is None:
        return
    updated_pages = _count(res.get("created")) + _count(res.get("updated"))
    console.print(
        f"[green]索引完成：[/green]本次更新 {updated_pages} 页 / "
        f"重嵌 {res.get('dense_embedded_chunks', 0)} 个切片，共扫描 {res.get('scanned', 0)} 页。"
    )


@app.command()
def search(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="搜索查询，支持自然语言语义检索"),
    mode: str = typer.Option(
        "hybrid", "--mode", "-m", help="检索模式：hybrid（混合）/ semantic（语义）/ keyword（BM25）"
    ),
    scope: str = typer.Option(
        "all", "--scope", "-s", help="检索分区：wiki / notes / sources / all"
    ),
    top_k: int = typer.Option(5, "--top-k", "-k", min=1, max=20, help="返回页面数"),
    threshold: float = typer.Option(
        DEFAULT_THRESHOLD, "--threshold", min=0.0, max=1.0, help="混合模式下语义分准入阈值"
    ),
    explain: bool = typer.Option(False, "--explain", help="展示语义/BM25 分项分数"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """对已建索引的 wiki 执行混合检索，按页面聚合展示最佳命中切片。"""
    if mode not in ("hybrid", "semantic", "keyword"):
        raise typer.BadParameter("--mode 仅支持 hybrid / semantic / keyword")
    if scope not in ("wiki", "notes", "sources", "all"):
        raise typer.BadParameter("--scope 仅支持 wiki / notes / sources / all")
    if not (output / "docs").is_dir():
        raise typer.BadParameter(f"{output}/docs 不存在，请先初始化或生成 wiki 页面。")

    auto_start = _should_auto_start(ctx, no_auto_start)
    result = _daemon_call(
        output,
        "POST",
        "/search",
        {
            "query": query,
            "mode": mode,
            "scope": scope,
            "top_k": top_k * 2,
            "threshold": threshold,
            "explain": explain,
        },
        auto_start=auto_start,
    )
    hits = result.get("hits", [])

    # 切片级命中按页面聚合，每页保留最高分切片
    pages: dict[str, dict[str, Any]] = {}
    for hit in hits:
        payload = hit.get("payload", {})
        key = payload.get("doc_path") or payload.get("slug") or ""
        if key not in pages or hit["score"] > pages[key]["hit"]["score"]:
            pages[key] = {"hit": hit, "payload": payload}
        if len(pages) >= top_k:
            break

    if json_out:
        _echo_json(
            {
                "query": query,
                "mode": mode,
                "scope": scope,
                "results": [
                    {
                        "path": payload.get("doc_path") or payload.get("slug"),
                        "zone": payload.get("zone", "wiki"),
                        "title": payload.get("title", ""),
                        "section": payload.get("section", ""),
                        "score": item["hit"]["score"],
                        "score_details": item["hit"].get("score_details"),
                        "snippet": _make_snippet(payload.get("text", ""), query),
                    }
                    for item in pages.values()
                    for payload in (item["payload"],)
                ],
                "hits": hits[:top_k],
            }
        )
        return

    if not pages:
        console.print("[yellow]未检索到满足阈值的结果，可尝试降低 --threshold 或换用 semantic 模式。[/yellow]")
        return

    table = Table(title=f"检索结果 · 模式={mode} · 分区={scope} · 查询：{query}")
    table.add_column("#", justify="center", style="dim")
    table.add_column("页面 / 章节", style="cyan")
    table.add_column("分区", justify="center")
    table.add_column("分数", justify="center")
    if explain:
        table.add_column("分项（语义 / BM25）", justify="center")
    table.add_column("命中片段")
    for rank, item in enumerate(pages.values(), start=1):
        hit, payload = item["hit"], item["payload"]
        location = f"{payload.get('title', '')}\n{payload.get('section', '')}"
        snippet = _make_snippet(payload.get("text", ""), query)
        row = [str(rank), location, str(payload.get("zone", "wiki")), f"{hit['score']:.3f}"]
        if explain:
            details = hit.get("score_details") or {}
            row.append(
                f"{details.get('semantic_score', 0.0):.3f} / "
                f"{details.get('bm25_score', details.get('bm25_raw', 0.0)):.3f}"
            )
        row.append(snippet)
        table.add_row(*row)
    console.print(table)


@app.command()
def read(
    ctx: typer.Context,
    path: str = typer.Argument(..., help="文档相对路径（相对 docs/，如 wiki/topics/foo.md）"),
    section: str | None = typer.Option(None, "--section", "-s", help="仅读取指定 H2 章节"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """精准读取整页或指定 H2 章节的正文与 frontmatter。"""
    payload: dict[str, Any] = {"path": path}
    if section is not None:
        payload["section"] = section
    res = _run_daemon_command(ctx, output, "/read", payload, json_out=json_out, no_auto_start=no_auto_start)
    if res is None:
        return
    console.print(f"[bold cyan]{res.get('title', path)}[/bold cyan] ({res.get('path', path)})")
    if res.get("section"):
        console.print(f"[dim]Section: {res['section']}[/dim]")
    typer.echo(res.get("content", ""))


@app.command()
def links(
    ctx: typer.Context,
    path: str = typer.Argument(..., help="文档相对路径（相对 docs/）"),
    hops: int = typer.Option(1, "--hops", min=1, max=3, help="图谱展开跳数"),
    direction: str = typer.Option("both", "--direction", "-d", help="方向：both / out / in"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """查询文档在 SQLite 知识图谱中的邻接节点（支持 1-hop / multi-hop）。"""
    if direction not in ("both", "out", "in"):
        raise typer.BadParameter("--direction 仅支持 both / out / in")
    res = _run_daemon_command(
        ctx,
        output,
        "/links",
        {"path": path, "hops": hops, "direction": direction},
        json_out=json_out,
        no_auto_start=no_auto_start,
    )
    if res is None:
        return
    neighbors = res.get("neighbors", [])
    if not neighbors:
        console.print(f"[yellow]{res.get('path', path)} 暂无图谱邻接节点。[/yellow]")
        return
    table = Table(title=f"图谱邻接 · {res.get('path', path)} (hops={hops}, dir={direction})")
    table.add_column("方向", justify="center")
    table.add_column("路径", style="cyan")
    table.add_column("标题")
    table.add_column("分区", justify="center")
    table.add_column("断链", justify="center")
    for n in neighbors:
        table.add_row(
            str(n.get("direction", "")),
            str(n.get("path") or n.get("dst_path") or n.get("raw_target", "")),
            str(n.get("title", "")),
            str(n.get("zone", "")),
            "[red]是[/red]" if n.get("is_broken") else "否",
        )
    console.print(table)


@app.command()
def sync(
    ctx: typer.Context,
    full: bool = typer.Option(False, "--full", help="全量扫描重建索引"),
    dry_run: bool = typer.Option(False, "--dry-run", help="仅分类诊断，不写入 SQLite/Qdrant"),
    explain: bool = typer.Option(False, "--explain", help="输出每个变更 Chunk 的命中闸门与原因"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """通过 aiwiki-daemon 触发一次快轨增量同步与变更分类诊断。"""
    res = _run_daemon_command(
        ctx,
        output,
        "/sync",
        {"full": full, "dry_run": dry_run, "explain": explain},
        json_out=json_out,
        no_auto_start=no_auto_start,
    )
    if res is None:
        return

    mode_tag = "DRY-RUN" if dry_run else ("FULL" if full else "INCREMENTAL")
    embedded = res.get("dense_embedded_chunks", res.get("chunks_embedded", 0))
    console.print(
        f"[green]同步完成 ({mode_tag})：[/green]"
        f"create={_count(res.get('created'))}, update={_count(res.get('updated'))}, "
        f"delete={_count(res.get('deleted'))}, rename={_count(res.get('renamed'))}, "
        f"embedded_chunks={embedded}"
    )
    items = res.get("events") or res.get("decisions") or []
    if explain and items:
        table = Table(title="变更分类诊断 (--explain)")
        table.add_column("文档", style="cyan")
        table.add_column("操作 / 等级", justify="center")
        table.add_column("章节")
        table.add_column("原因")
        for d in items:
            doc_label = str(d.get("path") or d.get("new_path") or "")
            chunk_decs = d.get("chunk_decisions")
            if not isinstance(chunk_decs, list):
                raw_chunks = d.get("chunks")
                chunk_decs = raw_chunks if isinstance(raw_chunks, list) else None
            if chunk_decs:
                for cd in chunk_decs:
                    table.add_row(
                        doc_label,
                        str(cd.get("level") or d.get("level") or d.get("op") or d.get("event", "")),
                        str(cd.get("h2_title", "")),
                        str(cd.get("reason", "")),
                    )
            else:
                table.add_row(
                    doc_label,
                    str(d.get("level") or d.get("tier") or d.get("op") or d.get("event", "")),
                    str(d.get("h2_title", "")),
                    str(d.get("reason", "")),
                )
        console.print(table)


@app.command()
def weave(
    ctx: typer.Context,
    no_extract: bool = typer.Option(False, "--no-extract", help="跳过词条抽取，仅执行确定性自动加链"),
    no_autolink: bool = typer.Option(False, "--no-autolink", help="跳过自动加链，仅抽取词条"),
    dry_run: bool = typer.Option(False, "--dry-run", help="仅预览词条抽取与加链结果，不修改文件"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """细粒度词条构建与确定性自动织网（0 LLM 成本为 wiki/ 正文术语自动补齐相对链接）。"""
    res = _run_daemon_command(
        ctx,
        output,
        "/weave",
        {
            "extract": not no_extract,
            "autolink": not no_autolink,
            "dry_run": dry_run,
        },
        json_out=json_out,
        no_auto_start=no_auto_start,
    )
    if res is None:
        return

    mode_tag = "DRY-RUN" if dry_run else "APPLY"
    console.print(
        f"[green]词条织网完成 ({mode_tag})：[/green]"
        f"created={_count(res.get('created_entities'))}, "
        f"updated={_count(res.get('updated_entities'))}, "
        f"autolinked_files={_count(res.get('autolinked_files'))}, "
        f"links_added={res.get('links_added', 0)}"
    )


@app.command()
def fuse(
    ctx: typer.Context,
    dry_run: bool = typer.Option(False, "--dry-run", help="仅规划慢轨融合与断链修复，不修改文件"),
    explain: bool = typer.Option(False, "--explain", help="输出每个待处理影响的详细动作说明"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """触发慢轨知识网融合（消费 pending_impacts、更新/新建 wiki 页、修复 wiki 断链并按范围 git commit）。"""
    res = _run_daemon_command(
        ctx,
        output,
        "/fuse",
        {"dry_run": dry_run, "explain": explain},
        json_out=json_out,
        no_auto_start=no_auto_start,
    )
    if res is None:
        return

    mode_tag = "DRY-RUN" if dry_run else "APPLY"
    processed = _count(res.get("processed_impacts") if "processed_impacts" in res else res.get("processed"))
    updated = _count(res.get("updated_wiki") or res.get("updated_pages") or res.get("updated"))
    created = _count(res.get("created_topics") or res.get("created_pages") or res.get("created"))
    repaired = _count(res.get("repaired_wiki") or res.get("repaired_pages") or res.get("repaired"))
    notes_warn = _count(res.get("notes_warnings"))
    console.print(
        f"[green]慢轨融合完成 ({mode_tag})：[/green]"
        f"processed={processed}, updated={updated}, created={created}, "
        f"repaired={repaired}, notes_warnings={notes_warn}"
    )
    actions = res.get("events") or res.get("actions") or res.get("decisions") or []
    if explain and isinstance(actions, list) and actions:
        table = Table(title="慢轨融合详情 (--explain)")
        table.add_column("来源", style="cyan")
        table.add_column("动作", justify="center")
        table.add_column("目标页")
        table.add_column("说明")
        for a in actions:
            if not isinstance(a, dict):
                continue
            targets = a.get("target_path") or a.get("target") or a.get("targets") or ""
            if isinstance(targets, list):
                targets = ", ".join(str(t) for t in targets)
            table.add_row(
                str(a.get("source_path") or a.get("source", "")),
                str(a.get("action") or a.get("op") or a.get("event_type", "")),
                str(targets),
                str(a.get("reason") or a.get("detail", "")),
            )
        console.print(table)


@app.command()
def lint(
    ctx: typer.Context,
    fix_links: bool = typer.Option(False, "--fix-links", help="自动重写可唯一解析的失效相对链接"),
    semantic: bool = typer.Option(False, "--semantic", help="启用语义检查（Phase 3 扩展）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """执行确定性知识库健康检查（断链、孤岛、缺附件、frontmatter、表格规范、重复标题）。"""
    res = _run_daemon_command(
        ctx,
        output,
        "/lint",
        {"fix_links": fix_links, "semantic": semantic},
        json_out=json_out,
        no_auto_start=no_auto_start,
    )
    if res is None:
        return
    summary = res.get("summary", {})
    color = "green" if res.get("ok") else "yellow"
    console.print(
        f"[{color}]Lint 完成：[/{color}]docs={summary.get('total_docs', 0)}, "
        f"errors={summary.get('errors', 0)}, warnings={summary.get('warnings', 0)}, "
        f"broken_links={summary.get('broken_links', 0)}, fixed={summary.get('fixed_links', 0)}"
    )
    if res.get("issues"):
        table = Table(title="Lint 问题清单")
        table.add_column("级别", justify="center")
        table.add_column("类型", style="cyan")
        table.add_column("路径")
        table.add_column("说明")
        for issue in res["issues"]:
            table.add_row(
                str(issue.get("severity", "")),
                str(issue.get("code", "")),
                str(issue.get("path", "")),
                str(issue.get("message", "")),
            )
        console.print(table)
    sem = res.get("semantic")
    if isinstance(sem, dict):
        stale = sem.get("stale_pages") or []
        contras = sem.get("contradictions") or []
        console.print(
            f"[cyan]语义审计：[/cyan]stale_pages={len(stale)}, contradictions={len(contras)}"
        )
        if stale:
            st_table = Table(title="陈旧页面（上游已更新）")
            st_table.add_column("Wiki 页面", style="cyan")
            st_table.add_column("上游来源")
            st_table.add_column("Wiki 更新时间")
            st_table.add_column("上游更新时间")
            for s in stale:
                st_table.add_row(
                    str(s.get("wiki_path", "")),
                    str(s.get("upstream_path", "")),
                    str(s.get("wiki_updated_at", "")),
                    str(s.get("upstream_updated_at", "")),
                )
            console.print(st_table)
        if contras:
            ct_table = Table(title="跨页事实矛盾")
            ct_table.add_column("页面 A", style="cyan")
            ct_table.add_column("页面 B", style="cyan")
            ct_table.add_column("冲突说明")
            for c in contras:
                ct_table.add_row(
                    str(c.get("page_a", "")),
                    str(c.get("page_b", "")),
                    str(c.get("reason") or f"{c.get('claim_a', '')} vs {c.get('claim_b', '')}"),
                )
            console.print(ct_table)


@app.command("sync-memory")
def sync_memory_cmd(
    ctx: typer.Context,
    dry_run: bool = typer.Option(False, "--dry-run", help="仅预览 mem0 增量抽象，不写入文件"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """将 mem0 长期记忆作为输入源增量聚类并同步到 docs/wiki/entities/。"""
    res = _run_daemon_command(
        ctx,
        output,
        "/sync-memory",
        {"dry_run": dry_run},
        json_out=json_out,
        no_auto_start=no_auto_start,
    )
    if res is None:
        return
    mode_tag = "DRY-RUN" if dry_run else "APPLY"
    created = res.get("created_entities") or []
    updated = res.get("updated_entities") or []
    console.print(
        f"[green]mem0 记忆同步完成 ({mode_tag})：[/green]"
        f"total={res.get('total_memories', 0)}, new={res.get('new_memories', 0)}, "
        f"created_entities={len(created) if isinstance(created, list) else created}, "
        f"updated_entities={len(updated) if isinstance(updated, list) else updated}, "
        f"evolution_entries={res.get('evolution_entries', 0)}"
    )


@export_app.command("ref")
def export_ref_cmd(
    target_type: str = typer.Argument(..., help="导出目标类型：feishu / video"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """打印对应导出目标的便携 Skill/Reference 规范（供任意 Agent/Harness 读取）。"""
    kind = target_type.strip().lower()
    ref_path = _reference_doc_path("export", kind)
    if not ref_path.is_file():
        raise typer.BadParameter(f"未找到导出规范文件：{ref_path}")
    text = ref_path.read_text(encoding="utf-8")
    if json_out:
        _echo_json({"type": kind, "reference_path": str(ref_path), "content": text})
    else:
        typer.echo(text)


@export_app.command("feishu")
def export_feishu_cmd(
    ctx: typer.Context,
    file: str | None = typer.Option(None, "--file", "-f", help="要导出的单篇 Markdown 文件路径（相对 vault 或 docs/）"),
    topic: str | None = typer.Option(None, "--topic", "-t", help="按主题检索 wiki/ 并综合导出飞书文档"),
    top_k: int = typer.Option(5, "--top-k", "-k", min=1, max=20, help="按主题导出时检索的相关 wiki 页数量"),
    folder_token: str | None = typer.Option(None, "--folder-token", help="目标飞书云空间文件夹 token（覆盖 config.yaml）"),
    dry_run: bool = typer.Option(False, "--dry-run", help="仅预览导出动作，不调用 lark-cli 且不改写文件"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """导出单篇 Markdown 或按主题综合导出至飞书文档（绑定 feishu_doc_token 支持原地更新）。"""
    if bool(file) == bool(topic):
        raise typer.BadParameter("请指定 --file 或 --topic 之一（二选一）。")
    payload: dict[str, Any] = {
        "file_path": file,
        "topic": topic,
        "top_k": top_k,
        "folder_token": folder_token,
        "dry_run": dry_run,
    }
    res = _run_daemon_command(ctx, output, "/export/feishu", payload, json_out=json_out, no_auto_start=no_auto_start)
    if res is None:
        return
    mode_tag = "DRY-RUN" if dry_run else str(res.get("action", "export")).upper()
    console.print(
        f"[green]飞书导出完成 ({mode_tag})：[/green]"
        f"mode={res.get('mode')}, token={res.get('doc_token') or 'N/A'}, url={res.get('url') or 'N/A'}"
    )


def _video_renderer_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "video-renderer"


def _default_video_output_path(script_path: Path, slug: str, vault: Path | None) -> Path:
    if vault is not None:
        return (vault / "docs" / "exports" / "video" / f"{slug}.mp4").resolve()
    return (script_path.resolve().parent / f"{slug}.mp4").resolve()


def _format_video_issue(item: Any) -> tuple[str, str, str]:
    if isinstance(item, dict):
        code = str(item.get("code", ""))
        loc = str(item.get("scene") or item.get("location") or item.get("line") or "")
        msg = str(item.get("message") or item.get("detail") or item)
        return code, loc, msg
    return "", "", str(item)


@video_app.command("lint")
def export_video_lint_cmd(
    script_path: Path = typer.Argument(..., help="视频分镜 Markdown 脚本路径"),
    vault: Path | None = typer.Option(None, "--vault", help="wiki vault 根目录（不传则自动从脚本路径推断）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """确定性校验视频分镜脚本（frontmatter、场景头、资产路径、keyframe 契约与 Beats）。"""
    from aiwiki.video_export import lint_video_script

    res = lint_video_script(script_path, vault_root=vault)
    ok = bool(res.get("ok"))
    if json_out:
        _echo_json(res)
        if not ok:
            raise typer.Exit(code=1)
        return

    summary = res.get("summary") or {}
    color = "green" if ok else "red"
    console.print(
        f"[{color}]视频脚本 Lint {'通过' if ok else '未通过'}：[/{color}]"
        f"scenes={summary.get('scenes', 0)}, beats={summary.get('beats', 0)}, "
        f"errors={summary.get('errors', len(res.get('errors') or []))}, "
        f"warnings={summary.get('warnings', len(res.get('warnings') or []))}"
    )
    errors = res.get("errors") or []
    warnings = res.get("warnings") or []
    if errors or warnings:
        table = Table(title="视频脚本 Lint 问题清单")
        table.add_column("级别", justify="center")
        table.add_column("类型", style="cyan")
        table.add_column("位置")
        table.add_column("说明")
        for err in errors:
            code, loc, msg = _format_video_issue(err)
            table.add_row("[red]error[/red]", code, loc, msg)
        for warn in warnings:
            code, loc, msg = _format_video_issue(warn)
            table.add_row("[yellow]warning[/yellow]", code, loc, msg)
        console.print(table)
    if not ok:
        raise typer.Exit(code=1)


@video_app.command("compile")
def export_video_compile_cmd(
    script_path: Path = typer.Argument(..., help="视频分镜 Markdown 脚本路径"),
    vault: Path | None = typer.Option(None, "--vault", help="wiki vault 根目录（不传则自动从脚本路径推断）"),
    tts: str | None = typer.Option(None, "--tts", help="覆盖 TTS 引擎：ark / openai / local / edge / none"),
    no_tts: bool = typer.Option(False, "--no-tts", help="禁用 TTS，按字数确定性估算时长"),
    regen_images: bool = typer.Option(False, "--regen-images", help="强制重新生成 image_prompt 概念图"),
    skip_snapshots: bool = typer.Option(False, "--skip-snapshots", help="跳过 Playwright 关键帧静态预览截图"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """编译视频分镜脚本为 storyboard.json 与 Remotion 资源包（含 TTS 缓存与预览图回写）。"""
    from aiwiki.video_export import compile_video_script

    valid_tts = ("ark", "openai", "local", "edge", "none")
    if tts is not None and tts not in valid_tts:
        raise typer.BadParameter(f"--tts 仅支持 {' / '.join(valid_tts)}")
    tts_override = "none" if no_tts else tts

    res = compile_video_script(
        script_path,
        vault_root=vault,
        tts_override=tts_override,
        regen_images=regen_images,
        skip_snapshots=skip_snapshots,
    )
    ok = bool(res.get("ok", True))
    if json_out:
        _echo_json(res)
        if not ok:
            raise typer.Exit(code=1)
        return

    fps = int(res.get("fps") or 30)
    total_frames = int(res.get("total_frames") or 0)
    duration_sec = total_frames / fps if fps > 0 else 0.0
    console.print(
        f"[green]视频脚本编译完成：[/green]slug={res.get('slug')}, "
        f"scenes={res.get('scenes', 0)}, frames={total_frames} ({duration_sec:.1f}s @ {fps}fps), "
        f"tts(hit={res.get('tts_cache_hits', 0)}, gen={res.get('tts_generated', 0)}), "
        f"images={len(res.get('generated_images') or [])}, "
        f"snapshots={len(res.get('generated_snapshots') or [])}"
    )
    console.print(f"  storyboard: {res.get('storyboard_path')}")
    console.print(f"  bundle_dir: {res.get('bundle_dir')}")
    if not ok:
        raise typer.Exit(code=1)


@video_app.command("preview")
def export_video_preview_cmd(
    script_path: Path = typer.Argument(..., help="视频分镜 Markdown 脚本路径"),
    vault: Path | None = typer.Option(None, "--vault", help="wiki vault 根目录（不传则自动从脚本路径推断）"),
    no_tts: bool = typer.Option(False, "--no-tts", help="禁用 TTS，按字数确定性估算时长"),
    port: int = typer.Option(3000, "--port", min=1, max=65535, help="Remotion Studio 监听端口"),
) -> None:
    """编译视频分镜并启动 Remotion Studio 本地可视化预览。"""
    from aiwiki.video_export import compile_video_script

    renderer_dir = _video_renderer_dir()
    if not renderer_dir.is_dir():
        console.print(f"[red]未找到 Remotion 渲染工程目录：[/red]{renderer_dir}")
        raise typer.Exit(code=1)

    res = compile_video_script(
        script_path,
        vault_root=vault,
        tts_override="none" if no_tts else None,
    )
    storyboard_path = str(Path(res["storyboard_path"]).resolve())
    bundle_dir = str(Path(res["bundle_dir"]).resolve())

    cmd = [
        "npx",
        "remotion",
        "studio",
        "src/index.ts",
        f"--public-dir={bundle_dir}",
        f"--port={port}",
    ]
    console.print(f"[cyan]启动 Remotion Studio (port={port})：[/cyan]{storyboard_path}")
    proc = subprocess.run(cmd, cwd=renderer_dir, check=False)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


@video_app.command("render")
def export_video_render_cmd(
    script_path: Path = typer.Argument(..., help="视频分镜 Markdown 脚本路径"),
    output: Path | None = typer.Option(
        None, "-o", "--output", help="输出 MP4 文件路径（默认 docs/exports/video/<slug>.mp4）"
    ),
    vault: Path | None = typer.Option(None, "--vault", help="wiki vault 根目录（不传则自动从脚本路径推断）"),
    no_tts: bool = typer.Option(False, "--no-tts", help="禁用 TTS，按字数确定性估算时长"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
) -> None:
    """编译视频分镜并调用 Remotion 渲染输出 1080p MP4 视频。"""
    from aiwiki.video_export import compile_video_script

    renderer_dir = _video_renderer_dir()
    if not renderer_dir.is_dir():
        msg = f"未找到 Remotion 渲染工程目录：{renderer_dir}"
        if json_out:
            _echo_json({"ok": False, "error": msg})
        else:
            console.print(f"[red]{msg}[/red]")
        raise typer.Exit(code=1)

    res = compile_video_script(
        script_path,
        vault_root=vault,
        tts_override="none" if no_tts else None,
    )
    slug = str(res.get("slug") or script_path.stem)
    storyboard_path = str(Path(res["storyboard_path"]).resolve())
    bundle_dir = str(Path(res["bundle_dir"]).resolve())
    out_mp4 = output.resolve() if output is not None else _default_video_output_path(script_path, slug, vault)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "npx",
        "remotion",
        "render",
        "src/index.ts",
        "StoryboardVideo",
        str(out_mp4),
        f"--props={storyboard_path}",
        f"--public-dir={bundle_dir}",
    ]
    if not json_out:
        console.print(f"[cyan]正在渲染 MP4：[/cyan]{out_mp4}")

    proc = subprocess.run(
        cmd,
        cwd=renderer_dir,
        check=False,
        capture_output=json_out,
        text=json_out,
    )
    if proc.returncode != 0:
        if json_out:
            _echo_json(
                {
                    "ok": False,
                    "slug": slug,
                    "output_path": str(out_mp4),
                    "storyboard_path": storyboard_path,
                    "bundle_dir": bundle_dir,
                    "returncode": proc.returncode,
                    "stderr": (proc.stderr or "").strip(),
                }
            )
        else:
            console.print(f"[red]Remotion 渲染失败 (exit={proc.returncode})[/red]")
        raise typer.Exit(code=proc.returncode)

    payload = {
        "ok": True,
        "slug": slug,
        "output_path": str(out_mp4),
        "storyboard_path": storyboard_path,
        "bundle_dir": bundle_dir,
        "total_frames": res.get("total_frames"),
        "fps": res.get("fps"),
        "scenes": res.get("scenes"),
    }
    if json_out:
        _echo_json(payload)
        return
    fps = int(res.get("fps") or 30)
    total_frames = int(res.get("total_frames") or 0)
    duration_sec = total_frames / fps if fps > 0 else 0.0
    console.print(
        f"[green]MP4 渲染完成：[/green]{out_mp4} "
        f"({total_frames} frames, {duration_sec:.1f}s @ {fps}fps)"
    )


@app.command()
def write(
    ctx: typer.Context,
    zone: str = typer.Option(..., "--zone", "-z", help="目标分区：wiki / wiki/topics / wiki/entities / notes / sources"),
    slug: str = typer.Option(..., "--slug", "-s", help="文档 slug（可含子路径，如 attention-kernel）"),
    file: Path | None = typer.Option(None, "--file", "-f", help="从本地 Markdown 文件读取正文（不传则读 --content 或 stdin）"),
    content: str | None = typer.Option(None, "--content", help="直接传入 Markdown 正文"),
    title: str | None = typer.Option(None, "--title", help="写入/覆盖 frontmatter.title"),
    kind: str | None = typer.Option(None, "--kind", help="写入/覆盖 frontmatter.kind"),
    frontmatter_json: str | None = typer.Option(None, "--frontmatter-json", help="额外 frontmatter JSON 对象"),
    patch: bool = typer.Option(False, "--patch", help="局部 Patch 模式（保留已有 frontmatter 与未修改 H2 章节）"),
    no_sync: bool = typer.Option(False, "--no-sync", help="仅写文件，不立即触发快轨同步"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """按统一规范写入/更新 Markdown（自动规范化公式、合并 frontmatter、校验表格规范并触发快轨同步）。"""
    if file is not None:
        if not file.is_file():
            raise typer.BadParameter(f"文件不存在：{file}")
        body = file.read_text(encoding="utf-8")
    elif content is not None:
        body = content
    else:
        body = sys.stdin.read()

    fm: dict[str, Any] = {}
    if frontmatter_json:
        try:
            parsed = json.loads(frontmatter_json)
            if not isinstance(parsed, dict):
                raise ValueError("must be JSON object")
            fm.update(parsed)
        except Exception as exc:
            raise typer.BadParameter(f"--frontmatter-json 解析失败：{exc}") from exc
    if title is not None:
        fm["title"] = title
    if kind is not None:
        fm["kind"] = kind

    res = _run_daemon_command(
        ctx,
        output,
        "/write",
        {
            "zone": zone,
            "slug": slug,
            "content": body,
            "frontmatter": fm or None,
            "patch": patch,
            "sync": not no_sync,
        },
        json_out=json_out,
        no_auto_start=no_auto_start,
    )
    if res is None:
        return
    console.print(f"[green]已写入：[/green]{res.get('path')} (sha256={str(res.get('sha256', ''))[:12]})")


@media_app.command("put")
def media_put(
    ctx: typer.Context,
    path_or_url: str = typer.Argument(..., help="本地文件路径或 HTTP(S) URL"),
    bucket: str = typer.Option(..., "--bucket", "-b", help="附件归档子目录名（docs/attachments/<bucket>/）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """本地化下载/归档图片或 PDF，按 SHA-256 去重并返回规范相对路径。"""
    res = _run_daemon_command(
        ctx,
        output,
        "/media/put",
        {"src_path_or_url": path_or_url, "bucket": bucket},
        json_out=json_out,
        no_auto_start=no_auto_start,
    )
    if res is None:
        return
    dedup_tag = " (去重复用)" if res.get("deduplicated") else ""
    console.print(f"[green]已归档{dedup_tag}：[/green]{res.get('rel_path')}")


@app.command("parse-pdf")
def parse_pdf_cmd(
    ctx: typer.Context,
    path_or_url: str = typer.Argument(..., help="本地 PDF 路径或 PDF URL"),
    bucket: str | None = typer.Option(None, "--bucket", "-b", help="归档子目录名（默认从文件名派生）"),
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    no_auto_start: bool = typer.Option(False, "--no-auto-start", help="禁用自动拉起 daemon"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """归档本地 PDF 或 PDF URL，提取 Markdown 正文与内嵌图片清单。"""
    payload: dict[str, Any] = {"path_or_url": path_or_url}
    if bucket is not None:
        payload["bucket"] = bucket
    res = _run_daemon_command(ctx, output, "/parse-pdf", payload, json_out=json_out, no_auto_start=no_auto_start)
    if res is None:
        return
    console.print(
        f"[green]PDF 解析完成：[/green]{res.get('pdf_rel_path')} "
        f"(pages={res.get('page_count', 0)}, images={len(res.get('images', []))})"
    )


@daemon_app.command("status")
def daemon_status_cmd(
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """查看 aiwiki-daemon 运行状态（不会自动拉起）。"""
    res = daemon_status(output)
    if json_out:
        _echo_json(res)
        return
    if res.get("running"):
        watcher_state = "active" if res.get("watcher_active") else "inactive"
        console.print(
            f"[green]aiwiki-daemon 运行中[/green] (pid={res['pid']}, version={res.get('version')}, "
            f"watcher={res.get('watcher_backend', 'disabled')}/{watcher_state}, "
            f"pending_impacts={res.get('pending_impacts', 0)}, vault={res['vault_root']})"
        )
    else:
        console.print(f"[yellow]aiwiki-daemon 未运行[/yellow] (vault={res['vault_root']})")


@daemon_app.command("start")
def daemon_start_cmd(
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """幂等启动 aiwiki-daemon。"""
    try:
        res = ensure_daemon(output)
    except DaemonError as exc:
        console.print(f"[red]启动失败：[/red]{exc}")
        raise typer.Exit(code=1) from exc
    if json_out:
        _echo_json(res)
        return
    console.print(f"[green]aiwiki-daemon 已就绪[/green] (pid={res['pid']}, vault={res['vault_root']})")


@daemon_app.command("stop")
def daemon_stop_cmd(
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """停止正在运行的 aiwiki-daemon。"""
    res = daemon_stop(output)
    if json_out:
        _echo_json(res)
        return
    if res.get("stopped"):
        console.print(f"[green]aiwiki-daemon 已停止[/green] (pid={res.get('pid')})")
    else:
        console.print("[yellow]aiwiki-daemon 未在运行。[/yellow]")


@daemon_app.command("restart")
def daemon_restart_cmd(
    json_out: bool = typer.Option(False, "--json", help="输出结构化 JSON"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """重启 aiwiki-daemon。"""
    try:
        res = daemon_restart(output)
    except DaemonError as exc:
        console.print(f"[red]重启失败：[/red]{exc}")
        raise typer.Exit(code=1) from exc
    if json_out:
        _echo_json(res)
        return
    cur = res.get("current", {})
    console.print(f"[green]aiwiki-daemon 已重启[/green] (pid={cur.get('pid')})")


@daemon_app.command("logs")
def daemon_logs_cmd(
    lines: int = typer.Option(50, "--lines", "-n", min=1, max=1000, help="展示末尾日志行数"),
    output: Path = typer.Option(
        ...,
        "--output",
        "-o",
        default_factory=_default_vault,
        help="Vault 根目录（默认读取 $AIWIKI_VAULT，或向上自动探测 .aiwiki/）",
    ),
) -> None:
    """查看 .aiwiki/daemon.log 末尾日志。"""
    text = daemon_logs(output, lines=lines)
    if not text:
        console.print("[yellow]暂无 daemon 日志。[/yellow]")
        return
    typer.echo(text)


@app.callback()
def _main(
    ctx: typer.Context,
    no_auto_start: bool = typer.Option(
        False, "--no-auto-start", help="禁用命令执行前自动拉起 aiwiki-daemon（调试用）"
    ),
) -> None:
    ctx.ensure_object(dict)
    ctx.obj["no_auto_start"] = no_auto_start


if __name__ == "__main__":
    app()
