"""页面生成：样片关卡、AsyncOpen 并发逐页生成、状态文件断点续跑。"""

import asyncio
import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn

from aiwiki.llm import chat_text
from aiwiki.markdown import normalize_math
from aiwiki.sources import ContextBundle

STATE_FILENAME = ".aiwiki_state.json"

SYSTEM_PROMPT = """你是资深技术 wiki 作者，根据大纲和素材撰写单个 wiki 页面。
写作要求：
1. 全部使用中文，输出纯 Markdown，以一级标题 `# 页面标题` 开头，不要输出任何解释或代码块包裹。
2. 内容必须基于给定素材，事实优先；素材不足处明确标注“待补充”，不得编造引用来源。
3. 结构清晰，合理使用二级/三级标题、列表、表格；需要流程说明时使用 mermaid 代码块。
4. 只能使用“可用内链清单”中的页面做内链，链接格式固定为 `[标题](./{slug}.md)`；首页需链接到其余所有页面。
5. 首页只做概览和导航，约 1500 字；专题页约 2000 字，二级标题不超过六个。取舍细节以保证每节完整，不重复背景、导航或完整引文清单。
6. 公式遵循 Obsidian Markdown：行内写 `$公式$`，定界符紧贴公式；行间公式用 `$$` 开始和结束，两个 `$$` 各自独占一行，公式块紧接上下文，前后只换行，不插入空白行。不要用 LaTeX 括号定界符、反引号或代码块包裹公式。
7. 图片和附件只引用素材中明确给出的本地文件路径；从当前页面以相对路径指向 `docs/attachments/` 内的文件。例如根部页面用 `![说明](./attachments/image.png)` 或 `[附件名](./attachments/file.pdf)`。保留真实文件名，不编造路径。
8. 将与本页内容相关的图片、白板和文件链接插入正文。先看它们在源文档中的标题、图注及前后段落（飞书素材优先参考原文位置），再放到本页讲解同一概念、步骤或实验结果的段落附近；若原文在图后解释结果，保留这一阅读顺序。不要隔开引导句与其后的公式、表格或列表。图片和白板用 Markdown 图片语法直接显示，并用有意义的替代文本；PDF、HTML 等文件用普通链接，并在附近说明用途。不要集中堆放在文末、附录或附件清单中；缺少对应上下文时不要硬插。
9. 多图排版遵循“纯 Markdown 表格 + 共享 CSS 等高放缩”规范，保证 Obsidian 与 MkDocs 一致显示：
   - 若源文档（如飞书分栏或表格）将多张图并排，或正文同一位置连续出现 2–4 张同主题对比图、步骤图、算法图+白板图、实验曲线图时，用标准 Markdown 表格并排（图片放第一行，分隔行用 `:---:` 居中，下一行放对应简洁图注）；4 张同类图可排为单行 4 列或 2×2 两行，单行尽量不超过 4 张。
   - 表格内图片严禁使用 `![说明|500](...)` 这类 Obsidian 宽度后缀（`|` 会破坏表格列结构），也不要使用原生 HTML `<img>` 或 `{ width=... }` 属性，缩放统一交给共享 CSS 处理。
   - 若图片分属不同段落/子节、或两张图几何比例极度悬殊（如超宽架构图配竖长图），保持独立成行，不要为并排而破坏行文顺序。
10. 不要添加 front matter，不要输出评审过程，只输出正文。"""

console = Console()


def _state_path(out_dir: Path) -> Path:
    return out_dir / STATE_FILENAME


def load_state(out_dir: Path) -> dict[str, Any]:
    path = _state_path(out_dir)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"sample_approved": False, "pages": {}}


def save_state(out_dir: Path, state: dict[str, Any]) -> None:
    _state_path(out_dir).write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def make_link_map(outline: dict[str, Any]) -> str:
    lines = [
        f"- {page['title']} → ./{page['slug']}.md"
        for page in outline["pages"]
    ]
    return "\n".join(lines)


def _page_prompt(
    page: dict[str, Any],
    bundle: ContextBundle,
    link_map: str,
    feedback: str | None = None,
) -> str:
    feedback_block = (
        "\n## 上一版的评审反馈\n"
        "先反思上一版被指出问题的根因（事实依据、结构表达、内链合规各自错在哪里），"
        f"再重写全文并针对性修复，禁止只做措辞层面的表面修改：\n{feedback}\n"
        if feedback
        else ""
    )
    return f"""## 本页任务
- 标题：{page['title']}
- 所属章节：{page['section']}
- 页面目标：{page['summary']}
- 参考素材：{', '.join(page.get('sources', [])) or '全部素材'}

## 可用内链清单（禁止链接清单之外的页面）
{link_map}
{feedback_block}
## 素材
{bundle.render()}"""


async def _generate_one(
    page: dict[str, Any],
    bundle: ContextBundle,
    link_map: str,
    semaphore: asyncio.Semaphore,
    feedback: str | None = None,
) -> str:
    async with semaphore:
        return await chat_text(
            SYSTEM_PROMPT,
            _page_prompt(page, bundle, link_map, feedback),
            temperature=0.3,
            max_tokens=8192,
        )


def _write_page(out_dir: Path, slug: str, content: str) -> Path:
    docs_dir = out_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    target = docs_dir / f"{slug}.md"
    target.write_text(normalize_math(content).strip() + "\n", encoding="utf-8")
    return target


async def generate_sample(
    outline: dict[str, Any],
    bundle: ContextBundle,
    out_dir: Path,
    feedback: str | None = None,
) -> Path:
    """第二道关卡：只生成大纲第一页（首页）作为风格样片；feedback 非空时按评审意见重写。"""
    first = outline["pages"][0]
    content = await _generate_one(
        first, bundle, make_link_map(outline), asyncio.Semaphore(1), feedback
    )
    return _write_page(out_dir, first["slug"], content)


async def generate_rest(
    outline: dict[str, Any],
    bundle: ContextBundle,
    out_dir: Path,
    concurrency: int,
) -> None:
    """并发生成剩余页面，已完成的页面自动跳过（断点续跑）。"""
    state = load_state(out_dir)
    done = state.setdefault("pages", {})
    pending = [page for page in outline["pages"] if done.get(page["slug"]) != "done"]
    if not pending:
        console.print("[green]所有页面均已生成，无需重复调用模型。[/green]")
        return

    semaphore = asyncio.Semaphore(concurrency)
    link_map = make_link_map(outline)
    async def generate_page(page: dict[str, Any]) -> tuple[str, str]:
        return page["slug"], await _generate_one(page, bundle, link_map, semaphore)

    tasks = [asyncio.create_task(generate_page(page)) for page in pending]
    try:
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            bar = progress.add_task("生成 wiki 页面", total=len(tasks))
            for task in asyncio.as_completed(tasks):
                slug, content = await task
                _write_page(out_dir, slug, content)
                done[slug] = "done"
                save_state(out_dir, state)
                progress.update(bar, advance=1)
    finally:
        unfinished = [t for t in tasks if not t.done()]
        for t in unfinished:
            t.cancel()
        if unfinished:
            await asyncio.gather(*unfinished, return_exceptions=True)
