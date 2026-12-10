"""LLM and deterministic extractive summarizers for L2 sections and L1 docs."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import re
from typing import Any, TypeVar

from aiwiki.errors import ProviderResponseError
from aiwiki.parsing import FoldUnit, ParsedDocumentTree
from aiwiki.settings import IndexingSettings, ProviderSettings, Settings

_PREFIX_RE = re.compile(r"^(?:摘要|总结|概述|summary)\s*[:：]\s*", flags=re.IGNORECASE)
_T = TypeVar("_T")


def chat_json(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Lazily delegate chat_json to avoid importing openai/providers at module load."""
    from aiwiki.providers.llm import chat_json as _chat_json

    return _chat_json(*args, **kwargs)


def chat_text_sync(*args: Any, **kwargs: Any) -> str:
    """Lazily delegate chat_text_sync to avoid importing openai/providers at module load."""
    from aiwiki.providers.llm import chat_text_sync as _chat_text_sync

    return _chat_text_sync(*args, **kwargs)
_FENCE_RE = re.compile(r"```.*?```|~~~.*?~~~", flags=re.DOTALL)
_TRUNCATE_MARKER = "\n...[中间内容已省略]...\n"

_SECTION_BATCH_SYSTEM_PROMPT = (
    "你是技术知识库渐进式披露摘要引擎。请为给定的各个章节分别生成 1~3 句高信息密度的中文摘要（80~180字）。"
    "必须保留核心术语、公式含义、关键参数/形状、结论与边界条件，不要说“本节介绍了”等空话。"
    '严格输出 JSON：{"summaries": {"<section_key>": "<该节摘要>"}}。'
)
_SECTION_SINGLE_SYSTEM_PROMPT = (
    "请用 1~3 句高信息密度中文概括以下技术章节核心机制、参数与结论（不要写“本节介绍了”）："
)
_DOC_SUMMARY_SYSTEM_PROMPT = (
    "你是技术知识库全局索引摘要器。请根据文档标题大纲与各小节要点，生成一段 2~4 句（100~220字）的高信息密度全文摘要，"
    "用于让检索系统和阅读 Agent 一眼判断该文档覆盖哪些核心技术概念、机制对比与适用场景。"
    "严禁使用“本文介绍了/本篇文档主要讲解”等废话开头，直接陈述核心内容。"
    '严格输出 JSON：{"summary": "<全文摘要>"}。'
)


def _truncate_head_tail(text: str, max_chars: int = 4000) -> str:
    """Keep head (~65%) and tail (~35%) when text exceeds max_chars."""
    if len(text) <= max_chars:
        return text
    budget = max_chars - len(_TRUNCATE_MARKER)
    if budget <= 1:
        return text[:max_chars]
    head_chars = max(1, int(budget * 0.65))
    tail_chars = max(1, budget - head_chars)
    return f"{text[:head_chars]}{_TRUNCATE_MARKER}{text[-tail_chars:]}"


def get_summary_signature(settings: Settings | None = None) -> str:
    """Return deterministic signature of LLM provider, model, and summary prompts."""
    cfg = settings if settings is not None else Settings.load()
    prov = (cfg.providers.llm_provider or "").strip().lower()
    model = (cfg.providers.llm_model or "").strip()
    payload = "\0".join(
        (
            prov,
            model,
            _SECTION_BATCH_SYSTEM_PROMPT,
            _SECTION_SINGLE_SYSTEM_PROMPT,
            _DOC_SUMMARY_SYSTEM_PROMPT,
        )
    )
    prompt_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{prov}:{model}:{prompt_hash}"


def clean_one_line_summary(text: str) -> str:
    """Normalize a summary string to one clean line without redundant prefixes."""
    cleaned = re.sub(r"\s+", " ", str(text or "").strip())
    return _PREFIX_RE.sub("", cleaned).strip()


def fallback_extractive_summary(raw_text: str, max_chars: int = 180) -> str:
    """Deterministic fallback summary if text is tiny or an entry is omitted."""
    no_code = _FENCE_RE.sub(" [代码段] ", raw_text)
    compact = re.sub(r"\s+", " ", no_code).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"


def _build_section_batches(
    units: list[FoldUnit], max_items: int, max_chars: int
) -> list[list[FoldUnit]]:
    batches: list[list[FoldUnit]] = []
    cur_batch: list[FoldUnit] = []
    cur_chars = 0
    for unit in units:
        snippet_len = min(len(unit.raw_text), 4000)
        if cur_batch and (len(cur_batch) >= max_items or cur_chars + snippet_len > max_chars):
            batches.append(cur_batch)
            cur_batch = []
            cur_chars = 0
        cur_batch.append(unit)
        cur_chars += snippet_len
    if cur_batch:
        batches.append(cur_batch)
    return batches


def _summarize_single_section(
    doc_title: str,
    unit: FoldUnit,
    settings: Settings | None,
) -> tuple[str, str]:
    try:
        single_text = chat_text_sync(
            _SECTION_SINGLE_SYSTEM_PROMPT,
            f"文档：{doc_title}\n章节：{unit.heading_path}\n\n{_truncate_head_tail(unit.raw_text, max_chars=4000)}",
            temperature=0.2,
            max_tokens=320,
            settings=settings,
        )
    except ProviderResponseError:
        return unit.section_key, fallback_extractive_summary(unit.raw_text)
    summary = clean_one_line_summary(single_text) or fallback_extractive_summary(unit.raw_text)
    return unit.section_key, summary


def _attach_partial_summaries(exc: BaseException, results: dict[str, str]) -> None:
    """Merge already-completed summaries with any nested partial summaries onto exc."""
    nested = getattr(exc, "_partial_summaries", None)
    merged = {**results, **(nested if isinstance(nested, dict) else {})}
    if merged:
        setattr(exc, "_partial_summaries", merged)


def _run_parallel_summary_map(
    max_workers: int,
    fn: Callable[[_T], dict[str, str]],
    items: list[_T],
    results: dict[str, str],
) -> None:
    """Execute fn across items in a bounded pool, cancelling queued work on failure."""
    pool = ThreadPoolExecutor(max_workers=max_workers)
    futures: list[Any] = []
    try:
        futures = [pool.submit(fn, item) for item in items]
        for fut in as_completed(futures):
            results.update(fut.result())
    except BaseException as exc:
        pool.shutdown(wait=False, cancel_futures=True)
        for fut in futures:
            if fut.done() and not fut.cancelled():
                try:
                    results.update(fut.result())
                except BaseException as fut_exc:
                    fut_partial = getattr(fut_exc, "_partial_summaries", None)
                    if isinstance(fut_partial, dict):
                        results.update(fut_partial)
        _attach_partial_summaries(exc, results)
        raise
    else:
        pool.shutdown(wait=True)


def _summarize_section_batch(
    doc_title: str,
    batch: list[FoldUnit],
    settings: Settings | None,
    *,
    max_workers: int = 1,
) -> dict[str, str]:
    blocks: list[str] = [f"文档标题: {doc_title}\n"]
    for u in batch:
        sub_hint = f"\n包含子标题: {', '.join(u.subheadings)}" if u.subheadings else ""
        blocks.append(
            f"[SECTION {u.section_key}]\n"
            f"章节路径: {u.heading_path}{sub_hint}\n"
            f"正文:\n{_truncate_head_tail(u.raw_text, max_chars=4000)}\n"
        )
    resp: dict[str, Any] | None = None
    try:
        resp = chat_json(
            _SECTION_BATCH_SYSTEM_PROMPT,
            "\n".join(blocks),
            temperature=0.2,
            max_tokens=2048,
            settings=settings,
        )
    except ProviderResponseError:
        resp = None

    batch_results: dict[str, str] = {}
    raw_map = resp.get("summaries") if isinstance(resp, dict) else None
    if isinstance(raw_map, dict):
        for u in batch:
            val = raw_map.get(u.section_key)
            if isinstance(val, str) and val.strip():
                batch_results[u.section_key] = clean_one_line_summary(val)

    missing = [u for u in batch if u.section_key not in batch_results]
    if missing:
        def _single_as_dict(unit: FoldUnit) -> dict[str, str]:
            key, summary = _summarize_single_section(doc_title, unit, settings)
            return {key: summary}

        if len(missing) > 1 and max_workers > 1:
            _run_parallel_summary_map(
                min(max_workers, len(missing)),
                _single_as_dict,
                missing,
                batch_results,
            )
        else:
            try:
                for u in missing:
                    key, summary = _summarize_single_section(doc_title, u, settings)
                    batch_results[key] = summary
            except BaseException as exc:
                _attach_partial_summaries(exc, batch_results)
                raise
    return batch_results


def default_batch_section_summarizer(
    doc_title: str,
    units: list[FoldUnit],
    *,
    settings: Settings | None = None,
) -> dict[str, str]:
    """Summarize dirty FoldUnits of a document in compact JSON batches."""
    if not units:
        return {}
    cfg = settings.indexing if settings is not None else IndexingSettings()
    llm_conc = max(
        1,
        settings.providers.llm_concurrency
        if settings is not None
        else ProviderSettings().llm_concurrency,
    )
    batches = _build_section_batches(
        units,
        max(1, cfg.section_batch_max_items),
        max(1, cfg.section_batch_max_chars),
    )
    results: dict[str, str] = {}
    if len(batches) <= 1 or llm_conc <= 1:
        try:
            for batch in batches:
                results.update(
                    _summarize_section_batch(doc_title, batch, settings, max_workers=llm_conc)
                )
        except BaseException as exc:
            _attach_partial_summaries(exc, results)
            raise
        return results

    _run_parallel_summary_map(
        min(llm_conc, len(batches)),
        lambda batch: _summarize_section_batch(doc_title, batch, settings, max_workers=llm_conc),
        batches,
        results,
    )
    return results


def default_doc_summarizer(
    tree: ParsedDocumentTree,
    section_summary_map: dict[str, str],
    *,
    settings: Settings | None = None,
) -> str:
    """Synthesize L1 full-document summary from document structure and L2 summaries."""
    cfg = settings.indexing if settings is not None else IndexingSettings()
    if tree.char_count <= cfg.short_doc_direct_summary_chars:
        return fallback_extractive_summary(tree.body, max_chars=200) or tree.title

    lines: list[str] = [f"# {tree.title}"]
    if tree.tags:
        lines.append(f"标签: {', '.join(tree.tags)}")
    if tree.aliases:
        lines.append(f"别名: {', '.join(tree.aliases)}")
    if tree.h2_titles:
        lines.append(f"一级章节(H2): {' | '.join(tree.h2_titles)}")
    lines.append("\n各部分要点:")
    for u in tree.fold_units:
        text = section_summary_map.get(u.section_key) or fallback_extractive_summary(
            u.raw_text, 200
        )
        lines.append(f"- [{u.heading_path}] {text}")

    digest = _truncate_head_tail("\n".join(lines), max_chars=8000)
    resp: dict[str, Any] | None = None
    try:
        resp = chat_json(
            _DOC_SUMMARY_SYSTEM_PROMPT,
            digest,
            temperature=0.2,
            max_tokens=600,
            settings=settings,
        )
    except ProviderResponseError:
        resp = None
    if isinstance(resp, dict) and isinstance(resp.get("summary"), str) and resp["summary"].strip():
        return clean_one_line_summary(resp["summary"])

    try:
        txt = chat_text_sync(
            "请用 2~4 句（100~220字）高信息密度中文概括该文档覆盖的核心技术概念、机制与结论：",
            digest,
            temperature=0.2,
            max_tokens=400,
            settings=settings,
        )
    except ProviderResponseError:
        return fallback_extractive_summary(tree.body, 200) or tree.title
    return clean_one_line_summary(txt) or fallback_extractive_summary(tree.body, 200) or tree.title
