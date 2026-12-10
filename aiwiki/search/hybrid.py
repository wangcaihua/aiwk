"""L1/L2 hybrid (Dense cosine + BM25 + FTS5 + RRF) document and section search."""

from __future__ import annotations

from typing import Any, Callable

from aiwiki.errors import EmbeddingMismatchError, ProviderError
from aiwiki.search.bm25 import score_bm25, tokenize_for_bm25
from aiwiki.settings import SearchSettings, Settings
from aiwiki.storage import DocRecord, IndexStore, SectionRecord

_RRF_K = 60.0
_BM25_SAT_K = 2.5
_FTS_DOC_BOOST = 1.2


def _resolve_search_settings(settings: Settings | None) -> SearchSettings:
    if settings is not None:
        return settings.search
    return SearchSettings()


def _make_snippet(
    sec: SectionRecord | None,
    q_tokens: list[str],
    *,
    fallback: str = "",
    max_chars: int = 140,
) -> str:
    source = ""
    if sec is not None:
        source = sec.raw_text.strip() or sec.summary.strip() or sec.anchor_norm_text.strip()
    if not source:
        source = fallback
    compact = " ".join(source.split())
    if len(compact) <= max_chars:
        return compact
    low = compact.lower()
    hit_pos = -1
    for tok in q_tokens:
        pos = low.find(tok.lower())
        if pos >= 0 and (hit_pos == -1 or pos < hit_pos):
            hit_pos = pos
    if hit_pos == -1:
        return compact[: max_chars - 1].rstrip() + "…"
    start = max(0, hit_pos - max_chars // 3)
    end = min(len(compact), start + max_chars)
    start = max(0, end - max_chars)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(compact) else ""
    return f"{prefix}{compact[start:end].strip()}{suffix}"


def _compute_final_score(
    *,
    mode: str,
    s_sem: float,
    s_bm25: float,
    sem_rank: int,
    bm25_rank: int,
    threshold: float,
    cfg: SearchSettings,
) -> float | None:
    if mode == "semantic":
        return s_sem if s_sem >= threshold else None
    if mode == "keyword":
        return s_bm25 if s_bm25 > 0.0 else None
    if s_bm25 <= 0.0 and s_sem < threshold:
        return None
    sem_norm = max(0.0, s_sem)
    bm25_norm = s_bm25 / (s_bm25 + _BM25_SAT_K) if s_bm25 > 0.0 else 0.0
    rrf = (1.0 / (_RRF_K + sem_rank) if s_sem > 0.0 else 0.0) + (
        1.0 / (_RRF_K + bm25_rank) if s_bm25 > 0.0 else 0.0
    )
    return (
        cfg.fusion_sem_weight * sem_norm
        + cfg.fusion_bm25_weight * bm25_norm
        + cfg.fusion_rrf_weight * rrf
    )


def _build_matched_sections(
    doc_path: str,
    *,
    mode: str,
    cfg: SearchSettings,
    q_tokens: list[str],
    sec_keys: set[str],
    sec_map: dict[tuple[str, str], SectionRecord],
    sec_headings: dict[tuple[str, str], str],
    sec_fts_scores: dict[tuple[str, str], float],
    sec_sem_scores: dict[tuple[str, str], float],
) -> list[dict[str, Any]]:
    candidates: list[tuple[float, str, SectionRecord | None]] = []
    for sec_key in sec_keys:
        key = (doc_path, sec_key)
        s_fts = sec_fts_scores.get(key, 0.0)
        s_sem = sec_sem_scores.get(key, 0.0) if mode != "keyword" else 0.0
        if mode == "keyword":
            if s_fts <= 0.0:
                continue
            sec_score = s_fts
        elif mode == "semantic":
            if s_sem <= 0.0:
                continue
            sec_score = s_sem
        else:
            if s_fts <= 0.0 and s_sem <= 0.0:
                continue
            fts_norm = s_fts / (s_fts + 1.0) if s_fts > 0.0 else 0.0
            sec_score = cfg.fusion_sem_weight * max(0.0, s_sem) + cfg.fusion_bm25_weight * fts_norm
        sec_rec = sec_map.get(key)
        heading_path = sec_rec.heading_path if sec_rec is not None else sec_headings.get(key, sec_key)
        candidates.append((sec_score, heading_path, sec_rec))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "section": heading_path,
            "score": round(sec_score, 4),
            "snippet": _make_snippet(sec_rec, q_tokens, fallback=heading_path),
            "read_cmd": f'aiwk read {doc_path} --section "{heading_path}" --json',
        }
        for sec_score, heading_path, sec_rec in candidates[:3]
    ]


def _rank_and_format(
    *,
    docs: list[DocRecord],
    sem_scores: dict[str, float],
    bm25_scores: dict[str, float],
    mode: str,
    threshold: float,
    cfg: SearchSettings,
    q_tokens: list[str],
    sec_keys_by_doc: dict[str, set[str]],
    sec_map: dict[tuple[str, str], SectionRecord],
    sec_headings: dict[tuple[str, str], str],
    sec_fts_scores: dict[tuple[str, str], float],
    sec_sem_scores: dict[tuple[str, str], float],
) -> list[dict[str, Any]]:
    sem_ranked = sorted(docs, key=lambda d: sem_scores[d.doc_path], reverse=True)
    bm25_ranked = sorted(docs, key=lambda d: bm25_scores[d.doc_path], reverse=True)
    sem_rank_map = {d.doc_path: idx for idx, d in enumerate(sem_ranked, start=1)}
    bm25_rank_map = {d.doc_path: idx for idx, d in enumerate(bm25_ranked, start=1)}

    scored_items: list[dict[str, Any]] = []
    for d in docs:
        p = d.doc_path
        s_sem, s_bm25 = sem_scores[p], bm25_scores[p]
        final_score = _compute_final_score(
            mode=mode,
            s_sem=s_sem,
            s_bm25=s_bm25,
            sem_rank=sem_rank_map[p],
            bm25_rank=bm25_rank_map[p],
            threshold=threshold,
            cfg=cfg,
        )
        if final_score is None:
            continue
        fm = d.frontmatter or {}
        matched_sections = _build_matched_sections(
            p,
            mode=mode,
            cfg=cfg,
            q_tokens=q_tokens,
            sec_keys=sec_keys_by_doc.get(p, set()),
            sec_map=sec_map,
            sec_headings=sec_headings,
            sec_fts_scores=sec_fts_scores,
            sec_sem_scores=sec_sem_scores,
        )
        scored_items.append(
            {
                "path": p,
                "top_dir": d.top_dir,
                "title": d.title,
                "tags": fm.get("tags") or [],
                "char_count": d.char_count,
                "h2_sections": d.h2_titles,
                "summary": d.doc_summary,
                "score": round(final_score, 4),
                "score_details": {
                    "semantic_score": round(s_sem, 4),
                    "bm25_score": round(s_bm25, 4),
                },
                "matched_sections": matched_sections,
                "next_step": f"aiwk outline {p} --json",
            }
        )

    scored_items.sort(key=lambda item: item["score"], reverse=True)
    return scored_items


def search_l1(
    store: IndexStore,
    query: str,
    *,
    mode: str = "hybrid",
    prefix: str | None = None,
    top_k: int = 5,
    threshold: float | None = None,
    embed_fn: Callable[[str], list[float]] | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute hybrid/semantic/keyword search over L1 summaries and L2 sections."""
    if mode not in ("hybrid", "semantic", "keyword"):
        raise ValueError(f"Invalid search mode {mode!r}; expected hybrid, semantic, or keyword")

    if not store.exists():
        return {"query": query, "mode": mode, "prefix": prefix, "total_indexed": 0, "results": []}

    docs = store.list_search_records(prefix=prefix)
    if not docs or not query.strip():
        return {"query": query, "mode": mode, "prefix": prefix, "total_indexed": len(docs), "results": []}

    cfg = _resolve_search_settings(settings)
    eff_threshold = float(threshold) if threshold is not None else cfg.default_threshold
    q_tokens = tokenize_for_bm25(query)

    bm25_scores: dict[str, float]
    sec_fts_scores: dict[tuple[str, str], float] = {}
    sec_headings: dict[tuple[str, str], str] = {}
    sec_keys_by_doc: dict[str, set[str]] = {}
    fts_hits: list[dict[str, Any]] = []

    if mode in ("hybrid", "keyword"):
        bm25_scores = score_bm25(query, docs, cfg)
        fts_hits = store.search_sections_fts(q_tokens, prefix=prefix, limit=max(50, top_k * 10))
        doc_fts_best: dict[str, float] = {}
        for idx, hit in enumerate(fts_hits, start=1):
            d_path = str(hit["doc_path"])
            sec_key = str(hit["section_key"])
            key = (d_path, sec_key)
            raw_fts = max(0.0, -float(hit["bm25_rank"]))
            rank_bonus = 1.0 / (1.0 + 0.1 * (idx - 1))
            sec_fts_score = 0.6 * (raw_fts / (raw_fts + 1.0)) + 0.4 * rank_bonus
            sec_fts_scores[key] = sec_fts_score
            sec_headings[key] = str(hit["heading_path"])
            sec_keys_by_doc.setdefault(d_path, set()).add(sec_key)
            if sec_fts_score > doc_fts_best.get(d_path, 0.0):
                doc_fts_best[d_path] = sec_fts_score
        for d_path, best_fts in doc_fts_best.items():
            if d_path in bm25_scores:
                bm25_scores[d_path] += _FTS_DOC_BOOST * best_fts
    else:
        bm25_scores = {d.doc_path: 0.0 for d in docs}

    if mode in ("hybrid", "semantic"):
        sec_records = store.list_section_records(prefix=prefix)
        sec_map: dict[tuple[str, str], SectionRecord] = {
            (d_path, sec.section_key): sec for d_path, sec in sec_records
        }
    elif fts_hits:
        sec_records = []
        sections_by_doc = store.get_sections_for_docs(list(sec_keys_by_doc.keys()))
        sec_map = {
            (d_path, sec_key): sec
            for d_path, smap in sections_by_doc.items()
            for sec_key, sec in smap.items()
        }
    else:
        sec_records = []
        sec_map = {}

    eff_mode = mode
    warnings: list[str] = []
    degraded_mode: str | None = None
    sem_scores: dict[str, float] = {d.doc_path: 0.0 for d in docs}
    sec_sem_scores: dict[tuple[str, str], float] = {}

    if mode in ("hybrid", "semantic"):
        from aiwiki.search.vectors import score_cosine_batch, score_section_cosine_batch

        try:
            if embed_fn is None:
                from aiwiki.providers.embeddings import embed_text

                q_vec = embed_text(query, settings=settings)
            else:
                q_vec = embed_fn(query)
            doc_sem = score_cosine_batch(q_vec, docs)
            if sec_records:
                sec_sem_scores = score_section_cosine_batch(q_vec, sec_records)
            best_sec_sem: dict[str, float] = {}
            for (d_path, sec_key), s_val in sec_sem_scores.items():
                sec_keys_by_doc.setdefault(d_path, set()).add(sec_key)
                if s_val > best_sec_sem.get(d_path, 0.0):
                    best_sec_sem[d_path] = s_val
            for p in sem_scores:
                sem_scores[p] = max(doc_sem.get(p, 0.0), best_sec_sem.get(p, 0.0))
        except (ProviderError, EmbeddingMismatchError, OSError) as exc:
            if mode == "semantic":
                raise
            eff_mode = "keyword"
            degraded_mode = "keyword"
            warnings.append(str(exc))
            sem_scores = {d.doc_path: 0.0 for d in docs}
            sec_sem_scores = {}

    scored_items = _rank_and_format(
        docs=docs,
        sem_scores=sem_scores,
        bm25_scores=bm25_scores,
        mode=eff_mode,
        threshold=eff_threshold,
        cfg=cfg,
        q_tokens=q_tokens,
        sec_keys_by_doc=sec_keys_by_doc,
        sec_map=sec_map,
        sec_headings=sec_headings,
        sec_fts_scores=sec_fts_scores,
        sec_sem_scores=sec_sem_scores,
    )
    payload: dict[str, Any] = {
        "query": query,
        "mode": mode,
        "prefix": prefix,
        "total_indexed": len(docs),
        "results": scored_items[: max(1, top_k)],
    }
    if degraded_mode is not None:
        payload["degraded_mode"] = degraded_mode
        payload["warnings"] = warnings
    return payload


def render_search_table(
    res: dict[str, Any],
    *,
    mode: str,
    prefix: str | None,
    query: str,
    explain: bool,
    console: Any | None = None,
) -> None:
    """Render L1 search results table to a Rich console."""
    if console is None:
        from rich.console import Console

        console = Console()
    for warn in res.get("warnings") or []:
        console.print(f"[yellow]警告（已降级为 keyword 检索）：{warn}[/yellow]")
    results = res.get("results") or []
    if not results:
        if res.get("total_indexed", 0) == 0:
            console.print("[yellow]当前索引为空，请先运行 `aiwk index` 建立摘要索引。[/yellow]")
        else:
            console.print("[yellow]未检索到匹配文档，可尝试降低 --threshold 或换用 keyword/semantic 模式。[/yellow]")
        return
    from rich.table import Table

    table = Table(
        title=f"L1 文档检索 · 模式={mode}"
        + (f" · 目录={prefix}" if prefix else "")
        + f" · 查询：{query}"
    )
    table.add_column("#", justify="center", style="dim")
    table.add_column("文档 / 路径", style="cyan")
    table.add_column("规模", justify="right")
    table.add_column("得分", justify="center")
    if explain:
        table.add_column("语义 / BM25", justify="center")
    table.add_column("L1 全文摘要 / 命中章节")
    for rank, item in enumerate(results, start=1):
        loc = f"{item['title']}\n[dim]{item['path']}[/dim]"
        row = [str(rank), loc, f"{item['char_count']:,} 字", f"{item['score']:.3f}"]
        if explain:
            det = item.get("score_details") or {}
            row.append(f"{det.get('semantic_score', 0.0):.3f} / {det.get('bm25_score', 0.0):.3f}")
        summary_cell = str(item.get("summary") or "")
        matched = item.get("matched_sections") or []
        if matched:
            sec_name = str(matched[0].get("section") or "")
            if sec_name:
                hint = f'[dim]命中章节: --section "{sec_name}"[/dim]'
                summary_cell = f"{summary_cell}\n{hint}" if summary_cell else hint
        row.append(summary_cell)
        table.add_row(*row)
    console.print(table)
    console.print('[dim]下一步：运行 `aiwk outline <路径>` 或 `aiwk read <路径> --section "<章节>"` 查看详情。[/dim]')
