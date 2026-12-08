"""aiwiki 混合检索索引：完全独立的 Qdrant 稠密 + BM25 稀疏双路召回。

- 本地 Qdrant 目录：<vault_root>/.aiwiki/qdrant（可用 AIWIKI_QDRANT_PATH 覆盖）
- 稠密向量：方舟 embedding（或 AIWIKI_EMBED_PROVIDER=hash 离线哈希向量），COSINE
- 稀疏向量：fastembed 的 Qdrant/bm25 编码器 + ChineseAwareTokenizer（jieba 中文分词），写入命名稀疏槽 "bm25"（IDF modifier）
- 融合：稠密 ∪ BM25 双路并集准入 + BM25 sigmoid 归一化 + RRF 融合排序，零依赖 mem0
"""

import logging
import math
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

import jieba
from fastembed.sparse.utils.tokenizer import SimpleTokenizer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    PointVectors,
    SparseVector,
    SparseVectorParams,
    VectorParams,
    models,
)

from aiwiki.embeddings import embed_text, embed_texts

try:
    from aiwiki.config import embed_dims
except ImportError:
    from envcfg import embed_dims

jieba.setLogLevel(logging.WARNING)  # 静音 jieba 前缀词典加载日志

# 默认向量目录：<vault_root>/.aiwiki/qdrant（可用 AIWIKI_QDRANT_PATH 或显式 qdrant_path 覆盖）
QDRANT_PATH = os.getenv(
    "AIWIKI_QDRANT_PATH", str(Path.cwd() / ".aiwiki" / "qdrant")
)
COLLECTION_NAME = "aiwiki_wiki"

DEFAULT_THRESHOLD = 0.1
BM25_ADMISSION_FLOOR = 0.35
RRF_K = 60
WIKI_SCOPE_BOOST = 1.15
VALID_SCOPES = frozenset({"all", "wiki", "notes", "sources"})

# 分词器版本：v1 为 fastembed 默认英文 tokenizer（中文整句坍缩成单 token），
# v2 起为 jieba 中英混合分词。版本变更后 term 空间不同，旧索引必须全量重建。
TOKENIZER_VERSION = 2

# 保守中文停用词表：只收无实义功能词，避免误杀「库/词/图」等有意义单字
CHINESE_STOPWORDS = frozenset(
    {
        "的", "了", "在", "是", "和", "与", "及", "或", "也", "都", "就", "还",
        "把", "被", "让", "给", "向", "从", "为", "对", "这", "那", "不", "有",
        "个", "上", "中", "等", "着", "地", "得", "而", "但", "并", "以", "于",
    }
)

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_MIXED_SEGMENT_RE = re.compile(r"[\u4e00-\u9fff]+|[^\u4e00-\u9fff]+")


class ChineseAwareTokenizer:
    """替换 fastembed SimpleTokenizer 的中英混合分词器，接口只保留静态 tokenize。

    - 中文连续段：jieba 切语义词，过滤空白与单字虚词；解决默认正则把整句中文
      坍缩为一个 token、导致 BM25 稀疏召回失效的问题。
    - 非中文段：完全沿用 SimpleTokenizer（lower + 非 \\w 替换 + split），
      query_points、FP8 等英文/代码标识符与默认行为逐 token 一致。
    输出仍交给 Bm25 的 Snowball 英文 stemmer：实测其中文 token 原样流过、
    英文 token 正常词干还原，两条路径互不干扰。
    """

    @staticmethod
    def tokenize(text: str) -> list[str]:
        tokens: list[str] = []
        for segment in _MIXED_SEGMENT_RE.findall(text):
            if _CJK_RUN_RE.fullmatch(segment):
                for word in jieba.cut(segment):
                    word = word.strip()
                    if word and word not in CHINESE_STOPWORDS:
                        tokens.append(word)
            else:
                tokens.extend(SimpleTokenizer.tokenize(segment))
        return tokens


def _build_index_text(chunk: dict[str, Any]) -> str:
    """构造用于稠密嵌入与 BM25 编码的上下文增强文本（前置标题与章节，不修改 payload['text']）。"""
    text = str(chunk.get("text") or "")
    title = str(chunk.get("title") or "").strip()
    section = str(chunk.get("h2_title") or chunk.get("section") or "").strip()
    if not title and not section:
        return text

    stripped = text.lstrip()
    if title and stripped.startswith(title):
        return text
    if not title and section and stripped.startswith(section):
        return text

    if title and section:
        header = f"{title} - {section}"
    elif title:
        header = title
    else:
        header = section

    return f"{header}\n{text}" if text else header


# ---------- 独立混合打分（零依赖 mem0） ----------


def _bm25_params(query: str) -> tuple[float, float]:
    """根据查询词数自适应 BM25 sigmoid 中点与斜率。"""
    n_terms = max(1, len(ChineseAwareTokenizer.tokenize(query)))
    midpoint = 0.4 + 1.0 * n_terms
    steepness = 0.6 / math.sqrt(n_terms)
    return midpoint, steepness


def _normalize_bm25(raw_score: float, midpoint: float, steepness: float) -> float:
    """将 BM25 原始正分数通过 sigmoid 映射到 (0, 1)。"""
    x = max(-60.0, min(60.0, steepness * (raw_score - midpoint)))
    return 1.0 / (1.0 + math.exp(-x))


def _score_and_rank(
    semantic_results: list[dict[str, Any]],
    keyword_results: list[dict[str, Any]] | None,
    *,
    threshold: float,
    top_k: int,
    explain: bool,
) -> list[dict[str, Any]]:
    """稠密 ∪ BM25 双路并集准入 + 归一化分数与 RRF 融合排序。"""
    sem_by_id: dict[str, tuple[int, dict[str, Any]]] = {}
    ordered_ids: list[str] = []
    for rank, item in enumerate(semantic_results, start=1):
        cid = str(item["id"])
        if cid not in sem_by_id:
            sem_by_id[cid] = (rank, item)
            ordered_ids.append(cid)

    bm25_available = keyword_results is not None
    kw_by_id: dict[str, tuple[int, dict[str, Any]]] = {}
    if keyword_results:
        for rank, item in enumerate(keyword_results, start=1):
            cid = str(item["id"])
            if cid not in kw_by_id:
                kw_by_id[cid] = (rank, item)
                if cid not in sem_by_id:
                    ordered_ids.append(cid)

    bm25_admit_floor = max(threshold, BM25_ADMISSION_FLOOR)
    max_rrf_single = 1.0 / (RRF_K + 1)
    max_rrf = (2.0 * max_rrf_single) if bm25_available else max_rrf_single

    ranked: list[dict[str, Any]] = []
    for cid in ordered_ids:
        sem_entry = sem_by_id.get(cid)
        kw_entry = kw_by_id.get(cid)

        sem = float(sem_entry[1].get("score") or 0.0) if sem_entry is not None else 0.0
        bm25 = float(kw_entry[1].get("score") or 0.0) if kw_entry is not None else 0.0

        in_kw = kw_entry is not None and bm25 > 0.0
        if not (sem >= threshold or (in_kw and bm25 >= bm25_admit_floor)):
            continue

        rrf_sem = (1.0 / (RRF_K + sem_entry[0])) if sem_entry is not None else 0.0
        rrf_kw = (1.0 / (RRF_K + kw_entry[0])) if in_kw and kw_entry is not None else 0.0
        rrf_raw = rrf_sem + rrf_kw
        rrf_norm = rrf_raw / max_rrf if max_rrf > 0.0 else 0.0

        sem_eff = max(0.0, min(1.0, sem))
        bm25_eff = max(0.0, min(1.0, bm25))

        if not bm25_available:
            combined = min(1.0, 0.95 * sem_eff + 0.05 * rrf_norm)
        else:
            primary = max(sem_eff, bm25_eff)
            secondary = min(sem_eff, bm25_eff)
            combined = min(1.0, 0.65 * primary + 0.30 * secondary + 0.05 * rrf_norm)

        payload = (
            sem_entry[1].get("payload")
            if sem_entry is not None and sem_entry[1].get("payload") is not None
            else (kw_entry[1].get("payload") if kw_entry is not None else {})
        )

        entry: dict[str, Any] = {
            "id": cid,
            "score": combined,
            "payload": payload,
            "score_details": {
                "semantic_score": sem,
                "bm25_score": bm25,
                "rrf_score": rrf_raw,
                "combined_score": combined,
            }
            if explain
            else None,
        }
        ranked.append(entry)

    ranked.sort(key=lambda r: r["score"], reverse=True)
    return ranked[:top_k]


# ---------- 索引主体 ----------


def _resolve_qdrant_path(
    qdrant_path: Path | str | None = None,
    vault_root: Path | str | None = None,
) -> str:
    """解析 Qdrant 存储路径：显式参数 > AIWIKI_QDRANT_PATH > <vault_root>/.aiwiki/qdrant > cwd/.aiwiki/qdrant。"""
    if qdrant_path is not None:
        raw = str(qdrant_path)
        if raw == ":memory:":
            return raw
        path = Path(raw)
        path.mkdir(parents=True, exist_ok=True)
        return str(path)
    env_path = os.getenv("AIWIKI_QDRANT_PATH")
    if env_path:
        if env_path != ":memory:":
            Path(env_path).mkdir(parents=True, exist_ok=True)
        return env_path
    base = Path(vault_root) if vault_root is not None else Path.cwd()
    default_path = base / ".aiwiki" / "qdrant"
    default_path.mkdir(parents=True, exist_ok=True)
    return str(default_path)


class WikiSearchIndex:
    """本地 Qdrant 双槽索引；支持 Chunk 级增量更新、分区/状态过滤与 wiki 加权。"""

    def __init__(
        self,
        qdrant_path: Path | str | None = None,
        embed_fn: Callable[[str], list[float]] | None = None,
        embed_batch_fn: Callable[[list[str]], list[list[float]]] | None = None,
        vault_root: Path | str | None = None,
        embed_dim: int | None = None,
    ) -> None:
        self.qdrant_path = _resolve_qdrant_path(qdrant_path=qdrant_path, vault_root=vault_root)
        self._lock = threading.RLock()
        self.client = QdrantClient(path=self.qdrant_path)
        self._bm25_encoder = None  # None 未尝试 / False 尝试失败 / 对象 可用
        self._collection_ready: bool = False
        self._closed = False

        if embed_fn is None and embed_batch_fn is None:
            self._embed_one: Callable[[str], list[float]] = embed_text
            self._embed_batch: Callable[[list[str]], list[list[float]]] = embed_texts
            self._embed_dim: int | None = embed_dim if embed_dim is not None else embed_dims
            self._ensure_collection(self._embed_dim)
        else:
            if embed_fn is not None and embed_batch_fn is None:
                self._embed_one = embed_fn
                self._embed_batch = lambda texts: [embed_fn(t) for t in texts]
            elif embed_batch_fn is not None and embed_fn is None:
                self._embed_batch = embed_batch_fn
                self._embed_one = lambda text: embed_batch_fn([text])[0]
            else:
                assert embed_fn is not None and embed_batch_fn is not None
                self._embed_one = embed_fn
                self._embed_batch = embed_batch_fn
            self._embed_dim = embed_dim
            if self._embed_dim is not None:
                self._ensure_collection(self._embed_dim)

    def close(self) -> None:
        """干净关闭底层 QdrantClient，释放本地文件锁（幂等且线程安全）。"""
        with self._lock:
            self._collection_ready = False
            if not self._closed:
                self._closed = True
                try:
                    self.client.close()
                except Exception:
                    pass

    def _get_bm25_encoder(self):
        """懒加载 BM25 编码器，sentinel 模式缓存（线程安全）。"""
        with self._lock:
            if self._bm25_encoder is None:
                try:
                    from fastembed.sparse.bm25 import Bm25

                    encoder = Bm25(model_name="Qdrant/bm25")
                    encoder.tokenizer = ChineseAwareTokenizer
                    self._bm25_encoder = encoder
                except Exception:
                    self._bm25_encoder = False
            return self._bm25_encoder if self._bm25_encoder is not False else None

    def _encode_bm25_batch(self, texts: list[str]) -> list[SparseVector | None]:
        """批量编码 BM25 稀疏向量，避免逐条循环调用 fastembed。"""
        if not texts:
            return []
        with self._lock:
            encoder = self._get_bm25_encoder()
            if encoder is None:
                return [None] * len(texts)
            sparses = list(encoder.embed(texts))
            return [
                SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist())
                for sp in sparses
            ]

    def _encode_bm25(self, text: str) -> SparseVector | None:
        encoded = self._encode_bm25_batch([text])
        return encoded[0] if encoded else None

    def _collection_exists(self) -> bool:
        with self._lock:
            if self._collection_ready:
                return True
            existing = {col.name for col in self.client.get_collections().collections}
            if COLLECTION_NAME in existing:
                self._collection_ready = True
                return True
            return False

    def _create_collection(self, vector_size: int | None = None) -> None:
        """建表：默认稠密槽（COSINE）+ bm25 稀疏槽（IDF）。"""
        with self._lock:
            size = vector_size or self._embed_dim or embed_dims
            self._embed_dim = size
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=size, distance=Distance.COSINE),
                sparse_vectors_config={
                    "bm25": SparseVectorParams(modifier=models.Modifier.IDF),
                },
            )
            self._collection_ready = True

    def _ensure_collection(self, vector_size: int | None = None) -> None:
        with self._lock:
            if not self._collection_exists():
                self._create_collection(vector_size=vector_size)

    def recreate_collection(self, vector_size: int | None = None) -> None:
        """分词器版本变更或显式全量重建时清空双槽数据后重建。"""
        with self._lock:
            self._collection_ready = False
            if self._collection_exists():
                self._collection_ready = False
                self.client.delete_collection(collection_name=COLLECTION_NAME)
            if vector_size is not None or self._embed_dim is not None:
                self._create_collection(vector_size=vector_size)

    def _recreate_collection(self, vector_size: int | None = None) -> None:
        self.recreate_collection(vector_size=vector_size)

    # ---------- 细粒度 Chunk / Doc CRUD 接口 ----------

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        dense_vectors: list[list[float]] | None = None,
    ) -> list[str]:
        """写入或更新指定 Chunks（同时更新稠密槽与 BM25 稀疏槽；索引文本带标题/章节前缀，payload['text'] 保持原文）。"""
        if not chunks:
            return []

        index_texts = [_build_index_text(chunk) for chunk in chunks]
        if dense_vectors is None:
            dense_vectors = self._embed_batch(index_texts)
        if len(dense_vectors) != len(chunks):
            raise ValueError(
                f"dense_vectors 长度 ({len(dense_vectors)}) 与 chunks 长度 ({len(chunks)}) 不一致"
            )

        with self._lock:
            self._ensure_collection(vector_size=len(dense_vectors[0]))
            sparse_vectors = self._encode_bm25_batch(index_texts)

            points: list[PointStruct] = []
            point_ids: list[str] = []
            for chunk, vector, sparse in zip(chunks, dense_vectors, sparse_vectors):
                pid = str(
                    chunk.get("qdrant_point_id")
                    or chunk.get("point_id")
                    or chunk.get("chunk_id")
                    or uuid.uuid4()
                )
                named_vectors: dict[str, Any] = {"": vector}
                if sparse is not None:
                    named_vectors["bm25"] = sparse

                payload = {
                    k: v for k, v in chunk.items() if k not in ("qdrant_point_id", "point_id")
                }
                payload.setdefault("chunk_id", pid)
                payload.setdefault("zone", "wiki")
                if "section" not in payload and "h2_title" in payload:
                    payload["section"] = payload["h2_title"]
                if "slug" not in payload and "doc_path" in payload:
                    payload["slug"] = Path(payload["doc_path"]).stem

                points.append(PointStruct(id=pid, vector=named_vectors, payload=payload))
                point_ids.append(pid)

            self.client.upsert(collection_name=COLLECTION_NAME, points=points)
            return point_ids

    def update_chunks_bm25_only(self, chunks: list[dict[str, Any]]) -> int:
        """仅原地批量刷新指定 Chunks 的 BM25 稀疏向量与文本 payload，保留原稠密向量（0 Dense 嵌入）。"""
        if not chunks:
            return 0
        with self._lock:
            if not self._collection_exists():
                return 0

            index_texts = [_build_index_text(chunk) for chunk in chunks]
            sparse_vectors = self._encode_bm25_batch(index_texts)

            point_vectors: list[PointVectors] = []
            payload_ops: list[tuple[str, dict[str, Any]]] = []
            for chunk, sparse in zip(chunks, sparse_vectors):
                pid = str(
                    chunk.get("qdrant_point_id")
                    or chunk.get("point_id")
                    or chunk["chunk_id"]
                )
                if sparse is not None:
                    point_vectors.append(PointVectors(id=pid, vector={"bm25": sparse}))
                payload_update = {
                    k: v for k, v in chunk.items() if k not in ("qdrant_point_id", "point_id")
                }
                if "section" not in payload_update and "h2_title" in payload_update:
                    payload_update["section"] = payload_update["h2_title"]
                if payload_update:
                    payload_ops.append((pid, payload_update))

            if point_vectors:
                self.client.update_vectors(
                    collection_name=COLLECTION_NAME,
                    points=point_vectors,
                )
            for pid, payload_update in payload_ops:
                self.client.set_payload(
                    collection_name=COLLECTION_NAME,
                    payload=payload_update,
                    points=[pid],
                )
            return len(chunks)

    def update_doc_metadata_only(
        self, doc_path: str, payload_updates: dict[str, Any]
    ) -> None:
        """0 嵌入原地更新整篇文档所有 Chunk 的 payload 元数据（适用于 M0 与 Rename）。"""
        if not payload_updates:
            return
        with self._lock:
            if not self._collection_exists():
                return
            self.client.set_payload(
                collection_name=COLLECTION_NAME,
                payload=payload_updates,
                points=Filter(
                    must=[FieldCondition(key="doc_path", match=MatchValue(value=doc_path))]
                ),
            )

    def delete_chunk_ids(self, point_ids: list[str]) -> None:
        """按 point_id 列表删除指定 Chunks。"""
        if not point_ids:
            return
        with self._lock:
            if not self._collection_exists():
                return
            self.client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=[str(pid) for pid in point_ids],
            )

    def delete_doc(self, doc_path: str) -> None:
        """按 doc_path 原子删除整篇文档的全部 Chunks，防止幽灵召回。"""
        with self._lock:
            if not self._collection_exists():
                return
            self.client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=Filter(
                    must=[FieldCondition(key="doc_path", match=MatchValue(value=doc_path))]
                ),
            )

    # ---------- 检索 ----------

    @staticmethod
    def _build_scope_filter(scope: str) -> Filter:
        must_not = [
            FieldCondition(key="status", match=MatchValue(value="draft")),
            FieldCondition(key="status", match=MatchValue(value="archived")),
        ]
        if scope in ("wiki", "notes", "sources"):
            return Filter(
                must=[FieldCondition(key="zone", match=MatchValue(value=scope))],
                must_not=must_not,
            )
        return Filter(must_not=must_not)

    @staticmethod
    def _apply_wiki_boost(
        results: list[dict[str, Any]],
        scope: str,
        top_k: int,
        explain: bool,
    ) -> list[dict[str, Any]]:
        if scope == "all":
            boosted: list[dict[str, Any]] = []
            for item in results:
                entry = dict(item)
                payload = entry.get("payload") or {}
                zone = payload.get("zone", "wiki")
                raw_score = float(entry["score"])
                if zone == "wiki":
                    entry["score"] = raw_score * WIKI_SCOPE_BOOST
                    if explain:
                        details = dict(entry.get("score_details") or {})
                        details["wiki_boost"] = WIKI_SCOPE_BOOST
                        details["pre_boost_score"] = raw_score
                        entry["score_details"] = details
                elif explain:
                    details = dict(entry.get("score_details") or {})
                    details["wiki_boost"] = 1.0
                    entry["score_details"] = details
                boosted.append(entry)
            boosted.sort(key=lambda x: x["score"], reverse=True)
            return boosted[:top_k]
        return results[:top_k]

    def _semantic_search(
        self, query: str, limit: int, query_filter: Filter | None = None
    ) -> list:
        vector = self._embed_one(query)
        with self._lock:
            if not self._collection_exists():
                return []
            return self.client.query_points(
                collection_name=COLLECTION_NAME,
                query=vector,
                query_filter=query_filter,
                limit=limit,
            ).points

    def _keyword_search(
        self, query: str, limit: int, query_filter: Filter | None = None
    ) -> list | None:
        """BM25 稀疏召回；编码器不可用时返回 None，由上层降级。"""
        with self._lock:
            if not self._collection_exists():
                return []
            sparse = self._encode_bm25(query)
            if sparse is None:
                return None
            return self.client.query_points(
                collection_name=COLLECTION_NAME,
                query=sparse,
                using="bm25",
                query_filter=query_filter,
                limit=limit,
            ).points

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        scope: str = "all",
        top_k: int = 5,
        threshold: float = DEFAULT_THRESHOLD,
        explain: bool = False,
    ) -> list[dict[str, Any]]:
        """三种模式：semantic 纯稠密 / keyword 纯 BM25 / hybrid 双路并集 + RRF 融合。

        scope: "all"（全区检索，对 zone=="wiki" 施加 1.15x 权重加成）| "wiki" | "notes" | "sources"
        默认排除 status=="draft" 与 status=="archived" 的切片。
        """
        if scope not in VALID_SCOPES:
            raise ValueError(f"无效的 scope={scope!r}，仅支持 {sorted(VALID_SCOPES)}")
        if not self._collection_exists():
            return []

        query_filter = self._build_scope_filter(scope)
        fetch_k = max(top_k * 2, 20) if scope == "all" else top_k

        if mode == "semantic":
            points = self._semantic_search(query, fetch_k, query_filter=query_filter)
            raw = [
                {
                    "id": str(point.id),
                    "score": point.score,
                    "payload": point.payload,
                    "score_details": {"semantic_score": point.score, "bm25_score": 0.0}
                    if explain
                    else None,
                }
                for point in points
            ]
            return self._apply_wiki_boost(raw, scope=scope, top_k=top_k, explain=explain)

        if mode == "keyword":
            points = self._keyword_search(query, fetch_k, query_filter=query_filter)
            if points is None:
                raise RuntimeError("BM25 编码器不可用（fastembed 未安装），无法执行关键词检索。")
            raw = [
                {
                    "id": str(point.id),
                    "score": point.score,
                    "payload": point.payload,
                    "score_details": {"semantic_score": 0.0, "bm25_raw": point.score}
                    if explain
                    else None,
                }
                for point in points
            ]
            return self._apply_wiki_boost(raw, scope=scope, top_k=top_k, explain=explain)

        # hybrid：稠密 ∪ BM25 并集准入、sigmoid 归一化与 RRF 融合排序（零依赖 mem0）
        internal_limit = max(top_k * 4, 60)
        semantic_points = self._semantic_search(
            query, internal_limit, query_filter=query_filter
        )
        keyword_points = self._keyword_search(
            query, internal_limit, query_filter=query_filter
        )

        semantic_candidates = [
            {"id": str(point.id), "score": point.score, "payload": point.payload}
            for point in semantic_points
        ]
        keyword_candidates: list[dict[str, Any]] | None
        if keyword_points is None:
            keyword_candidates = None
        else:
            keyword_candidates = []
            if keyword_points:
                midpoint, steepness = _bm25_params(query)
                for point in keyword_points:
                    if point.score and point.score > 0:
                        keyword_candidates.append(
                            {
                                "id": str(point.id),
                                "score": _normalize_bm25(
                                    point.score, midpoint, steepness
                                ),
                                "payload": point.payload,
                            }
                        )

        ranked = _score_and_rank(
            semantic_results=semantic_candidates,
            keyword_results=keyword_candidates,
            threshold=threshold,
            top_k=fetch_k,
            explain=explain,
        )
        return self._apply_wiki_boost(ranked, scope=scope, top_k=top_k, explain=explain)
