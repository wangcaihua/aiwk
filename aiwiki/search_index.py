"""aiwiki 混合检索索引：完全独立的 Qdrant 稠密 + BM25 稀疏双路召回。

- 本地 Qdrant 目录：<vault_root>/.aiwiki/qdrant（可用 AIWIKI_QDRANT_PATH 覆盖）
- 稠密向量：方舟 embedding（或 AIWIKI_EMBED_PROVIDER=hash 离线哈希向量），COSINE
- 稀疏向量：fastembed 的 Qdrant/bm25 编码器 + ChineseAwareTokenizer（jieba 中文分词），写入命名稀疏槽 "bm25"（IDF modifier）
- 融合：内置 BM25 sigmoid 归一化与语义+BM25 加分排序，零依赖 mem0
"""

import hashlib
import json
import logging
import math
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

import jieba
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
from fastembed.sparse.utils.tokenizer import SimpleTokenizer

from aiwiki.embeddings import embed_text, embed_texts
from envcfg import embed_dims

jieba.setLogLevel(logging.WARNING)  # 静音 jieba 前缀词典加载日志

# 默认向量目录：<vault_root>/.aiwiki/qdrant（可用 AIWIKI_QDRANT_PATH 或显式 qdrant_path 覆盖）
QDRANT_PATH = os.getenv(
    "AIWIKI_QDRANT_PATH", str(Path.cwd() / ".aiwiki" / "qdrant")
)
COLLECTION_NAME = "aiwiki_wiki"
MANIFEST_FILENAME = ".search_index.json"

# 点 ID 的确定性命名空间：同一 slug+chunk 重索引时原地替换
POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "aiwiki.wiki.search")

# 与 mem0 保持一致的语义分阈值与过取倍数
DEFAULT_THRESHOLD = 0.1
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
      query_points、FP8 等英文/代码标识符与 mem0 默认行为逐 token 一致。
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


def _manifest_path(out_dir: Path) -> Path:
    return out_dir / MANIFEST_FILENAME


# ---------- 独立混合打分（零依赖 mem0） ----------

def _bm25_params(query: str) -> tuple[float, float]:
    """根据查询词数自适应 BM25 sigmoid 中点与斜率。"""
    n_terms = max(1, len(ChineseAwareTokenizer.tokenize(query)))
    midpoint = 2.0 + 1.5 * n_terms
    steepness = 0.5 / math.sqrt(n_terms)
    return midpoint, steepness


def _normalize_bm25(raw_score: float, midpoint: float, steepness: float) -> float:
    """将 BM25 原始正分数通过 sigmoid 映射到 (0, 1)。"""
    x = max(-60.0, min(60.0, steepness * (raw_score - midpoint)))
    return 1.0 / (1.0 + math.exp(-x))


def _score_and_rank(
    semantic_results: list[dict[str, Any]],
    bm25_scores: dict[str, float],
    *,
    threshold: float,
    top_k: int,
    explain: bool,
) -> list[dict[str, Any]]:
    """语义准入 + BM25 归一化加分融合排序。"""
    has_bm25 = bool(bm25_scores)
    max_possible = 2.0 if has_bm25 else 1.0
    ranked: list[dict[str, Any]] = []
    for item in semantic_results:
        sem = float(item.get("score") or 0.0)
        if sem < threshold:
            continue
        bm25 = float(bm25_scores.get(item["id"], 0.0))
        combined = (sem + bm25) / max_possible
        entry: dict[str, Any] = {
            "id": item["id"],
            "score": combined,
            "payload": item["payload"],
        }
        if explain:
            entry["score_details"] = {
                "semantic_score": sem,
                "bm25_score": bm25,
                "combined_score": combined,
            }
        else:
            entry["score_details"] = None
        ranked.append(entry)
    ranked.sort(key=lambda r: r["score"], reverse=True)
    return ranked[:top_k]


# ---------- Markdown 切片 ----------

def chunk_markdown(slug: str, text: str, max_chars: int = 800) -> list[dict[str, str]]:
    """按 H2 章节切片；超长章节按段落二次切窗，每片带页面标题保证语义自足。"""
    lines = text.splitlines()
    title = next((line[2:].strip() for line in lines if line.startswith("# ")), slug)

    sections: list[tuple[str, list[str]]] = []
    current_heading = "概述"
    buffer: list[str] = []
    for line in lines:
        if line.startswith("## "):
            if buffer:
                sections.append((current_heading, buffer))
            current_heading = line[3:].strip()
            buffer = []
        elif not line.startswith("# "):  # H1 已提取为标题，不进切片正文
            buffer.append(line)
    if buffer:
        sections.append((current_heading, buffer))

    chunks: list[dict[str, str]] = []
    for heading, body_lines in sections:
        paragraphs: list[str] = []
        para_buf: list[str] = []
        for ln in body_lines:
            if ln.strip():
                para_buf.append(ln)
            elif para_buf:
                paragraphs.append("\n".join(para_buf))
                para_buf = []
        if para_buf:
            paragraphs.append("\n".join(para_buf))
        if not paragraphs:
            continue
        body = "\n\n".join(paragraphs)
        prefix = f"{title} - {heading}\n"
        if len(prefix) + len(body) <= max_chars:
            windows = [body]
        else:
            windows, window = [], ""
            for paragraph in paragraphs:
                if window and len(window) + len(paragraph) + 2 > max_chars:
                    windows.append(window)
                    window = paragraph
                else:
                    window = f"{window}\n\n{paragraph}".strip()
            if window:
                windows.append(window)
        for window in windows:
            chunks.append(
                {"slug": slug, "title": title, "section": heading, "text": prefix + window}
            )
    return chunks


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
    """本地 Qdrant 双槽索引；支持 Chunk 级增量更新、分区过滤与 wiki 加权。"""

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
            if not self._closed:
                self._closed = True
                try:
                    self.client.close()
                except Exception:
                    pass

    def _get_bm25_encoder(self):
        """懒加载 BM25 编码器，与 mem0 的 sentinel 模式一致（线程安全）。"""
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

    def _encode_bm25(self, text: str) -> SparseVector | None:
        with self._lock:
            encoder = self._get_bm25_encoder()
            if encoder is None:
                return None
            sparse = list(encoder.embed([text]))[0]
            return SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist())

    def _collection_exists(self) -> bool:
        with self._lock:
            existing = {col.name for col in self.client.get_collections().collections}
            return COLLECTION_NAME in existing

    def _create_collection(self, vector_size: int | None = None) -> None:
        """建表参数与 mem0 create_col 对齐：默认稠密槽 + bm25 稀疏槽（IDF）。"""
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

    def _ensure_collection(self, vector_size: int | None = None) -> None:
        with self._lock:
            if not self._collection_exists():
                self._create_collection(vector_size=vector_size)

    def recreate_collection(self, vector_size: int | None = None) -> None:
        """分词器版本变更或显式 --rebuild 时清空双槽数据后重建。"""
        with self._lock:
            if self._collection_exists():
                self.client.delete_collection(collection_name=COLLECTION_NAME)
            if vector_size is not None or self._embed_dim is not None:
                self._create_collection(vector_size=vector_size)

    def _recreate_collection(self, vector_size: int | None = None) -> None:
        self.recreate_collection(vector_size=vector_size)

    def _point_id(self, slug: str, chunk_index: int) -> uuid.UUID:
        return uuid.uuid5(POINT_NAMESPACE, f"{slug}#{chunk_index}")

    def _delete_page(self, slug: str) -> None:
        with self._lock:
            if not self._collection_exists():
                return
            self.client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=Filter(
                    must=[FieldCondition(key="slug", match=MatchValue(value=slug))]
                ),
            )

    # ---------- 细粒度 Chunk / Doc CRUD 接口 ----------

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        dense_vectors: list[list[float]] | None = None,
    ) -> list[str]:
        """写入或更新指定 Chunks（同时更新稠密槽与 BM25 稀疏槽）。"""
        if not chunks:
            return []

        if dense_vectors is None:
            dense_vectors = self._embed_batch([chunk["text"] for chunk in chunks])
        if len(dense_vectors) != len(chunks):
            raise ValueError(
                f"dense_vectors 长度 ({len(dense_vectors)}) 与 chunks 长度 ({len(chunks)}) 不一致"
            )

        with self._lock:
            self._ensure_collection(vector_size=len(dense_vectors[0]))

            points: list[PointStruct] = []
            point_ids: list[str] = []
            for chunk, vector in zip(chunks, dense_vectors):
                pid = str(
                    chunk.get("qdrant_point_id")
                    or chunk.get("point_id")
                    or chunk.get("chunk_id")
                    or uuid.uuid4()
                )
                sparse = self._encode_bm25(chunk["text"])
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
        """仅原地刷新指定 Chunks 的 BM25 稀疏向量与文本 payload，保留原稠密向量（0 Dense 嵌入）。"""
        if not chunks:
            return 0
        with self._lock:
            if not self._collection_exists():
                return 0

            updated = 0
            for chunk in chunks:
                pid = str(
                    chunk.get("qdrant_point_id")
                    or chunk.get("point_id")
                    or chunk["chunk_id"]
                )
                sparse = self._encode_bm25(chunk["text"])
                if sparse is not None:
                    self.client.update_vectors(
                        collection_name=COLLECTION_NAME,
                        points=[PointVectors(id=pid, vector={"bm25": sparse})],
                    )
                payload_update = {
                    k: v for k, v in chunk.items() if k not in ("qdrant_point_id", "point_id")
                }
                if "section" not in payload_update and "h2_title" in payload_update:
                    payload_update["section"] = payload_update["h2_title"]
                if payload_update:
                    self.client.set_payload(
                        collection_name=COLLECTION_NAME,
                        payload=payload_update,
                        points=[pid],
                    )
                updated += 1
            return updated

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

    def build(self, out_dir: Path, force_rebuild: bool = False) -> dict[str, Any]:
        """增量构建索引：按内容哈希跳过未变页，删除失效页，重写变更页。

        force_rebuild 或 manifest 记录的 TOKENIZER_VERSION 与当前不一致时，
        清空 collection 全量重建（分词规则变化后旧稀疏向量的 term 空间已失效）。
        """
        docs_dir = out_dir / "docs"
        if not docs_dir.is_dir():
            raise FileNotFoundError(f"{docs_dir} 不存在，请先生成 wiki 页面。")

        manifest_path = _manifest_path(out_dir)
        pages: dict[str, dict[str, Any]] = {}
        if manifest_path.exists() and not force_rebuild:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            # 新格式为 {"_meta": ..., "pages": {...}}；旧格式（裸 slug 映射）直接视为失效
            if isinstance(raw.get("pages"), dict):
                if raw.get("_meta", {}).get("tokenizer_version") == TOKENIZER_VERSION:
                    pages = raw["pages"]
                else:
                    self._recreate_collection()
            else:
                self._recreate_collection()
        elif force_rebuild:
            self._recreate_collection()

        current_slugs: set[str] = set()
        indexed_pages = 0
        indexed_chunks = 0
        for md_file in sorted(docs_dir.glob("*.md")):
            slug = md_file.stem
            current_slugs.add(slug)
            content = md_file.read_text(encoding="utf-8")
            content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if pages.get(slug, {}).get("hash") == content_hash:
                indexed_chunks += pages[slug]["chunks"]
                continue

            chunks = chunk_markdown(slug, content)
            dense_vectors = self._embed_batch([chunk["text"] for chunk in chunks])
            if dense_vectors:
                self._ensure_collection(vector_size=len(dense_vectors[0]))
            points = []
            for index, (chunk, vector) in enumerate(zip(chunks, dense_vectors)):
                sparse = self._encode_bm25(chunk["text"])
                named_vectors: dict[str, Any] = {"": vector}
                if sparse is not None:
                    named_vectors["bm25"] = sparse
                points.append(
                    PointStruct(
                        id=self._point_id(slug, index),
                        vector=named_vectors,
                        payload={
                            **chunk,
                            "doc_path": md_file.relative_to(docs_dir).as_posix(),
                            "zone": "wiki",
                            "chunk_index": index,
                            "hash": content_hash,
                        },
                    )
                )
            with self._lock:
                self._delete_page(slug)
                if points:
                    self.client.upsert(collection_name=COLLECTION_NAME, points=points)
            pages[slug] = {"hash": content_hash, "chunks": len(chunks)}
            indexed_pages += 1
            indexed_chunks += len(chunks)

        for stale_slug in set(pages) - current_slugs:
            self._delete_page(stale_slug)
            pages.pop(stale_slug)

        manifest_path.write_text(
            json.dumps(
                {"_meta": {"tokenizer_version": TOKENIZER_VERSION}, "pages": pages},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "indexed_pages": indexed_pages,
            "indexed_chunks": indexed_chunks,
            "total_pages": len(current_slugs),
            "total_chunks": sum(item["chunks"] for item in pages.values()),
        }

    # ---------- 检索 ----------

    @staticmethod
    def _build_scope_filter(scope: str) -> Filter | None:
        if scope in ("wiki", "notes", "sources"):
            return Filter(
                must=[FieldCondition(key="zone", match=MatchValue(value=scope))]
            )
        return None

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
        """三种模式：semantic 纯稠密 / keyword 纯 BM25 / hybrid mem0 同款加分融合。

        scope: "all"（全区检索，对 zone=="wiki" 施加 1.15x 权重加成）| "wiki" | "notes" | "sources"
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

        # hybrid：内置过取、sigmoid 归一化与加分排序（零依赖 mem0）
        internal_limit = max(top_k * 4, 60)
        semantic_points = self._semantic_search(
            query, internal_limit, query_filter=query_filter
        )
        keyword_points = self._keyword_search(
            query, internal_limit, query_filter=query_filter
        )

        candidates = [
            {"id": str(point.id), "score": point.score, "payload": point.payload}
            for point in semantic_points
        ]
        bm25_scores: dict[str, float] = {}
        if keyword_points:
            midpoint, steepness = _bm25_params(query)
            for point in keyword_points:
                if point.score and point.score > 0:
                    bm25_scores[str(point.id)] = _normalize_bm25(
                        point.score, midpoint, steepness
                    )

        ranked = _score_and_rank(
            semantic_results=candidates,
            bm25_scores=bm25_scores,
            threshold=threshold,
            top_k=fetch_k,
            explain=explain,
        )
        return self._apply_wiki_boost(ranked, scope=scope, top_k=top_k, explain=explain)


def make_snippet(text: str, query: str, width: int = 80) -> str:
    """命中片段：有关键词直命中时取词窗口，否则取切片开头（语义命中场景）。"""
    compact = " ".join(text.split())
    for term in query.split():
        position = compact.find(term)
        if position >= 0:
            start = max(0, position - width)
            end = min(len(compact), position + len(term) + width)
            prefix = "…" if start > 0 else ""
            suffix = "…" if end < len(compact) else ""
            return prefix + compact[start:end] + suffix
    return compact[: width * 2] + ("…" if len(compact) > width * 2 else "")
