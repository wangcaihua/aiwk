"""文本嵌入封装（支持火山方舟多模态嵌入、标准 OpenAI 批量嵌入与离线哈希嵌入）。

关于为什么多模态模式（默认 `/embeddings/multimodal`）不能在单次 HTTP 请求里打包多条文本：
1. 火山方舟多模态向量模型（`doubao-embedding-vision` / `Seed-embedding` 系列，默认 2048 维）
   不支持标准 `/embeddings` 路由（请求会返回 400 `does not support this api`），必须走
   `/embeddings/multimodal`；
2. `/embeddings/multimodal` 的 `input: list[dict]` 语义是「单个多模态样本的多个模态片段」
   （例如 `[text, image_url]`），服务端会把整个 `input` 数组融合编码为 **1 条** 统一向量
   （响应 `response["data"]["embedding"]` 为单条向量，而非 N 条向量列表）；如果把 N 个切片塞进
   同一个 `input`，只会得到 1 条融合向量而不是 N 条独立向量；
3. 方舟平台未提供同步的多样本 `/embeddings/multimodal` 在线接口（其 Batch 推理为离线异步任务），
   官方 SDK 同样推荐通过单连接池并发请求实现在线批处理。

若切换为支持标准 OpenAI `/embeddings` 批量协议的纯文本向量模型（如 `doubao-embedding-text-*`、
`text-embedding-3-*`、BGE/Qwen 等），只需设置 `AIWIKI_EMBED_PROVIDER=openai`（或直接配置上述模型名
自动识别），即可走原生单请求 Batch 模式（`input: list[str]`，按 `AIWIKI_EMBED_BATCH_SIZE` 分批）。
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import os
import re

from openai import APIError, OpenAI

from aiwiki.config import api_key, base_url, embed_dims, embed_model

RETRIEVAL_INSTRUCTIONS = (
    "Target_modality: text.\n"
    "Instruction:Retrieve semantically similar text\n"
    "Query:"
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")

_STANDARD_TEXT_MODEL_PREFIXES = (
    "text-embedding-",
    "doubao-embedding-text",
    "doubao-embedding-large",
    "bge-",
)


def _current_model() -> str:
    return (os.getenv("EMBED_MODEL") or embed_model or "").strip()


def _provider() -> str:
    raw = os.getenv("AIWIKI_EMBED_PROVIDER", "").strip().lower()
    if raw in ("hash", "multimodal"):
        return raw
    if raw in ("openai", "standard", "text"):
        return "openai"
    model_lower = _current_model().lower()
    if model_lower.startswith(_STANDARD_TEXT_MODEL_PREFIXES):
        return "openai"
    return "multimodal"


def _effective_dims() -> int:
    raw = os.getenv("EMBED_DIMS")
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return int(embed_dims)


def _hash_embed(text: str, dims: int) -> list[float]:
    """Deterministic, unit-normalized token-hash embedding (no network)."""
    if dims <= 0:
        raise ValueError(f"dims must be positive, got {dims}")
    vec = [0.0] * dims
    lowered = text.lower()
    tokens = _TOKEN_RE.findall(lowered)
    # Add character bigrams for Chinese/contiguous tokens to improve overlap sensitivity.
    cjk_chars = [t for t in tokens if len(t) == 1 and "\u4e00" <= t <= "\u9fff"]
    features = list(tokens) + [
        cjk_chars[i] + cjk_chars[i + 1] for i in range(len(cjk_chars) - 1)
    ]
    if not features:
        features = [text or "<empty>"]

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
        vec[int.from_bytes(digest[:4], "big") % dims] = 1.0
        return vec
    return [v / norm for v in vec]


def _client() -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key)


def _embed_concurrency() -> int:
    raw = os.getenv("AIWIKI_EMBED_CONCURRENCY", "8").strip()
    try:
        return max(1, min(32, int(raw)))
    except ValueError:
        return 8


def _embed_batch_size() -> int:
    raw = os.getenv("AIWIKI_EMBED_BATCH_SIZE", "64").strip()
    try:
        return max(1, min(512, int(raw)))
    except ValueError:
        return 64


def _post_multimodal_embedding(client: OpenAI, text: str, dims: int) -> list[float]:
    """调用方舟 `/embeddings/multimodal` 获取单条文本向量（该端点每次请求仅产出 1 条融合向量）。"""
    body = {
        "model": _current_model() or embed_model,
        "input": [{"type": "text", "text": text}],
        "instructions": RETRIEVAL_INSTRUCTIONS,
        "encoding_format": "float",
        "dimensions": dims,
    }
    response = client.post("/embeddings/multimodal", cast_to=dict, body=body)
    return response["data"]["embedding"]


def _post_openai_batch_embeddings(
    client: OpenAI, texts: list[str], dims: int
) -> list[list[float]]:
    """调用标准 OpenAI `/embeddings` 原生 Batch 接口：单次 HTTP 请求批量编码多条文本。"""
    model_name = _current_model() or embed_model or ""
    batch_size = _embed_batch_size()
    results: list[list[float]] = []
    include_dims = True

    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        kwargs: dict = {
            "model": model_name,
            "input": chunk,
            "encoding_format": "float",
        }
        if include_dims and dims > 0:
            kwargs["dimensions"] = dims
        try:
            resp = client.embeddings.create(**kwargs)
        except APIError as exc:
            # 兼容不支持 dimensions 参数的纯文本 Embedding 模型（如部分 BGE / ada-002 端点）
            if include_dims and "dimension" in str(exc).lower():
                include_dims = False
                kwargs.pop("dimensions", None)
                resp = client.embeddings.create(**kwargs)
            else:
                raise
        ordered = sorted(resp.data, key=lambda item: item.index)
        results.extend(list(item.embedding) for item in ordered)
    return results


def embed_text(text: str) -> list[float]:
    """单条文本嵌入，返回维度与 .env 中 EMBED_DIMS 一致的向量。"""
    dims = _effective_dims()
    provider = _provider()
    if provider == "hash":
        return _hash_embed(text, dims)
    with _client() as client:
        if provider == "openai":
            return _post_openai_batch_embeddings(client, [text], dims)[0]
        return _post_multimodal_embedding(client, text, dims)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """批量文本嵌入：
    - `openai` 模式（标准 `/embeddings`）：直接走原生单请求 Batch（`input: list[str]`，按批大小切分）；
    - `multimodal` 模式（方舟 `/embeddings/multimodal`）：因服务端会将同一 `input` 数组融合为单条多模态向量，
      单次请求只能编码 1 条文本，故复用单个 HTTP 连接池并通过线程池并发请求以降低多切片写入延迟。
    """
    if not texts:
        return []
    dims = _effective_dims()
    provider = _provider()
    if provider == "hash":
        return [_hash_embed(text, dims) for text in texts]

    with _client() as client:
        if provider == "openai":
            return _post_openai_batch_embeddings(client, texts, dims)
        if len(texts) == 1:
            return [_post_multimodal_embedding(client, texts[0], dims)]
        workers = min(_embed_concurrency(), len(texts))
        if workers <= 1:
            return [_post_multimodal_embedding(client, text, dims) for text in texts]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(
                pool.map(
                    lambda t: _post_multimodal_embedding(client, t, dims),
                    texts,
                )
            )
