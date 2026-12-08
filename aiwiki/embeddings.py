"""方舟多模态文本嵌入封装。

使用 aiwiki.config 中的模型与端点配置。
方舟 multimodal embedding 不支持标准 OpenAI /embeddings，且单次调用只处理
一条文本，因此这里逐条调用低层 /embeddings/multimodal 接口。
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import os
import re

from openai import OpenAI

from aiwiki.config import api_key, base_url, embed_dims, embed_model

RETRIEVAL_INSTRUCTIONS = (
    "Target_modality: text.\n"
    "Instruction:Retrieve semantically similar text\n"
    "Query:"
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


def _provider() -> str:
    return os.getenv("AIWIKI_EMBED_PROVIDER", "").strip().lower()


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


def _post_embedding(client: OpenAI, text: str, dims: int) -> list[float]:
    body = {
        "model": embed_model,
        "input": [{"type": "text", "text": text}],
        "instructions": RETRIEVAL_INSTRUCTIONS,
        "encoding_format": "float",
        "dimensions": dims,
    }
    response = client.post("/embeddings/multimodal", cast_to=dict, body=body)
    return response["data"]["embedding"]


def embed_text(text: str) -> list[float]:
    """单条文本嵌入，返回维度与 .env 中 EMBED_DIMS 一致的向量。"""
    if _provider() == "hash":
        return _hash_embed(text, _effective_dims())
    with _client() as client:
        return _post_embedding(client, text, _effective_dims())


def embed_texts(texts: list[str]) -> list[list[float]]:
    """批量嵌入：复用单个 HTTP 连接池并用线程池并发请求，显著降低多切片写入延迟。"""
    if not texts:
        return []
    dims = _effective_dims()
    if _provider() == "hash":
        return [_hash_embed(text, dims) for text in texts]
    if len(texts) == 1:
        return [embed_text(texts[0])]
    workers = min(_embed_concurrency(), len(texts))
    with _client() as client:
        if workers <= 1:
            return [_post_embedding(client, text, dims) for text in texts]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda t: _post_embedding(client, t, dims), texts))
