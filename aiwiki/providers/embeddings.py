"""Text embedding providers, retry wrappers, and provider registry."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import re
import threading
from typing import Any

from aiwiki.errors import ProviderError, ProviderResponseError
from aiwiki.providers import rpc
from aiwiki.providers.llm import (
    _call_with_retry,
    _get_openai_client,
    _resolve_provider_settings,
    non_retryable_api_error,
)
from aiwiki.providers.protocols import EmbeddingProvider
from aiwiki.settings import (
    ProviderSettings,
    Settings,
    resolve_embed_provider,
)

RETRIEVAL_INSTRUCTIONS = (
    "Target_modality: text.\n"
    "Instruction:Retrieve semantically similar text\n"
    "Query:"
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


def _validate_embedding_vector(raw_vec: Any, *, index: int | None = None) -> list[float]:
    loc = f" (index={index})" if index is not None else ""
    if not isinstance(raw_vec, (list, tuple)) or not raw_vec:
        raise ProviderResponseError(f"Embedding 响应向量无效或为空{loc}。", operation="Embedding")
    out: list[float] = []
    for pos, val in enumerate(raw_vec):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ProviderResponseError(
                f"Embedding 响应包含非数值元素{loc} at pos={pos}。", operation="Embedding"
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise ProviderResponseError(
                f"Embedding 响应包含非有限数值{loc} at pos={pos}。", operation="Embedding"
            )
        out.append(fval)
    return out


def _require_embed_model(model_name: str) -> str:
    if not model_name:
        raise ProviderError("EMBED_MODEL 未配置，无法调用 Embedding 接口。", operation="Embedding")
    return model_name


def _effective_embed_retries(settings: ProviderSettings) -> int:
    raw = settings.embed_max_retries if settings.embed_max_retries is not None else settings.llm_max_retries
    return max(0, raw)


def _call_embed_rpc(settings: ProviderSettings, max_retries: int, fn: Callable[[], Any]) -> Any:
    return _call_with_retry(
        fn, max_retries=max_retries, base_delay=settings.retry_base_delay_sec,
        max_delay=settings.retry_max_delay_sec,
        total_timeout_sec=settings.embed_timeout_sec * (max_retries + 1), operation="Embedding",
    )


def _get_embed_client(settings: ProviderSettings) -> Any:
    return _get_openai_client(
        settings.base_url, settings.api_key,
        timeout_sec=settings.embed_timeout_sec, connect_timeout_sec=settings.connect_timeout_sec,
    )


class HashEmbeddingProvider:
    """Deterministic offline token + CJK bigram hash embedding provider."""

    def __init__(self, settings: ProviderSettings | None = None, *, dims: int | None = None) -> None:
        resolved_dims = dims if dims is not None else (settings.embed_dims if settings is not None else 2048)
        if resolved_dims <= 0:
            raise ValueError(f"dims must be positive, got {resolved_dims}")
        self.model_name: str = "hash"
        self.dims: int = resolved_dims

    def embed(self, text: str) -> list[float]:
        """Compute deterministic, unit-normalized hash embedding for text."""
        vec = [0.0] * self.dims
        tokens = _TOKEN_RE.findall(text.lower())
        cjk_chars = [
            t for t in tokens if len(t) == 1 and "\u4e00" <= t <= "\u9fff"
        ]
        features = list(tokens) + [
            cjk_chars[i] + cjk_chars[i + 1] for i in range(len(cjk_chars) - 1)
        ]
        if not features:
            features = [text or "<empty>"]

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dims
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
            vec[int.from_bytes(digest[:4], "big") % self.dims] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts deterministically."""
        return [self.embed(text) for text in texts]


class _BaseRemoteEmbeddingProvider:
    """Shared concurrency, dims-negotiation, and actual-dims tracking for remote embedders."""

    def __init__(self, settings: ProviderSettings) -> None:
        self._settings = settings
        self.model_name: str = (settings.embed_model or "").strip()
        self.dims: int = settings.embed_dims
        self._concurrency: int = max(1, settings.embed_concurrency)
        self._max_retries: int = _effective_embed_retries(settings)
        self._supports_dims: bool = True
        self._dims_lock = threading.Lock()
        self._semaphore = rpc.get_shared_semaphore("embed", settings.base_url, self._concurrency)

    def _call_with_dims_fallback(
        self, model: str, payload: dict[str, Any], rpc_fn: Callable[[], Any]
    ) -> tuple[Any, int, bool]:
        with self._dims_lock:
            include_dims = self._supports_dims and rpc.is_dims_supported(self._settings.base_url, model)
            configured_dims = self.dims
        if include_dims and self._settings.embed_dims > 0 and configured_dims > 0:
            payload["dimensions"] = configured_dims
        dims_fallback = not include_dims
        with self._semaphore:
            try:
                resp = _call_embed_rpc(self._settings, self._max_retries, rpc_fn)
            except ProviderError as exc:
                cause = non_retryable_api_error(exc)
                if (
                    cause is not None
                    and exc.status_code == 400
                    and include_dims
                    and "dimension" in str(cause).lower()
                ):
                    with self._dims_lock:
                        self._supports_dims = False
                    rpc.mark_dims_unsupported(self._settings.base_url, model)
                    dims_fallback = True
                    payload.pop("dimensions", None)
                    resp = _call_embed_rpc(self._settings, self._max_retries, rpc_fn)
                else:
                    raise
        return resp, configured_dims, dims_fallback

    def _maybe_record_actual_dims(
        self, model: str, vec: list[float], configured_dims: int, dims_fallback: bool
    ) -> None:
        if dims_fallback or configured_dims <= 0 or self._settings.embed_dims <= 0:
            actual_dims = len(vec)
            rpc.record_actual_dims(self._settings.base_url, model, actual_dims)
            with self._dims_lock:
                self.dims = actual_dims


class MultimodalEmbeddingProvider(_BaseRemoteEmbeddingProvider):
    """Volcano Ark /embeddings/multimodal embedding provider with thread pool."""

    def embed(self, text: str) -> list[float]:
        """Embed a single text via /embeddings/multimodal."""
        model = _require_embed_model(self.model_name)
        client = _get_embed_client(self._settings)
        body: dict[str, Any] = {
            "model": model,
            "input": [{"type": "text", "text": text}],
            "instructions": RETRIEVAL_INSTRUCTIONS,
            "encoding_format": "float",
        }
        response, configured_dims, dims_fallback = self._call_with_dims_fallback(
            model, body, lambda: client.post("/embeddings/multimodal", cast_to=dict, body=body)
        )
        try:
            raw_vec = response["data"]["embedding"]
        except (KeyError, TypeError) as exc:
            raise ProviderResponseError(
                f"Unexpected multimodal embedding response: {response!r}", operation="Embedding"
            ) from exc
        vec = _validate_embedding_vector(raw_vec)
        self._maybe_record_actual_dims(model, vec, configured_dims, dims_fallback)
        return vec

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts concurrently bounded by embed_concurrency."""
        if not texts:
            return []
        _require_embed_model(self.model_name)
        if len(texts) == 1:
            return [self.embed(texts[0])]
        workers = min(self._concurrency, len(texts))
        if workers <= 1:
            return [self.embed(text) for text in texts]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.embed, texts))


class OpenAIEmbeddingProvider(_BaseRemoteEmbeddingProvider):
    """Standard OpenAI /embeddings batch provider with dimensions fallback."""

    def __init__(self, settings: ProviderSettings) -> None:
        super().__init__(settings)
        self._batch_size: int = max(1, settings.embed_batch_size)

    def _embed_chunk(self, chunk: list[str]) -> list[list[float]]:
        model = _require_embed_model(self.model_name)
        client = _get_embed_client(self._settings)
        kwargs: dict[str, Any] = {"model": model, "input": chunk, "encoding_format": "float"}
        resp, configured_dims, dims_fallback = self._call_with_dims_fallback(
            model, kwargs, lambda: client.embeddings.create(**kwargs)
        )
        data = getattr(resp, "data", None)
        if not isinstance(data, list) or len(data) != len(chunk):
            got = len(data) if isinstance(data, list) else type(data).__name__
            raise ProviderResponseError(
                f"Unexpected OpenAI embedding response count: expected {len(chunk)}, got {got}",
                operation="Embedding",
            )
        ordered = sorted(data, key=lambda item: getattr(item, "index", 0))
        vecs = [_validate_embedding_vector(getattr(item, "embedding", None), index=i) for i, item in enumerate(ordered)]
        if vecs:
            self._maybe_record_actual_dims(model, vecs[0], configured_dims, dims_fallback)
        return vecs

    def embed(self, text: str) -> list[float]:
        """Embed a single text string."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts in chunks of embed_batch_size."""
        if not texts:
            return []
        _require_embed_model(self.model_name)
        results: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            results.extend(self._embed_chunk(texts[start : start + self._batch_size]))
        return results


_EMBED_REGISTRY: dict[str, Callable[[ProviderSettings], EmbeddingProvider]] = {
    "hash": HashEmbeddingProvider,
    "multimodal": MultimodalEmbeddingProvider,
    "openai": OpenAIEmbeddingProvider,
}


def register_embedding_provider(
    name: str, factory: Callable[[ProviderSettings], EmbeddingProvider]
) -> None:
    """Register a custom embedding provider factory under a normalized name."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Provider name must not be empty")
    _EMBED_REGISTRY[key] = factory


def _resolve_embed_provider_name(ps: ProviderSettings) -> str:
    return resolve_embed_provider(ps.embed_provider, ps.embed_model, allow_custom=True)


def get_embedding_provider(settings: Settings | ProviderSettings | None = None) -> EmbeddingProvider:
    """Instantiate the configured embedding provider from settings."""
    ps = _resolve_provider_settings(settings)
    name = _resolve_embed_provider_name(ps)
    factory = _EMBED_REGISTRY.get(name)
    if factory is None:
        raise ProviderError(f"Unknown embedding provider: {name!r}")
    return factory(ps)


def embed_text(text: str, *, settings: Settings | ProviderSettings | None = None) -> list[float]:
    """Convenience wrapper embedding a single text with the configured provider."""
    return get_embedding_provider(settings).embed(text)


def embed_texts(
    texts: list[str], *, settings: Settings | ProviderSettings | None = None
) -> list[list[float]]:
    """Convenience wrapper embedding a batch of texts with the configured provider."""
    if not texts:
        return []
    return get_embedding_provider(settings).embed_batch(texts)


def get_embedding_signature(
    settings: Settings | ProviderSettings | None = None,
) -> tuple[str, str, int]:
    """Return (provider_name, model_name, dims) for the configured embedding provider."""
    ps = _resolve_provider_settings(settings)
    provider_name = _resolve_embed_provider_name(ps)
    provider = get_embedding_provider(ps)
    dims = provider.dims
    if provider_name in ("openai", "multimodal") and (
        not rpc.is_dims_supported(ps.base_url, provider.model_name) or dims <= 0
    ):
        actual_dims = rpc.get_actual_dims(ps.base_url, provider.model_name)
        if actual_dims is not None:
            dims = actual_dims
    return (provider_name, provider.model_name, dims)
