"""AIWiki LLM and embedding provider abstractions, implementations, and registries."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "ProviderError": "aiwiki.errors",
    "ProviderTimeoutError": "aiwiki.errors",
    "ProviderRateLimitError": "aiwiki.errors",
    "ProviderResponseError": "aiwiki.errors",
    "HashEmbeddingProvider": "aiwiki.providers.embeddings",
    "MultimodalEmbeddingProvider": "aiwiki.providers.embeddings",
    "OpenAIEmbeddingProvider": "aiwiki.providers.embeddings",
    "embed_text": "aiwiki.providers.embeddings",
    "embed_texts": "aiwiki.providers.embeddings",
    "get_embedding_provider": "aiwiki.providers.embeddings",
    "get_embedding_signature": "aiwiki.providers.embeddings",
    "register_embedding_provider": "aiwiki.providers.embeddings",
    "EchoLLMProvider": "aiwiki.providers.llm",
    "FlakyLLMProvider": "aiwiki.providers.llm",
    "OpenAILLMProvider": "aiwiki.providers.llm",
    "chat_json": "aiwiki.providers.llm",
    "chat_text_sync": "aiwiki.providers.llm",
    "clear_llm_client_cache": "aiwiki.providers.llm",
    "extract_json": "aiwiki.providers.llm",
    "get_llm_provider": "aiwiki.providers.llm",
    "register_llm_provider": "aiwiki.providers.llm",
    "EmbeddingProvider": "aiwiki.providers.protocols",
    "LLMProvider": "aiwiki.providers.protocols",
    "clear_provider_caches": "aiwiki.providers.rpc",
}

__all__ = [
    "ProviderError",
    "ProviderTimeoutError",
    "ProviderRateLimitError",
    "ProviderResponseError",
    "LLMProvider",
    "EmbeddingProvider",
    "EchoLLMProvider",
    "FlakyLLMProvider",
    "OpenAILLMProvider",
    "HashEmbeddingProvider",
    "MultimodalEmbeddingProvider",
    "OpenAIEmbeddingProvider",
    "register_llm_provider",
    "get_llm_provider",
    "register_embedding_provider",
    "get_embedding_provider",
    "chat_json",
    "chat_text_sync",
    "extract_json",
    "embed_text",
    "embed_texts",
    "get_embedding_signature",
    "clear_llm_client_cache",
    "clear_provider_caches",
]


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(mod_name), name)
