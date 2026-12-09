"""AIWiki LLM and embedding provider abstractions, implementations, and registries."""

from __future__ import annotations

from aiwiki.errors import (
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from aiwiki.providers.embeddings import (
    HashEmbeddingProvider,
    MultimodalEmbeddingProvider,
    OpenAIEmbeddingProvider,
    embed_text,
    embed_texts,
    get_embedding_provider,
    get_embedding_signature,
    register_embedding_provider,
)
from aiwiki.providers.llm import (
    EchoLLMProvider,
    FlakyLLMProvider,
    OpenAILLMProvider,
    chat_json,
    chat_text_sync,
    clear_llm_client_cache,
    extract_json,
    get_llm_provider,
    register_llm_provider,
)
from aiwiki.providers.protocols import EmbeddingProvider, LLMProvider
from aiwiki.providers.rpc import clear_provider_caches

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
