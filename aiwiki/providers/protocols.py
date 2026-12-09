"""Protocol definitions for AIWiki LLM and embedding providers."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol for synchronous LLM chat providers."""

    def chat_json(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        *,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Invoke the LLM and return a parsed JSON object."""
        ...

    def chat_text(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        *,
        max_tokens: int | None = None,
    ) -> str:
        """Invoke the LLM and return plain text or Markdown."""
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers."""

    model_name: str
    dims: int

    def embed(self, text: str) -> list[float]:
        """Embed a single text string into a float vector."""
        ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple text strings into float vectors preserving order."""
        ...
