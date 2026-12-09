"""Domain exception hierarchy for AIWiki."""

from __future__ import annotations


class AiwikiError(Exception):
    """Base exception for all AIWiki domain errors."""


class AmbiguousSectionError(AiwikiError):
    """Raised when a short section query matches multiple sections in one document."""

    def __init__(self, query: str, candidates: list[str]) -> None:
        self.query = query
        self.candidates = candidates
        super().__init__(
            f"Section {query!r} is ambiguous; specify one of: {candidates}"
        )


class SectionNotFoundError(AiwikiError):
    """Raised when a section query matches no section in a document."""

    def __init__(self, query: str, doc_path: str, available: list[str]) -> None:
        self.query = query
        self.doc_path = doc_path
        self.available = available
        super().__init__(
            f"Section {query!r} not found in {doc_path}; available sections: {available}"
        )


class InvalidDocPathError(AiwikiError):
    """Raised when a document or path segment is empty, invalid, or escapes docs/."""


class VaultNotInitializedError(AiwikiError):
    """Raised when an operation requires an initialized vault that is missing."""


class EmbeddingMismatchError(AiwikiError):
    """Raised when stored embeddings do not match configured model or dimensions."""


class DocumentConflictError(AiwikiError):
    """Raised when an optimistic concurrency check (`if_match`) fails on write."""

    def __init__(
        self,
        doc_path: str,
        expected_sha: str,
        actual_sha: str | None = None,
    ) -> None:
        self.doc_path = doc_path
        self.expected_sha = expected_sha
        self.actual_sha = actual_sha
        if actual_sha is None:
            msg = (
                f"Document conflict on {doc_path!r}: expected sha256 {expected_sha!r}, "
                "but target document does not exist"
            )
        else:
            msg = (
                f"Document conflict on {doc_path!r}: expected sha256 {expected_sha!r}, "
                f"actual {actual_sha!r}"
            )
        super().__init__(msg)


class ProviderError(AiwikiError):
    """Raised when an LLM or embedding provider fails unrecoverably."""

    def __init__(
        self,
        message: str,
        *,
        operation: str = "",
        status_code: int | None = None,
        attempts: int = 1,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.operation = operation
        self.status_code = status_code
        self.attempts = attempts
        self.retryable = retryable


class ProviderTimeoutError(ProviderError):
    """Raised when a provider RPC call times out or exceeds its retry budget."""


class ProviderRateLimitError(ProviderError):
    """Raised when a provider RPC call is rate-limited (HTTP 429) after retries."""


class ProviderResponseError(ProviderError):
    """Raised when a provider returns an invalid, empty, or truncated response."""
