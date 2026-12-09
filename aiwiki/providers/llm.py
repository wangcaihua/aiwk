"""LLM providers, client pool, JSON extraction, retry resilience, and registry."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
import re
import sys
import threading
import time
from typing import Any, TypeVar

from aiwiki.errors import ProviderError, ProviderResponseError
from aiwiki.providers import rpc
from aiwiki.providers.protocols import LLMProvider
from aiwiki.settings import ProviderSettings, Settings

_T = TypeVar("_T")
OpenAI: Any = None


def _get_openai_client(
    base_url: str | None, api_key: str | None, *, timeout_sec: float = 60.0, connect_timeout_sec: float = 10.0
) -> Any:
    """Return a cached thread-safe OpenAI client keyed by endpoint and timeouts."""
    cls = OpenAI
    if cls is None:
        from openai import OpenAI as _OpenAI

        cls = _OpenAI
    return rpc.get_openai_client(
        base_url, api_key, timeout_sec=timeout_sec, connect_timeout_sec=connect_timeout_sec, openai_cls=cls
    )


def clear_llm_client_cache() -> None:
    """Clear and close all cached OpenAI clients, semaphores, and caps."""
    rpc.clear_provider_caches()


def _is_retryable_error(exc: Exception) -> bool:
    return rpc.is_retryable_exception(exc)


def non_retryable_api_error(exc: ProviderError) -> BaseException | None:
    """Return the underlying non-retryable API/HTTP error if one caused exc."""
    if exc.retryable:
        return None
    cause = exc.__cause__
    err_types: list[type[BaseException]] = []
    openai_mod = sys.modules.get("openai")
    if openai_mod is not None:
        err_types.append(openai_mod.APIError)
    httpx_mod = sys.modules.get("httpx")
    if httpx_mod is not None:
        err_types.append(httpx_mod.HTTPStatusError)
    if err_types and isinstance(cause, tuple(err_types)) and not rpc.is_retryable_exception(cause):
        return cause
    return None


_non_retryable_api_error = non_retryable_api_error


def _call_with_retry(
    fn: Callable[[], _T], *, max_retries: int, base_delay: float = 0.25, max_delay: float = 8.0,
    total_timeout_sec: float | None = None, operation: str = "API",
) -> _T:
    """Execute fn with bounded exponential backoff on transient OpenAI/HTTP errors."""
    return rpc.call_with_retry(
        fn, max_retries=max_retries, base_delay=base_delay, max_delay=max_delay,
        total_timeout_sec=total_timeout_sec, operation=operation, sleep_fn=time.sleep,
    )


def extract_json(text: str) -> dict[str, Any]:
    """Extract a JSON object from model output, supporting code fences and strict=False."""
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    payload = fence.group(1) if fence else text
    start, end = payload.find("{"), payload.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ProviderResponseError(f"模型输出中未找到 JSON 对象：{text[:200]}", operation="LLM")
    raw = payload[start : end + 1]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        try:
            parsed = json.loads(raw, strict=False)
        except json.JSONDecodeError as exc:
            raise ProviderResponseError(f"模型输出 JSON 解析失败：{exc}", operation="LLM") from exc
    if not isinstance(parsed, dict):
        raise ProviderResponseError(
            f"模型输出必须是 JSON 对象，实际为 {type(parsed).__name__}", operation="LLM"
        )
    return parsed


def _resolve_provider_settings(settings: Settings | ProviderSettings | None) -> ProviderSettings:
    if settings is None:
        return Settings.load().providers
    return settings.providers if isinstance(settings, Settings) else settings


class EchoLLMProvider:
    """Deterministic offline LLM provider for testing and dry runs."""

    def __init__(self, settings: ProviderSettings | None = None) -> None:
        self._settings = settings

    def chat_json(
        self, system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None
    ) -> dict[str, Any]:
        combined = f"{system}\n{user}".lower()
        found_keys = re.findall(r"\[SECTION\s+([^\]]+)\]", user)
        if found_keys:
            return {
                "summaries": {k.strip(): f"Echo summary for {k.strip()}." for k in found_keys}
            }
        if "summaries" in combined:
            return {"summaries": {}}
        if "doc_summary" in combined or "summary" in combined:
            first_line = next((ln.strip() for ln in user.splitlines() if ln.strip()), "Document")
            clean_title = first_line.lstrip("# ").strip()[:80]
            return {"summary": f"Echo document summary for {clean_title}."}
        return {"echo": True, "system": system[:80], "user": user[:200]}

    def chat_text(
        self, system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None
    ) -> str:
        first_line = next((ln.strip() for ln in user.splitlines() if ln.strip()), "Echo")
        clean_title = first_line.lstrip("# ").strip() or "Echo"
        return f"Echo summary: {clean_title[:120]}"


class FlakyLLMProvider(EchoLLMProvider):
    """Echo provider that simulates failures when AIWIKI_LLM_FAIL_MATCH matches."""

    def _check_failure(self, system: str, user: str) -> None:
        pattern = os.getenv("AIWIKI_LLM_FAIL_MATCH", "").strip()
        if pattern and (pattern in user or pattern in system):
            raise ProviderError(f"Simulated LLM failure matching {pattern!r}")

    def chat_json(
        self, system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None
    ) -> dict[str, Any]:
        self._check_failure(system, user)
        return super().chat_json(system, user, temperature, max_tokens=max_tokens)

    def chat_text(
        self, system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None
    ) -> str:
        self._check_failure(system, user)
        return super().chat_text(system, user, temperature, max_tokens=max_tokens)


def _extract_first_choice(completion: Any) -> Any:
    choices = getattr(completion, "choices", None)
    if not choices:
        raise ProviderResponseError("LLM 响应缺少 choices。", operation="LLM")
    choice = choices[0]
    if getattr(choice, "message", None) is None:
        raise ProviderResponseError("LLM 响应缺少 message。", operation="LLM")
    return choice


class OpenAILLMProvider:
    """OpenAI-compatible LLM provider with concurrency cap, timeouts, and retries."""

    def __init__(self, settings: ProviderSettings) -> None:
        self._settings = settings
        self._semaphore = rpc.get_shared_semaphore("llm", settings.base_url, settings.llm_concurrency)

    def _require_model(self) -> str:
        model = (self._settings.llm_model or "").strip()
        if not model:
            raise ProviderError("LLM_MODEL 未配置，无法调用 OpenAI LLM。", operation="LLM")
        return model

    def _create_completion(self, **kwargs: Any) -> Any:
        s = self._settings
        client = _get_openai_client(
            s.base_url, s.api_key, timeout_sec=s.llm_timeout_sec, connect_timeout_sec=s.connect_timeout_sec
        )
        retries = max(0, s.llm_max_retries)
        return _call_with_retry(
            lambda: client.chat.completions.create(**kwargs),
            max_retries=retries, base_delay=s.retry_base_delay_sec, max_delay=s.retry_max_delay_sec,
            total_timeout_sec=s.llm_timeout_sec * (retries + 1), operation="LLM",
        )

    def _chat_json_with_fallbacks(
        self, base_kwargs: dict[str, Any], eff_max_tokens: int
    ) -> Any:
        try:
            return self._create_completion(
                **base_kwargs,
                max_tokens=eff_max_tokens,
                response_format={"type": "json_object"},
            )
        except ProviderError as exc:
            if non_retryable_api_error(exc) is None:
                raise
        try:
            return self._create_completion(**base_kwargs, max_tokens=eff_max_tokens)
        except ProviderError as exc:
            cause = non_retryable_api_error(exc)
            if cause is not None and "max_tokens" in str(cause).lower():
                return self._create_completion(**base_kwargs)
            raise

    def chat_json(
        self, system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None
    ) -> dict[str, Any]:
        model = self._require_model()
        eff_max_tokens = max_tokens if max_tokens is not None else self._settings.llm_max_tokens
        base_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
        }
        with self._semaphore:
            completion = self._chat_json_with_fallbacks(base_kwargs, eff_max_tokens)
        choice = _extract_first_choice(completion)
        if getattr(choice, "finish_reason", None) == "length":
            raise ProviderResponseError("模型输出达到长度上限，JSON 被截断。", operation="LLM")
        return extract_json(getattr(choice.message, "content", None) or "")

    def chat_text(
        self, system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None
    ) -> str:
        model = self._require_model()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        with self._semaphore:
            try:
                completion = self._create_completion(**kwargs)
            except ProviderError as exc:
                cause = non_retryable_api_error(exc)
                if cause is not None and "max_tokens" in str(cause).lower() and "max_tokens" in kwargs:
                    kwargs.pop("max_tokens", None)
                    completion = self._create_completion(**kwargs)
                else:
                    raise
        choice = _extract_first_choice(completion)
        content = (getattr(choice.message, "content", None) or "").strip()
        if not content:
            raise ProviderResponseError("模型未返回文本内容。", operation="LLM")
        return content


_LLM_REGISTRY: dict[str, Callable[[ProviderSettings], LLMProvider]] = {
    "echo": EchoLLMProvider,
    "flaky": FlakyLLMProvider,
    "openai": OpenAILLMProvider,
}


def register_llm_provider(name: str, factory: Callable[[ProviderSettings], LLMProvider]) -> None:
    """Register a custom LLM provider factory under a normalized name."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Provider name must not be empty")
    _LLM_REGISTRY[key] = factory


def get_llm_provider(settings: Settings | ProviderSettings | None = None) -> LLMProvider:
    """Instantiate the configured LLM provider from settings."""
    ps = _resolve_provider_settings(settings)
    name = (ps.llm_provider or "openai").strip().lower()
    factory = _LLM_REGISTRY.get(name)
    if factory is None:
        raise ProviderError(f"Unknown LLM provider: {name!r}")
    return factory(ps)


def chat_json(
    system: str, user: str, temperature: float = 0.2, *,
    max_tokens: int | None = None, settings: Settings | ProviderSettings | None = None,
) -> dict[str, Any]:
    """Convenience wrapper calling chat_json on the configured LLM provider."""
    return get_llm_provider(settings).chat_json(system, user, temperature, max_tokens=max_tokens)


def chat_text_sync(
    system: str, user: str, temperature: float = 0.2, *,
    max_tokens: int | None = None, settings: Settings | ProviderSettings | None = None,
) -> str:
    """Convenience wrapper calling chat_text on the configured LLM provider."""
    return get_llm_provider(settings).chat_text(system, user, temperature, max_tokens=max_tokens)
