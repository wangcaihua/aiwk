"""Offline unit tests for aiwiki.providers (protocols, llm, and embeddings)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import json
import math
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import httpx
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError
import pytest

from aiwiki.errors import (
    AmbiguousSectionError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    SectionNotFoundError,
)
from aiwiki.providers import (
    EchoLLMProvider,
    EmbeddingProvider,
    FlakyLLMProvider,
    HashEmbeddingProvider,
    LLMProvider,
    MultimodalEmbeddingProvider,
    OpenAIEmbeddingProvider,
    OpenAILLMProvider,
    chat_json,
    chat_text_sync,
    clear_llm_client_cache,
    clear_provider_caches,
    embed_text,
    embed_texts,
    extract_json,
    get_embedding_provider,
    get_embedding_signature,
    get_llm_provider,
    register_embedding_provider,
    register_llm_provider,
    rpc,
)
from aiwiki.providers.embeddings import _EMBED_REGISTRY, _resolve_embed_provider_name
from aiwiki.providers.llm import (
    _LLM_REGISTRY,
    _call_with_retry,
    _get_openai_client,
    _is_retryable_error,
    non_retryable_api_error,
)
from aiwiki.settings import (
    ProviderSettings,
    Settings,
    _clamp_float,
    _clamp_int,
    _coerce_field,
    _pos_int,
    _resolve_embed_provider,
)

_DUMMY_REQ = httpx.Request("POST", "https://mock.local/v1/chat/completions")


def _status_err(status_code: int, message: str = "api error") -> APIStatusError:
    resp = httpx.Response(status_code, request=_DUMMY_REQ)
    return APIStatusError(message, response=resp, body=None)


def _conn_err() -> APIConnectionError:
    return APIConnectionError(message="connection error", request=_DUMMY_REQ)


def _timeout_err() -> APITimeoutError:
    return APITimeoutError(request=_DUMMY_REQ)


def _generic_api_err() -> APIError:
    return APIError("generic api failure", request=_DUMMY_REQ, body=None)


def _make_completion(content: str | None, finish_reason: str = "stop") -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ]
    )


@pytest.fixture(autouse=True)
def reset_provider_caches(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Keep OpenAI client cache, semaphores, dims cache, and sleep isolated."""
    clear_provider_caches()
    clear_llm_client_cache()
    monkeypatch.setattr("aiwiki.providers.llm.time.sleep", lambda _s: None)
    monkeypatch.setattr("aiwiki.providers.rpc.time.sleep", lambda _s: None)
    yield
    clear_provider_caches()
    clear_llm_client_cache()


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


def test_runtime_protocols() -> None:
    assert isinstance(EchoLLMProvider(), LLMProvider)
    assert isinstance(HashEmbeddingProvider(), EmbeddingProvider)
    assert not isinstance(object(), LLMProvider)
    assert not isinstance(object(), EmbeddingProvider)


# ---------------------------------------------------------------------------
# Client cache & retry helpers
# ---------------------------------------------------------------------------


def test_openai_client_cache_and_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[tuple[str | None, str | None]] = []

    class ClosableClient:
        def __init__(self, base_url: str | None, api_key: str | None) -> None:
            self.base_url = base_url
            self.api_key = api_key
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class FailingCloseClient:
        def close(self) -> None:
            raise RuntimeError("close failed")

    class NoCloseClient:
        pass

    clients: list[Any] = []

    def fake_openai(*, base_url: str | None, api_key: str | None) -> Any:
        created.append((base_url, api_key))
        if len(created) == 1:
            c: Any = ClosableClient(base_url, api_key)
        elif len(created) == 2:
            c = FailingCloseClient()
        else:
            c = NoCloseClient()
        clients.append(c)
        return c

    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", fake_openai)

    c1 = _get_openai_client("https://a.test", "k1")
    c1_again = _get_openai_client("https://a.test", "k1")
    assert c1 is c1_again
    assert len(created) == 1

    _get_openai_client("https://b.test", "k2")
    _get_openai_client("https://c.test", "k3")
    assert len(created) == 3

    clear_llm_client_cache()
    assert clients[0].closed is True

    # Next fetch creates fresh client
    c_new = _get_openai_client("https://a.test", "k1")
    assert c_new is not c1


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_conn_err(), True),
        (_timeout_err(), True),
        (_status_err(429), True),
        (_status_err(500), True),
        (_status_err(503), True),
        (_status_err(400), False),
        (_status_err(404), False),
        (ValueError("local"), False),
    ],
)
def test_is_retryable_error(exc: Exception, expected: bool) -> None:
    assert _is_retryable_error(exc) is expected


def test_is_retryable_error_non_int_status() -> None:
    err = _status_err(500)
    err.status_code = None  # type: ignore[assignment]
    assert _is_retryable_error(err) is False


def test_call_with_retry_behaviors() -> None:
    # Transient errors then success
    attempts = 0

    def flaky_then_ok() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _status_err(429)
        if attempts == 2:
            raise _conn_err()
        if attempts == 3:
            raise _timeout_err()
        if attempts == 4:
            raise _status_err(500)
        return "ok"

    assert _call_with_retry(flaky_then_ok, max_retries=4) == "ok"
    assert attempts == 5

    # Exhausted retries
    always_500 = 0

    def fail_500() -> str:
        nonlocal always_500
        always_500 += 1
        raise _status_err(502)

    with pytest.raises(ProviderError, match="after 3 attempts"):
        _call_with_retry(fail_500, max_retries=2)
    assert always_500 == 3

    # Non-retryable 400 fails immediately without retry
    calls_400 = 0

    def fail_400() -> str:
        nonlocal calls_400
        calls_400 += 1
        raise _status_err(400, "bad request")

    with pytest.raises(ProviderError, match="API request failed"):
        _call_with_retry(fail_400, max_retries=3)
    assert calls_400 == 1

    # Generic APIError fails immediately
    with pytest.raises(ProviderError, match="API request failed"):
        _call_with_retry(lambda: (_ for _ in ()).throw(_generic_api_err()), max_retries=2)

    # Negative max_retries clamped to 0 retries (1 attempt)
    neg_calls = 0

    def fail_once() -> str:
        nonlocal neg_calls
        neg_calls += 1
        raise _timeout_err()

    with pytest.raises(ProviderError, match="after 1 attempts"):
        _call_with_retry(fail_once, max_retries=-2)
    assert neg_calls == 1


# ---------------------------------------------------------------------------
# extract_json
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": 1, "b": "ok"}', {"a": 1, "b": "ok"}),
        ('Here you go:\n```json\n{"k": [1, 2]}\n```\nDone.', {"k": [1, 2]}),
        ('```\n{"plain": true}\n```', {"plain": True}),
        ('Prefix text {"x": "line1\nline2"} suffix', {"x": "line1\nline2"}),
    ],
)
def test_extract_json_valid(raw: str, expected: dict[str, Any]) -> None:
    assert extract_json(raw) == expected


@pytest.mark.parametrize(
    "bad_raw",
    [
        "no braces here",
        "reversed } before {",
        "{not valid json: ???}",
    ],
)
def test_extract_json_invalid(bad_raw: str) -> None:
    with pytest.raises(ProviderError):
        extract_json(bad_raw)


def test_extract_json_non_dict_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(json, "loads", lambda *_a, **_kw: [1, 2, 3])
    with pytest.raises(ProviderError, match="必须是 JSON 对象"):
        extract_json('{"a": 1}')


# ---------------------------------------------------------------------------
# EchoLLMProvider & FlakyLLMProvider
# ---------------------------------------------------------------------------


def test_echo_and_flaky_llm_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    echo = EchoLLMProvider()
    assert echo.chat_json("sys", "[SECTION s1] text\n[SECTION s2] more") == {
        "summaries": {
            "s1": "Echo summary for s1.",
            "s2": "Echo summary for s2.",
        }
    }
    assert echo.chat_json("Return summaries json", "plain body") == {"summaries": {}}
    doc_sum = echo.chat_json("Generate doc_summary", "# My Title\nDetails")
    assert doc_sum == {"summary": "Echo document summary for My Title."}
    generic = echo.chat_json("sys prompt", "hello world")
    assert generic["echo"] is True
    assert echo.chat_text("sys", "# Paper Title\nBody") == "Echo summary: Paper Title"
    assert echo.chat_text("sys", "   \n  ") == "Echo summary: Echo"

    flaky = FlakyLLMProvider()
    monkeypatch.delenv("AIWIKI_LLM_FAIL_MATCH", raising=False)
    assert flaky.chat_text("sys", "# Safe\nBody") == "Echo summary: Safe"
    assert flaky.chat_json("sys", "plain")["echo"] is True

    monkeypatch.setenv("AIWIKI_LLM_FAIL_MATCH", "TRIGGER")
    assert flaky.chat_text("sys", "normal content") == "Echo summary: normal content"
    with pytest.raises(ProviderError, match="Simulated LLM failure"):
        flaky.chat_json("sys", "contains TRIGGER keyword")
    with pytest.raises(ProviderError, match="Simulated LLM failure"):
        flaky.chat_text("TRIGGER in system", "user")


# ---------------------------------------------------------------------------
# OpenAILLMProvider
# ---------------------------------------------------------------------------


def test_openai_llm_provider_chat_json_success_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls: list[dict[str, Any]] = []
    responses: list[Any] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            recorded_calls.append(kwargs)
            nxt = responses.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: fake_client)

    ps = ProviderSettings(
        base_url="https://mock.local/v1",
        api_key="sk-mock",
        llm_model="mock-gpt",
        llm_max_tokens=4096,
        llm_max_retries=1,
        llm_concurrency=2,
    )
    provider = OpenAILLMProvider(ps)

    # 1. Direct success with response_format + custom max_tokens
    responses.append(_make_completion('{"ok": 1}'))
    assert provider.chat_json("sys", "usr", temperature=0.1, max_tokens=512) == {"ok": 1}
    assert recorded_calls[-1]["response_format"] == {"type": "json_object"}
    assert recorded_calls[-1]["max_tokens"] == 512

    # 2. Fallback: response_format rejected (400), then max_tokens rejected (400), then succeeds
    recorded_calls.clear()
    responses.extend([
        _status_err(400, "response_format not supported"),
        _status_err(400, "unsupported parameter: max_tokens"),
        _make_completion("```json\n{\"fallback\": true}\n```"),
    ])
    assert provider.chat_json("sys", "usr") == {"fallback": True}
    assert len(recorded_calls) == 3
    assert "response_format" in recorded_calls[0]
    assert "response_format" not in recorded_calls[1] and "max_tokens" in recorded_calls[1]
    assert "response_format" not in recorded_calls[2] and "max_tokens" not in recorded_calls[2]

    # 3. Non-max_tokens 400 on second fallback raises ProviderError
    responses.extend([
        _status_err(400, "response_format not supported"),
        _status_err(400, "invalid model name"),
    ])
    with pytest.raises(ProviderError):
        provider.chat_json("sys", "usr")

    # 4. Retryable 500 exhausted on first call does NOT trigger fallback
    recorded_calls.clear()
    responses.extend([_status_err(500), _status_err(500)])
    with pytest.raises(ProviderError, match="after 2 attempts"):
        provider.chat_json("sys", "usr")
    assert len(recorded_calls) == 2

    # 5. finish_reason == "length"
    responses.append(_make_completion('{"partial": ', finish_reason="length"))
    with pytest.raises(ProviderError, match="截断"):
        provider.chat_json("sys", "usr")

    # 6. Empty / None content
    responses.append(_make_completion(None))
    with pytest.raises(ProviderError, match="未找到 JSON"):
        provider.chat_json("sys", "usr")


def test_openai_llm_provider_chat_text_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls: list[dict[str, Any]] = []
    responses: list[Any] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            recorded_calls.append(kwargs)
            nxt = responses.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: fake_client)

    ps = ProviderSettings(llm_model="mock-gpt", llm_max_retries=0)
    provider = OpenAILLMProvider(ps)

    # 1. Success without max_tokens
    responses.append(_make_completion("  Hello world  "))
    assert provider.chat_text("sys", "usr") == "Hello world"
    assert "max_tokens" not in recorded_calls[-1]

    # 2. max_tokens rejected -> retries without max_tokens
    recorded_calls.clear()
    responses.extend([
        _status_err(400, "unknown field max_tokens"),
        _make_completion("Fallback text"),
    ])
    assert provider.chat_text("sys", "usr", max_tokens=256) == "Fallback text"
    assert "max_tokens" in recorded_calls[0]
    assert "max_tokens" not in recorded_calls[1]

    # 3. Non-max_tokens error propagates
    responses.append(_status_err(400, "bad prompt"))
    with pytest.raises(ProviderError):
        provider.chat_text("sys", "usr", max_tokens=256)

    # 4. Empty content raises ProviderError
    responses.append(_make_completion("   "))
    with pytest.raises(ProviderError, match="未返回文本内容"):
        provider.chat_text("sys", "usr")


# ---------------------------------------------------------------------------
# LLM registry & wrappers
# ---------------------------------------------------------------------------


def test_llm_registry_and_convenience_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="empty"):
        register_llm_provider("   ", EchoLLMProvider)

    class CustomLLM:
        def __init__(self, ps: ProviderSettings) -> None:
            self.ps = ps

        def chat_json(
            self, system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None
        ) -> dict[str, Any]:
            return {"custom": user, "temp": temperature, "max": max_tokens}

        def chat_text(
            self, system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None
        ) -> str:
            return f"custom:{user}"

    monkeypatch.setitem(_LLM_REGISTRY, "custom_test", CustomLLM)
    register_llm_provider("  CUSTOM_TEST ", CustomLLM)

    ps = ProviderSettings(llm_provider="custom_test")
    assert chat_json("s", "hello", 0.5, max_tokens=100, settings=ps) == {
        "custom": "hello",
        "temp": 0.5,
        "max": 100,
    }
    assert chat_text_sync("s", "hello", settings=Settings(providers=ps)) == "custom:hello"

    # settings=None resolves via Settings.load()
    monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "echo")
    assert isinstance(get_llm_provider(), EchoLLMProvider)

    with pytest.raises(ProviderError, match="Unknown LLM provider"):
        get_llm_provider(ProviderSettings(llm_provider="nonexistent"))


# ---------------------------------------------------------------------------
# HashEmbeddingProvider
# ---------------------------------------------------------------------------


def test_hash_embedding_provider() -> None:
    with pytest.raises(ValueError, match="positive"):
        HashEmbeddingProvider(dims=0)
    with pytest.raises(ValueError, match="positive"):
        HashEmbeddingProvider(dims=-8)

    p_default = HashEmbeddingProvider()
    assert p_default.model_name == "hash"
    assert p_default.dims == 2048

    p_settings = HashEmbeddingProvider(ProviderSettings(embed_dims=64))
    assert p_settings.dims == 64

    p = HashEmbeddingProvider(dims=128)
    v1 = p.embed("Transformer attention mechanism 注意力机制")
    v1_again = p.embed("Transformer attention mechanism 注意力机制")
    v2 = p.embed("Transformer attention layer 注意力计算")
    v3 = p.embed("Cooking pasta with tomato sauce")

    assert v1 == v1_again
    assert len(v1) == 128
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-6)

    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    assert cosine(v1, v2) > cosine(v1, v3)

    # Empty / punctuation-only fallback
    v_empty = p.embed("")
    v_punct = p.embed("...!!!")
    assert len(v_empty) == 128
    assert math.isclose(math.sqrt(sum(x * x for x in v_empty)), 1.0, rel_tol=1e-6)
    assert math.isclose(math.sqrt(sum(x * x for x in v_punct)), 1.0, rel_tol=1e-6)

    # Zero-norm cancellation branch: 'a' hashes to -1.0 and 'd' hashes to +1.0 in dims=1
    p_cancel = HashEmbeddingProvider(dims=1)
    assert p_cancel.embed("a d") == [1.0]

    # embed_batch preserves order and matches single embed
    batch = p.embed_batch(["hello", "world"])
    assert batch == [p.embed("hello"), p.embed("world")]


# ---------------------------------------------------------------------------
# MultimodalEmbeddingProvider
# ---------------------------------------------------------------------------


def test_multimodal_embedding_provider_single_batch_and_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted: list[tuple[str, dict[str, Any]]] = []
    fail_once = True

    class FakeClient:
        def post(self, path: str, *, cast_to: Any, body: dict[str, Any]) -> dict[str, Any]:
            nonlocal fail_once
            posted.append((path, body))
            assert cast_to is dict
            if body["input"][0]["text"] == "retry-me" and fail_once:
                fail_once = False
                raise _status_err(429)
            if body["input"][0]["text"] == "bad-resp":
                return {"unexpected": {}}
            val = float(len(body["input"][0]["text"]))
            return {"data": {"embedding": [val, val + 1.0]}}

    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: FakeClient())

    ps_concurrent = ProviderSettings(
        base_url="https://mock.local/v1",
        api_key="k",
        embed_model="doubao-embedding-vision",
        embed_dims=2,
        embed_concurrency=4,
        llm_max_retries=2,
    )
    prov = MultimodalEmbeddingProvider(ps_concurrent)

    # Single embed + retry on 429
    vec = prov.embed("retry-me")
    assert vec == [8.0, 9.0]
    assert posted[0][0] == "/embeddings/multimodal"
    assert posted[0][1]["dimensions"] == 2

    # Bad response raises ProviderError
    with pytest.raises(ProviderError, match="Unexpected multimodal embedding response"):
        prov.embed("bad-resp")

    # Empty, single, and multi-item concurrent batch
    assert prov.embed_batch([]) == []
    assert prov.embed_batch(["ab"]) == [[2.0, 3.0]]
    assert prov.embed_batch(["a", "bb", "ccc", "dddd"]) == [
        [1.0, 2.0],
        [2.0, 3.0],
        [3.0, 4.0],
        [4.0, 5.0],
    ]

    # Sequential branch when embed_concurrency == 1
    ps_seq = ProviderSettings(
        embed_model="doubao-embedding-vision",
        embed_dims=2,
        embed_concurrency=1,
        llm_max_retries=0,
    )
    prov_seq = MultimodalEmbeddingProvider(ps_seq)
    assert prov_seq.embed_batch(["a", "bb"]) == [[1.0, 2.0], [2.0, 3.0]]


# ---------------------------------------------------------------------------
# OpenAIEmbeddingProvider
# ---------------------------------------------------------------------------


def test_openai_embedding_provider_chunking_reordering_and_dims_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    reject_dims = False

    class FakeEmbeddings:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            if reject_dims and "dimensions" in kwargs:
                raise _status_err(400, "Unknown parameter: dimensions")
            inp = kwargs["input"]
            if inp == ["non-dim-error"]:
                raise _status_err(400, "invalid input")
            # Return items in reverse order to verify sorting by item.index
            items = [
                SimpleNamespace(index=i, embedding=[float(i), float(len(txt))])
                for i, txt in enumerate(inp)
            ]
            items.reverse()
            return SimpleNamespace(data=items)

    fake_client = SimpleNamespace(embeddings=FakeEmbeddings())
    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: fake_client)

    ps = ProviderSettings(
        embed_model="text-embedding-3-small",
        embed_dims=4,
        embed_batch_size=2,
        llm_max_retries=1,
    )
    prov = OpenAIEmbeddingProvider(ps)

    assert prov.embed_batch([]) == []
    assert prov.embed("abc") == [0.0, 3.0]

    # Batch chunking (5 items with batch_size=2 -> 3 chunks) & index reordering
    calls.clear()
    vecs = prov.embed_batch(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [len(c["input"]) for c in calls] == [2, 2, 1]
    assert vecs == [
        [0.0, 1.0],
        [1.0, 2.0],
        [0.0, 3.0],
        [1.0, 4.0],
        [0.0, 5.0],
    ]
    assert all(c["dimensions"] == 4 for c in calls)

    # Non-dimension 400 error raises ProviderError immediately
    with pytest.raises(ProviderError):
        prov.embed_batch(["non-dim-error"])

    # Dimensions rejected -> falls back and remembers _supports_dims = False
    calls.clear()
    reject_dims = True
    fallback_vecs = prov.embed_batch(["x", "yy"])
    assert fallback_vecs == [[0.0, 1.0], [1.0, 2.0]]
    assert "dimensions" in calls[0]
    assert "dimensions" not in calls[1]

    # Subsequent call omits dimensions right away
    calls.clear()
    assert prov.embed("zzz") == [0.0, 3.0]
    assert len(calls) == 1
    assert "dimensions" not in calls[0]

    # embed_dims <= 0 omits dimensions from the start
    calls.clear()
    prov_no_dims = OpenAIEmbeddingProvider(ProviderSettings(embed_model="bge-m3", embed_dims=0))
    assert prov_no_dims.embed("hi") == [0.0, 2.0]
    assert "dimensions" not in calls[0]


# ---------------------------------------------------------------------------
# Embedding registry, helpers & signature
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("embed_provider", "embed_model", "expected"),
    [
        ("openai", None, "openai"),
        ("standard", None, "openai"),
        ("text", None, "openai"),
        ("hash", None, "hash"),
        ("multimodal", None, "multimodal"),
        ("", "text-embedding-3-small", "openai"),
        ("", "doubao-embedding-text-240715", "openai"),
        ("", "doubao-embedding-large-240715", "openai"),
        ("", "bge-large-zh", "openai"),
        ("", "doubao-embedding-vision", "multimodal"),
    ],
)
def test_resolve_embed_provider_name(
    embed_provider: str, embed_model: str | None, expected: str
) -> None:
    ps = ProviderSettings(embed_provider=embed_provider, embed_model=embed_model)
    assert _resolve_embed_provider_name(ps) == expected


def test_embedding_registry_wrappers_and_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="empty"):
        register_embedding_provider("  ", HashEmbeddingProvider)

    class CustomEmbedder:
        def __init__(self, ps: ProviderSettings) -> None:
            self.model_name = ps.embed_model or "custom-model"
            self.dims = ps.embed_dims

        def embed(self, text: str) -> list[float]:
            return [float(len(text))] * self.dims

        def embed_batch(self, texts: list[str]) -> list[list[float]]:
            return [self.embed(t) for t in texts]

    monkeypatch.setitem(_EMBED_REGISTRY, "custom_emb", CustomEmbedder)
    register_embedding_provider(" CUSTOM_EMB ", CustomEmbedder)

    ps = ProviderSettings(embed_provider="custom_emb", embed_model="my-emb", embed_dims=3)
    assert embed_text("ab", settings=ps) == [2.0, 2.0, 2.0]
    assert embed_texts([], settings=ps) == []
    assert embed_texts(["a", "bc"], settings=Settings(providers=ps)) == [
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
    ]
    assert get_embedding_signature(ps) == ("custom_emb", "my-emb", 3)

    # Signature with HashEmbeddingProvider
    hash_ps = ProviderSettings(embed_provider="hash", embed_dims=64)
    assert get_embedding_signature(hash_ps) == ("hash", "hash", 64)

    # settings=None resolves via Settings.load()
    monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "hash")
    monkeypatch.setenv("EMBED_DIMS", "128")
    assert get_embedding_signature() == ("hash", "hash", 128)

    with pytest.raises(ProviderError, match="Unknown embedding provider"):
        get_embedding_provider(ProviderSettings(embed_provider="missing_emb"))


# ---------------------------------------------------------------------------
# Error hierarchy & metadata
# ---------------------------------------------------------------------------


def test_error_hierarchy_and_metadata() -> None:
    base = ProviderError(
        "boom",
        operation="LLM",
        status_code=503,
        attempts=3,
        retryable=True,
    )
    assert str(base) == "boom"
    assert base.operation == "LLM"
    assert base.status_code == 503
    assert base.attempts == 3
    assert base.retryable is True

    default_err = ProviderError("simple")
    assert default_err.operation == ""
    assert default_err.status_code is None
    assert default_err.attempts == 1
    assert default_err.retryable is False

    timeout_err = ProviderTimeoutError("timed out", operation="Embedding", attempts=2, retryable=True)
    rate_err = ProviderRateLimitError("429", operation="LLM", status_code=429, attempts=4, retryable=True)
    resp_err = ProviderResponseError("bad json", operation="LLM")
    for sub in (timeout_err, rate_err, resp_err):
        assert isinstance(sub, ProviderError)
    assert rate_err.status_code == 429
    assert timeout_err.attempts == 2
    assert resp_err.retryable is False

    amb = AmbiguousSectionError("Sec", ["A > Sec", "B > Sec"])
    assert amb.query == "Sec"
    assert amb.candidates == ["A > Sec", "B > Sec"]
    assert "ambiguous" in str(amb)

    not_found = SectionNotFoundError("Missing", "doc.md", ["Intro"])
    assert not_found.query == "Missing"
    assert not_found.doc_path == "doc.md"
    assert not_found.available == ["Intro"]
    assert "not found" in str(not_found)


# ---------------------------------------------------------------------------
# Settings: ProviderSettings env overrides, clamping, helpers & YAML
# ---------------------------------------------------------------------------


def test_settings_helpers_and_env_clamping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Low-level clamping & coercion helpers
    assert _clamp_int(None, 5, 1, 10) == 5
    assert _clamp_int("", 5, 1, 10) == 5
    assert _clamp_int("bad", 5, 1, 10) == 5
    assert _clamp_int("99", 5, 1, 10) == 10
    assert _clamp_int("-3", 5, 1, 10) == 1

    assert _clamp_float(None, 2.5, 0.5, 10.0) == 2.5
    assert _clamp_float("  ", 2.5, 0.5, 10.0) == 2.5
    assert _clamp_float("nan", 2.5, 0.5, 10.0) == 2.5
    assert _clamp_float("inf", 2.5, 0.5, 10.0) == 2.5
    assert _clamp_float("abc", 2.5, 0.5, 10.0) == 2.5
    assert _clamp_float("0.1", 2.5, 0.5, 10.0) == 0.5
    assert _clamp_float("25.0", 2.5, 0.5, 10.0) == 10.0

    assert _pos_int(None, 2048) == 2048
    assert _pos_int("", 2048) == 2048
    assert _pos_int("0", 2048) == 2048
    assert _pos_int("-4", 2048) == 2048
    assert _pos_int("nope", 2048) == 2048
    assert _pos_int("512", 2048) == 512

    assert _coerce_field(None, 10) == 10
    assert _coerce_field(1, False) is True
    assert _coerce_field("bad", 7) == 7
    assert _coerce_field("12", 7) == 12
    assert _coerce_field("bad", 1.5) == 1.5
    assert _coerce_field("2.5", 1.5) == 2.5
    assert _coerce_field(True, None, "int | None") is None
    assert _coerce_field("   ", None, "int | None") is None
    assert _coerce_field("abc", None, "int | None") is None
    assert _coerce_field("4", None, "int | None") == 4
    assert _coerce_field("  ", "fallback") == "fallback"
    assert _coerce_field("  ok ", "fallback") == "ok"
    assert _coerce_field("ignored", [1, 2]) == [1, 2]

    assert _resolve_embed_provider("standard", None) == "openai"
    assert _resolve_embed_provider("text", None) == "openai"
    assert _resolve_embed_provider(None, "text-embedding-3-large") == "openai"
    assert _resolve_embed_provider(None, "bge-m3") == "openai"
    assert _resolve_embed_provider(None, "doubao-embedding-vision") == "multimodal"

    # Isolate from host env
    for key in (
        "BASE_URL",
        "API_KEY",
        "LLM_MODEL",
        "EMBED_MODEL",
        "AIWIKI_BASE_URL",
        "AIWIKI_API_KEY",
        "AIWIKI_LLM_MODEL",
        "AIWIKI_EMBED_MODEL",
        "AIWIKI_EMBED_DIMS",
        "AIWIKI_ENV_FILE",
        "AIWIKI_LLM_PROVIDER",
        "AIWIKI_EMBED_PROVIDER",
        "AIWIKI_LLM_MAX_TOKENS",
        "AIWIKI_LLM_MAX_RETRIES",
        "AIWIKI_LLM_CONCURRENCY",
        "AIWIKI_EMBED_CONCURRENCY",
        "AIWIKI_EMBED_BATCH_SIZE",
        "EMBED_DIMS",
        "AIWIKI_LLM_TIMEOUT",
        "AIWIKI_EMBED_TIMEOUT",
        "AIWIKI_CONNECT_TIMEOUT",
        "AIWIKI_EMBED_MAX_RETRIES",
        "AIWIKI_RETRY_BASE_DELAY",
        "AIWIKI_RETRY_MAX_DELAY",
        "AIWIKI_HTTP_TIMEOUT",
        "AIWIKI_HTTP_MAX_RETRIES",
    ):
        monkeypatch.delenv(key, raising=False)

    # Env overrides within bounds
    monkeypatch.setenv("BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("API_KEY", "sk-env")
    monkeypatch.setenv("LLM_MODEL", "gpt-env")
    monkeypatch.setenv("EMBED_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "openai")
    monkeypatch.setenv("AIWIKI_LLM_TIMEOUT", "45.5")
    monkeypatch.setenv("AIWIKI_EMBED_TIMEOUT", "12.5")
    monkeypatch.setenv("AIWIKI_CONNECT_TIMEOUT", "3.5")
    monkeypatch.setenv("AIWIKI_EMBED_MAX_RETRIES", "5")
    monkeypatch.setenv("AIWIKI_RETRY_BASE_DELAY", "0.5")
    monkeypatch.setenv("AIWIKI_RETRY_MAX_DELAY", "15.0")
    monkeypatch.setenv("AIWIKI_HTTP_TIMEOUT", "20.0")
    monkeypatch.setenv("AIWIKI_HTTP_MAX_RETRIES", "6")

    loaded = Settings.load()
    ps = loaded.providers
    assert ps.base_url == "https://env.test/v1"
    assert ps.api_key == "sk-env"
    assert ps.llm_model == "gpt-env"
    assert ps.embed_model == "text-embedding-3-small"
    assert ps.embed_provider == "openai"
    assert ps.llm_timeout_sec == 45.5
    assert ps.embed_timeout_sec == 12.5
    assert ps.connect_timeout_sec == 3.5
    assert ps.embed_max_retries == 5
    assert ps.retry_base_delay_sec == 0.5
    assert ps.retry_max_delay_sec == 15.0
    assert ps.http_timeout_sec == 20.0
    assert ps.http_max_retries == 6

    # Out-of-bounds clamping (low & high)
    monkeypatch.setenv("AIWIKI_LLM_TIMEOUT", "0.1")
    monkeypatch.setenv("AIWIKI_EMBED_TIMEOUT", "9999.0")
    monkeypatch.setenv("AIWIKI_CONNECT_TIMEOUT", "0.05")
    monkeypatch.setenv("AIWIKI_EMBED_MAX_RETRIES", "99")
    monkeypatch.setenv("AIWIKI_RETRY_BASE_DELAY", "0.001")
    monkeypatch.setenv("AIWIKI_RETRY_MAX_DELAY", "999.0")
    monkeypatch.setenv("AIWIKI_HTTP_TIMEOUT", "0.2")
    monkeypatch.setenv("AIWIKI_HTTP_MAX_RETRIES", "-2")

    clamped = Settings.load().providers
    assert clamped.llm_timeout_sec == 1.0
    assert clamped.embed_timeout_sec == 300.0
    assert clamped.connect_timeout_sec == 0.5
    assert clamped.embed_max_retries == 10
    assert clamped.retry_base_delay_sec == 0.01
    assert clamped.retry_max_delay_sec == 120.0
    assert clamped.http_timeout_sec == 1.0
    assert clamped.http_max_retries == 0

    # Invalid float/int fallbacks fall back to YAML/defaults
    monkeypatch.setenv("AIWIKI_LLM_TIMEOUT", "not-a-number")
    monkeypatch.setenv("AIWIKI_EMBED_TIMEOUT", "nan")
    monkeypatch.setenv("AIWIKI_CONNECT_TIMEOUT", "inf")
    monkeypatch.setenv("AIWIKI_EMBED_MAX_RETRIES", "not-an-int")
    monkeypatch.setenv("AIWIKI_RETRY_BASE_DELAY", "bad")
    monkeypatch.setenv("AIWIKI_RETRY_MAX_DELAY", "")
    monkeypatch.setenv("AIWIKI_HTTP_TIMEOUT", "bad")
    monkeypatch.setenv("AIWIKI_HTTP_MAX_RETRIES", "bad")

    fallback_ps = Settings.load().providers
    assert fallback_ps.llm_timeout_sec == 60.0
    assert fallback_ps.embed_timeout_sec == 30.0
    assert fallback_ps.connect_timeout_sec == 10.0
    assert fallback_ps.embed_max_retries is None
    assert fallback_ps.retry_base_delay_sec == 0.25
    assert fallback_ps.retry_max_delay_sec == 8.0
    assert fallback_ps.http_timeout_sec == 30.0
    assert fallback_ps.http_max_retries == 3


def test_settings_yaml_embed_max_retries_and_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (
        "BASE_URL",
        "API_KEY",
        "LLM_MODEL",
        "EMBED_MODEL",
        "AIWIKI_LLM_PROVIDER",
        "AIWIKI_EMBED_PROVIDER",
        "AIWIKI_EMBED_MAX_RETRIES",
        "AIWIKI_LLM_TIMEOUT",
    ):
        monkeypatch.delenv(key, raising=False)

    vault = tmp_path / "vault"
    cfg_dir = vault / ".aiwiki"
    cfg_dir.mkdir(parents=True)
    cfg_path = cfg_dir / "config.yaml"

    # 1. Valid YAML with int embed_max_retries (clamped) & indexing/search overrides
    cfg_path.write_text(
        "providers:\n"
        "  base_url: https://yaml.local/v1\n"
        "  embed_provider: standard\n"
        "  embed_max_retries: 25\n"
        "  llm_timeout_sec: 90\n"
        "indexing:\n"
        "  default_workers: 4\n"
        "search:\n"
        "  default_threshold: 0.42\n",
        encoding="utf-8",
    )
    s1 = Settings.load(vault)
    assert s1.providers.base_url == "https://yaml.local/v1"
    assert s1.providers.embed_provider == "openai"
    assert s1.providers.embed_max_retries == 10  # clamped to [0, 10]
    assert s1.providers.llm_timeout_sec == 90.0
    assert s1.indexing.default_workers == 4
    assert s1.search.default_threshold == 0.42

    # 2. YAML embed_max_retries: null -> stays None
    cfg_path.write_text("providers:\n  embed_max_retries: null\n", encoding="utf-8")
    assert Settings.load(vault).providers.embed_max_retries is None

    # 3. YAML embed_max_retries: 2 -> int 2
    cfg_path.write_text("providers:\n  embed_max_retries: 2\n", encoding="utf-8")
    assert Settings.load(vault).providers.embed_max_retries == 2

    # 4. Non-dict YAML -> safely falls back to defaults
    cfg_path.write_text("- not\n- a\n- dict\n", encoding="utf-8")
    assert Settings.load(vault).providers.embed_max_retries is None

    # 5. Malformed YAML -> safely falls back to defaults
    cfg_path.write_text("providers: [unclosed\n", encoding="utf-8")
    assert Settings.load(vault).providers.llm_timeout_sec == 60.0

    # 6. OSError reading config.yaml -> safely falls back to defaults
    monkeypatch.setattr(Path, "read_text", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("denied")))
    assert Settings.load(vault).providers.llm_timeout_sec == 60.0


# ---------------------------------------------------------------------------
# aiwiki.providers.rpc
# ---------------------------------------------------------------------------


def test_rpc_build_httpx_timeout_clamping() -> None:
    t1 = rpc.build_httpx_timeout(60.0, 10.0)
    assert t1.read == 60.0
    assert t1.connect == 10.0

    # connect_sec > total_sec is clamped to total_sec
    t2 = rpc.build_httpx_timeout(4.0, 15.0)
    assert t2.read == 4.0
    assert t2.connect == 4.0

    # Values below 0.1 are clamped up to 0.1
    t3 = rpc.build_httpx_timeout(0.01, 0.0)
    assert t3.read == 0.1
    assert t3.connect == 0.1


def test_rpc_get_openai_client_params_fallback_and_clear() -> None:
    full_calls: list[dict[str, Any]] = []

    class FullClient:
        def __init__(self, *, base_url: Any, api_key: Any, timeout: Any, max_retries: int) -> None:
            full_calls.append(
                {
                    "base_url": base_url,
                    "api_key": api_key,
                    "timeout": timeout,
                    "max_retries": max_retries,
                }
            )
            self.closed = False

        def close(self) -> None:
            self.closed = True

    c1 = rpc.get_openai_client(
        "https://rpc.test/v1", "sk-1", timeout_sec=15.0, connect_timeout_sec=3.0, openai_cls=FullClient
    )
    c1_dup = rpc.get_openai_client(
        "https://rpc.test/v1", "sk-1", timeout_sec=15.0, connect_timeout_sec=3.0, openai_cls=FullClient
    )
    assert c1 is c1_dup
    assert len(full_calls) == 1
    assert full_calls[0]["max_retries"] == 0
    assert full_calls[0]["timeout"].read == 15.0
    assert full_calls[0]["timeout"].connect == 3.0

    # TypeError fallback to 2-arg client
    two_arg_calls: list[tuple[Any, Any]] = []

    def two_arg_cls(*, base_url: Any, api_key: Any) -> SimpleNamespace:
        two_arg_calls.append((base_url, api_key))
        return SimpleNamespace(base_url=base_url, api_key=api_key)

    c2 = rpc.get_openai_client(
        "https://two-arg.test/v1", "sk-2", timeout_sec=20.0, connect_timeout_sec=5.0, openai_cls=two_arg_cls
    )
    assert c2.base_url == "https://two-arg.test/v1"
    assert two_arg_calls == [("https://two-arg.test/v1", "sk-2")]

    rpc.clear_provider_caches()
    assert c1.closed is True


def test_rpc_shared_semaphore_and_dims_cache() -> None:
    s1 = rpc.get_shared_semaphore("llm", "https://ep1.test", 4)
    s2 = rpc.get_shared_semaphore("llm", "https://ep1.test", 4)
    assert s1 is s2

    # None and "" normalize to the same endpoint key
    s_none = rpc.get_shared_semaphore("llm", None, 2)
    s_empty = rpc.get_shared_semaphore("llm", "", 2)
    assert s_none is s_empty

    # Distinct scopes, endpoints, or concurrency get separate semaphores
    s_embed = rpc.get_shared_semaphore("embed", "https://ep1.test", 4)
    s_ep2 = rpc.get_shared_semaphore("llm", "https://ep2.test", 4)
    s_conc = rpc.get_shared_semaphore("llm", "https://ep1.test", 2)
    assert s_embed is not s1
    assert s_ep2 is not s1
    assert s_conc is not s1

    # Concurrency <= 0 clamps to 1
    s_clamped = rpc.get_shared_semaphore("llm", "https://clamp.test", 0)
    assert s_clamped.acquire(blocking=False) is True
    assert s_clamped.acquire(blocking=False) is False
    s_clamped.release()

    # Dims support tracking
    assert rpc.is_dims_supported("https://ep1.test", "m1") is True
    rpc.mark_dims_unsupported("https://ep1.test", "m1")
    assert rpc.is_dims_supported("https://ep1.test", "m1") is False
    assert rpc.is_dims_supported("https://ep1.test", "m2") is True
    assert rpc.is_dims_supported(None, "m1") is True

    rpc.mark_dims_unsupported(None, "m1")
    assert rpc.is_dims_supported("", "m1") is False

    rpc.clear_provider_caches()
    assert rpc.is_dims_supported("https://ep1.test", "m1") is True
    assert rpc.get_shared_semaphore("llm", "https://ep1.test", 4) is not s1


def test_rpc_timeout_status_code_and_retryability() -> None:
    # is_timeout_exception
    assert rpc.is_timeout_exception(_timeout_err()) is True
    assert rpc.is_timeout_exception(httpx.ReadTimeout("read timeout", request=_DUMMY_REQ)) is True
    assert rpc.is_timeout_exception(TimeoutError("py timeout")) is True
    assert rpc.is_timeout_exception(_conn_err()) is False

    # extract_status_code
    assert rpc.extract_status_code(SimpleNamespace(status_code=429)) == 429  # type: ignore[arg-type]
    assert rpc.extract_status_code(SimpleNamespace(status_code=True)) is None  # type: ignore[arg-type]
    assert rpc.extract_status_code(SimpleNamespace(status_code="429")) is None  # type: ignore[arg-type]
    assert rpc.extract_status_code(SimpleNamespace(code=503)) == 503  # type: ignore[arg-type]
    assert rpc.extract_status_code(SimpleNamespace(code=False, response=SimpleNamespace(status_code=502))) == 502  # type: ignore[arg-type]
    assert rpc.extract_status_code(SimpleNamespace(response=SimpleNamespace(status_code=True))) is None  # type: ignore[arg-type]
    assert rpc.extract_status_code(SimpleNamespace(response=None)) is None  # type: ignore[arg-type]

    # is_retryable_exception
    for code in (408, 409, 425, 429, 500, 502, 503, 504, 529, 599):
        assert rpc.is_retryable_exception(_status_err(code)) is True
        http_err = httpx.HTTPStatusError(
            "http err", request=_DUMMY_REQ, response=httpx.Response(code, request=_DUMMY_REQ)
        )
        assert rpc.is_retryable_exception(http_err) is True

    for non_retry_code in (400, 401, 403, 404, 422):
        http_err = httpx.HTTPStatusError(
            "client err", request=_DUMMY_REQ, response=httpx.Response(non_retry_code, request=_DUMMY_REQ)
        )
        assert rpc.is_retryable_exception(http_err) is False

    assert rpc.is_retryable_exception(httpx.ConnectError("transport", request=_DUMMY_REQ)) is True
    assert rpc.is_retryable_exception(ConnectionError("os conn err")) is True
    assert rpc.is_retryable_exception(ProviderError("retry me", retryable=True)) is True
    assert rpc.is_retryable_exception(ProviderError("fatal", retryable=False)) is False
    assert rpc.is_retryable_exception(ValueError("local")) is False


def test_rpc_parse_retry_after() -> None:
    # Numeric headers via response and via exc.headers
    exc_num = SimpleNamespace(response=SimpleNamespace(headers={"Retry-After": "2.5"}))
    assert rpc.parse_retry_after(exc_num, max_delay=10.0) == 2.5  # type: ignore[arg-type]

    exc_neg = SimpleNamespace(headers={"retry-after": "-4"})
    assert rpc.parse_retry_after(exc_neg, max_delay=10.0) == 0.0  # type: ignore[arg-type]

    exc_clamp = SimpleNamespace(headers={"Retry-After": "99"})
    assert rpc.parse_retry_after(exc_clamp, max_delay=8.0) == 8.0  # type: ignore[arg-type]

    for bad_val in ("nan", "inf", "-inf", "", "not-a-date"):
        exc_bad = SimpleNamespace(headers={"Retry-After": bad_val})
        assert rpc.parse_retry_after(exc_bad) is None  # type: ignore[arg-type]

    # Non-dict / missing headers
    assert rpc.parse_retry_after(SimpleNamespace(headers=object())) is None  # type: ignore[arg-type]
    assert rpc.parse_retry_after(SimpleNamespace(response=SimpleNamespace(headers={}))) is None  # type: ignore[arg-type]

    # HTTP-date: future tz-aware, future naive (treated as UTC), and past
    future_dt = datetime.now(timezone.utc) + timedelta(seconds=5)
    exc_future = SimpleNamespace(headers={"Retry-After": format_datetime(future_dt, usegmt=True)})
    parsed_future = rpc.parse_retry_after(exc_future, max_delay=30.0)  # type: ignore[arg-type]
    assert parsed_future is not None and 0.0 < parsed_future <= 6.0

    naive_future = (datetime.now(timezone.utc) + timedelta(seconds=20)).strftime("%a, %d %b %Y %H:%M:%S")
    exc_naive = SimpleNamespace(headers={"Retry-After": naive_future})
    parsed_naive = rpc.parse_retry_after(exc_naive, max_delay=10.0)  # type: ignore[arg-type]
    assert parsed_naive == 10.0

    exc_past = SimpleNamespace(headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"})
    assert rpc.parse_retry_after(exc_past, max_delay=10.0) == 0.0  # type: ignore[arg-type]


def test_rpc_compute_backoff_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify jitter bounds & exponential growth with deterministic uniform endpoints
    monkeypatch.setattr(rpc.random, "uniform", lambda lo, _hi: lo)
    assert rpc.compute_backoff_delay(0, base_delay=1.0, max_delay=10.0, jitter_ratio=0.25) == 0.75
    assert rpc.compute_backoff_delay(2, base_delay=1.0, max_delay=10.0, jitter_ratio=0.25) == 3.0

    monkeypatch.setattr(rpc.random, "uniform", lambda _lo, hi: hi)
    assert rpc.compute_backoff_delay(0, base_delay=1.0, max_delay=10.0, jitter_ratio=0.25) == 1.25
    # Capped at max_delay
    assert rpc.compute_backoff_delay(5, base_delay=1.0, max_delay=10.0, jitter_ratio=0.25) == 10.0

    # retry_after acts as floor (clamped to max_delay)
    assert (
        rpc.compute_backoff_delay(
            0, base_delay=0.25, max_delay=8.0, retry_after=5.0, jitter_ratio=0.25
        )
        == 5.0
    )
    assert (
        rpc.compute_backoff_delay(
            0, base_delay=0.25, max_delay=8.0, retry_after=50.0, jitter_ratio=0.25
        )
        == 8.0
    )


def test_rpc_call_with_retry_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    # 1. Exhausted 429 -> ProviderRateLimitError
    with pytest.raises(ProviderRateLimitError) as exc429:
        rpc.call_with_retry(
            lambda: (_ for _ in ()).throw(_status_err(429)),
            max_retries=2,
            base_delay=0.1,
            max_delay=1.0,
            operation="LLM",
            sleep_fn=sleeps.append,
        )
    assert exc429.value.status_code == 429
    assert exc429.value.attempts == 3
    assert exc429.value.retryable is True
    assert exc429.value.operation == "LLM"
    assert len(sleeps) == 2

    # 2. Exhausted timeout -> ProviderTimeoutError
    with pytest.raises(ProviderTimeoutError) as exc_to:
        rpc.call_with_retry(
            lambda: (_ for _ in ()).throw(httpx.ReadTimeout("timeout", request=_DUMMY_REQ)),
            max_retries=1,
            operation="Embedding",
            sleep_fn=sleeps.append,
        )
    assert exc_to.value.attempts == 2
    assert exc_to.value.retryable is True
    assert exc_to.value.operation == "Embedding"

    # 3. Exhausted 503 -> ProviderError (not timeout / rate-limit) with retryable=True
    with pytest.raises(ProviderError) as exc503:
        rpc.call_with_retry(
            lambda: (_ for _ in ()).throw(_status_err(503)),
            max_retries=1,
            operation="LLM",
            sleep_fn=sleeps.append,
        )
    assert type(exc503.value) is ProviderError
    assert exc503.value.status_code == 503
    assert exc503.value.attempts == 2
    assert exc503.value.retryable is True

    # 4. Non-retryable 400 / json.JSONDecodeError -> ProviderError(retryable=False)
    with pytest.raises(ProviderError) as exc400:
        rpc.call_with_retry(
            lambda: (_ for _ in ()).throw(_status_err(400)),
            max_retries=3,
            operation="LLM",
            sleep_fn=sleeps.append,
        )
    assert exc400.value.status_code == 400
    assert exc400.value.attempts == 1
    assert exc400.value.retryable is False

    with pytest.raises(ProviderError) as exc_json:
        rpc.call_with_retry(
            lambda: (_ for _ in ()).throw(json.JSONDecodeError("bad", "x", 0)),
            max_retries=2,
            operation="LLM",
            sleep_fn=sleeps.append,
        )
    assert exc_json.value.retryable is False
    assert exc_json.value.attempts == 1

    # 5. Pre-built non-retryable ProviderError is re-raised untouched
    prebuilt = ProviderError("prebuilt fatal", operation="LLM", status_code=422, attempts=1, retryable=False)
    with pytest.raises(ProviderError) as exc_pre:
        rpc.call_with_retry(
            lambda: (_ for _ in ()).throw(prebuilt),
            max_retries=3,
            sleep_fn=sleeps.append,
        )
    assert exc_pre.value is prebuilt

    # 6. Retryable ProviderError is retried and succeeds
    pe_attempts = 0

    def flaky_pe() -> str:
        nonlocal pe_attempts
        pe_attempts += 1
        if pe_attempts == 1:
            raise ProviderError("transient", retryable=True)
        return "recovered"

    assert rpc.call_with_retry(flaky_pe, max_retries=2) == "recovered"
    assert pe_attempts == 2

    # 7. Total timeout deadline budget expiry -> ProviderTimeoutError
    ticks = iter([100.0, 100.5, 106.0])
    monkeypatch.setattr(rpc.time, "monotonic", lambda: next(ticks))
    budget_calls = 0

    def fail_503_budget() -> str:
        nonlocal budget_calls
        budget_calls += 1
        raise _status_err(503)

    with pytest.raises(ProviderTimeoutError) as exc_budget:
        rpc.call_with_retry(
            fail_503_budget,
            max_retries=5,
            base_delay=1.0,
            max_delay=2.0,
            total_timeout_sec=5.0,
            operation="LLM",
            sleep_fn=sleeps.append,
        )
    assert budget_calls == 2
    assert exc_budget.value.attempts == 2
    assert exc_budget.value.retryable is True

    # 8. Delay > remaining budget triggers ProviderTimeoutError without sleeping
    ticks2 = iter([200.0, 204.9])
    monkeypatch.setattr(rpc.time, "monotonic", lambda: next(ticks2))
    monkeypatch.setattr(rpc.random, "uniform", lambda _lo, _hi: 1.0)
    with pytest.raises(ProviderTimeoutError):
        rpc.call_with_retry(
            lambda: (_ for _ in ()).throw(_status_err(503)),
            max_retries=5,
            base_delay=2.0,
            max_delay=4.0,
            total_timeout_sec=5.0,
            operation="Embedding",
            sleep_fn=lambda _d: pytest.fail("sleep_fn must not be called when delay > remaining"),
        )


# ---------------------------------------------------------------------------
# Additional LLM resilience & semaphore tests
# ---------------------------------------------------------------------------


def test_llm_missing_model_bad_choices_non_retryable_and_shared_semaphore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # non_retryable_api_error branches
    assert non_retryable_api_error(ProviderError("x", retryable=True)) is None
    assert non_retryable_api_error(ProviderError("x", retryable=False)) is None
    cause_400 = _status_err(400)
    wrapped = ProviderError("wrapped", retryable=False)
    wrapped.__cause__ = cause_400
    assert non_retryable_api_error(wrapped) is cause_400

    # Empty llm_model fails fast before creating client
    monkeypatch.setattr(
        "aiwiki.providers.llm.OpenAI",
        lambda **_kw: pytest.fail("OpenAI client should not be instantiated when llm_model is empty"),
    )
    empty_prov = OpenAILLMProvider(ProviderSettings(llm_model="   "))
    with pytest.raises(ProviderError, match="LLM_MODEL"):
        empty_prov.chat_json("sys", "usr")
    with pytest.raises(ProviderError, match="LLM_MODEL"):
        empty_prov.chat_text("sys", "usr")

    # Empty choices / missing message -> ProviderResponseError
    bad_responses: list[Any] = [
        SimpleNamespace(choices=[]),
        SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=None)]),
        SimpleNamespace(choices=None),
    ]
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_kw: bad_responses.pop(0))
        )
    )
    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: fake_client)

    prov = OpenAILLMProvider(ProviderSettings(llm_model="mock-gpt", llm_max_retries=0))
    with pytest.raises(ProviderResponseError, match="choices"):
        prov.chat_json("sys", "usr")
    with pytest.raises(ProviderResponseError, match="message"):
        prov.chat_json("sys", "usr")
    with pytest.raises(ProviderResponseError, match="choices"):
        prov.chat_text("sys", "usr")

    # Shared semaphore enforcement across separate OpenAILLMProvider instances
    in_flight = 0
    max_observed = 0
    lock = threading.Lock()
    entered_first = threading.Event()
    release_first = threading.Event()

    class BlockingCompletions:
        def create(self, **_kwargs: Any) -> Any:
            nonlocal in_flight, max_observed
            with lock:
                in_flight += 1
                max_observed = max(max_observed, in_flight)
            entered_first.set()
            release_first.wait(timeout=2.0)
            with lock:
                in_flight -= 1
            return _make_completion('{"ok": true}')

    monkeypatch.setattr(
        "aiwiki.providers.llm.OpenAI",
        lambda **_kw: SimpleNamespace(chat=SimpleNamespace(completions=BlockingCompletions())),
    )

    p_a = OpenAILLMProvider(
        ProviderSettings(base_url="https://shared-sem.local/v1", llm_model="m", llm_concurrency=1)
    )
    p_b = OpenAILLMProvider(
        ProviderSettings(base_url="https://shared-sem.local/v1", llm_model="m", llm_concurrency=1)
    )
    assert p_a._semaphore is p_b._semaphore

    results: list[dict[str, Any]] = []
    t1 = threading.Thread(target=lambda: results.append(p_a.chat_json("s", "u1")))
    t2 = threading.Thread(target=lambda: results.append(p_b.chat_json("s", "u2")))
    t1.start()
    assert entered_first.wait(timeout=2.0)
    t2.start()
    release_first.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert len(results) == 2
    assert max_observed == 1


# ---------------------------------------------------------------------------
# Additional Embedding resilience & shared dims cache tests
# ---------------------------------------------------------------------------


def test_embeddings_missing_model_validation_retry_override_and_shared_dims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Empty embed_model fails fast in both providers
    monkeypatch.setattr(
        "aiwiki.providers.llm.OpenAI",
        lambda **_kw: pytest.fail("OpenAI client should not be instantiated when embed_model is empty"),
    )
    mm_empty = MultimodalEmbeddingProvider(ProviderSettings(embed_model=""))
    with pytest.raises(ProviderError, match="EMBED_MODEL"):
        mm_empty.embed("hello")
    with pytest.raises(ProviderError, match="EMBED_MODEL"):
        mm_empty.embed_batch(["hello"])

    oa_empty = OpenAIEmbeddingProvider(ProviderSettings(embed_model="  "))
    with pytest.raises(ProviderError, match="EMBED_MODEL"):
        oa_empty.embed("hello")
    with pytest.raises(ProviderError, match="EMBED_MODEL"):
        oa_empty.embed_batch(["hello"])

    # 2. Multimodal vector validation & embed_max_retries override vs llm_max_retries fallback
    mm_attempts = 0
    mm_vectors: list[Any] = [
        _status_err(503),
        _status_err(503),
        {"data": {"embedding": []}},
        {"data": {"embedding": [1.0, float("nan")]}},
        {"data": {"embedding": [1.0, float("inf")]}},
        {"data": {"embedding": [True, 1.0]}},
        {"data": {"embedding": "not-a-list"}},
    ]

    class FakeMMClient:
        def post(self, _path: str, *, cast_to: Any, body: dict[str, Any]) -> Any:
            nonlocal mm_attempts
            mm_attempts += 1
            nxt = mm_vectors.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: FakeMMClient())

    # embed_max_retries=0 overrides llm_max_retries=3 (only 1 attempt)
    mm_override = MultimodalEmbeddingProvider(
        ProviderSettings(embed_model="doubao-embedding-vision", llm_max_retries=3, embed_max_retries=0)
    )
    with pytest.raises(ProviderError):
        mm_override.embed("hi")
    assert mm_attempts == 1

    # embed_max_retries=None falls back to llm_max_retries=0
    mm_fallback = MultimodalEmbeddingProvider(
        ProviderSettings(embed_model="doubao-embedding-vision", llm_max_retries=0, embed_max_retries=None)
    )
    with pytest.raises(ProviderError):
        mm_fallback.embed("hi")
    assert mm_attempts == 2

    for _ in range(5):
        with pytest.raises(ProviderResponseError):
            mm_fallback.embed("bad-vec")

    # 3. OpenAIEmbeddingProvider: response mismatch, missing .data, non-finite vec,
    #    retryable 500 without dims fallback, and shared rpc.mark_dims_unsupported across instances
    oa_calls: list[dict[str, Any]] = []
    oa_actions: list[Any] = []

    class FakeOAEmbeddings:
        def create(self, **kwargs: Any) -> Any:
            oa_calls.append(kwargs)
            nxt = oa_actions.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

    monkeypatch.setattr(
        "aiwiki.providers.llm.OpenAI",
        lambda **_kw: SimpleNamespace(embeddings=FakeOAEmbeddings()),
    )

    # embed_max_retries=1 overrides llm_max_retries=0
    oa_p1 = OpenAIEmbeddingProvider(
        ProviderSettings(
            base_url="https://dims-shared.test/v1",
            embed_model="text-embedding-3-small",
            embed_dims=4,
            llm_max_retries=0,
            embed_max_retries=1,
        )
    )

    # Response count mismatch -> ProviderResponseError
    oa_actions.append(SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0, 2.0])]))
    with pytest.raises(ProviderResponseError, match="count"):
        oa_p1.embed_batch(["a", "b"])

    # Missing .data -> ProviderResponseError
    oa_actions.append(SimpleNamespace(data=None))
    with pytest.raises(ProviderResponseError, match="NoneType"):
        oa_p1.embed("a")

    # Non-finite vector -> ProviderResponseError
    oa_actions.append(SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.1, float("nan")])]))
    with pytest.raises(ProviderResponseError):
        oa_p1.embed("a")

    # Retryable 500 exhausted with include_dims=True does NOT strip dimensions (re-raises)
    oa_calls.clear()
    oa_actions.extend([_status_err(500), _status_err(500)])
    with pytest.raises(ProviderError):
        oa_p1.embed("a")
    assert len(oa_calls) == 2

    # First instance hits 400 dimension error -> marks (base_url, model) unsupported in rpc
    oa_calls.clear()
    oa_actions.extend([
        _status_err(400, "Unknown parameter: dimensions"),
        SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0, 2.0])]),
    ])
    assert oa_p1.embed("hello") == [1.0, 2.0]
    assert "dimensions" in oa_calls[0]
    assert "dimensions" not in oa_calls[1]

    # A brand-new OpenAIEmbeddingProvider instance for the same (base_url, model)
    # shares rpc._DIMS_UNSUPPORTED and omits dimensions from its first call!
    oa_calls.clear()
    oa_p2 = OpenAIEmbeddingProvider(
        ProviderSettings(
            base_url="https://dims-shared.test/v1",
            embed_model="text-embedding-3-small",
            embed_dims=4,
        )
    )
    oa_actions.append(SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[3.0, 4.0])]))
    assert oa_p2.embed("world") == [3.0, 4.0]
    assert len(oa_calls) == 1
    assert "dimensions" not in oa_calls[0]

