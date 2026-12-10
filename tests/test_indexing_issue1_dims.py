"""TDD tests for Issue 1: OpenAI embedding actual dimensions tracking."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
from openai import APIStatusError
import pytest

from aiwiki.providers import (
    OpenAIEmbeddingProvider,
    clear_provider_caches,
    get_embedding_signature,
    rpc,
)
from aiwiki.settings import ProviderSettings

_DUMMY_REQ = httpx.Request("POST", "https://mock.local/v1/embeddings")


def _status_err(status_code: int, message: str) -> APIStatusError:
    resp = httpx.Response(status_code, request=_DUMMY_REQ)
    return APIStatusError(message, response=resp, body=None)


@pytest.fixture(autouse=True)
def _reset_caches(monkeypatch: pytest.MonkeyPatch) -> Any:
    clear_provider_caches()
    monkeypatch.setattr("time.sleep", lambda _s: None)
    yield
    clear_provider_caches()


def test_openai_embedding_dims_rejected_records_actual_dims_and_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class FakeEmbeddings:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            if "dimensions" in kwargs:
                raise _status_err(400, "Unknown parameter: dimensions")
            items = [
                SimpleNamespace(index=i, embedding=[float(i)] * 8)
                for i, _txt in enumerate(kwargs["input"])
            ]
            return SimpleNamespace(data=items)

    fake_client = SimpleNamespace(embeddings=FakeEmbeddings())
    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: fake_client)

    ps = ProviderSettings(
        embed_provider="openai",
        embed_model="bge-m3",
        embed_dims=32,
        base_url="https://mock.local/v1/",
        llm_max_retries=0,
    )
    prov = OpenAIEmbeddingProvider(ps)
    vecs = prov.embed_batch(["hello", "world"])

    assert len(vecs) == 2
    assert all(len(v) == 8 for v in vecs)
    assert "dimensions" in calls[0]
    assert "dimensions" not in calls[1]

    assert rpc.is_dims_supported(ps.base_url, "bge-m3") is False
    assert rpc.get_actual_dims(ps.base_url, "bge-m3") == 8
    assert rpc.get_actual_dims("https://mock.local/v1", "bge-m3") == 8
    assert prov.dims == 8
    assert get_embedding_signature(ps) == ("openai", "bge-m3", 8)

    # Fresh provider skips dimensions immediately and still observes actual dims=8.
    calls.clear()
    prov2 = OpenAIEmbeddingProvider(ps)
    vecs2 = prov2.embed_batch(["next"])
    assert len(vecs2) == 1 and len(vecs2[0]) == 8
    assert len(calls) == 1
    assert "dimensions" not in calls[0]
    assert prov2.dims == 8

    clear_provider_caches()
    assert rpc.get_actual_dims(ps.base_url, "bge-m3") is None
    assert rpc.is_dims_supported(ps.base_url, "bge-m3") is True
    assert get_embedding_signature(ps) == ("openai", "bge-m3", 32)


def test_openai_embedding_zero_embed_dims_records_actual_dims_and_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class FakeEmbeddings:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            items = [
                SimpleNamespace(index=i, embedding=[1.0] * 8)
                for i, _txt in enumerate(kwargs["input"])
            ]
            return SimpleNamespace(data=items)

    fake_client = SimpleNamespace(embeddings=FakeEmbeddings())
    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: fake_client)

    ps = ProviderSettings(
        embed_provider="openai",
        embed_model="bge-m3",
        embed_dims=0,
        embed_batch_size=1,
        base_url="https://mock.local/v1",
        llm_max_retries=0,
    )
    prov = OpenAIEmbeddingProvider(ps)
    vecs = prov.embed_batch(["first", "second"])

    assert len(vecs) == 2
    assert all(len(v) == 8 for v in vecs)
    assert len(calls) == 2
    assert all("dimensions" not in c for c in calls)

    assert rpc.get_actual_dims(ps.base_url, "bge-m3") == 8
    assert prov.dims == 8
    assert get_embedding_signature(ps) == ("openai", "bge-m3", 8)


def test_openai_embedding_supported_dims_preserves_configured_dims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class FakeEmbeddings:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            items = [
                SimpleNamespace(index=i, embedding=[float(i), float(len(txt))])
                for i, txt in enumerate(kwargs["input"])
            ]
            return SimpleNamespace(data=items)

    fake_client = SimpleNamespace(embeddings=FakeEmbeddings())
    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: fake_client)

    ps = ProviderSettings(
        embed_provider="openai",
        embed_model="text-embedding-3-small",
        embed_dims=4,
        base_url="https://mock.local/v1",
        llm_max_retries=0,
    )
    prov = OpenAIEmbeddingProvider(ps)
    vec = prov.embed("abc")

    assert vec == [0.0, 3.0]
    assert calls[0]["dimensions"] == 4
    assert prov.dims == 4
    assert rpc.get_actual_dims(ps.base_url, "text-embedding-3-small") is None
    assert get_embedding_signature(ps) == ("openai", "text-embedding-3-small", 4)


def test_rpc_record_actual_dims_ignores_non_positive() -> None:
    rpc.record_actual_dims("https://mock.local/v1", "m", 0)
    assert rpc.get_actual_dims("https://mock.local/v1", "m") is None
    rpc.record_actual_dims("https://mock.local/v1", "m", -3)
    assert rpc.get_actual_dims("https://mock.local/v1", "m") is None
