"""Offline unit tests for aiwiki.config, aiwiki.embeddings, and aiwiki.llm."""

import asyncio
import math
from types import SimpleNamespace

import httpx
import pytest
from openai import APIError

from aiwiki import config, embeddings, llm


# ---------------------------------------------------------------------------
# aiwiki.embeddings
# ---------------------------------------------------------------------------


def test_hash_embed_deterministic_and_unit_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "hash")
    monkeypatch.setenv("EMBED_DIMS", "64")

    v1 = embeddings.embed_text("FlashAttention reduces HBM memory IO 内存优化")
    v2 = embeddings.embed_text("FlashAttention reduces HBM memory IO 内存优化")
    assert v1 == v2
    assert len(v1) == 64
    norm = math.sqrt(sum(x * x for x in v1))
    assert math.isclose(norm, 1.0, rel_tol=1e-6)


def test_hash_embed_overlap_similarity_and_empty_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "hash")
    monkeypatch.setenv("EMBED_DIMS", "128")

    a, b, c = embeddings.embed_texts(
        [
            "transformer attention mechanism",
            "transformer attention layer",
            "cooking pasta recipe",
        ]
    )
    sim_ab = sum(x * y for x, y in zip(a, b))
    sim_ac = sum(x * y for x, y in zip(a, c))
    assert sim_ab > sim_ac

    # Empty / punctuation-only input still produces a valid unit vector
    empty_vec = embeddings.embed_text("   ...   ")
    assert len(empty_vec) == 128
    assert math.isclose(sum(x * x for x in empty_vec), 1.0, rel_tol=1e-6)


def test_hash_embed_zero_norm_cancellation_and_invalid_dims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "hash")
    monkeypatch.setenv("EMBED_DIMS", "not-an-int")
    vec = embeddings.embed_text("fallback dims test")
    assert len(vec) == int(embeddings.embed_dims)

    # Force zero-norm cancellation by using dims=1 with two opposing tokens
    # (just test _hash_embed directly with a patched blake2b digest)
    orig_blake2b = embeddings.hashlib.blake2b

    class _AlternatingHash:
        count = 0

        def __init__(self, data: bytes, digest_size: int = 8) -> None:
            _AlternatingHash.count += 1
            self._sign_byte = _AlternatingHash.count % 2

        def digest(self) -> bytes:
            return bytes([0, 0, 0, 0, self._sign_byte, 0, 0, 0])

    monkeypatch.setattr(embeddings.hashlib, "blake2b", _AlternatingHash)
    cancelled = embeddings._hash_embed("alpha beta", 4)
    monkeypatch.setattr(embeddings.hashlib, "blake2b", orig_blake2b)
    assert math.isclose(sum(x * x for x in cancelled), 1.0, rel_tol=1e-6)


    # dims <= 0 raises ValueError
    with pytest.raises(ValueError, match="dims must be positive"):
        embeddings._hash_embed("hello", 0)


def test_online_embed_path_with_mock_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIWIKI_EMBED_PROVIDER", raising=False)
    monkeypatch.setenv("EMBED_DIMS", "8")

    calls: list[dict] = []
    closed = {"count": 0}

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed["count"] += 1

        def post(self, path: str, cast_to=None, body=None):
            calls.append({"path": path, "body": body})
            return {"data": {"embedding": [0.1] * 8}}

    # Exercise real _client() constructor without network before monkeypatching
    with embeddings._client() as real_client:
        assert real_client is not None

    monkeypatch.setattr(embeddings, "_client", lambda: FakeClient())
    res = embeddings.embed_texts(["hello"])
    assert res == [[0.1] * 8]
    assert closed["count"] == 1
    assert calls[0]["path"] == "/embeddings/multimodal"
    assert calls[0]["body"]["dimensions"] == 8

    # Batch embed_texts reuses a single client and preserves order concurrently
    client_created = {"count": 0}

    class BatchFakeClient:
        def __init__(self):
            client_created["count"] += 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def post(self, path: str, cast_to=None, body=None):
            txt = body["input"][0]["text"]
            return {"data": {"embedding": [float(len(txt))] * 8}}

    monkeypatch.setattr(embeddings, "_client", lambda: BatchFakeClient())
    monkeypatch.setenv("AIWIKI_EMBED_CONCURRENCY", "4")
    batch_res = embeddings.embed_texts(["a", "bb", "ccc", "dddd", "eeeee"])
    assert batch_res == [[1.0] * 8, [2.0] * 8, [3.0] * 8, [4.0] * 8, [5.0] * 8]
    assert client_created["count"] == 1


def test_openai_native_batch_embed_path_and_dims_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "openai")
    monkeypatch.setenv("EMBED_MODEL", "doubao-embedding-text-240715")
    monkeypatch.setenv("EMBED_DIMS", "4")
    monkeypatch.setenv("AIWIKI_EMBED_BATCH_SIZE", "2")

    create_calls: list[dict] = []

    class FakeEmbeddingsAPI:
        def __init__(self, reject_dims: bool = False) -> None:
            self.reject_dims = reject_dims

        def create(self, **kwargs):
            create_calls.append(dict(kwargs))
            if self.reject_dims and "dimensions" in kwargs:
                req = httpx.Request("POST", "https://example.invalid/embeddings")
                raise APIError("dimensions parameter is not supported", request=req, body=None)
            inp = kwargs["input"]
            # Return reversed order to verify index-based re-ordering
            data = [
                SimpleNamespace(index=i, embedding=[float(len(t))] * 4)
                for i, t in reversed(list(enumerate(inp)))
            ]
            return SimpleNamespace(data=data)

    def _make_client(reject_dims: bool = False):
        class FakeOpenAIClient:
            embeddings = FakeEmbeddingsAPI(reject_dims=reject_dims)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        return FakeOpenAIClient()

    monkeypatch.setattr(embeddings, "_client", lambda: _make_client(reject_dims=False))
    vecs = embeddings.embed_texts(["x", "yy", "zzz"])
    assert vecs == [[1.0] * 4, [2.0] * 4, [3.0] * 4]
    # 3 items with batch_size=2 -> 2 HTTP batch requests instead of 3 individual requests
    assert len(create_calls) == 2
    assert create_calls[0]["input"] == ["x", "yy"]
    assert create_calls[1]["input"] == ["zzz"]
    assert create_calls[0]["dimensions"] == 4

    # Auto-detect standard text embedding model prefix + dimensions fallback
    create_calls.clear()
    monkeypatch.delenv("AIWIKI_EMBED_PROVIDER", raising=False)
    monkeypatch.setenv("EMBED_MODEL", "text-embedding-3-small")
    monkeypatch.setattr(embeddings, "_client", lambda: _make_client(reject_dims=True))
    single = embeddings.embed_text("abcd")
    assert single == [4.0] * 4
    assert len(create_calls) == 2
    assert "dimensions" in create_calls[0]
    assert "dimensions" not in create_calls[1]


# ---------------------------------------------------------------------------
# aiwiki.llm
# ---------------------------------------------------------------------------


def test_echo_llm_chat_json_schemas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "echo")

    contra = llm.chat_json("Check contradiction between two pages", "doc a vs doc b")
    assert contra["contradiction"] is False
    assert "severity" in contra

    verdict = llm.chat_json("Return approve and confidence with evidence", "outline")
    assert verdict["approve"] is True
    assert 0.0 <= verdict["confidence"] <= 1.0
    assert len(verdict["evidence"]) == 3

    outline = llm.chat_json("Generate pages with slug and section", "topic: llm")
    assert outline["pages"][0]["slug"] == "index"

    generic = llm.chat_json("Generic system prompt", "hello world")
    assert generic["echo"] is True


def test_echo_llm_chat_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "echo")

    out = asyncio.run(llm.chat_text("system", "# My Topic\nDetails here."))
    assert out.startswith("# My Topic")
    assert "## Overview" in out


def test_extract_json_variants() -> None:
    assert llm._extract_json('{"a": 1}') == {"a": 1}
    assert llm._extract_json('prefix ```json\n{"k": "v"}\n``` suffix') == {"k": "v"}
    with pytest.raises(ValueError, match="未找到 JSON"):
        llm._extract_json("no braces here")


def test_online_chat_json_and_api_error_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIWIKI_LLM_PROVIDER", raising=False)

    # 1. Normal response_format path
    class FakeCompletions:
        def __init__(self, fail_first: bool = False, content: str | None = '{"ok": true}') -> None:
            self.fail_first = fail_first
            self.content = content
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.fail_first and self.calls == 1:
                req = httpx.Request("POST", "https://example.invalid")
                raise APIError("unsupported response_format", request=req, body=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
            )

    def _wrap_sync(comp):
        class FakeSyncClient:
            chat = SimpleNamespace(completions=comp)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        return FakeSyncClient()

    comp_ok = FakeCompletions(fail_first=False)
    monkeypatch.setattr(llm, "sync_client", lambda: _wrap_sync(comp_ok))
    assert llm.chat_json("sys", "usr") == {"ok": True}
    assert comp_ok.calls == 1

    # 2. Fallback path when APIError is raised on response_format
    comp_fb = FakeCompletions(fail_first=True)
    monkeypatch.setattr(llm, "sync_client", lambda: _wrap_sync(comp_fb))
    assert llm.chat_json("sys", "usr") == {"ok": True}
    assert comp_fb.calls == 2

    # 3. None content raises ValueError (not TypeError)
    comp_none = FakeCompletions(fail_first=False, content=None)
    monkeypatch.setattr(llm, "sync_client", lambda: _wrap_sync(comp_none))
    with pytest.raises(ValueError, match="未找到 JSON"):
        llm.chat_json("sys", "usr")


def test_online_chat_text_success_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIWIKI_LLM_PROVIDER", raising=False)

    def _make_async_client(content: str | None, finish_reason: str = "stop"):
        class FakeAsyncCompletions:
            async def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            finish_reason=finish_reason,
                            message=SimpleNamespace(content=content),
                        )
                    ]
                )

        class FakeAsyncClient:
            chat = SimpleNamespace(completions=FakeAsyncCompletions())

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

        return FakeAsyncClient()

    monkeypatch.setattr(llm, "async_client", lambda: _make_async_client("# Hello\nBody"))
    assert asyncio.run(llm.chat_text("s", "u", max_tokens=256)) == "# Hello\nBody"

    monkeypatch.setattr(llm, "async_client", lambda: _make_async_client("cut", "length"))
    with pytest.raises(ValueError, match="长度上限"):
        asyncio.run(llm.chat_text("s", "u"))

    monkeypatch.setattr(llm, "async_client", lambda: _make_async_client("   ", "stop"))
    with pytest.raises(ValueError, match="未返回正文"):
        asyncio.run(llm.chat_text("s", "u"))


def test_client_constructors_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Constructing OpenAI/AsyncOpenAI clients does not perform network IO
    with llm.sync_client() as c:
        assert c is not None

    async def _check_async():
        async with llm.async_client() as ac:
            assert ac is not None

    asyncio.run(_check_async())

    # Verify aiwiki.config helpers
    monkeypatch.setenv("AIWIKI_TEST_INT", "not-an-int")
    assert config._parse_int_env("AIWIKI_TEST_INT", default=512) == 512
    monkeypatch.setenv("AIWIKI_TEST_INT", "1024")
    assert config._parse_int_env("AIWIKI_TEST_INT", default=512) == 1024
