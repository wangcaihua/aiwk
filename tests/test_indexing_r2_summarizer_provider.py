"""Round-2 TDD tests for MultimodalEmbeddingProvider dims fallback and summarizer cancellation/partial results."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any

import httpx
from openai import APIStatusError
import pytest

from aiwiki.errors import (
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)
import aiwiki.indexing.summarizers as summarizers_mod
from aiwiki.indexing.summarizers import (
    _summarize_section_batch,
    default_batch_section_summarizer,
)
from aiwiki.parsing import FoldKind, FoldUnit
from aiwiki.providers import (
    MultimodalEmbeddingProvider,
    clear_provider_caches,
    get_embedding_signature,
    rpc,
)
from aiwiki.settings import IndexingSettings, ProviderSettings, Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
_DUMMY_REQ = httpx.Request("POST", "https://mock.local/v1/embeddings/multimodal")


def _status_err(status_code: int, message: str) -> APIStatusError:
    resp = httpx.Response(status_code, request=_DUMMY_REQ)
    return APIStatusError(message, response=resp, body=None)


def _make_unit(section_key: str, raw_text: str, heading_path: str | None = None) -> FoldUnit:
    return FoldUnit(
        section_key=section_key,
        heading_path=heading_path or section_key,
        kind=FoldKind.H3_SUBTREE,
        level=3,
        title=section_key,
        start_line=1,
        end_line=10,
        raw_text=raw_text,
        char_count=len(raw_text),
        needs_summary=True,
        subheadings=[],
    )


@pytest.fixture(autouse=True)
def _reset_caches(monkeypatch: pytest.MonkeyPatch) -> Any:
    clear_provider_caches()
    monkeypatch.setattr("aiwiki.providers.llm.time.sleep", lambda _s: None)
    monkeypatch.setattr("aiwiki.providers.rpc.time.sleep", lambda _s: None)
    yield
    clear_provider_caches()


# ---------------------------------------------------------------------------
# MultimodalEmbeddingProvider dims fallback & signature
# ---------------------------------------------------------------------------


def test_multimodal_embedding_dims_rejected_records_actual_dims_and_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted: list[dict[str, Any]] = []

    class FakeClient:
        def post(self, path: str, *, cast_to: Any, body: dict[str, Any]) -> dict[str, Any]:
            assert path == "/embeddings/multimodal"
            assert cast_to is dict
            posted.append(dict(body))
            if "dimensions" in body:
                raise _status_err(400, "Invalid parameter: dimensions not supported")
            return {"data": {"embedding": [0.25] * 1024}}

    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: FakeClient())

    ps = ProviderSettings(
        embed_provider="multimodal",
        embed_model="doubao-embedding-vision",
        embed_dims=2048,
        base_url="https://mock.local/v1/",
        llm_max_retries=0,
    )
    prov = MultimodalEmbeddingProvider(ps)
    vec = prov.embed("hello multimodal")

    assert len(vec) == 1024
    assert posted[0]["dimensions"] == 2048
    assert "dimensions" not in posted[1]

    assert rpc.is_dims_supported(ps.base_url, "doubao-embedding-vision") is False
    assert rpc.get_actual_dims(ps.base_url, "doubao-embedding-vision") == 1024
    assert prov.dims == 1024
    assert get_embedding_signature(ps) == ("multimodal", "doubao-embedding-vision", 1024)

    # Fresh instance shares rpc dims cache and omits dimensions on first call.
    posted.clear()
    prov2 = MultimodalEmbeddingProvider(ps)
    vec2 = prov2.embed("second call")
    assert len(vec2) == 1024
    assert len(posted) == 1
    assert "dimensions" not in posted[0]
    assert prov2.dims == 1024


def test_multimodal_embedding_zero_embed_dims_omits_dimensions_and_records_actual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted: list[dict[str, Any]] = []

    class FakeClient:
        def post(self, path: str, *, cast_to: Any, body: dict[str, Any]) -> dict[str, Any]:
            posted.append(dict(body))
            return {"data": {"embedding": [0.5] * 512}}

    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: FakeClient())

    ps = ProviderSettings(
        embed_provider="multimodal",
        embed_model="doubao-embedding-vision",
        embed_dims=0,
        base_url="https://mock.local/v1",
        llm_max_retries=0,
    )
    prov = MultimodalEmbeddingProvider(ps)
    v1 = prov.embed("first")
    v2 = prov.embed("second")

    assert len(v1) == 512 and len(v2) == 512
    assert len(posted) == 2
    assert all("dimensions" not in b for b in posted)
    assert rpc.get_actual_dims(ps.base_url, "doubao-embedding-vision") == 512
    assert prov.dims == 512
    assert get_embedding_signature(ps) == ("multimodal", "doubao-embedding-vision", 512)


def test_multimodal_embedding_non_dimension_or_non_400_does_not_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted: list[dict[str, Any]] = []
    errors: list[Exception] = [
        _status_err(400, "invalid text payload"),
        _status_err(403, "dimension feature forbidden"),
    ]

    class FakeClient:
        def post(self, path: str, *, cast_to: Any, body: dict[str, Any]) -> dict[str, Any]:
            posted.append(dict(body))
            raise errors.pop(0)

    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: FakeClient())

    ps = ProviderSettings(
        embed_provider="multimodal",
        embed_model="doubao-embedding-vision",
        embed_dims=128,
        base_url="https://mock.local/v1",
        llm_max_retries=0,
    )
    prov = MultimodalEmbeddingProvider(ps)

    with pytest.raises(ProviderError):
        prov.embed("bad-payload")
    with pytest.raises(ProviderError):
        prov.embed("forbidden-403")

    assert len(posted) == 2
    assert rpc.is_dims_supported(ps.base_url, "doubao-embedding-vision") is True


def test_multimodal_embedding_concurrent_batch_dims_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeClient:
        def post(self, path: str, *, cast_to: Any, body: dict[str, Any]) -> dict[str, Any]:
            if "dimensions" in body:
                raise _status_err(400, "Unknown parameter: dimensions")
            val = float(len(body["input"][0]["text"]))
            return {"data": {"embedding": [val] * 64}}

    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: FakeClient())

    ps = ProviderSettings(
        embed_provider="multimodal",
        embed_model="doubao-embedding-vision",
        embed_dims=128,
        embed_concurrency=4,
        base_url="https://mock.local/v1",
        llm_max_retries=0,
    )
    prov = MultimodalEmbeddingProvider(ps)
    vecs = prov.embed_batch(["a", "bb", "ccc", "dddd"])

    assert len(vecs) == 4
    assert [v[0] for v in vecs] == [1.0, 2.0, 3.0, 4.0]
    assert all(len(v) == 64 for v in vecs)
    assert prov.dims == 64
    assert get_embedding_signature(ps) == ("multimodal", "doubao-embedding-vision", 64)


# ---------------------------------------------------------------------------
# Summarizers: immediate cancellation & partial summary preservation
# ---------------------------------------------------------------------------


def test_default_batch_section_summarizer_parallel_cancels_and_preserves_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_calls: list[tuple[bool, bool]] = []
    s1_future_done = threading.Event()
    real_tpe = ThreadPoolExecutor

    class SpyExecutor(real_tpe):
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            fut = super().submit(fn, *args, **kwargs)
            if args and isinstance(args[0], list) and args[0][0].section_key == "s1":
                fut.add_done_callback(lambda _f: s1_future_done.set())
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(summarizers_mod, "ThreadPoolExecutor", SpyExecutor)

    units = [
        _make_unit("s1", "A" * 50),
        _make_unit("s2", "B" * 50),
        _make_unit("s3", "C" * 50),
        _make_unit("s4", "D" * 50),
        _make_unit("s5", "E" * 50),
    ]
    cfg = Settings(
        providers=ProviderSettings(llm_concurrency=2),
        indexing=IndexingSettings(section_batch_max_items=1, section_batch_max_chars=100),
    )

    s3_started = threading.Event()
    release_blocked = threading.Event()
    started: list[str] = []
    started_lock = threading.Lock()

    def fake_chat_json(system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None, settings=None):
        if "[SECTION s1]" in user:
            with started_lock:
                started.append("s1")
            return {"summaries": {"s1": "Summary 1"}}
        if "[SECTION s3]" in user:
            with started_lock:
                started.append("s3")
            s3_started.set()
            release_blocked.wait(timeout=5.0)
            return {"summaries": {"s3": "Summary 3"}}
        if "[SECTION s2]" in user:
            s1_future_done.wait(timeout=2.0)
            s3_started.wait(timeout=2.0)
            with started_lock:
                started.append("s2")
            raise ProviderRateLimitError("rate limited", operation="LLM", status_code=429, attempts=2, retryable=True)
        if "[SECTION s4]" in user:
            with started_lock:
                started.append("s4")
            release_blocked.wait(timeout=5.0)
            return {"summaries": {"s4": "Summary 4"}}
        with started_lock:
            started.append("s5")
        return {"summaries": {"s5": "Summary 5"}}

    monkeypatch.setattr(summarizers_mod, "chat_json", fake_chat_json)

    try:
        with pytest.raises(ProviderRateLimitError) as exc_info:
            default_batch_section_summarizer("Doc", units, settings=cfg)
    finally:
        release_blocked.set()

    assert shutdown_calls == [(False, True)]
    assert "s5" not in started
    partial = getattr(exc_info.value, "_partial_summaries", None)
    assert isinstance(partial, dict)
    assert partial["s1"] == "Summary 1"


def test_default_batch_section_summarizer_normal_exit_waits_and_total_failure_has_no_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_calls: list[tuple[bool, bool]] = []
    real_tpe = ThreadPoolExecutor

    class SpyExecutor(real_tpe):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(summarizers_mod, "ThreadPoolExecutor", SpyExecutor)
    units = [_make_unit("s1", "A" * 50), _make_unit("s2", "B" * 50)]
    cfg = Settings(
        providers=ProviderSettings(llm_concurrency=2),
        indexing=IndexingSettings(section_batch_max_items=1, section_batch_max_chars=100),
    )

    monkeypatch.setattr(
        summarizers_mod,
        "chat_json",
        lambda _s, user, *_a, **_kw: {
            "summaries": {"s1": "Sum 1"} if "[SECTION s1]" in user else {"s2": "Sum 2"}
        },
    )
    assert default_batch_section_summarizer("Doc", units, settings=cfg) == {
        "s1": "Sum 1",
        "s2": "Sum 2",
    }
    assert shutdown_calls == [(True, False)]

    # Total failure on all batches leaves _partial_summaries unset
    def always_fail(*_a, **_kw):
        raise ProviderTimeoutError("timeout all", operation="LLM", attempts=2, retryable=True)

    monkeypatch.setattr(summarizers_mod, "chat_json", always_fail)
    with pytest.raises(ProviderTimeoutError) as exc_info:
        default_batch_section_summarizer("Doc", units, settings=cfg)
    assert getattr(exc_info.value, "_partial_summaries", None) is None


def test_default_batch_section_summarizer_sequential_preserves_partial_and_nested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    units = [
        _make_unit("s1", "A" * 50),
        _make_unit("s2", "B" * 50),
        _make_unit("s3", "C" * 50),
    ]
    cfg = Settings(
        providers=ProviderSettings(llm_concurrency=1),
        indexing=IndexingSettings(section_batch_max_items=1, section_batch_max_chars=100),
    )

    def fake_chat_json(system: str, user: str, temperature: float = 0.2, *, max_tokens: int | None = None, settings=None):
        if "[SECTION s1]" in user:
            return {"summaries": {"s1": "Summary 1"}}
        if "[SECTION s2]" in user:
            err = ProviderTimeoutError("timeout s2", operation="LLM", attempts=2, retryable=True)
            setattr(err, "_partial_summaries", {"s2": "Partial from s2"})
            raise err
        pytest.fail("s3 must not execute after s2 fails")

    monkeypatch.setattr(summarizers_mod, "chat_json", fake_chat_json)

    with pytest.raises(ProviderTimeoutError) as exc_info:
        default_batch_section_summarizer("Doc", units, settings=cfg)

    assert getattr(exc_info.value, "_partial_summaries", None) == {
        "s1": "Summary 1",
        "s2": "Partial from s2",
    }


def test_summarize_section_batch_single_fallback_cancels_and_preserves_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Sequential fallback with partial JSON hit + 1 single-section success before failure
    units = [_make_unit("s1", "A" * 50), _make_unit("s2", "B" * 50), _make_unit("s3", "C" * 50)]
    monkeypatch.setattr(
        summarizers_mod,
        "chat_json",
        lambda *_a, **_kw: {"summaries": {"s1": "Batch S1"}},
    )

    def fake_text_seq(_sys: str, user: str, *_a, **_kw) -> str:
        if "章节：s2" in user:
            return "Single S2"
        raise ProviderRateLimitError("429 on s3", operation="LLM", status_code=429, attempts=2, retryable=True)

    monkeypatch.setattr(summarizers_mod, "chat_text_sync", fake_text_seq)

    with pytest.raises(ProviderRateLimitError) as seq_exc:
        _summarize_section_batch("Doc", units, None, max_workers=1)

    assert getattr(seq_exc.value, "_partial_summaries", None) == {
        "s1": "Batch S1",
        "s2": "Single S2",
    }

    # 2. Parallel fallback cancels queued futures on failure and preserves completed work
    shutdown_calls: list[tuple[bool, bool]] = []
    s1_future_done = threading.Event()
    real_tpe = ThreadPoolExecutor

    class SpyExecutor(real_tpe):
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            fut = super().submit(fn, *args, **kwargs)
            if args and getattr(args[0], "section_key", None) == "s1":
                fut.add_done_callback(lambda _f: s1_future_done.set())
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(summarizers_mod, "ThreadPoolExecutor", SpyExecutor)
    monkeypatch.setattr(
        summarizers_mod,
        "chat_json",
        lambda *_a, **_kw: (_ for _ in ()).throw(ProviderResponseError("bad json", operation="LLM")),
    )

    def fake_text_par(_sys: str, user: str, *_a, **_kw) -> str:
        if "章节：s1" in user:
            return "Parallel S1"
        if "章节：s2" in user:
            s1_future_done.wait(timeout=2.0)
            raise ProviderTimeoutError("timeout s2", operation="LLM", attempts=2, retryable=True)
        return "Parallel S3"

    monkeypatch.setattr(summarizers_mod, "chat_text_sync", fake_text_par)

    with pytest.raises(ProviderTimeoutError) as par_exc:
        _summarize_section_batch("Doc", units, None, max_workers=2)

    assert shutdown_calls == [(False, True)]
    partial = getattr(par_exc.value, "_partial_summaries", None)
    assert isinstance(partial, dict)
    assert partial["s1"] == "Parallel S1"


def test_summarize_section_batch_keyboard_interrupt_cancels_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_calls: list[tuple[bool, bool]] = []
    s1_future_done = threading.Event()
    real_tpe = ThreadPoolExecutor

    class SpyExecutor(real_tpe):
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            fut = super().submit(fn, *args, **kwargs)
            if args and getattr(args[0], "section_key", None) == "s1":
                fut.add_done_callback(lambda _f: s1_future_done.set())
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(summarizers_mod, "ThreadPoolExecutor", SpyExecutor)
    monkeypatch.setattr(summarizers_mod, "chat_json", lambda *_a, **_kw: {})

    units = [_make_unit("s1", "A" * 50), _make_unit("s2", "B" * 50)]

    def fake_text(_sys: str, user: str, *_a, **_kw) -> str:
        if "章节：s1" in user:
            return "Done S1"
        s1_future_done.wait(timeout=2.0)
        raise KeyboardInterrupt()

    monkeypatch.setattr(summarizers_mod, "chat_text_sync", fake_text)

    with pytest.raises(KeyboardInterrupt) as ki_exc:
        _summarize_section_batch("Doc", units, None, max_workers=2)

    assert shutdown_calls == [(False, True)]
    assert getattr(ki_exc.value, "_partial_summaries", None) == {"s1": "Done S1"}


def test_summarizers_no_eager_heavy_imports() -> None:
    forbidden = ("openai", "httpx", "aiwiki.providers")
    probe = (
        "import sys; import aiwiki.indexing.summarizers; "
        f"bad = [m for m in {forbidden!r} if m in sys.modules]; "
        "print(','.join(bad))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "", f"heavy modules imported: {proc.stdout.strip()}"
