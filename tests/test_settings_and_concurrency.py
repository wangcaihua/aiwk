"""Tests for settings env isolation, precedence, bool coercion, and LLM concurrency."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import aiwiki.settings as settings_mod
from aiwiki.providers import (
    chat_json,
    chat_text_sync,
    clear_llm_client_cache,
    clear_provider_caches,
    rpc,
)
from aiwiki.settings import (
    STANDARD_TEXT_MODEL_PREFIXES,
    ProviderSettings,
    Settings,
    _coerce_field,
    resolve_embed_provider,
)

_ISOLATED_ENV_KEYS = (
    "BASE_URL",
    "API_KEY",
    "LLM_MODEL",
    "EMBED_MODEL",
    "EMBED_DIMS",
    "AIWIKI_BASE_URL",
    "AIWIKI_API_KEY",
    "AIWIKI_LLM_MODEL",
    "AIWIKI_EMBED_MODEL",
    "AIWIKI_EMBED_DIMS",
    "AIWIKI_ENV_FILE",
    "AIWIKI_LLM_PROVIDER",
    "AIWIKI_EMBED_PROVIDER",
)


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate HOME and settings env vars for deterministic env-layer tests."""
    fake_home = tmp_path / "home"
    fake_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    for key in _ISOLATED_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    return fake_home


@pytest.fixture(autouse=True)
def _clean_rpc_caches() -> Any:
    clear_provider_caches()
    clear_llm_client_cache()
    yield
    clear_provider_caches()
    clear_llm_client_cache()


def test_cwd_dotenv_never_loaded_on_import_or_load(
    tmp_path: Path, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd_dir = tmp_path / "untrusted_cwd"
    cwd_dir.mkdir()
    (cwd_dir / ".env").write_text(
        "API_KEY=sk-leaked-cwd\n"
        "BASE_URL=https://leaked.cwd.example/v1\n"
        "AIWIKI_API_KEY=sk-leaked-prefixed\n",
        encoding="utf-8",
    )

    vault = tmp_path / "vault"
    vault.mkdir()

    monkeypatch.chdir(cwd_dir)
    importlib.reload(settings_mod)

    assert "API_KEY" not in os.environ
    assert "BASE_URL" not in os.environ
    assert "AIWIKI_API_KEY" not in os.environ

    loaded = settings_mod.Settings.load(vault)
    assert loaded.providers.api_key is None
    assert loaded.providers.base_url is None
    assert "API_KEY" not in os.environ
    assert "BASE_URL" not in os.environ

    # Also verify in a fresh Python subprocess starting in untrusted cwd
    repo_root = Path(__file__).resolve().parent.parent
    env = {k: v for k, v in os.environ.items() if k not in _ISOLATED_ENV_KEYS}
    env["PYTHONPATH"] = str(repo_root)
    env["HOME"] = str(isolated_env)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os; from aiwiki.settings import Settings; "
                "s = Settings.load(); "
                "assert 'API_KEY' not in os.environ; "
                "assert 'BASE_URL' not in os.environ; "
                "assert s.providers.api_key is None; "
                "assert s.providers.base_url is None"
            ),
        ],
        cwd=cwd_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_trusted_dotenv_layers_and_aiwiki_prefix_precedence(
    tmp_path: Path, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home_env = isolated_env / ".config" / "aiwiki" / ".env"
    home_env.parent.mkdir(parents=True)
    home_env.write_text(
        "BASE_URL=https://home.example/v1\n"
        "API_KEY=sk-home\n"
        "LLM_MODEL=home-llm\n"
        "EMBED_MODEL=home-embed\n"
        "EMBED_DIMS=512\n",
        encoding="utf-8",
    )

    vault = tmp_path / "vault"
    vault_env = vault / ".aiwiki" / ".env"
    vault_env.parent.mkdir(parents=True)
    vault_env.write_text(
        "API_KEY=sk-vault\n"
        "LLM_MODEL=vault-llm\n"
        "EMBED_DIMS=768\n",
        encoding="utf-8",
    )

    # 1. ~/.config/aiwiki/.env < <vault>/.aiwiki/.env, without mutating os.environ
    s1 = Settings.load(vault)
    assert s1.providers.base_url == "https://home.example/v1"
    assert s1.providers.api_key == "sk-vault"
    assert s1.providers.llm_model == "vault-llm"
    assert s1.providers.embed_model == "home-embed"
    assert s1.providers.embed_dims == 768
    for key in ("BASE_URL", "API_KEY", "LLM_MODEL", "EMBED_MODEL", "EMBED_DIMS"):
        assert key not in os.environ

    # 2. AIWIKI_ENV_FILE overrides <vault>/.aiwiki/.env without mutating os.environ
    custom_env_file = tmp_path / "custom.env"
    custom_env_file.write_text(
        "API_KEY=sk-envfile\n"
        "EMBED_MODEL=text-embedding-3-small\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AIWIKI_ENV_FILE", str(custom_env_file))
    s2 = Settings.load(vault)
    assert s2.providers.api_key == "sk-envfile"
    assert s2.providers.embed_model == "text-embedding-3-small"
    assert s2.providers.embed_provider == "openai"
    assert s2.providers.llm_model == "vault-llm"
    assert "API_KEY" not in os.environ

    # 3. Live os.environ overrides all .env layers
    monkeypatch.setenv("API_KEY", "sk-live-legacy")
    monkeypatch.setenv("BASE_URL", "https://live-legacy.example/v1")
    monkeypatch.setenv("EMBED_DIMS", "1024")
    s3 = Settings.load(vault)
    assert s3.providers.api_key == "sk-live-legacy"
    assert s3.providers.base_url == "https://live-legacy.example/v1"
    assert s3.providers.embed_dims == 1024

    # 4. AIWIKI_* prefixed vars take higher priority than legacy unprefixed vars
    monkeypatch.setenv("AIWIKI_BASE_URL", "https://prefixed.example/v1")
    monkeypatch.setenv("AIWIKI_API_KEY", "sk-prefixed")
    monkeypatch.setenv("AIWIKI_LLM_MODEL", "prefixed-llm")
    monkeypatch.setenv("AIWIKI_EMBED_MODEL", "bge-m3")
    monkeypatch.setenv("AIWIKI_EMBED_DIMS", "256")
    s4 = Settings.load(vault)
    assert s4.providers.base_url == "https://prefixed.example/v1"
    assert s4.providers.api_key == "sk-prefixed"
    assert s4.providers.llm_model == "prefixed-llm"
    assert s4.providers.embed_model == "bge-m3"
    assert s4.providers.embed_dims == 256
    assert s4.providers.embed_provider == "openai"


def test_dotenv_error_fallbacks(
    tmp_path: Path, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = tmp_path / "vault"
    vault_env = vault / ".aiwiki" / ".env"
    vault_env.parent.mkdir(parents=True)
    vault_env.write_text("API_KEY=sk-vault\n", encoding="utf-8")

    monkeypatch.setattr(Path, "home", staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("no home"))))
    monkeypatch.setattr(settings_mod, "dotenv_values", lambda _p: (_ for _ in ()).throw(OSError("denied")))

    loaded = Settings.load(vault)
    assert loaded.providers.api_key is None


@pytest.mark.parametrize(
    ("value", "default", "expected"),
    [
        ("false", True, False),
        ("FALSE", True, False),
        (" 0 ", True, False),
        ("no", True, False),
        ("Off", True, False),
        ("true", False, True),
        ("TRUE", False, True),
        (" 1 ", False, True),
        ("yes", False, True),
        ("On", False, True),
        (False, True, False),
        (True, False, True),
        (0, True, False),
        (1, False, True),
        (2, False, True),
        ("maybe", True, True),
        ("", False, False),
        (["unexpected"], True, True),
    ],
)
def test_coerce_field_bool_parsing(value: Any, default: bool, expected: bool) -> None:
    assert _coerce_field(value, default) is expected


def test_resolve_embed_provider_shared_with_embeddings() -> None:
    assert "text-embedding-" in STANDARD_TEXT_MODEL_PREFIXES
    assert resolve_embed_provider(None, "text-embedding-3-small") == "openai"
    assert resolve_embed_provider("custom_x", "my-model") == "multimodal"
    assert resolve_embed_provider("custom_x", "my-model", allow_custom=True) == "custom_x"


def test_shared_semaphore_normalizes_base_url() -> None:
    s1 = rpc.get_shared_semaphore("llm", "https://api.example/v1", 2)
    s2 = rpc.get_shared_semaphore("llm", "https://api.example/v1/", 2)
    s3 = rpc.get_shared_semaphore("llm", "  https://api.example/v1///  ", 2)
    assert s1 is s2 is s3

    rpc.mark_dims_unsupported("https://api.example/v1/", "m1")
    assert rpc.is_dims_supported("https://api.example/v1", "m1") is False


def test_multithreaded_chat_json_and_text_enforce_llm_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_flight = 0
    max_in_flight = 0
    both_entered = threading.Event()
    state_lock = threading.Lock()

    class SlowCompletions:
        def create(self, **kwargs: Any) -> Any:
            nonlocal in_flight, max_in_flight
            with state_lock:
                in_flight += 1
                if in_flight > max_in_flight:
                    max_in_flight = in_flight
                if in_flight == 2:
                    both_entered.set()
            time.sleep(0.03)
            with state_lock:
                in_flight -= 1
            is_json = "response_format" in kwargs
            content = '{"ok": true}' if is_json else "ok text"
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=content),
                    )
                ]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SlowCompletions()))
    monkeypatch.setattr("aiwiki.providers.llm.OpenAI", lambda **_kw: fake_client)

    settings_no_slash = Settings(
        providers=ProviderSettings(
            base_url="https://api.example/v1",
            api_key="sk-test",
            llm_model="gpt-test",
            llm_provider="openai",
            llm_concurrency=2,
            llm_max_retries=0,
        )
    )
    settings_with_slash = Settings(
        providers=ProviderSettings(
            base_url="https://api.example/v1/",
            api_key="sk-test",
            llm_model="gpt-test",
            llm_provider="openai",
            llm_concurrency=2,
            llm_max_retries=0,
        )
    )

    def run_call(idx: int) -> Any:
        cfg = settings_no_slash if idx % 2 == 0 else settings_with_slash
        if idx % 3 == 0:
            return chat_text_sync("sys", f"user-{idx}", settings=cfg)
        return chat_json("sys", f"user-{idx}", settings=cfg)

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(run_call, range(12)))

    assert len(results) == 12
    assert both_entered.is_set()
    assert max_in_flight <= 2
    assert max_in_flight == 2
