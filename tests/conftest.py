"""Shared pytest fixtures for AIWiki unit and integration tests."""

from pathlib import Path

import pytest

from aiwiki.builder import scaffold


@pytest.fixture
def temp_vault(tmp_path: Path) -> Path:
    """Create a fresh scaffolded AIWiki vault in a temporary directory."""
    vault = tmp_path / "vault"
    scaffold(vault)
    return vault


@pytest.fixture
def offline_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enable deterministic offline embedding and LLM providers (no network)."""
    monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "hash")
    monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "echo")


@pytest.fixture
def isolated_qdrant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point AIWIKI_QDRANT_PATH at an isolated temporary directory."""
    qdrant_dir = tmp_path / "qdrant"
    monkeypatch.setenv("AIWIKI_QDRANT_PATH", str(qdrant_dir))
    return qdrant_dir
