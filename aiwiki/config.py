"""Environment and model endpoint configuration for AIWiki."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Prefer working-directory .env if present, then fall back to repo-root .env for editable installs.
load_dotenv(Path.cwd() / ".env")
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _parse_int_env(name: str, default: int = 2048) -> int:
    raw = os.getenv(name)
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return default


base_url: str | None = os.getenv("BASE_URL")
api_key: str | None = os.getenv("API_KEY")

llm_model: str | None = os.getenv("LLM_MODEL")

embed_model: str | None = os.getenv("EMBED_MODEL")
embed_dims: int = _parse_int_env("EMBED_DIMS", default=2048)

img_model: str | None = os.getenv("IMG_MODEL")
tts_model: str | None = os.getenv("TTS_MODEL")

__all__ = [
    "base_url",
    "api_key",
    "llm_model",
    "embed_model",
    "embed_dims",
    "img_model",
    "tts_model",
]
