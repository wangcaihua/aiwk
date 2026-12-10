"""Runtime settings loaded from defaults, vault config.yaml, and live environment."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import math
import os
from pathlib import Path
from typing import Any, Mapping

STANDARD_TEXT_MODEL_PREFIXES = (
    "text-embedding-",
    "doubao-embedding-text",
    "doubao-embedding-large",
    "bge-",
)
_STANDARD_TEXT_MODEL_PREFIXES = STANDARD_TEXT_MODEL_PREFIXES


def _clamp_int(raw: Any, default: int, lo: int, hi: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        return max(lo, min(hi, int(raw)))
    except (TypeError, ValueError):
        return default


def _clamp_float(raw: Any, default: float, lo: float, hi: float) -> float:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    try:
        val = float(raw)
        if not math.isfinite(val):
            return default
        return max(lo, min(hi, val))
    except (TypeError, ValueError):
        return default


def _pos_int(raw: Any, default: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
        return val if val > 0 else default
    except (TypeError, ValueError):
        return default


def _coerce_field(value: Any, default: Any, field_type: str = "") -> Any:
    if value is None:
        return default
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value != 0
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in ("true", "1", "yes", "on"):
                return True
            if norm in ("false", "0", "no", "off"):
                return False
            return default
        return default
    if isinstance(default, int):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default
    if isinstance(default, float):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
    if default is None and "int" in field_type:
        if isinstance(value, bool) or (isinstance(value, str) and not value.strip()):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    if isinstance(default, str) or default is None:
        text = str(value).strip()
        return text if text else default
    return default


def _merge_dataclass(cls: type[Any], cfg_dict: Any) -> dict[str, Any]:
    defaults = cls()
    type_map = {f.name: str(f.type) for f in fields(cls)}
    merged: dict[str, Any] = {
        f.name: getattr(defaults, f.name) for f in fields(cls)
    }
    if isinstance(cfg_dict, dict):
        for name, default in merged.items():
            if name in cfg_dict:
                merged[name] = _coerce_field(
                    cfg_dict[name], default, type_map.get(name, "")
                )
    return merged


def _resolve_llm_provider(raw: str | None) -> str:
    val = (raw or "").strip().lower()
    if val in ("echo", "flaky"):
        return val
    return "openai"


def resolve_embed_provider(
    raw: str | None,
    embed_model: str | None,
    *,
    allow_custom: bool = False,
) -> str:
    """Resolve embedding provider name from explicit config/env or model prefix."""
    val = (raw or "").strip().lower()
    if val in ("openai", "standard", "text"):
        return "openai"
    if val in ("hash", "multimodal") or (allow_custom and val):
        return val
    model_lower = (embed_model or "").strip().lower()
    if model_lower.startswith(STANDARD_TEXT_MODEL_PREFIXES):
        return "openai"
    return "multimodal"


_resolve_embed_provider = resolve_embed_provider


def dotenv_values(*args: Any, **kwargs: Any) -> dict[str, str | None]:
    """Lazily delegate python-dotenv loading to avoid importing it at module load."""
    from dotenv import dotenv_values as _dotenv_values

    return _dotenv_values(*args, **kwargs)


def _read_dotenv_layer(path: Path) -> dict[str, str]:
    try:
        if not path.is_file():
            return {}
        raw = dotenv_values(path)
    except OSError:
        return {}
    return {k: v for k, v in raw.items() if k and v is not None}


def _load_effective_env(vault_root: Path | str | None = None) -> dict[str, str]:
    """Build layered env mapping without mutating os.environ."""
    env: dict[str, str] = {}
    candidates: list[Path] = []
    try:
        candidates.append(Path.home() / ".config" / "aiwiki" / ".env")
    except RuntimeError:
        pass
    if vault_root:
        candidates.append(Path(vault_root) / ".aiwiki" / ".env")
    env_file = os.environ.get("AIWIKI_ENV_FILE", "").strip()
    if env_file:
        candidates.append(Path(env_file).expanduser())
    for path in candidates:
        env.update(_read_dotenv_layer(path))
    env.update(os.environ)
    return env


def _get_env_value(env: Mapping[str, str], *keys: str) -> str | None:
    for key in keys:
        raw = env.get(key)
        if raw is not None and raw.strip():
            return raw.strip()
    return None


def _load_vault_yaml(vault_root: Path | str | None) -> dict[str, Any]:
    if not vault_root:
        return {}
    cfg_path = Path(vault_root) / ".aiwiki" / "config.yaml"
    if not cfg_path.is_file():
        return {}
    import yaml

    try:
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, yaml.YAMLError):
        return {}


@dataclass(frozen=True)
class ProviderSettings:
    """LLM and embedding provider connection and concurrency settings."""

    base_url: str | None = None
    api_key: str | None = None
    llm_model: str | None = None
    llm_provider: str = "openai"
    llm_max_tokens: int = 16384
    llm_max_retries: int = 3
    llm_concurrency: int = 16
    llm_timeout_sec: float = 60.0
    embed_model: str | None = None
    embed_provider: str = "multimodal"
    embed_dims: int = 2048
    embed_concurrency: int = 16
    embed_batch_size: int = 64
    embed_timeout_sec: float = 30.0
    embed_max_retries: int | None = None
    connect_timeout_sec: float = 10.0
    retry_base_delay_sec: float = 0.25
    retry_max_delay_sec: float = 8.0
    http_timeout_sec: float = 30.0
    http_max_retries: int = 3


@dataclass(frozen=True)
class IndexingSettings:
    """Thresholds and batch sizes for L2/L1 progressive indexing."""

    min_h3_summary_chars: int = 250
    min_direct_summary_chars: int = 350
    short_doc_direct_summary_chars: int = 180
    minor_edit_similarity_min: float = 0.88
    minor_edit_len_delta_max: float = 0.15
    section_batch_max_chars: int = 6000
    section_batch_max_items: int = 3
    default_workers: int = 12
    commit_batch_size: int = 20


@dataclass(frozen=True)
class SearchSettings:
    """BM25 field weights and hybrid fusion parameters for L1 search."""

    default_threshold: float = 0.25
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    title_weight: float = 2.5
    stem_weight: float = 2.0
    alias_weight: float = 2.5
    tag_weight: float = 2.2
    h2_weight: float = 1.5
    summary_weight: float = 1.0
    fusion_sem_weight: float = 0.55
    fusion_bm25_weight: float = 0.35
    fusion_rrf_weight: float = 6.0


def _apply_provider_env(
    prov: dict[str, Any], raw_cfg: dict[str, Any], env: Mapping[str, str]
) -> None:
    for key, env_keys in (
        ("base_url", ("AIWIKI_BASE_URL", "BASE_URL")),
        ("api_key", ("AIWIKI_API_KEY", "API_KEY")),
        ("llm_model", ("AIWIKI_LLM_MODEL", "LLM_MODEL")),
        ("embed_model", ("AIWIKI_EMBED_MODEL", "EMBED_MODEL")),
    ):
        val = _get_env_value(env, *env_keys)
        if val is not None:
            prov[key] = val

    raw_llm_prov = _get_env_value(env, "AIWIKI_LLM_PROVIDER") or prov["llm_provider"]
    prov["llm_provider"] = _resolve_llm_provider(raw_llm_prov)

    raw_embed_prov = _get_env_value(env, "AIWIKI_EMBED_PROVIDER") or (
        (raw_cfg.get("providers") or {}).get("embed_provider")
        if isinstance(raw_cfg.get("providers"), dict)
        else None
    )
    prov["embed_provider"] = resolve_embed_provider(raw_embed_prov, prov["embed_model"])


def _apply_provider_limits(prov: dict[str, Any], env: Mapping[str, str]) -> None:
    prov["llm_max_tokens"] = _clamp_int(
        env.get("AIWIKI_LLM_MAX_TOKENS", prov["llm_max_tokens"]), 16384, 1024, 65536
    )
    prov["llm_max_retries"] = _clamp_int(
        env.get("AIWIKI_LLM_MAX_RETRIES", prov["llm_max_retries"]), 3, 0, 10
    )
    prov["llm_concurrency"] = _clamp_int(
        env.get("AIWIKI_LLM_CONCURRENCY", prov["llm_concurrency"]), 16, 1, 32
    )
    prov["embed_concurrency"] = _clamp_int(
        env.get("AIWIKI_EMBED_CONCURRENCY", prov["embed_concurrency"]), 16, 1, 32
    )
    prov["embed_batch_size"] = _clamp_int(
        env.get("AIWIKI_EMBED_BATCH_SIZE", prov["embed_batch_size"]), 64, 1, 512
    )
    embed_dims_raw = _get_env_value(env, "AIWIKI_EMBED_DIMS", "EMBED_DIMS")
    prov["embed_dims"] = _pos_int(
        embed_dims_raw if embed_dims_raw is not None else prov["embed_dims"], 2048
    )

    prov["llm_timeout_sec"] = _clamp_float(
        env.get("AIWIKI_LLM_TIMEOUT", prov["llm_timeout_sec"]), 60.0, 1.0, 600.0
    )
    prov["embed_timeout_sec"] = _clamp_float(
        env.get("AIWIKI_EMBED_TIMEOUT", prov["embed_timeout_sec"]), 30.0, 1.0, 300.0
    )
    prov["connect_timeout_sec"] = _clamp_float(
        env.get("AIWIKI_CONNECT_TIMEOUT", prov["connect_timeout_sec"]), 10.0, 0.5, 120.0
    )
    prov["retry_base_delay_sec"] = _clamp_float(
        env.get("AIWIKI_RETRY_BASE_DELAY", prov["retry_base_delay_sec"]), 0.25, 0.01, 30.0
    )
    prov["retry_max_delay_sec"] = _clamp_float(
        env.get("AIWIKI_RETRY_MAX_DELAY", prov["retry_max_delay_sec"]), 8.0, 0.1, 120.0
    )
    prov["http_timeout_sec"] = _clamp_float(
        env.get("AIWIKI_HTTP_TIMEOUT", prov["http_timeout_sec"]), 30.0, 1.0, 300.0
    )
    prov["http_max_retries"] = _clamp_int(
        env.get("AIWIKI_HTTP_MAX_RETRIES", prov["http_max_retries"]), 3, 0, 10
    )
    raw_embed_retries = env.get("AIWIKI_EMBED_MAX_RETRIES", "").strip()
    if raw_embed_retries:
        try:
            prov["embed_max_retries"] = max(0, min(10, int(raw_embed_retries)))
        except ValueError:
            pass
    if prov["embed_max_retries"] is not None:
        prov["embed_max_retries"] = _clamp_int(prov["embed_max_retries"], 0, 0, 10)


@dataclass(frozen=True)
class Settings:
    """Top-level immutable configuration bundle."""

    providers: ProviderSettings = field(default_factory=ProviderSettings)
    indexing: IndexingSettings = field(default_factory=IndexingSettings)
    search: SearchSettings = field(default_factory=SearchSettings)

    @classmethod
    def load(cls, vault_root: Path | str | None = None) -> Settings:
        """Load settings merging defaults < config.yaml < trusted .env layers < os.environ."""
        raw_cfg = _load_vault_yaml(vault_root)
        prov = _merge_dataclass(ProviderSettings, raw_cfg.get("providers"))
        idx_cfg = _merge_dataclass(IndexingSettings, raw_cfg.get("indexing"))
        srch_cfg = _merge_dataclass(SearchSettings, raw_cfg.get("search"))

        env = _load_effective_env(vault_root)
        _apply_provider_env(prov, raw_cfg, env)
        _apply_provider_limits(prov, env)

        return cls(
            providers=ProviderSettings(**prov),
            indexing=IndexingSettings(**idx_cfg),
            search=SearchSettings(**srch_cfg),
        )
