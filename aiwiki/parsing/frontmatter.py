"""YAML frontmatter parsing and rendering helpers."""

from __future__ import annotations

from datetime import date, datetime
import re
from typing import Any

_FRONTMATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)"
    r"|\A---[ \t]*\r?\n---[ \t]*(?:\r?\n|\Z)",
    re.DOTALL,
)


def _normalize_yaml_value(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _normalize_yaml_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_yaml_value(v) for v in value]
    return value


def split_frontmatter_with_offset(text: str) -> tuple[dict[str, Any], str, int]:
    """Split YAML frontmatter, returning `(frontmatter, body, body_start_line_1based)`."""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text, 1
    raw_yaml = m.group(1) or ""
    prefix = text[: m.end()]
    body = text[m.end() :]
    body_start_line = prefix.count("\n") + 1
    if not raw_yaml.strip():
        return {}, body, body_start_line
    import yaml

    try:
        parsed = yaml.safe_load(raw_yaml)
        if isinstance(parsed, dict):
            return _normalize_yaml_value(parsed), body, body_start_line
    except yaml.YAMLError:
        pass
    return {}, text, 1


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split YAML frontmatter from Markdown text, returning `(frontmatter, body)`."""
    fm, body, _ = split_frontmatter_with_offset(text)
    return fm, body


def render_frontmatter(frontmatter: dict[str, Any]) -> str:
    """Render a frontmatter dict as a YAML block with `---` delimiters."""
    if not frontmatter:
        return ""
    import yaml

    dumped = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
    return f"---\n{dumped}\n---\n"


def replace_frontmatter(text: str, updates: dict[str, Any]) -> str:
    """Merge `updates` into existing frontmatter and re-serialize."""
    fm, body = split_frontmatter(text)
    merged = dict(fm)
    merged.update(updates)
    fm_block = render_frontmatter(merged)
    if not fm_block:
        return body
    if not fm and body and not body.startswith("\n"):
        return f"{fm_block}\n{body}"
    return f"{fm_block}{body}"


def parse_str_list(raw_val: Any) -> list[str]:
    """Coerce a frontmatter string or list field into a list of non-empty strings."""
    if not raw_val:
        return []
    if isinstance(raw_val, str):
        return [x.strip() for x in raw_val.split(",") if x.strip()]
    if isinstance(raw_val, list):
        return [str(x).strip() for x in raw_val if str(x).strip()]
    return []
