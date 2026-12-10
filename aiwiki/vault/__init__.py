"""Vault operations: scaffolding, media archival, writing/patching, linting, and hooks."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from aiwiki.vault.scaffold import scaffold

_EXPORTS: dict[str, str] = {
    "LEGACY_HOOKS": "aiwiki.vault.git_hooks",
    "MANAGED_HOOKS": "aiwiki.vault.git_hooks",
    "diagnose_vault_hooks": "aiwiki.vault.git_hooks",
    "hooks_status": "aiwiki.vault.git_hooks",
    "install_hooks": "aiwiki.vault.git_hooks",
    "render_hooks_doctor": "aiwiki.vault.git_hooks",
    "render_hooks_status": "aiwiki.vault.git_hooks",
    "uninstall_hooks": "aiwiki.vault.git_hooks",
    "render_lint_output": "aiwiki.vault.linter",
    "run_lint": "aiwiki.vault.linter",
    "put_media": "aiwiki.vault.media",
    "HOOK_KEY_NAME": "aiwiki.vault.session_hook",
    "HOOK_TARGETS": "aiwiki.vault.session_hook",
    "SESSION_FORMATTERS": "aiwiki.vault.session_hook",
    "SUPPORTED_FORMAT_NAMES": "aiwiki.vault.session_hook",
    "build_hook_command_str": "aiwiki.vault.session_hook",
    "build_session_start_context": "aiwiki.vault.session_hook",
    "format_session_start_payload": "aiwiki.vault.session_hook",
    "install_agent_session_hook": "aiwiki.vault.session_hook",
    "resolve_aiwiki_cli_prefix": "aiwiki.vault.session_hook",
    "uninstall_agent_session_hook": "aiwiki.vault.session_hook",
    "write_markdown": "aiwiki.vault.writer",
}

__all__ = [
    "HOOK_KEY_NAME",
    "HOOK_TARGETS",
    "LEGACY_HOOKS",
    "MANAGED_HOOKS",
    "SESSION_FORMATTERS",
    "SUPPORTED_FORMAT_NAMES",
    "build_hook_command_str",
    "build_session_start_context",
    "diagnose_vault_hooks",
    "format_session_start_payload",
    "hooks_status",
    "install_agent_session_hook",
    "install_hooks",
    "put_media",
    "render_hooks_doctor",
    "render_hooks_status",
    "render_lint_output",
    "resolve_aiwiki_cli_prefix",
    "run_lint",
    "scaffold",
    "uninstall_agent_session_hook",
    "uninstall_hooks",
    "write_markdown",
]


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(mod_name), name)
