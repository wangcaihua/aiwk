"""Vault operations: scaffolding, media archival, writing/patching, linting, and hooks."""

from aiwiki.vault.git_hooks import (
    LEGACY_HOOKS,
    MANAGED_HOOKS,
    diagnose_vault_hooks,
    hooks_status,
    install_hooks,
    uninstall_hooks,
)
from aiwiki.vault.linter import run_lint
from aiwiki.vault.media import put_media
from aiwiki.vault.scaffold import scaffold
from aiwiki.vault.session_hook import (
    HOOK_KEY_NAME,
    HOOK_TARGETS,
    SESSION_FORMATTERS,
    SUPPORTED_FORMAT_NAMES,
    build_hook_command_str,
    build_session_start_context,
    format_session_start_payload,
    install_agent_session_hook,
    uninstall_agent_session_hook,
)
from aiwiki.vault.writer import write_markdown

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
    "run_lint",
    "scaffold",
    "uninstall_agent_session_hook",
    "uninstall_hooks",
    "write_markdown",
]
