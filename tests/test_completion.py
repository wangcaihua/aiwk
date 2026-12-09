"""Tests for Bash/Zsh shell completion and vault-rooted <path> autocompletion."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace
from typing import Any

import pytest
import typer
from typer._completion_classes import BashComplete, ZshComplete
from typer.testing import CliRunner

from aiwiki.cli import app
from aiwiki.cli.completion import (
    BASH_COMPLETION_SCRIPT,
    ZSH_COMPLETION_SCRIPT,
    complete_agent_target,
    complete_doc_section,
    complete_media_bucket,
    complete_search_mode,
    complete_session_format,
    complete_shell_name,
    complete_vault_dir_path,
    complete_vault_doc_path,
    complete_vault_paths,
    complete_write_doc_path,
    detect_shell,
    get_completion_script,
    install_shell_completion,
    resolve_completion_vault,
)

runner = CliRunner()


def _seed_sample_vault(vault: Path) -> Path:
    docs = vault / "docs"
    (docs / "papers" / "sub").mkdir(parents=True)
    (docs / "notes").mkdir(parents=True)
    (docs / ".obsidian" / "snippets").mkdir(parents=True)
    (docs / "attachments" / "flash-attn").mkdir(parents=True)
    (docs / "attachments" / "cuda-guide").mkdir(parents=True)
    (docs / "attachments" / ".hidden-bucket").mkdir(parents=True)
    (docs / "stylesheets").mkdir(parents=True)
    (docs / ".git").mkdir(parents=True)

    (docs / "index.md").write_text("# Index\n\n## Intro\n\nHome.\n", encoding="utf-8")
    (docs / ".hidden.md").write_text("# Hidden\n", encoding="utf-8")
    (docs / "raw.txt").write_text("not markdown", encoding="utf-8")
    (docs / "papers" / "flash.md").write_text(
        "# FlashAttention\n\n## Forward计算\n\n### 内层计算\n\nDetails.\n\n## Backward\n\nGrad.\n",
        encoding="utf-8",
    )
    (docs / "papers" / "sub" / "deep.md").write_text("# Deep\n\n## Sec\n\nBody.\n", encoding="utf-8")
    (docs / "notes" / "cuda.md").write_text("# CUDA\n", encoding="utf-8")
    (docs / "notes" / "fenced.md").write_text(
        "---\ntitle: Fenced\n---\n# Fenced Doc\n\n## Real Sec\n\n```bash\n# fake comment\n## fake heading\n```\n\n### Inner\n\nText.\n",
        encoding="utf-8",
    )
    return vault


# ---------------------------------------------------------------------------
# 1. Vault path completion & context resolution
# ---------------------------------------------------------------------------


def test_complete_vault_paths_tree_prefixes_and_filters(tmp_path: Path) -> None:
    vault = _seed_sample_vault(tmp_path / "v1")

    # Root listing: sorted dirs first, then .md files; excludes ignored & hidden & non-.md
    assert complete_vault_paths(vault, "") == ["notes/", "papers/", "index.md"]
    assert complete_vault_paths(vault, "pa") == ["papers/"]
    assert complete_vault_paths(vault, "papers") == ["papers/"]
    assert complete_vault_paths(vault, "papers/") == ["papers/sub/", "papers/flash.md"]
    assert complete_vault_paths(vault, "papers/fl") == ["papers/flash.md"]
    assert complete_vault_paths(vault, "papers/sub/") == ["papers/sub/deep.md"]

    # Preserves optional leading docs/ and ./ prefixes for Typer's startswith filter
    assert complete_vault_paths(vault, "docs/") == ["docs/notes/", "docs/papers/", "docs/index.md"]
    assert complete_vault_paths(vault, "docs/pa") == ["docs/papers/"]
    assert complete_vault_paths(vault, "./pa") == ["./papers/"]
    assert complete_vault_paths(vault, "./papers/fl") == ["./papers/flash.md"]

    # Directory-only mode and subdir mode (used by write --dir)
    assert complete_vault_paths(vault, "", include_files=False) == ["notes/", "papers/"]
    assert complete_vault_paths(vault, "", subdir="papers") == ["sub/", "flash.md"]
    assert complete_vault_paths(vault, "docs/", subdir="papers") == []

    # Invalid/unsafe/missing paths all return []
    assert complete_vault_paths(vault, "/etc/") == []
    assert complete_vault_paths(vault, "../") == []
    assert complete_vault_paths(vault, "papers/..") == []
    assert complete_vault_paths(vault, ".obsidian/") == []
    assert complete_vault_paths(vault, "attachments/") == []
    assert complete_vault_paths(vault, "nonexistent/") == []
    assert complete_vault_paths(vault, "", subdir="../etc") == []
    assert complete_vault_paths(vault, "", subdir=".") == []
    assert complete_vault_paths(vault, "", subdir="missing") == []
    assert complete_vault_paths(tmp_path / "no_vault", "") == []


def test_complete_vault_paths_handles_scandir_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = _seed_sample_vault(tmp_path / "v_err")

    def _boom(_path: Any) -> Any:
        raise OSError("permission denied")

    monkeypatch.setattr(os, "scandir", _boom)
    assert complete_vault_paths(vault, "") == []
    assert complete_media_bucket(SimpleNamespace(params={"output": vault}), "") == []  # type: ignore[arg-type]


def test_resolve_completion_vault_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1 = tmp_path / "v1"
    v2 = tmp_path / "v2"
    monkeypatch.setenv("AIWIKI_VAULT", str(v2))

    assert resolve_completion_vault(None) == v2
    assert resolve_completion_vault(SimpleNamespace(params={"output": v1})) == v1  # type: ignore[arg-type]
    assert resolve_completion_vault(SimpleNamespace(params={"output": str(v1)})) == v1  # type: ignore[arg-type]
    assert resolve_completion_vault(SimpleNamespace(params={"output": "   "})) == v2  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Direct callback unit tests
# ---------------------------------------------------------------------------


def test_callbacks_sections_buckets_and_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = _seed_sample_vault(tmp_path / "v_cb")

    # Section completion
    ctx_ok = SimpleNamespace(params={"output": vault, "path": "papers/flash.md"})
    assert complete_doc_section(ctx_ok, "") == [  # type: ignore[arg-type]
        "Forward计算",
        "Forward计算 > 内层计算",
        "Backward",
    ]
    assert complete_doc_section(ctx_ok, "Forward") == [  # type: ignore[arg-type]
        "Forward计算",
        "Forward计算 > 内层计算",
    ]

    # Missing/invalid/unreadable path for section completion
    assert complete_doc_section(SimpleNamespace(params={"output": vault}), "") == []  # type: ignore[arg-type]
    assert complete_doc_section(SimpleNamespace(params={"output": vault, "path": "missing.md"}), "") == []  # type: ignore[arg-type]
    assert complete_doc_section(SimpleNamespace(params={"output": vault, "path": "../bad.md"}), "") == []  # type: ignore[arg-type]

    # Media bucket completion
    assert complete_media_bucket(SimpleNamespace(params={"output": vault}), "") == [  # type: ignore[arg-type]
        "cuda-guide",
        "flash-attn",
    ]
    assert complete_media_bucket(SimpleNamespace(params={"output": vault}), "fl") == ["flash-attn"]  # type: ignore[arg-type]
    assert complete_media_bucket(SimpleNamespace(params={"output": tmp_path / "empty"}), "") == []  # type: ignore[arg-type]

    # Write & dir callbacks
    assert complete_vault_doc_path(SimpleNamespace(params={"output": vault}), "no") == ["notes/"]  # type: ignore[arg-type]
    assert complete_vault_dir_path(SimpleNamespace(params={"output": vault}), "") == ["notes/", "papers/"]  # type: ignore[arg-type]
    assert complete_write_doc_path(
        SimpleNamespace(params={"output": vault, "directory": "papers"}), ""  # type: ignore[arg-type]
    ) == ["sub/", "flash.md"]

    # Choice callbacks
    assert complete_search_mode("hy") == ["hybrid"]
    assert complete_agent_target("agy") == ["agy-global", "agy-workspace"]
    assert complete_session_format("c") == ["claude"]
    assert complete_shell_name("z") == ["zsh"]

    # Script & shell detection helpers
    assert get_completion_script("bash") == BASH_COMPLETION_SCRIPT
    assert get_completion_script("ZSH") == ZSH_COMPLETION_SCRIPT
    with pytest.raises(ValueError, match="Unsupported shell"):
        get_completion_script("fish")

    monkeypatch.setenv("SHELL", "/bin/zsh")
    assert detect_shell() == "zsh"
    monkeypatch.setenv("SHELL", "/usr/local/bin/fish")
    assert detect_shell() == "bash"
    monkeypatch.delenv("SHELL", raising=False)
    assert detect_shell() == "bash"


# ---------------------------------------------------------------------------
# 3. Typer BashComplete & ZshComplete end-to-end tests
# ---------------------------------------------------------------------------


def test_typer_bash_and_zsh_complete_all_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = _seed_sample_vault(tmp_path / "v_cli")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("AIWIKI_VAULT", str(vault))

    cli = typer.main.get_command(app)
    bc = BashComplete(cli, {}, "aiwiki", "_AIWIKI_COMPLETE")
    zc = ZshComplete(cli, {}, "aiwiki", "_AIWIKI_COMPLETE")

    # Top-level and nested subcommands
    top_cmds = [c.value for c in bc.get_completions([], "")]
    assert {"outline", "read", "write", "index", "completion", "hooks"}.issubset(top_cmds)
    assert [c.value for c in bc.get_completions([], "comp")] == ["completion"]
    assert [c.value for c in bc.get_completions(["completion"], "")] == ["bash", "zsh", "install"]
    assert [c.value for c in bc.get_completions(["hooks"], "in")] == ["install-agent", "install"]

    # outline / read / write / index via env AIWIKI_VAULT
    assert [c.value for c in bc.get_completions(["outline"], "")] == ["notes/", "papers/", "index.md"]
    assert [c.value for c in bc.get_completions(["outline"], "pa")] == ["papers/"]
    assert [c.value for c in bc.get_completions(["outline"], "papers/")] == ["papers/sub/", "papers/flash.md"]
    assert [c.value for c in bc.get_completions(["read"], "papers/fl")] == ["papers/flash.md"]
    assert [c.value for c in bc.get_completions(["read", "papers/flash.md", "-s"], "")] == [
        "Forward计算",
        "Forward计算 > 内层计算",
        "Backward",
    ]
    assert [c.value for c in bc.get_completions(["write"], "no")] == ["notes/"]
    assert [c.value for c in bc.get_completions(["write", "-d", "papers"], "")] == ["sub/", "flash.md"]
    assert [c.value for c in bc.get_completions(["write", "-s"], "papers/fl")] == ["papers/flash.md"]
    assert [c.value for c in bc.get_completions(["write", "-d"], "")] == ["notes/", "papers/"]
    assert [c.value for c in bc.get_completions(["index", "-p"], "papers/")] == [
        "papers/sub/",
        "papers/flash.md",
    ]
    assert [
        c.value for c in bc.get_completions(["index", "-p", "papers/flash.md", "--path"], "no")
    ] == ["notes/"]

    # Explicit -o / -V overrides AIWIKI_VAULT
    other_vault = tmp_path / "v_other"
    (other_vault / "docs" / "guides").mkdir(parents=True)
    (other_vault / "docs" / "guides" / "start.md").write_text("# Start\n", encoding="utf-8")
    assert [c.value for c in bc.get_completions(["outline", "-o", str(other_vault)], "")] == ["guides/"]
    assert [c.value for c in bc.get_completions(["read", "-V", str(other_vault)], "guides/")] == [
        "guides/start.md"
    ]

    # catalog, search, media put, hooks, session-start
    assert [c.value for c in bc.get_completions(["catalog", "-p"], "")] == ["notes/", "papers/"]
    assert [c.value for c in bc.get_completions(["search", "-m"], "")] == ["hybrid", "semantic", "keyword"]
    assert [c.value for c in bc.get_completions(["search", "-p"], "pa")] == ["papers/"]
    assert [c.value for c in bc.get_completions(["media", "put", "img.png", "-b"], "")] == [
        "cuda-guide",
        "flash-attn",
    ]
    assert [c.value for c in bc.get_completions(["hooks", "install-agent", "-t"], "cl")] == [
        "claude-global",
        "claude-workspace",
    ]
    assert [c.value for c in bc.get_completions(["session-start", "-f"], "")] == ["agy", "claude", "plain"]

    # ZshComplete integration
    monkeypatch.setenv("_TYPER_COMPLETE_ARGS", "aiwiki outline papers/")
    zsh_out = zc.complete()
    assert '"papers/sub/"' in zsh_out and '"papers/flash.md"' in zsh_out


# ---------------------------------------------------------------------------
# 4. Pure-shell script parity, syntax, real /bin/bash & /bin/zsh, and speed
# ---------------------------------------------------------------------------


def test_shell_scripts_cli_parity_and_syntax(tmp_path: Path) -> None:
    cli = typer.main.get_command(app)

    def _collect(cmd: Any, prefix: str = "") -> list[tuple[str, list[str]]]:
        items: list[tuple[str, list[str]]] = []
        opts: list[str] = []
        for param in cmd.params:
            if param.param_type_name == "option":
                opts.extend(param.opts)
                if getattr(param, "secondary_opts", None):
                    opts.extend(param.secondary_opts)
        items.append((prefix, opts))
        if hasattr(cmd, "commands"):
            for name, sub in cmd.commands.items():
                items.extend(_collect(sub, f"{prefix} {name}".strip()))
        return items

    for full_cmd, opts in _collect(cli):
        if full_cmd:
            for part in full_cmd.split():
                assert part in BASH_COMPLETION_SCRIPT, f"Missing {part!r} in Bash script"
                assert part in ZSH_COMPLETION_SCRIPT, f"Missing {part!r} in Zsh script"
        for opt in opts:
            assert opt in BASH_COMPLETION_SCRIPT, f"Missing {opt!r} ({full_cmd}) in Bash script"
            assert opt in ZSH_COMPLETION_SCRIPT, f"Missing {opt!r} ({full_cmd}) in Zsh script"

    bash_script = tmp_path / "aiwiki.bash"
    bash_script.write_text(BASH_COMPLETION_SCRIPT + "\n", encoding="utf-8")
    bash_syn = subprocess.run(["/bin/bash", "-n", str(bash_script)], capture_output=True, text=True)
    assert bash_syn.returncode == 0, bash_syn.stderr

    if Path("/bin/zsh").exists():
        zsh_script = tmp_path / "_aiwiki"
        zsh_script.write_text(ZSH_COMPLETION_SCRIPT + "\n", encoding="utf-8")
        zsh_syn = subprocess.run(["/bin/zsh", "-n", str(zsh_script)], capture_output=True, text=True)
        assert zsh_syn.returncode == 0, zsh_syn.stderr


def test_real_bash_completion_script_behavior_and_speed(tmp_path: Path) -> None:
    vault = _seed_sample_vault(tmp_path / "v_bash")
    other_vault = tmp_path / "v_other"
    (other_vault / "docs" / "guides").mkdir(parents=True)
    (other_vault / "docs" / "guides" / "start.md").write_text("# Start\n", encoding="utf-8")

    auto_vault = tmp_path / "v_auto"
    (auto_vault / ".aiwiki").mkdir(parents=True)
    (auto_vault / "docs" / "auto").mkdir(parents=True)
    (auto_vault / "docs" / "auto" / "note.md").write_text("# Auto\n", encoding="utf-8")
    auto_subdir = auto_vault / "docs" / "auto"

    script_file = tmp_path / "aiwiki.bash"
    script_file.write_text(BASH_COMPLETION_SCRIPT + "\n", encoding="utf-8")

    bash_probe = f"""
source "{script_file}"

run_comp() {{
    local label="$1"
    local cword="$2"
    shift 2
    COMP_WORDS=("$@")
    COMP_CWORD="$cword"
    _aiwiki_completion aiwiki
    printf '=== %s ===\\n' "$label"
    local item
    if (( ${{#COMPREPLY[@]}} )); then
        for item in "${{COMPREPLY[@]}}"; do
            printf 'ITEM=[%s]\\n' "$item"
        done
    fi
}}

run_comp SUBCMD 1 aiwiki out
run_comp HOOKS_SUB 2 aiwiki hooks in
run_comp COMP_SUB 2 aiwiki completion ""
run_comp MEDIA_SUB 2 aiwiki media ""
run_comp ROOT_FLAGS 1 aiwiki --
run_comp OUTLINE_ROOT 2 aiwiki outline ""
run_comp OUTLINE_DIR 2 aiwiki outline pa
run_comp OUTLINE_INDIR 2 aiwiki outline papers/
run_comp OUTLINE_SUB 2 aiwiki outline papers/sub/
run_comp OUTLINE_DOCS 2 aiwiki outline docs/pa
run_comp OUTLINE_DOT 2 aiwiki outline ./pa
run_comp OUTLINE_OTHER_V 4 aiwiki outline -o "{other_vault}" ""
run_comp OUTLINE_FLAGS 3 aiwiki outline --auto-index --
run_comp OUTLINE_TRAV 2 aiwiki outline ../
run_comp OUTLINE_OBS 2 aiwiki outline .obsidian/
run_comp OUTLINE_ATT 2 aiwiki outline attachments/
run_comp READ_SEC 4 aiwiki read papers/flash.md -s ""
run_comp READ_FENCED 4 aiwiki read notes/fenced.md -s ""
run_comp WRITE_DIR_ARG 4 aiwiki write -d papers ""
run_comp WRITE_SLUG 3 aiwiki write -s papers/fl
run_comp WRITE_DIR_OPT 3 aiwiki write -d ""
run_comp INDEX_PATH 3 aiwiki index -p papers/fl
run_comp INDEX_EQ_SPLIT 4 aiwiki index --path = pa
run_comp INDEX_EQ_JOINED 2 aiwiki index --path=pa
run_comp INDEX_REPEAT 5 aiwiki index -p papers/flash.md --path no
run_comp CATALOG_PRE 3 aiwiki catalog -p ""
run_comp SEARCH_MODE 3 aiwiki search -m ""
run_comp SEARCH_PRE 3 aiwiki search -p pa
run_comp MEDIA_BUCKET 5 aiwiki media put img.png -b ""
run_comp HOOKS_TARGET 4 aiwiki hooks install-agent -t cl
run_comp SESSION_FMT 3 aiwiki session-start -f ""
run_comp COMP_SHELL 4 aiwiki completion install -s ""
"""
    env = os.environ.copy()
    env["AIWIKI_VAULT"] = str(vault)
    proc = subprocess.run(["/bin/bash", "-c", bash_probe], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    sections: dict[str, list[str]] = {}
    cur_label = ""
    for line in proc.stdout.splitlines():
        if line.startswith("=== ") and line.endswith(" ==="):
            cur_label = line[4:-4]
            sections[cur_label] = []
        elif line.startswith("ITEM=[") and line.endswith("]"):
            sections[cur_label].append(line[6:-1])

    assert any(x.startswith("outline") for x in sections["SUBCMD"])
    assert set(sections["HOOKS_SUB"]) == {"install-agent", "install"}
    assert set(sections["COMP_SUB"]) == {"bash", "zsh", "install"}
    assert [x.strip() for x in sections["MEDIA_SUB"]] == ["put"]
    assert {"--install-completion", "--show-completion", "--help"}.issubset(sections["ROOT_FLAGS"])
    assert sections["OUTLINE_ROOT"] == ["notes/", "papers/", "index.md"]
    assert sections["OUTLINE_DIR"] == ["papers/"]  # no trailing space!
    assert sections["OUTLINE_INDIR"] == ["papers/sub/", "papers/flash.md"]
    assert [x.strip() for x in sections["OUTLINE_SUB"]] == ["papers/sub/deep.md"]
    assert sections["OUTLINE_DOCS"] == ["docs/papers/"]
    assert sections["OUTLINE_DOT"] == ["./papers/"]
    assert sections["OUTLINE_OTHER_V"] == ["guides/"]
    assert "--auto-index" in sections["OUTLINE_FLAGS"] and "--json" in sections["OUTLINE_FLAGS"]
    assert sections["OUTLINE_TRAV"] == []
    assert sections["OUTLINE_OBS"] == []
    assert sections["OUTLINE_ATT"] == []
    assert sections["READ_SEC"] == ["Forward计算", "Forward计算 > 内层计算", "Backward"]
    assert sections["READ_FENCED"] == ["Real Sec", "Real Sec > Inner"]
    assert sections["WRITE_DIR_ARG"] == ["sub/", "flash.md"]
    assert [x.strip() for x in sections["WRITE_SLUG"]] == ["papers/flash.md"]
    assert sections["WRITE_DIR_OPT"] == ["notes/", "papers/"]
    assert [x.strip() for x in sections["INDEX_PATH"]] == ["papers/flash.md"]
    assert sections["INDEX_EQ_SPLIT"] == ["papers/"]
    assert sections["INDEX_EQ_JOINED"] == ["--path=papers/"]
    assert sections["INDEX_REPEAT"] == ["notes/"]
    assert sections["CATALOG_PRE"] == ["notes/", "papers/"]
    assert sections["SEARCH_MODE"] == ["hybrid", "semantic", "keyword"]
    assert sections["SEARCH_PRE"] == ["papers/"]
    assert sections["MEDIA_BUCKET"] == ["cuda-guide", "flash-attn"]
    assert sections["HOOKS_TARGET"] == ["claude-global", "claude-workspace"]
    assert sections["SESSION_FMT"] == ["agy", "claude", "plain"]
    assert sections["COMP_SHELL"] == ["bash", "zsh"]

    # Upward .aiwiki/ auto-detection when AIWIKI_VAULT is unset
    auto_env = {k: v for k, v in os.environ.items() if k not in ("AIWIKI_VAULT", "AIWIKI_VAULT_ROOT")}
    auto_proc = subprocess.run(
        [
            "/bin/bash",
            "-c",
            f'source "{script_file}"; COMP_WORDS=(aiwiki outline ""); COMP_CWORD=2; _aiwiki_completion aiwiki; printf "%s\\n" "${{COMPREPLY[@]}}"',
        ],
        cwd=str(auto_subdir),
        env=auto_env,
        capture_output=True,
        text=True,
    )
    assert auto_proc.returncode == 0, auto_proc.stderr
    assert auto_proc.stdout.strip().splitlines() == ["auto/"]

    # Speed test: 20 completions in one bash process must complete in < 0.5s
    speed_script = (
        f'source "{script_file}"\n'
        'for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do\n'
        '  COMP_WORDS=(aiwiki outline papers/)\n'
        '  COMP_CWORD=2\n'
        '  _aiwiki_completion aiwiki\n'
        'done\n'
    )
    t0 = time.monotonic()
    sp = subprocess.run(["/bin/bash", "-c", speed_script], env=env, capture_output=True, text=True)
    elapsed = time.monotonic() - t0
    assert sp.returncode == 0, sp.stderr
    assert elapsed < 0.5, f"20 completions took too long: {elapsed:.3f}s"


def test_real_zsh_completion_script_functions(tmp_path: Path) -> None:
    if not Path("/bin/zsh").exists():  # pragma: no cover
        pytest.skip("/bin/zsh not available")

    vault = _seed_sample_vault(tmp_path / "v_zsh")
    zsh_script = tmp_path / "_aiwiki"
    zsh_script.write_text(ZSH_COMPLETION_SCRIPT + "\n", encoding="utf-8")

    # Stub compdef/compadd/_describe/_files to verify pure-Zsh vault & section helpers directly
    zsh_probe = f"""
compdef() {{ :; }}
source "{zsh_script}"
typeset -a CAPTURED
compadd() {{
  local arg
  while (( $# )); do
    case "$1" in
      -Q|-a) shift ;;
      -qS) shift 2 ;;
      --) shift; break ;;
      -*) shift ;;
      *) break ;;
    esac
  done
  if (( $# == 1 )) && [[ "${{(P)1+x}}" != "" ]]; then
    CAPTURED+=("${{(@P)1}}")
  else
    CAPTURED+=("$@")
  fi
}}
_aiwiki_zsh_resolve_vault_test() {{
  local words CURRENT=3 REPLY=""
  words=(aiwiki outline "")
  _aiwiki_zsh_resolve_vault
  print -r -- "VAULT=$REPLY"
}}
_aiwiki_zsh_resolve_vault_test
CAPTURED=()
_aiwiki_zsh_complete_vault_paths "papers/" 1 "" "" "{vault}"
print -r -- "PATHS=${{(j:,:)CAPTURED}}"
CAPTURED=()
_aiwiki_zsh_complete_doc_sections "" "notes/fenced.md" "{vault}"
print -r -- "SECTIONS=${{(j:,:)CAPTURED}}"
"""
    env = os.environ.copy()
    env["AIWIKI_VAULT"] = str(vault)
    proc = subprocess.run(["/bin/zsh", "-c", zsh_probe], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert f"VAULT={vault}" in proc.stdout
    assert "PATHS=papers/sub/,papers/flash.md" in proc.stdout
    assert "SECTIONS=Real Sec,Real Sec > Inner" in proc.stdout


# ---------------------------------------------------------------------------
# 5. `aiwiki completion` CLI & installer tests
# ---------------------------------------------------------------------------


def test_completion_cli_and_installer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    r_bash = runner.invoke(app, ["completion", "bash"])
    assert r_bash.exit_code == 0
    assert "_aiwiki_completion" in r_bash.output

    r_zsh = runner.invoke(app, ["completion", "zsh"])
    assert r_zsh.exit_code == 0
    assert "#compdef aiwiki" in r_zsh.output

    # Install bash (also tests rc file without trailing newline)
    bashrc = fake_home / ".bashrc"
    bashrc.write_text("export FOO=1", encoding="utf-8")
    r_inst_bash = runner.invoke(app, ["completion", "install", "--shell", "bash"])
    assert r_inst_bash.exit_code == 0
    assert "已安装 bash 自动补全脚本" in " ".join(r_inst_bash.output.split())
    assert (fake_home / ".bash_completions" / "aiwiki.sh").is_file()
    assert f'source "{fake_home / ".bash_completions" / "aiwiki.sh"}"' in bashrc.read_text(encoding="utf-8")

    # Idempotent reinstall reports rc_updated=False
    r_inst_bash_again = runner.invoke(app, ["completion", "install", "--shell", "bash", "--json"])
    assert r_inst_bash_again.exit_code == 0
    payload = json.loads(r_inst_bash_again.output)
    assert payload["shell"] == "bash"
    assert payload["rc_updated"] is False

    # Auto-detect zsh from $SHELL with custom --rc-file
    custom_zshrc = tmp_path / "custom.zshrc"
    monkeypatch.setenv("SHELL", "/bin/zsh")
    r_inst_zsh = runner.invoke(app, ["completion", "install", "--rc-file", str(custom_zshrc)])
    assert r_inst_zsh.exit_code == 0
    assert (fake_home / ".zfunc" / "_aiwiki").is_file()
    assert "fpath+=~/.zfunc; autoload -Uz compinit; compinit" in custom_zshrc.read_text(encoding="utf-8")

    # Unsupported shell errors (normal & --json)
    r_bad = runner.invoke(app, ["completion", "install", "--shell", "fish"])
    assert r_bad.exit_code == 1
    r_bad_json = runner.invoke(app, ["completion", "install", "--shell", "fish", "--json"])
    assert r_bad_json.exit_code == 1
    assert json.loads(r_bad_json.output)["ok"] is False

    # Direct installer helper unit check
    res = install_shell_completion("bash", home=fake_home, rc_file=tmp_path / "rc2")
    assert res["rc_updated"] is True
