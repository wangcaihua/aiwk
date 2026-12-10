"""Tests for writer patch semantics, per-doc write locks, optimistic concurrency, and CLI handling."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date
import fcntl
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Iterator

import pytest
from typer.testing import CliRunner

from aiwiki.cli import app
from aiwiki.errors import DocumentConflictError, InvalidDocPathError, VaultNotInitializedError
from aiwiki.fs_utils import sha256_text
from aiwiki.vault import write_markdown

runner = CliRunner()


# ---------------------------------------------------------------------------
# B4a: updated_at refresh on patch
# ---------------------------------------------------------------------------


def test_patch_refreshes_stale_updated_at_and_respects_explicit(temp_vault: Path) -> None:
    today = date.today().isoformat()

    res_init = write_markdown(
        temp_vault,
        "notes/dated.md",
        "# Dated Note\n\n## Alpha\n\nOriginal.\n",
        frontmatter={"updated_at": "2020-01-01", "tags": ["keep"]},
        auto_index=False,
    )
    assert res_init["frontmatter"]["updated_at"] == "2020-01-01"

    # Patch without explicit updated_at must refresh to today
    res_p1 = write_markdown(
        temp_vault,
        "notes/dated.md",
        "## Alpha\n\nPatched.\n",
        patch=True,
        auto_index=False,
    )
    assert res_p1["frontmatter"]["updated_at"] == today
    assert res_p1["frontmatter"]["tags"] == ["keep"]

    # Patch with explicit updated_at in frontmatter arg is respected
    res_p2 = write_markdown(
        temp_vault,
        "notes/dated.md",
        "## Alpha\n\nPatched again.\n",
        frontmatter={"updated_at": "2024-05-06"},
        patch=True,
        auto_index=False,
    )
    assert res_p2["frontmatter"]["updated_at"] == "2024-05-06"

    # Patch with explicit updated_at in content frontmatter is respected
    res_p3 = write_markdown(
        temp_vault,
        "notes/dated.md",
        "---\nupdated_at: 2023-11-12\n---\n\n## Alpha\n\nPatched third time.\n",
        patch=True,
        auto_index=False,
    )
    assert res_p3["frontmatter"]["updated_at"] == "2023-11-12"


# ---------------------------------------------------------------------------
# B4b: Preamble preservation & update on patch
# ---------------------------------------------------------------------------


def test_patch_preserves_or_replaces_preamble_and_h1(temp_vault: Path) -> None:
    write_markdown(
        temp_vault,
        "notes/preamble.md",
        "# Original Title\n\nOld intro paragraph.\n\n## SecA\n\nBody A1.\n\n## SecB\n\nBody B1.\n",
        auto_index=False,
    )

    # Patch preamble without H1 + H2 section: preserves existing H1, replaces intro below it
    res1 = write_markdown(
        temp_vault,
        "notes/preamble.md",
        "New intro paragraph.\n\n## SecA\n\nBody A2.\n",
        patch=True,
        auto_index=False,
    )
    text1 = Path(res1["abs_path"]).read_text(encoding="utf-8")
    assert "# Original Title\n\nNew intro paragraph.\n\n## SecA" in text1
    assert "Old intro paragraph." not in text1
    assert "Body A2." in text1
    assert "Body B1." in text1

    # Patch preamble WITH H1: replaces the entire preamble (including old H1)
    res2 = write_markdown(
        temp_vault,
        "notes/preamble.md",
        "# Replaced Title\n\nBrand new intro.\n\n## SecB\n\nBody B2.\n",
        patch=True,
        auto_index=False,
    )
    text2 = Path(res2["abs_path"]).read_text(encoding="utf-8")
    assert "# Original Title" not in text2
    assert "# Replaced Title\n\nBrand new intro.\n\n## SecA" in text2
    assert "Body A2." in text2
    assert "Body B2." in text2

    # Code-fence `# comment` inside patch preamble is NOT treated as H1
    res3 = write_markdown(
        temp_vault,
        "notes/preamble.md",
        "Intro with fence:\n\n```python\n# not an H1\n```\n\n## SecA\n\nBody A3.\n",
        patch=True,
        auto_index=False,
    )
    text3 = Path(res3["abs_path"]).read_text(encoding="utf-8")
    assert "# Replaced Title\n\nIntro with fence:" in text3
    assert "# not an H1" in text3

    # Existing doc without H1 gets preamble replaced cleanly when patch has non-H1 preamble
    write_markdown(
        temp_vault,
        "notes/no-h1.md",
        "Plain old intro.\n\n## Only\n\nV1.\n",
        auto_index=False,
    )
    res4 = write_markdown(
        temp_vault,
        "notes/no-h1.md",
        "Plain new intro.\n\n## Only\n\nV2.\n",
        patch=True,
        auto_index=False,
    )
    text4 = Path(res4["abs_path"]).read_text(encoding="utf-8")
    assert "Plain old intro." not in text4
    assert "Plain new intro.\n\n## Only\n\nV2." in text4


# ---------------------------------------------------------------------------
# B4c: Duplicate H2 preservation on patch
# ---------------------------------------------------------------------------


def test_patch_preserves_and_targets_duplicate_h2_by_occurrence(temp_vault: Path) -> None:
    write_markdown(
        temp_vault,
        "notes/dup-h2.md",
        (
            "# Duplicate H2s\n\n"
            "## Notes\n\nFirst notes.\n\n"
            "## Middle\n\nMiddle body.\n\n"
            "## Notes\n\nSecond notes.\n"
        ),
        auto_index=False,
    )

    # Patching only one ## Notes updates the 1st occurrence and preserves the 2nd
    res1 = write_markdown(
        temp_vault,
        "notes/dup-h2.md",
        "## Notes\n\nFirst notes updated.\n",
        patch=True,
        auto_index=False,
    )
    text1 = Path(res1["abs_path"]).read_text(encoding="utf-8")
    assert text1.count("## Notes") == 2
    assert "First notes updated." in text1
    assert "First notes.\n" not in text1
    assert "Second notes." in text1
    assert "Middle body." in text1

    # Patching two ## Notes updates both occurrences in order without collapsing
    res2 = write_markdown(
        temp_vault,
        "notes/dup-h2.md",
        "## Notes\n\nFirst v2.\n\n## Notes\n\nSecond v2.\n",
        patch=True,
        auto_index=False,
    )
    text2 = Path(res2["abs_path"]).read_text(encoding="utf-8")
    assert text2.count("## Notes") == 2
    assert text2.index("First v2.") < text2.index("Middle body.") < text2.index("Second v2.")

    # Patching a 3rd ## Notes appends the 3rd occurrence while keeping the first two
    res3 = write_markdown(
        temp_vault,
        "notes/dup-h2.md",
        "## Notes\n\nFirst v3.\n\n## notes\n\nSecond v3.\n\n## Notes\n\nThird v1.\n",
        patch=True,
        auto_index=False,
    )
    text3 = Path(res3["abs_path"]).read_text(encoding="utf-8")
    assert text3.lower().count("## notes") == 3
    assert "First v3." in text3
    assert "Second v3." in text3
    assert "Third v1." in text3

    # Doc with NO preamble and duplicate H2s preserves empty preamble cleanly
    write_markdown(
        temp_vault,
        "notes/no-preamble-dup.md",
        "## Item\n\nOne.\n\n## Item\n\nTwo.\n",
        auto_index=False,
    )
    res4 = write_markdown(
        temp_vault,
        "notes/no-preamble-dup.md",
        "## Item\n\nOne updated.\n",
        patch=True,
        auto_index=False,
    )
    text4 = Path(res4["abs_path"]).read_text(encoding="utf-8")
    assert "## Item\n\nOne updated.\n\n## Item\n\nTwo.\n" in text4


# ---------------------------------------------------------------------------
# B5a: Lock ALL writes (patch=False and patch=True)
# ---------------------------------------------------------------------------


def test_full_write_acquires_per_doc_lock_and_respects_flock_contention(
    temp_vault: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aiwiki.vault.writer as writer_mod

    acquired_locks: list[Path] = []
    orig_lock = writer_mod.file_lock

    @contextmanager
    def spy_lock(lock_path: Path, *, blocking: bool = True, timeout: float = 60.0) -> Iterator[bool]:
        acquired_locks.append(lock_path)
        with orig_lock(lock_path, blocking=blocking, timeout=timeout) as ok:
            yield ok

    monkeypatch.setattr(writer_mod, "file_lock", spy_lock)

    res = write_markdown(
        temp_vault,
        "notes/locked.md",
        "# Locked\n\nFull write body.\n",
        patch=False,
        auto_index=False,
    )
    assert res["written"] is True
    assert len(acquired_locks) == 1
    expected_lock = temp_vault / ".aiwiki" / "locks" / f"{sha256_text('notes/locked.md')[:16]}.lock"
    assert acquired_locks[0] == expected_lock

    # Contention test: hold real OS flock on expected_lock and force short timeout -> TimeoutError
    @contextmanager
    def short_timeout_lock(
        lock_path: Path, *, blocking: bool = True, timeout: float = 60.0
    ) -> Iterator[bool]:
        with orig_lock(lock_path, blocking=blocking, timeout=0.05) as ok:
            yield ok

    monkeypatch.setattr(writer_mod, "file_lock", short_timeout_lock)
    expected_lock.parent.mkdir(parents=True, exist_ok=True)
    with open(expected_lock, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with pytest.raises(TimeoutError):
                write_markdown(
                    temp_vault,
                    "notes/locked.md",
                    "# Locked\n\nShould timeout.\n",
                    patch=False,
                    auto_index=False,
                )
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# B5b: Optimistic concurrency if_match
# ---------------------------------------------------------------------------


def test_if_match_exact_prefix_create_only_and_conflicts(temp_vault: Path) -> None:
    # Create only succeeds with if_match="none" or "" when target is missing
    res_new = write_markdown(
        temp_vault,
        "notes/occ.md",
        "# OCC\n\n## S1\n\nv1\n",
        if_match="none",
        auto_index=False,
    )
    sha1 = res_new["sha256"]

    # Missing file with non-empty/non-'none' if_match raises DocumentConflictError
    with pytest.raises(DocumentConflictError) as exc_missing:
        write_markdown(
            temp_vault,
            "notes/does-not-exist.md",
            "# Missing\n",
            if_match="deadbeef",
            auto_index=False,
        )
    assert exc_missing.value.doc_path == "notes/does-not-exist.md"
    assert exc_missing.value.expected_sha == "deadbeef"
    assert exc_missing.value.actual_sha is None
    assert not (temp_vault / "docs" / "notes" / "does-not-exist.md").exists()

    # Exact SHA-256 match succeeds
    res2 = write_markdown(
        temp_vault,
        "notes/occ.md",
        "## S1\n\nv2\n",
        patch=True,
        if_match=sha1,
        auto_index=False,
    )
    sha2 = res2["sha256"]
    assert sha2 != sha1

    # >= 8 char prefix match succeeds
    res3 = write_markdown(
        temp_vault,
        "notes/occ.md",
        "# OCC\n\n## S1\n\nv3\n",
        patch=False,
        if_match=sha2[:8],
        auto_index=False,
    )
    sha3 = res3["sha256"]

    # Too-short prefix (< 8 chars) is rejected even if it matches prefix
    with pytest.raises(DocumentConflictError) as exc_short:
        write_markdown(
            temp_vault,
            "notes/occ.md",
            "# OCC\n\nShould fail\n",
            if_match=sha3[:7],
            auto_index=False,
        )
    assert exc_short.value.actual_sha == sha3
    assert "v3" in Path(res3["abs_path"]).read_text(encoding="utf-8")

    # Mismatched SHA raises DocumentConflictError without modifying file
    with pytest.raises(DocumentConflictError) as exc_mismatch:
        write_markdown(
            temp_vault,
            "notes/occ.md",
            "# OCC\n\nShould fail\n",
            if_match="0" * 64,
            auto_index=False,
        )
    assert exc_mismatch.value.doc_path == "notes/occ.md"
    assert exc_mismatch.value.expected_sha == "0" * 64
    assert exc_mismatch.value.actual_sha == sha3
    assert "v3" in Path(res3["abs_path"]).read_text(encoding="utf-8")

    # Existing file with if_match="none" or "" raises DocumentConflictError
    for sentinel in ("none", ""):
        with pytest.raises(DocumentConflictError) as exc_exists:
            write_markdown(
                temp_vault,
                "notes/occ.md",
                "# OCC\n\nOverwrite fail\n",
                if_match=sentinel,
                auto_index=False,
            )
        assert exc_exists.value.actual_sha == sha3


# ---------------------------------------------------------------------------
# CLI: --if-match and TimeoutError clean handling
# ---------------------------------------------------------------------------


def test_cli_write_if_match_and_timeout_handling(
    temp_vault: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r1 = runner.invoke(
        app,
        [
            "write",
            "-o",
            str(temp_vault),
            "notes/cli-occ.md",
            "--content",
            "# CLI OCC\n\nv1\n",
            "--no-index",
            "--json",
        ],
    )
    assert r1.exit_code == 0
    sha1 = json.loads(r1.output)["sha256"]

    # Succeeds with >=8 char prefix
    r2 = runner.invoke(
        app,
        [
            "write",
            "-o",
            str(temp_vault),
            "notes/cli-occ.md",
            "--content",
            "# CLI OCC\n\nv2\n",
            "--if-match",
            sha1[:12],
            "--no-index",
            "--json",
        ],
    )
    assert r2.exit_code == 0
    sha2 = json.loads(r2.output)["sha256"]
    assert sha2 != sha1

    # Conflict in --json mode emits structured JSON with ok=False and conflict=True
    r_conflict_json = runner.invoke(
        app,
        [
            "write",
            "-o",
            str(temp_vault),
            "notes/cli-occ.md",
            "--content",
            "# CLI OCC\n\nv3\n",
            "--if-match",
            sha1[:12],
            "--no-index",
            "--json",
        ],
    )
    assert r_conflict_json.exit_code == 1
    payload = json.loads(r_conflict_json.output)
    assert payload["ok"] is False
    assert payload["conflict"] is True
    assert payload["actual_sha"] == sha2

    # Conflict in Rich mode exits 1 cleanly
    r_conflict_text = runner.invoke(
        app,
        [
            "write",
            "-o",
            str(temp_vault),
            "notes/cli-occ.md",
            "--content",
            "# CLI OCC\n\nv3\n",
            "--if-match",
            "badsha1234",
            "--no-index",
        ],
    )
    assert r_conflict_text.exit_code == 1
    assert "Document conflict" in r_conflict_text.output

    # TimeoutError in write CLI handler (Rich + JSON)
    import aiwiki.cli.write_cmds as write_cmds

    def _raise_timeout(*_a: Any, **_kw: Any) -> Any:
        raise TimeoutError("Timed out waiting for lock: doc.lock")

    monkeypatch.setattr(write_cmds, "write_markdown", _raise_timeout)
    r_w_to_json = runner.invoke(
        app,
        ["write", "-o", str(temp_vault), "notes/cli-occ.md", "--content", "x", "--json"],
    )
    assert r_w_to_json.exit_code == 1
    assert json.loads(r_w_to_json.output)["ok"] is False
    assert "Timed out waiting for lock" in r_w_to_json.output

    r_w_to_rich = runner.invoke(
        app,
        ["write", "-o", str(temp_vault), "notes/cli-occ.md", "--content", "x"],
    )
    assert r_w_to_rich.exit_code == 1
    assert "Timed out waiting for lock" in r_w_to_rich.output
    monkeypatch.undo()

    # TimeoutError in index CLI handler (Rich + JSON)
    import aiwiki.indexing as idx_pkg

    monkeypatch.setattr(idx_pkg, "index_vault", _raise_timeout)
    r_i_to_json = runner.invoke(app, ["index", "-o", str(temp_vault), "--json"])
    assert r_i_to_json.exit_code == 1
    assert json.loads(r_i_to_json.output)["ok"] is False
    assert "Timed out waiting for lock" in r_i_to_json.output

    r_i_to_rich = runner.invoke(app, ["index", "-o", str(temp_vault)])
    assert r_i_to_rich.exit_code == 1
    assert "Timed out waiting for lock" in r_i_to_rich.output


def test_writer_p0_guards_and_frontmatter_only_patch(
    temp_vault: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Reserved & hidden paths (including docs/ prefix bypass) are rejected
    for bad_path in (
        "docs/attachments/evil.md",
        "docs/.obsidian/evil.md",
        "stylesheets/a.md",
        ".hidden/a.md",
        "notes/.secret.md",
        ".",
    ):
        with pytest.raises(InvalidDocPathError):
            write_markdown(temp_vault, bad_path, "# Bad\n", auto_index=False)

    # 2. Uninitialized vault rejects write_markdown & CLI write without creating docs/ or wiki_out/
    uninit = tmp_path / "uninit_vault"
    uninit.mkdir()
    with pytest.raises(VaultNotInitializedError):
        write_markdown(uninit, "a.md", "# A\n", auto_index=False)
    assert not (uninit / "docs").exists()

    monkeypatch.chdir(uninit)
    monkeypatch.delenv("AIWIKI_VAULT", raising=False)
    monkeypatch.delenv("AIWIKI_VAULT_ROOT", raising=False)
    r_uninit = runner.invoke(app, ["write", "a.md", "--content", "# A\n"])
    assert r_uninit.exit_code == 1
    assert not (uninit / "wiki_out").exists()

    # 3. Frontmatter-only --patch on TTY does not hang or append trailing blank lines
    res_init = write_markdown(
        temp_vault,
        "notes/fm-patch.md",
        "# FM Patch\n\nBody paragraph.\n",
        auto_index=False,
    )
    orig_body = Path(res_init["abs_path"]).read_text(encoding="utf-8").split("---\n", 2)[-1]

    import aiwiki.cli.write_cmds as write_cmds

    def _fail_stdin_read() -> str:
        raise AssertionError("TTY mode must not block on sys.stdin.read()")

    monkeypatch.setattr(
        write_cmds,
        "sys",
        SimpleNamespace(
            stdin=SimpleNamespace(isatty=lambda: True, read=_fail_stdin_read),
            stderr=sys.stderr,
        ),
    )
    r_fm_patch = runner.invoke(
        app,
        [
            "write",
            "-o",
            str(temp_vault),
            "notes/fm-patch.md",
            "--frontmatter-json",
            '{"feishu_doc_token": "tok123"}',
            "--patch",
            "--no-index",
            "--json",
        ],
    )
    assert r_fm_patch.exit_code == 0, r_fm_patch.output
    payload_fm = json.loads(r_fm_patch.output)
    assert payload_fm["frontmatter"]["feishu_doc_token"] == "tok123"
    patched_text = Path(res_init["abs_path"]).read_text(encoding="utf-8")
    assert patched_text.endswith("Body paragraph.\n")
    assert not patched_text.endswith("\n\n")
    assert patched_text.split("---\n", 2)[-1] == orig_body

    # Non-patch TTY call without --file/--content fails fast without reading stdin
    r_tty_missing = runner.invoke(
        app,
        ["write", "-o", str(temp_vault), "notes/fm-patch.md"],
    )
    assert r_tty_missing.exit_code != 0
    monkeypatch.undo()

    # 4. auto_index warnings (with empty failed) must set indexed=False and index_warning
    import aiwiki.indexing as idx_pkg

    monkeypatch.setattr(
        idx_pkg,
        "index_vault",
        lambda *a, **kw: {
            "failed": [],
            "warnings": ["Skipped committing notes/warn-stale.md: file modified on disk."],
        },
    )
    res_warn = write_markdown(
        temp_vault, "notes/warn-stale.md", "# Stale\n\nBody.\n", auto_index=True
    )
    assert res_warn["indexed"] is False
    assert "Skipped committing" in res_warn["index_warning"]
