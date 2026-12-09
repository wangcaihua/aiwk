"""Unit tests for aiwiki.errors, aiwiki.settings, aiwiki.fs_utils, and aiwiki.parsing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import email.utils
import http.client
import io
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any
import urllib.error
import urllib.request

import pytest

from aiwiki import errors, http_utils
from aiwiki.fs_utils import (
    ATTACHMENT_EXTS,
    EXTERNAL_SCHEMES,
    IGNORED_DIRS,
    _unlink_quiet,
    archive_bytes_dedup,
    atomic_write_text,
    download_url_bytes,
    extract_top_dir,
    file_lock,
    git_stdout,
    is_git_worktree,
    is_http_url,
    is_indexable_doc_rel_path,
    iter_indexable_docs,
    load_json_dict,
    make_slug,
    normalize_rel_path,
    relative_md_link,
    resolve_relative_path,
    resolve_vault_doc_path,
    run_git,
    sanitize_segment,
    sha256_bytes,
    sha256_text,
)
from aiwiki.parsing import (
    FoldKind,
    FoldUnit,
    HeadingNode,
    OutlineBlock,
    ParsedDocumentTree,
    ParsedLink,
    compact_display_math,
    extract_links,
    extract_redline_signature,
    has_redline_change,
    iter_lines_with_fence_state,
    normalize_chunk_text,
    normalize_crlf,
    normalize_math,
    normalize_section_text,
    parse_document_tree,
    parse_str_list,
    render_frontmatter,
    replace_frontmatter,
    resolve_section_node,
    scan_headings,
    split_fenced_blocks,
    split_frontmatter,
    split_frontmatter_with_offset,
    strip_code_fences,
)
from aiwiki.settings import (
    IndexingSettings,
    ProviderSettings,
    SearchSettings,
    Settings,
    _clamp_int,
    _coerce_field,
    _load_vault_yaml,
    _merge_dataclass,
    _pos_int,
    _resolve_embed_provider,
    _resolve_llm_provider,
)

_SETTING_ENV_KEYS = (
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
    "AIWIKI_LLM_MAX_TOKENS",
    "AIWIKI_LLM_MAX_RETRIES",
    "AIWIKI_LLM_CONCURRENCY",
    "AIWIKI_EMBED_CONCURRENCY",
    "AIWIKI_EMBED_BATCH_SIZE",
)


@pytest.fixture
def clean_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear settings-related environment variables for deterministic Settings.load() tests."""
    for key in _SETTING_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# aiwiki/errors.py
# ---------------------------------------------------------------------------


def test_error_hierarchy_and_messages() -> None:
    for cls in (
        errors.AmbiguousSectionError,
        errors.SectionNotFoundError,
        errors.InvalidDocPathError,
        errors.VaultNotInitializedError,
        errors.EmbeddingMismatchError,
        errors.ProviderError,
    ):
        assert issubclass(cls, errors.AiwikiError)

    amb = errors.AmbiguousSectionError("Intro", ["A > Intro", "B > Intro"])
    assert amb.query == "Intro"
    assert amb.candidates == ["A > Intro", "B > Intro"]
    assert "Intro" in str(amb)
    assert "A > Intro" in str(amb)

    nf = errors.SectionNotFoundError("Missing", "papers/a.md", ["Overview"])
    assert nf.query == "Missing"
    assert nf.doc_path == "papers/a.md"
    assert nf.available == ["Overview"]
    assert "Missing" in str(nf)
    assert "papers/a.md" in str(nf)
    assert "Overview" in str(nf)


# ---------------------------------------------------------------------------
# aiwiki/settings.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "default", "lo", "hi", "expected"),
    [
        (None, 10, 1, 20, 10),
        ("", 10, 1, 20, 10),
        ("15", 10, 1, 20, 15),
        (-5, 10, 1, 20, 1),
        (999, 10, 1, 20, 20),
        ("not-an-int", 10, 1, 20, 10),
        (object(), 10, 1, 20, 10),
    ],
)
def test_clamp_int(raw: Any, default: int, lo: int, hi: int, expected: int) -> None:
    assert _clamp_int(raw, default, lo, hi) == expected


@pytest.mark.parametrize(
    ("raw", "default", "expected"),
    [
        (None, 2048, 2048),
        ("", 2048, 2048),
        ("1024", 2048, 1024),
        (0, 2048, 2048),
        ("-3", 2048, 2048),
        ("bad", 2048, 2048),
        ([], 2048, 2048),
    ],
)
def test_pos_int(raw: Any, default: int, expected: int) -> None:
    assert _pos_int(raw, default) == expected


@pytest.mark.parametrize(
    ("value", "default", "expected"),
    [
        (None, 5, 5),
        (1, False, True),
        (0, True, False),
        ("42", 10, 42),
        ("bad", 10, 10),
        ("0.75", 0.5, 0.75),
        ("bad", 0.5, 0.5),
        ("  hello  ", "default", "hello"),
        ("   ", "default", "default"),
        ("  ok  ", None, "ok"),
        ("   ", None, None),
        ("ignored", [1, 2], [1, 2]),
    ],
)
def test_coerce_field(value: Any, default: Any, expected: Any) -> None:
    assert _coerce_field(value, default) == expected


def test_merge_dataclass_variants() -> None:
    defaults = _merge_dataclass(IndexingSettings, None)
    assert defaults["min_h3_summary_chars"] == 250

    merged = _merge_dataclass(
        IndexingSettings,
        {"min_h3_summary_chars": "300", "unknown_field": 999},
    )
    assert merged["min_h3_summary_chars"] == 300
    assert "unknown_field" not in merged


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("echo", "echo"),
        ("  FLAKY ", "flaky"),
        ("openai", "openai"),
        ("", "openai"),
        (None, "openai"),
        ("custom-other", "openai"),
    ],
)
def test_resolve_llm_provider(raw: str | None, expected: str) -> None:
    assert _resolve_llm_provider(raw) == expected


@pytest.mark.parametrize(
    ("raw", "embed_model", "expected"),
    [
        ("hash", None, "hash"),
        ("MULTIMODAL", "text-embedding-3-small", "multimodal"),
        ("openai", "doubao-embedding-vision", "openai"),
        ("standard", None, "openai"),
        ("text", None, "openai"),
        (None, "text-embedding-3-large", "openai"),
        ("", "Doubao-Embedding-Text-240715", "openai"),
        ("", "doubao-embedding-large-text", "openai"),
        (None, "BGE-M3", "openai"),
        (None, "doubao-embedding-vision-250615", "multimodal"),
        (None, None, "multimodal"),
    ],
)
def test_resolve_embed_provider(
    raw: str | None, embed_model: str | None, expected: str
) -> None:
    assert _resolve_embed_provider(raw, embed_model) == expected


def test_load_vault_yaml_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _load_vault_yaml(None) == {}
    assert _load_vault_yaml(tmp_path) == {}

    cfg_dir = tmp_path / ".aiwiki"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "config.yaml"

    # Non-dict YAML
    cfg_file.write_text("- item1\n- item2\n", encoding="utf-8")
    assert _load_vault_yaml(tmp_path) == {}

    # Invalid YAML
    cfg_file.write_text("providers:\n  [unclosed\n", encoding="utf-8")
    assert _load_vault_yaml(tmp_path) == {}

    # OSError during read_text
    cfg_file.write_text("providers:\n  llm_model: m\n", encoding="utf-8")
    original_read_text = Path.read_text

    def boom_read(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == cfg_file:
            raise OSError("permission denied")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", boom_read)
    assert _load_vault_yaml(tmp_path) == {}


def test_settings_load_defaults_yaml_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_settings_env: None
) -> None:
    # 1. Pure defaults
    base = Settings.load()
    assert base.providers == ProviderSettings()
    assert base.indexing == IndexingSettings()
    assert base.search == SearchSettings()

    # 2. Vault config.yaml overrides + auto-detection of openai embed_provider
    cfg_dir = tmp_path / ".aiwiki"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.yaml").write_text(
        """
providers:
  base_url: https://yaml.example/v1
  api_key: yaml-key
  llm_model: yaml-llm
  llm_provider: echo
  llm_max_tokens: 2048
  llm_max_retries: 5
  llm_concurrency: 4
  embed_model: text-embedding-3-small
  embed_dims: 1536
  embed_concurrency: 3
  embed_batch_size: 32
indexing:
  min_h3_summary_chars: 120
  minor_edit_similarity_min: 0.91
search:
  default_threshold: 0.42
  title_weight: 3.0
""",
        encoding="utf-8",
    )
    from_yaml = Settings.load(tmp_path)
    assert from_yaml.providers.base_url == "https://yaml.example/v1"
    assert from_yaml.providers.api_key == "yaml-key"
    assert from_yaml.providers.llm_model == "yaml-llm"
    assert from_yaml.providers.llm_provider == "echo"
    assert from_yaml.providers.embed_provider == "openai"
    assert from_yaml.providers.embed_dims == 1536
    assert from_yaml.indexing.min_h3_summary_chars == 120
    assert from_yaml.indexing.minor_edit_similarity_min == pytest.approx(0.91)
    assert from_yaml.search.default_threshold == pytest.approx(0.42)
    assert from_yaml.search.title_weight == pytest.approx(3.0)

    # 3. Config.yaml with explicit providers: null (non-dict)
    (cfg_dir / "config.yaml").write_text("providers: null\n", encoding="utf-8")
    null_prov = Settings.load(tmp_path)
    assert null_prov.providers.embed_provider == "multimodal"

    # 4. Env overrides + clamping + whitespace ignoring
    monkeypatch.setenv("BASE_URL", " https://env.example/v1 ")
    monkeypatch.setenv("API_KEY", "   ")  # whitespace ignored -> keeps default None
    monkeypatch.setenv("LLM_MODEL", "env-llm")
    monkeypatch.setenv("EMBED_MODEL", "bge-large-zh")
    monkeypatch.setenv("AIWIKI_LLM_PROVIDER", "flaky")
    monkeypatch.setenv("AIWIKI_EMBED_PROVIDER", "hash")
    monkeypatch.setenv("AIWIKI_LLM_MAX_TOKENS", "100")  # clamped up to 1024
    monkeypatch.setenv("AIWIKI_LLM_MAX_RETRIES", "99")  # clamped down to 10
    monkeypatch.setenv("AIWIKI_LLM_CONCURRENCY", "0")  # clamped up to 1
    monkeypatch.setenv("AIWIKI_EMBED_CONCURRENCY", "100")  # clamped down to 32
    monkeypatch.setenv("AIWIKI_EMBED_BATCH_SIZE", "bad")  # fallback default 64
    monkeypatch.setenv("EMBED_DIMS", "-5")  # non-positive -> default 2048

    from_env = Settings.load(tmp_path)
    assert from_env.providers.base_url == "https://env.example/v1"
    assert from_env.providers.api_key is None
    assert from_env.providers.llm_model == "env-llm"
    assert from_env.providers.embed_model == "bge-large-zh"
    assert from_env.providers.llm_provider == "flaky"
    assert from_env.providers.embed_provider == "hash"
    assert from_env.providers.llm_max_tokens == 1024
    assert from_env.providers.llm_max_retries == 10
    assert from_env.providers.llm_concurrency == 1
    assert from_env.providers.embed_concurrency == 32
    assert from_env.providers.embed_batch_size == 64
    assert from_env.providers.embed_dims == 2048


# ---------------------------------------------------------------------------
# aiwiki/fs_utils.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        ("   ", ""),
        ("note.md", "note.md"),
        ("././papers\\sub/a.md", "papers/sub/a.md"),
        ("/docs/a/../b.md", "docs/b.md"),
    ],
)
def test_normalize_rel_path(raw: str, expected: str) -> None:
    assert normalize_rel_path(raw) == expected


@pytest.mark.parametrize(
    ("rel", "expected"),
    [
        ("note.md", ""),
        ("papers/sub/a.md", "papers"),
        ("./concepts/x.md", "concepts"),
    ],
)
def test_extract_top_dir(rel: str, expected: str) -> None:
    assert extract_top_dir(rel) == expected


@pytest.mark.parametrize(
    ("rel", "expected"),
    [
        ("note.md", True),
        ("papers/attention.md", True),
        ("", False),
        ("papers/readme.txt", False),
        (".obsidian/app.md", False),
        ("attachments/note.md", False),
        ("stylesheets/custom.md", False),
        (".git/HEAD.md", False),
        (".hidden/note.md", False),
        ("papers/.draft.md", False),
    ],
)
def test_is_indexable_doc_rel_path(rel: str, expected: bool) -> None:
    assert is_indexable_doc_rel_path(rel) is expected
    assert ".obsidian" in IGNORED_DIRS
    assert ".png" in ATTACHMENT_EXTS
    assert "https://" in EXTERNAL_SCHEMES


def test_iter_indexable_docs(tmp_path: Path) -> None:
    # Missing docs/ directory
    assert iter_indexable_docs(tmp_path) == []

    docs = tmp_path / "docs"
    (docs / "papers").mkdir(parents=True)
    (docs / ".obsidian").mkdir()
    (docs / "attachments").mkdir()
    (docs / ".private").mkdir()

    (docs / "z_root.md").write_text("# Z", encoding="utf-8")
    (docs / "a_root.md").write_text("# A", encoding="utf-8")
    (docs / "papers" / "p1.md").write_text("# P1", encoding="utf-8")
    (docs / ".hidden.md").write_text("# H", encoding="utf-8")
    (docs / "image.png").write_bytes(b"png")
    (docs / ".obsidian" / "cfg.md").write_text("# Ignored", encoding="utf-8")
    (docs / "attachments" / "note.md").write_text("# Ignored", encoding="utf-8")
    (docs / ".private" / "secret.md").write_text("# Ignored", encoding="utf-8")

    found = iter_indexable_docs(tmp_path)
    rels = [rel for _, rel in found]
    assert rels == ["a_root.md", "papers/p1.md", "z_root.md"]
    assert all(p.is_file() for p, _ in found)


@pytest.mark.parametrize(
    ("raw_path", "expected_rel"),
    [
        ("papers/a.md", "papers/a.md"),
        ("./docs/papers/b.md", "papers/b.md"),
        ("docs\\c.md", "c.md"),
    ],
)
def test_resolve_vault_doc_path_valid(
    tmp_path: Path, raw_path: str, expected_rel: str
) -> None:
    (tmp_path / "docs").mkdir(exist_ok=True)
    abs_p, rel_p = resolve_vault_doc_path(tmp_path, raw_path)
    assert rel_p == expected_rel
    assert abs_p == (tmp_path / "docs" / expected_rel).resolve()

    # Absolute path inside docs/
    abs_p2, rel_p2 = resolve_vault_doc_path(tmp_path, str(abs_p))
    assert abs_p2 == abs_p
    assert rel_p2 == expected_rel


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        ".",
        "docs",
        "../outside.md",
        "docs/../../outside.md",
        "/tmp/somewhere-else-outside-vault/x.md",
    ],
)
def test_resolve_vault_doc_path_invalid(tmp_path: Path, bad_path: str) -> None:
    (tmp_path / "docs").mkdir(exist_ok=True)
    with pytest.raises(errors.InvalidDocPathError):
        resolve_vault_doc_path(tmp_path, bad_path)


@pytest.mark.parametrize(
    ("src_path", "raw_target", "expected"),
    [
        ("papers/a.md", "", None),
        ("papers/a.md", "#section", None),
        ("papers/a.md", "https://example.com/x.md", None),
        ("papers/a.md", "mailto:user@example.com", None),
        ("papers/a.md", "?query=only", None),
        ("papers/a.md", "b.md#heading?foo=1", "papers/b.md"),
        ("papers/a.md", "my%20note.md", "papers/my note.md"),
        ("papers/a.md", "../concepts/c.md", "concepts/c.md"),
        ("papers/a.md", "/root.md", "root.md"),
        ("root.md", "sub/x.md", "sub/x.md"),
        ("papers/a.md", "../../escape.md", None),
        ("papers/a.md", "..", None),
    ],
)
def test_resolve_relative_path(
    src_path: str, raw_target: str, expected: str | None
) -> None:
    assert resolve_relative_path(src_path, raw_target) == expected


@pytest.mark.parametrize(
    ("src", "dst", "expected"),
    [
        ("a.md", "b.md", "b.md"),
        ("papers/a.md", "concepts/b.md", "../concepts/b.md"),
        ("papers/a.md", "papers/sub/b.md", "sub/b.md"),
    ],
)
def test_relative_md_link(src: str, dst: str, expected: str) -> None:
    assert relative_md_link(src, dst) == expected


@pytest.mark.parametrize(
    ("text", "default", "expected"),
    [
        ("Hello World! 2026", "doc", "hello-world-2026"),
        ("中文标题 Test", "doc", "中文标题-test"),
        ("!!!", "fallback", "fallback"),
        ("", "doc", "doc"),
    ],
)
def test_make_slug(text: str, default: str, expected: str) -> None:
    assert make_slug(text, default=default) == expected


def test_sanitize_segment_and_hashing() -> None:
    assert sanitize_segment("  hello world!  ") == "hello-world"
    assert sanitize_segment("...", default="safe") == "safe"
    assert sanitize_segment("", default="safe") == "safe"
    with pytest.raises(errors.InvalidDocPathError):
        sanitize_segment("...")
    with pytest.raises(errors.InvalidDocPathError):
        sanitize_segment("")

    assert sha256_text("abc") == sha256_bytes(b"abc")
    assert len(sha256_text("abc")) == 64


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://example.com/a.pdf", True),
        ("https://example.com/a?x=1", True),
        ("http://", False),
        ("ftp://example.com/a", False),
        ("/local/path.png", False),
    ],
)
def test_is_http_url(url: str, expected: bool) -> None:
    assert is_http_url(url) is expected


@pytest.mark.parametrize(
    ("url", "content_type", "default_stem", "default_ext", "expected_name"),
    [
        ("https://example.com/paper.pdf", "text/html", "dl", "", "paper.pdf"),
        ("https://example.com/my%20file", "application/pdf", "dl", "", "my file.pdf"),
        ("https://example.com/img", "image/png; charset=binary", "dl", "", "img.png"),
        ("https://example.com/img", "image/jpeg", "dl", "", "img.jpg"),
        ("https://example.com/img", "image/jpg", "dl", "", "img.jpg"),
        ("https://example.com/img", "image/webp", "dl", "", "img.webp"),
        ("https://example.com/", "application/octet-stream", "asset", "bin", "asset.bin"),
        ("https://example.com/raw", "application/octet-stream", "dl", ".dat", "raw.dat"),
        ("https://example.com/raw", "", "dl", "", "raw"),
    ],
)
def test_download_url_bytes_mocked(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    content_type: str,
    default_stem: str,
    default_ext: str,
    expected_name: str,
) -> None:
    payload = b"mock-bytes"

    class FakeResp:
        def __init__(self) -> None:
            self.headers = {"Content-Type": content_type}

        def read(self) -> bytes:
            return payload

        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    seen_urls: list[str] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> FakeResp:
        seen_urls.append(req.full_url)
        assert timeout == 12.0
        return FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    data, fname = download_url_bytes(
        url, timeout=12.0, default_stem=default_stem, default_ext=default_ext
    )
    assert data == payload
    assert fname == expected_name
    assert seen_urls == [url]


def test_atomic_write_text_and_cleanup_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "nested" / "doc.md"
    atomic_write_text(target, "initial content")
    assert target.read_text(encoding="utf-8") == "initial content"

    # Failure inside write_fn cleans up temp file and preserves target
    class BoomWrite(RuntimeError):
        pass

    orig_ntf = __import__("tempfile").NamedTemporaryFile

    class FailingFile:
        def __init__(self, real: Any) -> None:
            self._real = real
            self.name = real.name

        def write(self, data: str) -> int:
            raise BoomWrite("disk full")

        def flush(self) -> None:
            self._real.flush()

        def fileno(self) -> int:
            return self._real.fileno()

        def __enter__(self) -> FailingFile:
            self._real.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._real.__exit__(*args)

    monkeypatch.setattr(
        "aiwiki.fs_utils.tempfile.NamedTemporaryFile",
        lambda **kw: FailingFile(orig_ntf(**kw)),
    )
    with pytest.raises(BoomWrite):
        atomic_write_text(target, "corrupted")
    assert target.read_text(encoding="utf-8") == "initial content"
    assert [p for p in target.parent.iterdir() if p.name.endswith(".tmp")] == []

    # Failure during os.replace also cleans up temp file
    monkeypatch.undo()

    def boom_replace(src: str, dst: Path) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr("aiwiki.fs_utils.os.replace", boom_replace)
    with pytest.raises(OSError, match="replace failed"):
        atomic_write_text(target, "new content")
    assert target.read_text(encoding="utf-8") == "initial content"
    assert [p for p in target.parent.iterdir() if p.name.endswith(".tmp")] == []

    # _unlink_quiet ignores missing paths
    _unlink_quiet(str(tmp_path / "nonexistent.tmp"))


def test_archive_bytes_dedup_all_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket = tmp_path / "assets"
    data = b"hello-aiwiki-bytes"
    digest = sha256_bytes(data)

    # 1. Fresh write (default_ext without leading dot)
    path1, d1, hit1 = archive_bytes_dedup(data, "My Image", bucket, default_ext="png")
    assert hit1 is False
    assert d1 == digest
    assert path1.name == f"My-Image-{digest[:8]}.png"
    assert path1.read_bytes() == data

    # 2. O(1) glob hit
    path2, d2, hit2 = archive_bytes_dedup(data, "My Image.png", bucket)
    assert hit2 is True
    assert d2 == digest
    assert path2 == path1

    # 3. Size-match hit with different filename (when glob misses)
    bucket2 = tmp_path / "assets2"
    bucket2.mkdir()
    (bucket2 / ".ignored-dotfile.bin").write_bytes(data)
    (bucket2 / "wrong-size.bin").write_bytes(b"x")
    (bucket2 / "subdir").mkdir()
    alt = (bucket2 / "legacy-name.png").resolve()
    alt.write_bytes(data)
    path3, d3, hit3 = archive_bytes_dedup(data, "fresh-name.png", bucket2)
    assert hit3 is True
    assert d3 == digest
    assert path3 == alt

    # 4. Hash-8 collision -> 12-char fallback
    bucket3 = tmp_path / "assets3"
    bucket3.mkdir()
    colliding = bucket3 / f"doc-{digest[:8]}.pdf"
    colliding.write_bytes(b"different-content-different-size")
    path4, d4, hit4 = archive_bytes_dedup(data, "doc.pdf", bucket3)
    assert hit4 is False
    assert d4 == digest
    assert path4.name == f"doc-{digest[:12]}.pdf"
    assert path4.read_bytes() == data

    # 5. Simulated race where _find_dedup_match misses initially, then dest appears before replace
    bucket4 = tmp_path / "assets4"
    bucket4.mkdir()
    raced_dest = (bucket4 / f"raced-{digest[:8]}.bin").resolve()
    orig_write_temp = __import__("aiwiki.fs_utils", fromlist=["_write_temp_atomic"])._write_temp_atomic

    def race_write_temp(*args: Any, **kwargs: Any) -> str:
        tmp_name = orig_write_temp(*args, **kwargs)
        raced_dest.write_bytes(data)
        return tmp_name

    monkeypatch.setattr("aiwiki.fs_utils._find_dedup_match", lambda *_a, **_kw: None)
    monkeypatch.setattr("aiwiki.fs_utils._write_temp_atomic", race_write_temp)
    path5, d5, hit5 = archive_bytes_dedup(data, "raced.bin", bucket4)
    assert hit5 is True
    assert d5 == digest
    assert path5 == raced_dest


def test_archive_bytes_dedup_concurrent_threads(tmp_path: Path) -> None:
    bucket = tmp_path / "concurrent"
    payload = b"concurrent-identical-payload-12345"
    barrier = threading.Barrier(6)

    def worker(idx: int) -> tuple[Path, str, bool]:
        barrier.wait()
        return archive_bytes_dedup(payload, f"shared.bin", bucket)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(worker, range(6)))

    paths = {p for p, _, _ in results}
    digests = {d for _, d, _ in results}
    assert len(paths) == 1
    assert digests == {sha256_bytes(payload)}
    assert next(iter(paths)).read_bytes() == payload


def test_load_json_dict(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    assert load_json_dict(missing) == {}
    assert load_json_dict(missing, strict=True) == {}

    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps({"a": 1}), encoding="utf-8")
    assert load_json_dict(valid) == {"a": 1}

    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    assert load_json_dict(empty) == {}
    with pytest.raises(ValueError, match="Failed to load JSON object"):
        load_json_dict(empty, strict=True)

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{bad json", encoding="utf-8")
    assert load_json_dict(corrupt) == {}
    with pytest.raises(ValueError, match="Failed to load JSON object"):
        load_json_dict(corrupt, strict=True)

    non_dict = tmp_path / "list.json"
    non_dict.write_text("[1, 2, 3]", encoding="utf-8")
    assert load_json_dict(non_dict) == {}
    with pytest.raises(ValueError, match="Expected JSON object"):
        load_json_dict(non_dict, strict=True)


def test_file_lock_non_blocking_blocking_and_timeout(tmp_path: Path) -> None:
    lock_p = tmp_path / "locks" / "vault.lock"

    # Non-blocking acquires when free, fails when held
    with file_lock(lock_p, blocking=False) as acquired_outer:
        assert acquired_outer is True
        with file_lock(lock_p, blocking=False) as acquired_inner:
            assert acquired_inner is False

    # Blocking times out when held
    with file_lock(lock_p, blocking=True, timeout=1.0) as held:
        assert held is True
        with pytest.raises(TimeoutError, match="Timed out waiting for lock"):
            with file_lock(lock_p, blocking=True, timeout=0.05):
                pass  # pragma: no cover

    # Blocking waits briefly and succeeds once holder releases
    ready = threading.Event()

    def hold_briefly() -> None:
        with file_lock(lock_p, blocking=True, timeout=2.0):
            ready.set()
            time.sleep(0.06)

    t = threading.Thread(target=hold_briefly)
    t.start()
    assert ready.wait(timeout=2.0)
    with file_lock(lock_p, blocking=True, timeout=2.0) as acquired_after_wait:
        assert acquired_after_wait is True
    t.join(timeout=2.0)


def test_git_helpers_real_repo_and_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    non_repo = tmp_path / "plain"
    non_repo.mkdir()
    assert is_git_worktree(non_repo) is False
    assert git_stdout(non_repo, ["rev-parse", "--is-inside-work-tree"]) is None

    repo = tmp_path / "repo"
    repo.mkdir()
    init_proc = run_git(repo, ["init"])
    assert init_proc is not None and init_proc.returncode == 0
    assert is_git_worktree(repo) is True
    assert git_stdout(repo, ["rev-parse", "--is-inside-work-tree"]) == "true"

    # Timeout / OSError via monkeypatch
    def raise_oserror(*args: Any, **kwargs: Any) -> Any:
        raise OSError("git missing")

    monkeypatch.setattr("aiwiki.fs_utils.subprocess.run", raise_oserror)
    assert run_git(repo, ["status"]) is None
    assert git_stdout(repo, ["status"]) is None
    assert is_git_worktree(repo) is False

    def raise_timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["git", "status"], timeout=1)

    monkeypatch.setattr("aiwiki.fs_utils.subprocess.run", raise_timeout)
    assert run_git(repo, ["status"], timeout=1) is None


# ---------------------------------------------------------------------------
# aiwiki/parsing/fences.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected_states"),
    [
        ("plain\n# Heading", [False, False]),
        ("```python\n# not heading\n```", [True, True, True]),
        ("~~~\n# not heading\n~~~", [True, True, True]),
        ("````md\n```\ninside\n```\n````\nafter", [True, True, True, True, True, False]),
        ("```py\n~~~not close\n```\nafter", [True, True, True, False]),
        ("```info`tick\n# real heading", [False, False]),
        ("~~~info`tick\n# inside tilde\n~~~", [True, True, True]),
        ("   ```py\ninside\n   ```\noutside", [True, True, True, False]),
        ("    ```py\nnot a fence", [False, False]),
        ("```\nstill open\n``` extra", [True, True, True]),
    ],
)
def test_iter_lines_with_fence_state_variants(
    text: str, expected_states: list[bool]
) -> None:
    rows = list(iter_lines_with_fence_state(text))
    assert [state for _, _, state in rows] == expected_states
    assert [idx for idx, _, _ in rows] == list(range(len(expected_states)))


def test_split_fenced_blocks_and_strip_code_fences() -> None:
    assert split_fenced_blocks("") == []

    md = "intro\n```py\nx = 1\n```\n```js\ny = 2\n```\noutro\n"
    blocks = split_fenced_blocks(md)
    assert blocks == [
        (False, "intro\n"),
        (True, "```py\nx = 1\n```\n"),
        (True, "```js\ny = 2\n```\n"),
        (False, "outro\n"),
    ]

    kept_nl = strip_code_fences(md, preserve_newlines=True)
    assert kept_nl.count("\n") == md.count("\n")
    assert "x = 1" not in kept_nl

    no_nl = strip_code_fences(md, preserve_newlines=False)
    assert no_nl == "intro\noutro\n"

    kept_keepends = list(iter_lines_with_fence_state("a\n```\nb\n```\n", keepends=True))
    assert kept_keepends[0][1] == "a\n"


# ---------------------------------------------------------------------------
# aiwiki/parsing/frontmatter.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected_fm", "expected_body", "expected_line"),
    [
        ("# Just Body\nHello", {}, "# Just Body\nHello", 1),
        ("---\ntitle: Demo\ntags: [a, b]\n---\n# Body", {"title": "Demo", "tags": ["a", "b"]}, "# Body", 5),
        ("---\r\ntitle: CRLF\r\n---\r\nBody", {"title": "CRLF"}, "Body", 4),
        ("---\n---\nBody", {}, "Body", 3),
        ("---\n   \n---\nBody", {}, "Body", 4),
        ("---\ntitle: EOF\n---", {"title": "EOF"}, "", 3),
        ("---\nkey: [unclosed\n---\nBody", {}, "---\nkey: [unclosed\n---\nBody", 1),
        ("---\n- not\n- a dict\n---\nBody", {}, "---\n- not\n- a dict\n---\nBody", 1),
    ],
)
def test_split_frontmatter_variants(
    text: str,
    expected_fm: dict[str, Any],
    expected_body: str,
    expected_line: int,
) -> None:
    fm, body, line = split_frontmatter_with_offset(text)
    assert fm == expected_fm
    assert body == expected_body
    assert line == expected_line
    assert split_frontmatter(text) == (expected_fm, expected_body)


def test_render_replace_and_parse_str_list() -> None:
    assert render_frontmatter({}) == ""
    rendered = render_frontmatter({"title": "中文", "tags": ["x"]})
    assert rendered.startswith("---\n")
    assert rendered.endswith("---\n")
    assert "中文" in rendered

    # Replace merges into existing
    updated = replace_frontmatter("---\ntitle: A\n---\nBody\n", {"tags": ["t1"]})
    fm, body = split_frontmatter(updated)
    assert fm == {"title": "A", "tags": ["t1"]}
    assert body == "Body\n"

    # Replace adds frontmatter when missing
    added = replace_frontmatter("# Heading\nText", {"title": "New"})
    assert added.startswith("---\ntitle: New\n---\n\n# Heading\nText")

    # Replace with body starting with newline doesn't double-insert extra blank line
    added_nl = replace_frontmatter("\n# Heading", {"title": "New"})
    assert added_nl == "---\ntitle: New\n---\n\n# Heading"

    # Replace with empty updates on text without frontmatter returns body
    assert replace_frontmatter("Plain body", {}) == "Plain body"

    assert parse_str_list(None) == []
    assert parse_str_list("") == []
    assert parse_str_list("a, b, , c ") == ["a", "b", "c"]
    assert parse_str_list([" x ", 42, "", "  "]) == ["x", "42"]
    assert parse_str_list(12345) == []


# ---------------------------------------------------------------------------
# aiwiki/parsing/normalize.py
# ---------------------------------------------------------------------------


def test_normalize_crlf_math_and_compact() -> None:
    assert normalize_crlf("a\r\nb\rc\n") == "a\nb\nc\n"

    src = (
        "Inline \\(x + y\\) and escaped \\\\(z\\\\) and code `\\(skip\\)` and ``\\(skip2\\)``.\n\n"
        "\\[ E = mc^2 \\]\n\n"
        "$$ a^2 + b^2 = c^2 $$\n\n"
        "```tex\n\\[ unchanged \\]\n\n$$\nx\n$$\n\n```"
    )
    out = normalize_math(src)
    assert "$x + y$" in out
    assert "\\\\(z\\\\)" in out
    assert "`\\(skip\\)`" in out
    assert "``\\(skip2\\)``" in out
    assert "$$\nE = mc^2\n$$" in out
    assert "$$\na^2 + b^2 = c^2\n$$" in out
    assert "```tex\n\\[ unchanged \\]\n\n$$\nx\n$$\n\n```" in out

    # compact_display_math collapses blank lines between standalone $$ blocks
    spaced = "text\n\n$$\nx=1\n$$\n\n\n$$\ny=2\n$$\n\ntail"
    compacted = compact_display_math(spaced)
    assert "$$\nx=1\n$$\n$$\ny=2\n$$" in compacted


def test_normalize_section_text_anti_churn() -> None:
    raw = (
        "<!-- comment -->\r\n"
        "* **Bold** and __Strong__ with [Link](https://a.com) and ![Img](pic.png)\r\n"
        "+ [[Page|Alias]] and ![[img.png|Caption]]\r\n"
        "1.   Ordered   item   with 中文，标点：测试！\r\n"
        "keep | single pipe line\r\n"
        "| Col A   | Col B |\r\n"
        "|:--------|------:|\r\n"
        "|  val1   |  val2 |\r\n"
        "```py\n"
        "x = [a](b)  # **keep**\n"
        "```\n"
    )
    norm = normalize_section_text(raw)
    assert normalize_chunk_text(raw) == norm
    assert "comment" not in norm
    assert "- Bold and Strong with[Link]and![Img]" in norm
    assert "-[Alias]and![Caption]" in norm
    assert "1. Ordered item with 中文,标点:测试!" in norm
    assert "keep | single pipe line" in norm
    assert "| Col A | Col B |" in norm
    assert "| --- | --- |" in norm
    assert "| val1 | val2 |" in norm
    assert "x =[a](b)# **keep**" in norm


# ---------------------------------------------------------------------------
# aiwiki/parsing/redline.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old_text", "new_text", "expected_cats"),
    [
        # Polarity (EN)
        ("Cache is enabled by default.", "Cache is disabled by default.", ["polarity"]),
        ("You must use TLS.", "You cannot skip TLS.", ["polarity"]),
        ("Flag is true.", "Flag is false.", ["polarity"]),
        # Polarity (ZH)
        ("系统支持并发写入。", "系统不支持并发写入。", ["polarity"]),
        ("该参数可以修改。", "禁止修改该参数。", ["polarity"]),
        ("旧接口继续使用。", "旧接口已废弃。", ["polarity"]),
        # Numbers & metrics
        ("Latency is 10ms with fp16.", "Latency is 20ms with fp16.", ["numbers"]),
        ("Use fp16 precision.", "Use bf16 precision.", ["numbers"]),
        ("Release v1.0 handles 1e3 reqs.", "Release v2.0 handles 1e3 reqs.", ["numbers"]),
        ("Memory is 4GB at 95%.", "Memory is 8GB at 95%.", ["numbers"]),
        # Math
        ("Formula $x + y = 1$ holds.", "Formula $x - y = 1$ holds.", ["math"]),
        ("$$\na = b + 1\n$$", "$$\na = b + 2\n$$", ["math"]),
        # Code & ops
        ("Use `foo(1)` here.", "Use `foo(2)` here.", ["code_and_ops"]),
        ("Condition a >= b holds.", "Condition a <= b holds.", ["code_and_ops"]),
        ("Flow A → B works.", "Flow A ← B works.", ["code_and_ops"]),
        ("```py\nx = 1\n```", "```py\nx = 2\n```", ["code_and_ops"]),
        # Multi-category simultaneous trigger
        ("Must use 10ms with `a == b` and $x=1$.", "Never use 20ms with `a != b` and $x=2$.", ["polarity", "numbers", "math", "code_and_ops"]),
    ],
)
def test_redline_triggers_all_categories(
    old_text: str, new_text: str, expected_cats: list[str]
) -> None:
    triggered, cats = has_redline_change(old_text, new_text)
    assert triggered is True
    assert cats == expected_cats


@pytest.mark.parametrize(
    ("old_text", "new_text"),
    [
        # Safe Chinese idioms whitelist (non-negation idioms)
        ("这个方法非常好，而且非常快。", "这个方法非凡，而且不断进步，无数用户受益。"),
        ("不仅如此，无论如何都不妨一试，不妨碍不同场景。", "不仅如此，不管怎样都无限接近，无非是不同视角。"),
        ("非但如此，还不得不说不同凡响且不少见。", "非但如此，而且不止一次不难发现不光如此不外乎此。"),
        # Fence comment-only edits & all-comment fences
        ("```py\n# old comment\n// old slash\nx = 1\n```", "```py\n# new comment\nx = 1\n```"),
        ("```py\n# only comment 1\n```", "```py\n# only comment 2\n```"),
        # HTML comment edits & blockquote '>' marker
        ("<!-- note 1 -->\n> quoted text", "<!-- note 2 -->\n>> quoted text"),
        # Formatting / prose paraphrase without semantic shift
        ("The **model** uses attention.", "The model uses _attention_."),
    ],
)
def test_redline_ignores_safe_edits(old_text: str, new_text: str) -> None:
    triggered, cats = has_redline_change(old_text, new_text)
    assert triggered is False
    assert cats == []


def test_extract_redline_signature_structure() -> None:
    sig = extract_redline_signature(
        "> quote with a > b\nInline `x = 1` and $y=2$ at 50% and not ready."
    )
    assert sig["code_and_ops"] == ["CODE:x = 1", "OP:>"]
    assert sig["math"] == ["y=2"]
    assert sig["numbers"] == ["50"]
    assert sig["polarity"] == ["not"]


# ---------------------------------------------------------------------------
# aiwiki/parsing/links.py
# ---------------------------------------------------------------------------


def test_extract_links_all_types_and_exclusions() -> None:
    body = """
See [[Concept A]], [[Concept B|Alias B]], [[Concept A#Sec|Dup]],
[[   ]], [[#only-frag]],
![[diagram.png|Fig 1]], [[attachments/report.pdf]], [[icon.svg]].

Also [Doc C](docs/c.md#part), [Doc C Dup](docs/c.md),
[Spaced](<folder/my doc.md> "Title"), [Titled](other.md "Title"),
[Empty](), [Anchor](#top), [FragOnly](#sec),
[Web](https://example.com/a.md), [Mail](mailto:a@b.com),
![Photo](images/pic.jpg), [PDF](files/paper.pdf), [Att](attachments/raw.bin).

`[[ignored_inline]]` and `[ignored](ignored.md)`
```md
[[ignored_fence]]
[ignored_fence](fence.md)
```
"""
    links = extract_links(body)
    got = [(lk.raw_target, lk.link_type, lk.label) for lk in links]
    assert got == [
        ("Concept A", "wikilink", ""),
        ("Concept B", "wikilink", "Alias B"),
        ("diagram.png", "attachment", "Fig 1"),
        ("attachments/report.pdf", "attachment", ""),
        ("icon.svg", "attachment", ""),
        ("docs/c.md", "md_link", "Doc C"),
        ("folder/my doc.md", "md_link", "Spaced"),
        ("other.md", "md_link", "Titled"),
        ("images/pic.jpg", "attachment", "Photo"),
        ("files/paper.pdf", "attachment", "PDF"),
        ("attachments/raw.bin", "attachment", "Att"),
    ]


# ---------------------------------------------------------------------------
# aiwiki/parsing/models.py & aiwiki/parsing/tree.py
# ---------------------------------------------------------------------------


def test_models_and_scan_headings() -> None:
    assert scan_headings([]) == []
    lines = [
        "# Main Title ###",
        "```python",
        "# Comment inside code",
        "## Not a heading",
        "```",
        "## Section One",
        "### ",  # empty title ignored
        "~~~",
        "### Hidden",
        "~~~",
        "   ### Real Sub",
    ]
    assert scan_headings(lines) == [
        (0, 1, "Main Title"),
        (5, 2, "Section One"),
        (10, 3, "Real Sub"),
    ]

    unit = FoldUnit(
        section_key="h2:Intro",
        heading_path="Intro",
        kind=FoldKind.H2_DIRECT,
        level=2,
        title="Intro",
        start_line=1,
        end_line=5,
        raw_text="**Hello** world!",
        char_count=16,
        needs_summary=False,
    )
    assert unit.norm_text == "Hello world!"
    assert unit.norm_sha256 == sha256_text("Hello world!")


def test_parse_document_tree_single_h1_hierarchy_and_folds() -> None:
    md = """---
title: Attention Guide
aliases: Attn, Transformer
tags: [nlp, dl]
---
# Ignored H1 Title

Lead paragraph introducing the topic with enough context.

## Methods

Direct intro under Methods.

### Scaled Dot-Product

Details about QKV.

#### Numerical Stability

Nested H4 detail folded into H3 subtree.

## Experiments

### Ablation

First ablation.

## Experiments

### Ablation

Duplicate heading path test.
"""
    tree = parse_document_tree(
        "papers/attention.md",
        md,
        min_h3_summary_chars=10,
        min_direct_summary_chars=20,
    )
    assert isinstance(tree, ParsedDocumentTree)
    assert tree.path == "papers/attention.md"
    assert tree.top_dir == "papers"
    assert tree.title == "Attention Guide"
    assert tree.aliases == ["Attn", "Transformer"]
    assert tree.tags == ["nlp", "dl"]
    assert tree.h2_titles == ["Methods", "Experiments", "Experiments"]

    assert tree.lead_unit is not None
    assert tree.lead_unit.kind == FoldKind.LEAD
    assert tree.lead_unit.needs_summary is True

    paths = [n.heading_path for n in tree.headings]
    assert "Methods > Scaled Dot-Product > Numerical Stability" in paths
    assert "Experiments (2)" in paths
    assert "Experiments > Ablation" in paths
    assert "Experiments > Ablation (2)" in paths

    # H4 folds into H3_SUBTREE unit
    h3_unit = next(u for u in tree.fold_units if u.heading_path == "Methods > Scaled Dot-Product")
    assert h3_unit.kind == FoldKind.H3_SUBTREE
    assert h3_unit.subheadings == ["Numerical Stability"]
    assert h3_unit.needs_summary is True


def test_parse_document_tree_multi_h1_orphans_and_stem_fallback() -> None:
    md = """### Orphan Sub

Orphan content before H1/H2.

# First H1

Direct H1 body.

# Second H1

Second H1 body.

## Empty Direct H2
### Child Under H2

Child body.
"""
    tree = parse_document_tree("notes/multi_h1.md", md)
    # No frontmatter title & multiple H1s -> first_h1 becomes doc_title
    assert tree.title == "First H1"
    # Orphan heading starts at line 1 so lead_unit is None
    assert tree.lead_unit is None

    # Orphan block + two H1 blocks + H2 block
    assert any(b.heading is None and len(b.h3_units) == 1 for b in tree.h2_blocks)
    assert any(b.heading is not None and b.heading.level == 1 and b.direct_unit is not None for b in tree.h2_blocks)
    empty_h2_block = next(
        b for b in tree.h2_blocks if b.heading is not None and b.heading.title == "Empty Direct H2"
    )
    assert empty_h2_block.direct_unit is None
    assert len(empty_h2_block.h3_units) == 1

    # Stem fallback when no frontmatter title and no H1
    no_h1 = parse_document_tree("plain_stem.md", "Just plain text with [Ref](other.md).")
    assert no_h1.title == "plain_stem"
    assert no_h1.headings == []
    assert no_h1.lead_unit is not None
    assert len(no_h1.file_sha256) == 64
    assert [lk.raw_target for lk in no_h1.links] == ["other.md"]

    # Empty lead when H2 starts immediately after single top H1
    no_lead = parse_document_tree("x.md", "# Title\n## First H2\nBody")
    assert no_lead.lead_unit is None

    # No headings and empty body -> no lead
    empty_doc = parse_document_tree("empty.md", "")
    assert empty_doc.lead_unit is None


def test_resolve_section_node_all_tiers_and_errors() -> None:
    md = """# Top Title

## Architecture
### Attention Block
### Feed Forward
### Attention Variant

## Training
### Optimizer
### Schedule

## Evaluation
### Optimizer
### Attention Subtree
#### Deep Attention Subtree
"""
    tree = parse_document_tree("guide.md", md)

    # Tier 1: exact heading_path
    n1 = resolve_section_node(tree, "  architecture  >  attention block ")
    assert n1.heading_path == "Architecture > Attention Block"

    # Tier 2: segmented '>' suffix / partial match
    n2 = resolve_section_node(tree, "Train > Optim")
    assert n2.heading_path == "Training > Optimizer"

    # Tier 2 ambiguity
    with pytest.raises(errors.AmbiguousSectionError) as amb_seg:
        resolve_section_node(tree, " > Optimizer")
    assert len(amb_seg.value.candidates) == 2

    # Tier 3: exact title match
    n3 = resolve_section_node(tree, "Feed Forward")
    assert n3.heading_path == "Architecture > Feed Forward"

    # Tier 3 ambiguity (two sections titled "Optimizer")
    with pytest.raises(errors.AmbiguousSectionError) as amb_title:
        resolve_section_node(tree, "Optimizer")
    assert set(amb_title.value.candidates) == {"Training > Optimizer", "Evaluation > Optimizer"}

    # Tier 4a: single substring match
    n4 = resolve_section_node(tree, "Sched")
    assert n4.heading_path == "Training > Schedule"

    # Tier 4b: multiple substring matches all under one top ancestor whose title contains query
    n_top = resolve_section_node(tree, "Attention Subtree")
    assert n_top.heading_path == "Evaluation > Attention Subtree"
    # Also partial query matching top + descendant under it:
    md_nested = """# Doc
## Alpha Beta
### Alpha Beta Details
#### Alpha Beta Extra
"""
    nested_tree = parse_document_tree("nested.md", md_nested)
    assert resolve_section_node(nested_tree, "Alpha Beta").heading_path == "Alpha Beta"
    assert resolve_section_node(nested_tree, "Alpha Be").heading_path == "Alpha Beta"

    # Tier 4c: ambiguous unrelated substring matches
    with pytest.raises(errors.AmbiguousSectionError) as amb_sub:
        resolve_section_node(tree, "Attention")
    assert len(amb_sub.value.candidates) >= 3

    # Empty query & not found
    with pytest.raises(errors.SectionNotFoundError) as nf_empty:
        resolve_section_node(tree, "   ")
    assert nf_empty.value.doc_path == "guide.md"

    with pytest.raises(errors.SectionNotFoundError):
        resolve_section_node(tree, "Nonexistent Section")

    with pytest.raises(errors.SectionNotFoundError):
        resolve_section_node(tree, "Missing > Section")

    # Single heading in document (H1 kept in candidates when len(headings) == 1)
    single_h1_tree = parse_document_tree("only_h1.md", "# Solo Title\nBody")
    assert resolve_section_node(single_h1_tree, "Solo Title").title == "Solo Title"


def test_archive_bytes_dedup_skips_same_size_different_hash(tmp_path: Path) -> None:
    bucket = tmp_path / "same_size_bucket"
    bucket.mkdir()
    payload = b"target-bytes-123"
    (bucket / "other-same-len.bin").write_bytes(b"X" * len(payload))
    path, digest, hit = archive_bytes_dedup(payload, "target.bin", bucket)
    assert hit is False
    assert digest == sha256_bytes(payload)
    assert path.read_bytes() == payload


def test_http_utils_parse_retry_after_and_bounded_read_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert http_utils._parse_retry_after(None) is None
    assert http_utils._parse_retry_after(object()) is None
    assert http_utils._parse_retry_after({}) is None
    assert http_utils._parse_retry_after({"Retry-After": "   "}) is None
    assert http_utils._parse_retry_after({"Retry-After": "nan"}) is None
    assert http_utils._parse_retry_after({"Retry-After": "inf"}) is None
    assert http_utils._parse_retry_after({"Retry-After": "not-a-valid-date"}) is None
    assert http_utils._parse_retry_after({"Retry-After": "2.5"}) == 2.5
    assert http_utils._parse_retry_after({"Retry-After": "120"}, max_delay=10.0) == 10.0
    assert http_utils._parse_retry_after({"Retry-After": "-5"}) == 0.0

    # Future HTTP-date with explicit GMT timezone and naive HTTP-date without timezone
    tz_delay = http_utils._parse_retry_after(
        {"Retry-After": "Wed, 21 Oct 2099 07:28:00 GMT"}, max_delay=15.0
    )
    assert tz_delay == 15.0
    naive_delay = http_utils._parse_retry_after(
        {"Retry-After": "Wed, 21 Oct 2099 07:28:00"}, max_delay=12.0
    )
    assert naive_delay == 12.0

    # parsedate_to_datetime returning None
    monkeypatch.setattr(email.utils, "parsedate_to_datetime", lambda _v: None)
    assert http_utils._parse_retry_after({"Retry-After": "Wed, 21 Oct 2099 07:28:00 GMT"}) is None
    monkeypatch.undo()

    # _read_content_type with missing/non-mapping headers
    class NoHeaderResp:
        headers = None

    assert http_utils._read_content_type(NoHeaderResp()) == ""


def test_download_url_bytes_invalid_urls() -> None:
    for bad in ("ftp://example.com/file.pdf", "not-a-url", "http://", "/local/file.png"):
        with pytest.raises(errors.InvalidDocPathError, match="Unsupported or invalid HTTP\\(S\\) URL"):
            download_url_bytes(bad)


def test_download_url_bytes_http_error_retries_and_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(http_utils.time, "sleep", lambda d: sleeps.append(d))

    class OkResp:
        def __init__(self, body: bytes = b"ok-data", content_type: str = "application/pdf") -> None:
            self.headers = {"Content-Type": content_type, "Content-Length": str(len(body))}
            self._body = body

        def read(self, _n: int = -1) -> bytes:
            return self._body

        def __enter__(self) -> OkResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def make_http_err(
        url: str, code: int, hdrs: dict[str, str] | None = None
    ) -> urllib.error.HTTPError:
        return urllib.error.HTTPError(url, code, f"HTTP {code}", hdrs, io.BytesIO(b""))

    # 1. 429 with numeric Retry-After, then 429 with HTTP-date Retry-After, then 503, then 200
    sleeps.clear()
    attempts = 0
    seq_errors = [
        make_http_err("https://example.com/doc", 429, {"Retry-After": "1.25"}),
        make_http_err("https://example.com/doc", 429, {"Retry-After": "Wed, 21 Oct 2099 07:28:00 GMT"}),
        make_http_err("https://example.com/doc", 503, {}),
    ]

    def urlopen_recover(req: urllib.request.Request, timeout: float = 30.0) -> OkResp:
        nonlocal attempts
        attempts += 1
        if attempts <= len(seq_errors):
            raise seq_errors[attempts - 1]
        return OkResp()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_recover)
    data, name = download_url_bytes("https://example.com/doc", max_retries=3)
    assert data == b"ok-data"
    assert name == "doc.pdf"
    assert attempts == 4
    assert len(sleeps) == 3
    assert sleeps[0] == 1.25
    assert sleeps[1] == 30.0  # clamped future HTTP-date
    assert sleeps[2] > 0.0

    # 2. Exhausted 429 -> ProviderRateLimitError
    sleeps.clear()
    calls_429 = 0

    def urlopen_429(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        nonlocal calls_429
        calls_429 += 1
        raise make_http_err(req.full_url, 429, {"Retry-After": "0.5"})

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_429)
    with pytest.raises(errors.ProviderRateLimitError, match="HTTP 429"):
        download_url_bytes("https://example.com/ratelimit", max_retries=2)
    assert calls_429 == 3
    assert sleeps == [0.5, 0.5]

    # 3. Exhausted 503 (and >=500 status code 507) -> ProviderError(retryable=True)
    sleeps.clear()
    calls_503 = 0

    def urlopen_503(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        nonlocal calls_503
        calls_503 += 1
        raise make_http_err(req.full_url, 503 if calls_503 == 1 else 507, None)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_503)
    with pytest.raises(errors.ProviderError) as exc_507:
        download_url_bytes("https://example.com/unavailable", max_retries=1)
    assert exc_507.value.status_code == 507
    assert exc_507.value.retryable is True
    assert calls_503 == 2
    assert len(sleeps) == 1

    # 4. Non-retryable 404 -> ProviderError(retryable=False) immediately on attempt 1 (zero retries)
    sleeps.clear()
    calls_404 = 0

    def urlopen_404(req: urllib.request.Request, timeout: float = 30.0) -> Any:
        nonlocal calls_404
        calls_404 += 1
        raise make_http_err(req.full_url, 404, {})

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_404)
    with pytest.raises(errors.ProviderError) as exc_404:
        download_url_bytes("https://example.com/missing", max_retries=3)
    assert exc_404.value.status_code == 404
    assert exc_404.value.retryable is False
    assert calls_404 == 1
    assert sleeps == []


def test_download_url_bytes_network_timeouts_and_size_caps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(http_utils.time, "sleep", lambda d: sleeps.append(d))

    # 1. Transient URLError(TimeoutError), TimeoutError, IncompleteRead, ConnectionError -> recovery
    transient_excs: list[Exception] = [
        urllib.error.URLError(TimeoutError("connect timed out")),
        TimeoutError("read timed out"),
        http.client.IncompleteRead(b"part", expected=100),
        ConnectionError("reset by peer"),
    ]

    class NoArgReadResp:
        def __init__(self, payload: bytes, headers: dict[str, str] | None = None) -> None:
            self.headers = headers if headers is not None else {"Content-Length": "invalid"}
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> NoArgReadResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    idx = 0

    def urlopen_flaky(req: urllib.request.Request, timeout: float = 30.0) -> NoArgReadResp:
        nonlocal idx
        if idx < len(transient_excs):
            exc = transient_excs[idx]
            idx += 1
            raise exc
        return NoArgReadResp(b"small")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_flaky)
    data, name = download_url_bytes("https://example.com/flaky.bin", max_retries=4, max_bytes=10)
    assert data == b"small"
    assert name == "flaky.bin"
    assert len(sleeps) == 4

    # 2. Exhausted TimeoutError -> ProviderTimeoutError
    sleeps.clear()
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("timed out")),
    )
    with pytest.raises(errors.ProviderTimeoutError, match="Timed out"):
        download_url_bytes("https://example.com/timeout", max_retries=1)
    assert len(sleeps) == 1

    # 3. Exhausted URLError(TimeoutError) -> ProviderTimeoutError
    sleeps.clear()
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(urllib.error.URLError(TimeoutError("wrapped"))),
    )
    with pytest.raises(errors.ProviderTimeoutError, match="Timed out"):
        download_url_bytes("https://example.com/urltimeout", max_retries=1)
    assert len(sleeps) == 1

    # 4. Exhausted URLError("dns fail") -> ProviderError(retryable=True)
    sleeps.clear()
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(urllib.error.URLError("dns fail")),
    )
    with pytest.raises(errors.ProviderError) as exc_dns:
        download_url_bytes("https://example.com/dnsfail", max_retries=2)
    assert exc_dns.value.retryable is True
    assert len(sleeps) == 2

    # 5. Size cap: Content-Length > max_bytes fails immediately with ProviderResponseError
    sleeps.clear()
    cl_calls = 0

    class SizedHeaderResp:
        def __init__(self, headers: dict[str, str], body: bytes) -> None:
            self.headers = headers
            self._body = body

        def read(self, n: int = -1) -> bytes:
            return self._body[:n] if n >= 0 else self._body

        def __enter__(self) -> SizedHeaderResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    def urlopen_big_cl(req: urllib.request.Request, timeout: float = 30.0) -> SizedHeaderResp:
        nonlocal cl_calls
        cl_calls += 1
        return SizedHeaderResp({"Content-Length": "999"}, b"")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen_big_cl)
    with pytest.raises(errors.ProviderResponseError, match="Content-Length 999 exceeds max size"):
        download_url_bytes("https://example.com/bigcl", max_bytes=100, max_retries=3)
    assert cl_calls == 1
    assert sleeps == []

    # 6. Size cap: streamed body > max_bytes without Content-Length (sized read)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: SizedHeaderResp({}, b"x" * 20),
    )
    with pytest.raises(errors.ProviderResponseError, match="Response exceeds max size"):
        download_url_bytes("https://example.com/bigstream", max_bytes=10, max_retries=2)

    # 7. Size cap: streamed body > max_bytes with no-arg read TypeError fallback
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: NoArgReadResp(b"y" * 20, headers={}),
    )
    with pytest.raises(errors.ProviderResponseError, match="Response exceeds max size"):
        download_url_bytes("https://example.com/bigfallback", max_bytes=10, max_retries=2)
