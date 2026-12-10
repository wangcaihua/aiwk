"""Unit tests for skills/aiwiki-import-feishu/scripts/feishu_lib/vault_sync.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "skills" / "aiwiki-import-feishu" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from feishu_lib.vault_sync import (  # noqa: E402
    FeishuVaultEntry,
    build_feishu_vault_index,
    build_token_to_rel_path,
    extract_feishu_url_tokens,
    find_existing_feishu_doc,
    is_feishu_doc_unchanged,
    rewrite_feishu_internal_links,
)


def _write_doc(vault: Path, rel_path: str, content: str) -> Path:
    target = vault / "docs" / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def test_extract_feishu_url_tokens_filters_non_feishu_hosts() -> None:
    assert extract_feishu_url_tokens("https://feishu.cn/docx/doxcnA1") == ("doxcnA1",)
    assert extract_feishu_url_tokens(
        "https://bytedance.larkoffice.com/wiki/wikcnB2?from=copylink#sec-1"
    ) == ("wikcnB2",)
    assert extract_feishu_url_tokens("https://acme.larksuite.com/docx/doxcnC3/") == ("doxcnC3",)
    assert extract_feishu_url_tokens("https://en.wikipedia.org/wiki/Attention") == ()
    assert extract_feishu_url_tokens("https://github.com/org/repo/wiki/Architecture") == ()
    assert extract_feishu_url_tokens(None) == ()


def test_build_feishu_vault_index_and_find_existing_doc(temp_vault: Path) -> None:
    # 1. Full metadata note with both doc_token and wiki_token + tags/aliases
    _write_doc(
        temp_vault,
        "papers/feishu-attention.md",
        "---\n"
        "title: Attention Notes\n"
        "aliases:\n"
        "  - Attn\n"
        "  - Transformer\n"
        "tags: [llm, paper]\n"
        "source_url: https://bytedance.feishu.cn/wiki/wikcnAttn01?from=share\n"
        "feishu_doc_token: doxcnAttn01\n"
        "feishu_wiki_token: wikcnAttn01\n"
        "feishu_revision_id: 17\n"
        "feishu_modified_time: 2026-04-01T12:00:00Z\n"
        "---\n\n"
        "# Attention Notes\n",
    )

    # 2. Legacy note imported via source_url only (no feishu_doc_token / feishu_wiki_token)
    _write_doc(
        temp_vault,
        "legacy/wiki-only.md",
        "---\n"
        "title: Legacy Wiki\n"
        "tags: legacy, feishu\n"
        "aliases: Old Name\n"
        "source_url: https://feishu.cn/wiki/wikcnLegacy99#top\n"
        "---\n\n"
        "# Legacy Wiki\n",
    )

    # 3. Legacy note with /docx/ source_url only
    _write_doc(
        temp_vault,
        "legacy/docx-only.md",
        "---\n"
        "title: Legacy Docx\n"
        "source_url: https://acme.larksuite.com/docx/doxcnLegacy88\n"
        "---\n\n"
        "# Legacy Docx\n",
    )

    # 4. Non-Feishu web clip (must NOT be indexed despite /wiki/ in URL)
    _write_doc(
        temp_vault,
        "web/wikipedia.md",
        "---\n"
        "title: Wikipedia\n"
        "source_url: https://en.wikipedia.org/wiki/Transformer\n"
        "---\n\n"
        "# Wikipedia\n",
    )

    # 5. Ignored directory must not be indexed
    _write_doc(
        temp_vault,
        ".obsidian/hidden.md",
        "---\nfeishu_doc_token: doxcnHidden\n---\n",
    )

    index = build_feishu_vault_index(temp_vault)

    # Non-Feishu and hidden docs are excluded
    assert "Transformer" not in index
    assert "wiki:Transformer" not in index
    assert "doxcnHidden" not in index

    # Full metadata entry checks
    entry = find_existing_feishu_doc(index, doc_token="doxcnAttn01")
    assert entry is not None
    assert entry.rel_path == "papers/feishu-attention.md"
    assert entry.abs_path == (temp_vault / "docs" / "papers" / "feishu-attention.md").resolve()
    assert entry.feishu_doc_token == "doxcnAttn01"
    assert entry.feishu_wiki_token == "wikcnAttn01"
    assert entry.source_url_tokens == ("wikcnAttn01",)
    assert entry.feishu_revision_id == "17"
    assert entry.feishu_modified_time == "2026-04-01T12:00:00+00:00"
    assert entry.title == "Attention Notes"
    assert entry.tags == ["llm", "paper"]
    assert entry.aliases == ["Attn", "Transformer"]

    # Lookup via wiki_token or source_url resolves same entry
    assert find_existing_feishu_doc(index, wiki_token="wikcnAttn01") is entry
    assert (
        find_existing_feishu_doc(
            index, source_url="https://feishu.cn/wiki/wikcnAttn01?from=x"
        )
        is entry
    )

    # Legacy wiki source_url-only note resolves via wiki_token or source_url (even if doc_token misses)
    legacy_wiki = find_existing_feishu_doc(
        index,
        doc_token="doxcnNewUnseen",
        wiki_token="wikcnLegacy99",
    )
    assert legacy_wiki is not None
    assert legacy_wiki.rel_path == "legacy/wiki-only.md"
    assert legacy_wiki.tags == ["legacy", "feishu"]
    assert legacy_wiki.aliases == ["Old Name"]

    # Legacy docx source_url-only note resolves via doc_token
    legacy_docx = find_existing_feishu_doc(index, doc_token="doxcnLegacy88")
    assert legacy_docx is not None
    assert legacy_docx.rel_path == "legacy/docx-only.md"

    # Unmatched lookup returns None
    assert find_existing_feishu_doc(index, doc_token="doxcnMissing") is None
    assert find_existing_feishu_doc(index) is None


def test_find_existing_feishu_doc_priority_and_explicit_precedence(temp_vault: Path) -> None:
    _write_doc(
        temp_vault,
        "a-url-only.md",
        "---\ntitle: URL Only\nsource_url: https://feishu.cn/docx/doxcnShared\n---\n",
    )
    _write_doc(
        temp_vault,
        "z-explicit.md",
        "---\ntitle: Explicit\nfeishu_doc_token: doxcnShared\nfeishu_wiki_token: wikcnPri\n---\n",
    )
    _write_doc(
        temp_vault,
        "b-wiki.md",
        "---\ntitle: Wiki Only\nfeishu_wiki_token: wikcnOther\n---\n",
    )

    index = build_feishu_vault_index(temp_vault)
    # Explicit token entry wins over alphabetical earlier URL-only entry
    matched = find_existing_feishu_doc(index, doc_token="doxcnShared")
    assert matched is not None
    assert matched.rel_path == "z-explicit.md"

    # doc_token takes priority over wiki_token, which takes priority over source_url
    by_doc = find_existing_feishu_doc(
        index,
        doc_token="doxcnShared",
        wiki_token="wikcnOther",
        source_url="https://feishu.cn/wiki/wikcnOther",
    )
    assert by_doc is not None
    assert by_doc.rel_path == "z-explicit.md"

    by_wiki = find_existing_feishu_doc(
        index,
        doc_token="doxcnMissing",
        wiki_token="wikcnOther",
        source_url="https://feishu.cn/docx/doxcnShared",
    )
    assert by_wiki is not None
    assert by_wiki.rel_path == "b-wiki.md"


def test_is_feishu_doc_unchanged_cases(tmp_path: Path) -> None:
    assert is_feishu_doc_unchanged(None, remote_revision_id="1") is False

    base = FeishuVaultEntry(
        rel_path="doc.md",
        abs_path=tmp_path / "doc.md",
        feishu_doc_token="doxcn1",
        feishu_revision_id="10",
        feishu_modified_time="2026-04-01T12:00:00Z",
    )
    # Revision ID takes precedence over modified_time
    assert is_feishu_doc_unchanged(base, remote_revision_id="10", remote_modified_time="2026-05-01T00:00:00Z") is True
    assert is_feishu_doc_unchanged(base, remote_revision_id="11", remote_modified_time="2026-04-01T12:00:00Z") is False

    # Falls back to modified_time when revision ID missing on either side
    assert is_feishu_doc_unchanged(base, remote_revision_id=None, remote_modified_time="2026-04-01T12:00:00+00:00") is True
    assert is_feishu_doc_unchanged(base, remote_revision_id=None, remote_modified_time="2026-04-01T20:00:00+08:00") is True
    assert is_feishu_doc_unchanged(base, remote_revision_id=None, remote_modified_time="2026-04-01T13:00:00Z") is False

    # Epoch seconds / milliseconds normalization
    epoch_entry = FeishuVaultEntry(
        rel_path="epoch.md",
        abs_path=tmp_path / "epoch.md",
        feishu_modified_time="1711965600",
    )
    assert is_feishu_doc_unchanged(epoch_entry, remote_modified_time="1711965600") is True
    assert is_feishu_doc_unchanged(epoch_entry, remote_modified_time="1711965600000") is True
    assert is_feishu_doc_unchanged(epoch_entry, remote_modified_time="2024-04-01T10:00:00Z") is True
    assert is_feishu_doc_unchanged(epoch_entry, remote_modified_time="1711965601") is False

    # Missing metadata on local or remote errs toward updating
    no_meta = FeishuVaultEntry(rel_path="nometa.md", abs_path=tmp_path / "nometa.md")
    assert is_feishu_doc_unchanged(no_meta, remote_revision_id="10", remote_modified_time="2026-04-01T12:00:00Z") is False
    assert is_feishu_doc_unchanged(base) is False


def test_rewrite_feishu_internal_links_relative_paths_and_anchors() -> None:
    token_map = {
        "doxcnSame": "notes/same.md",
        "wikcnChild": "notes/sub/child.md",
        "docx:doxcnRoot": "root.md",
        "wiki:wikcnSibling": "other/sibling.md",
    }
    md = (
        "---\n"
        "title: Current\n"
        "source_url: https://feishu.cn/docx/doxcnSame\n"
        "---\n\n"
        "# Current\n\n"
        "- Same dir: [Same](https://feishu.cn/docx/doxcnSame)\n"
        "- Nested with query+anchor: [Child](https://bytedance.feishu.cn/wiki/wikcnChild?from=copylink#section-2)\n"
        "- Parent/root with CJK anchor: [Root](https://acme.larksuite.com/docx/doxcnRoot#概述)\n"
        "- Sibling dir with title: [Sibling](<https://acme.larkoffice.com/wiki/wikcnSibling#h3> \"Sibling Title\")\n"
        "- Unresolved external Feishu: [Ext](https://feishu.cn/docx/doxcnUnknown#x)\n"
        "- Non-Feishu wiki untouched: [GH](https://github.com/org/repo/wiki/doxcnSame)\n"
        "- Image link untouched: ![img](https://feishu.cn/docx/doxcnSame)\n"
        "- Linked image rewritten: [![img](att/a.png)](https://feishu.cn/docx/doxcnSame)\n"
        "- Autolink: <https://feishu.cn/docx/doxcnSame#top>\n"
        "- Bare mention: 参考https://feishu.cn/wiki/wikcnChild?tab=1#end。\n"
        "\n"
        "[ref1]: https://feishu.cn/docx/doxcnRoot#refs\n"
        "[ref2]: <https://feishu.cn/wiki/wikcnSibling> \"Ref Title\"\n"
    )

    rewritten, count = rewrite_feishu_internal_links(
        md,
        current_rel_path="notes/current.md",
        token_to_rel_path=token_map,
    )

    assert count == 9
    # Frontmatter source_url MUST stay intact
    assert "source_url: https://feishu.cn/docx/doxcnSame\n" in rewritten
    # Relative paths and anchors
    assert "[Same](same.md)" in rewritten
    assert "[Child](sub/child.md#section-2)" in rewritten
    assert "[Root](../root.md#概述)" in rewritten
    assert '[Sibling](../other/sibling.md#h3 "Sibling Title")' in rewritten
    # Unresolved / non-Feishu / image links untouched
    assert "[Ext](https://feishu.cn/docx/doxcnUnknown#x)" in rewritten
    assert "[GH](https://github.com/org/repo/wiki/doxcnSame)" in rewritten
    assert "![img](https://feishu.cn/docx/doxcnSame)" in rewritten
    assert "[![img](att/a.png)](same.md)" in rewritten
    # Autolink, bare mention, reference links
    assert "[same.md#top](same.md#top)" in rewritten
    assert "参考[sub/child.md#end](sub/child.md#end)。" in rewritten
    assert "[ref1]: ../root.md#refs" in rewritten
    assert '[ref2]: ../other/sibling.md "Ref Title"' in rewritten


def test_rewrite_feishu_internal_links_skips_code_blocks_and_inline_code() -> None:
    token_map = {"doxcnTarget": "target.md", "wikcnTarget": "sub/wiki-target.md"}
    md = (
        "# Code Preservation\n\n"
        "Inline code `[Link](https://feishu.cn/docx/doxcnTarget)` stays intact.\n\n"
        "Multi-backtick `` `nested` [Link](https://feishu.cn/wiki/wikcnTarget) `` stays intact.\n\n"
        "Escaped \\`[Real After Escaped](https://feishu.cn/docx/doxcnTarget)\n\n"
        "Unclosed `typo in paragraph one.\n\n"
        "[Real In Paragraph Two](https://feishu.cn/wiki/wikcnTarget#p2)\n\n"
        "```markdown\n"
        "[Fence Backtick](https://feishu.cn/docx/doxcnTarget)\n"
        "https://feishu.cn/wiki/wikcnTarget\n"
        "```\n\n"
        "~~~\n"
        "[Fence Tilde](https://feishu.cn/docx/doxcnTarget)\n"
        "[ref]: https://feishu.cn/wiki/wikcnTarget\n"
        "~~~\n\n"
        "After fences: [Final](https://feishu.cn/docx/doxcnTarget#done)\n"
    )

    rewritten, count = rewrite_feishu_internal_links(
        md,
        current_rel_path="index.md",
        token_to_rel_path=token_map,
    )

    assert count == 3
    assert "`[Link](https://feishu.cn/docx/doxcnTarget)`" in rewritten
    assert "`` `nested` [Link](https://feishu.cn/wiki/wikcnTarget) ``" in rewritten
    assert "[Real After Escaped](target.md)" in rewritten
    assert "[Real In Paragraph Two](sub/wiki-target.md#p2)" in rewritten
    assert "[Fence Backtick](https://feishu.cn/docx/doxcnTarget)" in rewritten
    assert "https://feishu.cn/wiki/wikcnTarget\n```" in rewritten
    assert "[Fence Tilde](https://feishu.cn/docx/doxcnTarget)" in rewritten
    assert "[ref]: https://feishu.cn/wiki/wikcnTarget" in rewritten
    assert "[Final](target.md#done)" in rewritten


def test_build_token_to_rel_path_integrates_with_rewrite(temp_vault: Path) -> None:
    _write_doc(
        temp_vault,
        "notes/doc-a.md",
        "---\ntitle: Doc A\nfeishu_doc_token: doxcnA\n---\n\n# Doc A\n",
    )
    _write_doc(
        temp_vault,
        "guides/doc-b.md",
        "---\ntitle: Doc B\nfeishu_wiki_token: wikcnB\n---\n\n# Doc B\n\nSee [A](https://feishu.cn/docx/doxcnA).\n",
    )

    index = build_feishu_vault_index(temp_vault)
    token_map = build_token_to_rel_path(index)
    body = (temp_vault / "docs" / "guides" / "doc-b.md").read_text(encoding="utf-8")
    rewritten, count = rewrite_feishu_internal_links(
        body, current_rel_path="guides/doc-b.md", token_to_rel_path=token_map
    )
    assert count == 1
    assert "See [A](../notes/doc-a.md)." in rewritten
