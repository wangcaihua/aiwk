"""End-to-end integration tests for P0 & P1 Feishu import workflows and CLI flags."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from aiwiki.parsing.frontmatter import split_frontmatter
from aiwiki.vault import run_lint, scaffold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "skills" / "aiwiki-import-feishu" / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "import_feishu.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load_import_feishu():
    spec = importlib.util.spec_from_file_location("aiwiki_import_feishu_integration", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_png_bytes(path: Path) -> bytes:
    im = Image.new("RGB", (240, 240), (255, 255, 255))
    ImageDraw.Draw(im).rectangle([60, 60, 140, 140], fill=(40, 100, 220))
    im.save(path, format="PNG")
    return path.read_bytes()


def test_p0_write_no_index_lint_and_cli_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    offline_providers: None,
) -> None:
    mod = _load_import_feishu()
    vault = tmp_path / "vault"
    scaffold(vault)

    def fake_lark(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        if args[:2] == ["docs", "+fetch"]:
            return {
                "ok": True,
                "data": {
                    "document": {
                        "document_id": "doxWrite01",
                        "revision_id": 11,
                        "modified_time": "2026-12-09T09:00:00Z",
                        "content": (
                            "<title>Write Mode Doc</title>"
                            '<p>Intro paragraph with <img src="imgW1" alt="diagram"/>.</p>'
                        ),
                    }
                },
            }
        if args[:2] == ["docs", "+media-download"]:
            out_p = Path(args[args.index("--output") + 1]).with_suffix(".png")
            _make_png_bytes(out_p)
            return {"ok": True, "data": {"saved_path": str(out_p)}}
        raise AssertionError(f"Unexpected lark call: {args}")

    monkeypatch.setattr(mod, "_run_lark_json", fake_lark)

    # 1. Default --write indexes into docs/sources/ and runs lint
    rc = mod.main(["https://feishu.cn/docx/doxWrite01", "--vault", str(vault), "--write", "--json"])
    assert rc == 0
    res1 = json.loads(capsys.readouterr().out)
    expected_path = (vault / "docs" / "sources" / "feishu-write-mode-doc.md").resolve()
    assert res1["status"] == "imported"
    assert res1["written_path"] == str(expected_path)
    assert res1["rel_path"] == "sources/feishu-write-mode-doc.md"
    assert res1["indexed"] is True
    assert res1["lint"]["ok"] is True
    assert res1["lint"]["errors"] == 0
    assert expected_path.is_file()
    fm1, _ = split_frontmatter(expected_path.read_text(encoding="utf-8"))
    assert fm1["feishu_doc_token"] == "doxWrite01"
    assert str(fm1["feishu_revision_id"]) == "11"
    assert fm1["feishu_modified_time"] == "2026-12-09T09:00:00Z"

    # 2. --write --no-index --dir --slug skips indexing while honoring custom nested path
    rc2 = mod.main([
        "https://feishu.cn/docx/doxWrite01",
        "--vault", str(vault),
        "--dir", "custom/sub",
        "--slug", "custom-slug",
        "--write",
        "--no-index",
        "--json",
    ])
    assert rc2 == 0
    res2 = json.loads(capsys.readouterr().out)
    nested_path = (vault / "docs" / "custom" / "sub" / "custom-slug.md").resolve()
    assert res2["written_path"] == str(nested_path)
    assert res2["indexed"] is False
    assert res2["lint"]["ok"] is True
    assert "../../attachments/feishu-doxWrite01/" in nested_path.read_text(encoding="utf-8")

    # 3. CLI flag validation errors
    for bad_argv in (
        ["https://feishu.cn/docx/doxWrite01", "--write"],
        ["https://feishu.cn/wiki/wikA", "--single", "--recursive", "--vault", str(vault)],
        ["https://feishu.cn/drive/folder/fldA", "--single", "--vault", str(vault)],
    ):
        with pytest.raises(SystemExit) as se:
            mod.main(bad_argv)
        assert se.value.code == 2


def test_p0_idempotent_inplace_update_preserves_relpath_and_frontmatter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    offline_providers: None,
) -> None:
    mod = _load_import_feishu()
    vault = tmp_path / "vault"
    scaffold(vault)

    existing_file = vault / "docs" / "papers" / "custom-name.md"
    existing_file.parent.mkdir(parents=True, exist_ok=True)
    existing_file.write_text(
        "---\n"
        "title: Old Paper Title\n"
        "aliases:\n"
        "  - Custom Alias\n"
        "tags:\n"
        "  - attention\n"
        "  - llm\n"
        "zone: papers\n"
        "custom_owner: alice\n"
        "source_url: https://feishu.cn/docx/doxIdem01\n"
        "feishu_doc_token: doxIdem01\n"
        "feishu_revision_id: '1'\n"
        "---\n\n# Old Paper Title\n\nOld body.\n",
        encoding="utf-8",
    )

    def fake_lark(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        if args[:2] == ["docs", "+fetch"]:
            return {
                "ok": True,
                "data": {
                    "document": {
                        "document_id": "doxIdem01",
                        "revision_id": 2,
                        "modified_time": "2026-12-09T11:00:00Z",
                        "content": "<title>Updated Paper Title</title><p>Fresh body.</p>",
                    }
                },
            }
        raise AssertionError(f"Unexpected lark call: {args}")

    monkeypatch.setattr(mod, "_run_lark_json", fake_lark)

    rc = mod.main(["https://feishu.cn/docx/doxIdem01", "--vault", str(vault), "--write", "--json"])
    assert rc == 0
    res = json.loads(capsys.readouterr().out)

    assert res["status"] == "updated"
    assert res["rel_path"] == "papers/custom-name.md"
    assert res["written_path"] == str(existing_file.resolve())
    assert not (vault / "docs" / "sources" / "feishu-updated-paper-title.md").exists()

    updated_fm, updated_body = split_frontmatter(existing_file.read_text(encoding="utf-8"))
    assert updated_fm["title"] == "Updated Paper Title"
    assert updated_fm["aliases"] == ["Custom Alias"]
    assert updated_fm["tags"] == ["attention", "llm"]
    assert updated_fm["zone"] == "papers"
    assert updated_fm["custom_owner"] == "alice"
    assert str(updated_fm["feishu_revision_id"]) == "2"
    assert "Fresh body." in updated_body


def test_p0_internal_cross_link_rewriting_single_and_directory_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    offline_providers: None,
) -> None:
    mod = _load_import_feishu()
    vault = tmp_path / "vault"
    scaffold(vault)

    # Pre-existing Vault note referenced by single-doc import
    existing_target = vault / "docs" / "guides" / "existing-ref.md"
    existing_target.parent.mkdir(parents=True, exist_ok=True)
    existing_target.write_text(
        "---\ntitle: Existing Ref\nfeishu_doc_token: doxExistingRef\n---\n\n# Existing Ref\n",
        encoding="utf-8",
    )

    def fake_lark(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        cmd = tuple(args[:2])
        if cmd == ("drive", "+inspect"):
            return {"ok": True, "data": {"title": "Batch Hub", "token": "fldBatch01", "type": "folder"}}
        if cmd == ("drive", "files"):
            return {
                "ok": True,
                "data": {
                    "files": [
                        {"token": "doxSiblingA", "name": "Sibling A", "type": "docx"},
                        {"token": "doxSiblingB", "name": "Sibling B", "type": "docx"},
                    ],
                    "has_more": False,
                },
            }
        if cmd == ("docs", "+fetch"):
            doc_arg = args[args.index("--doc") + 1]
            if "doxSingleLink" in doc_arg:
                return {
                    "ok": True,
                    "data": {
                        "document": {
                            "document_id": "doxSingleLink",
                            "content": (
                                "<title>Single Linker</title>"
                                '<p>See <a href="https://feishu.cn/docx/doxExistingRef#sec-2">Existing</a> '
                                'and <a href="https://feishu.cn/docx/doxUnresolved">External</a>.</p>'
                                "<p>Inline code <code>https://feishu.cn/docx/doxExistingRef</code> stays raw.</p>"
                                '<pre lang="markdown"><code>[Keep](https://feishu.cn/docx/doxExistingRef)</code></pre>'
                            ),
                        }
                    },
                }
            if "doxSiblingA" in doc_arg:
                return {
                    "ok": True,
                    "data": {
                        "document": {
                            "document_id": "doxSiblingA",
                            "revision_id": 1,
                            "content": (
                                "<title>Sibling A</title>"
                                '<p>Link to <mention-doc token="doxSiblingB" title="Sibling B"/> '
                                'and <a href="https://feishu.cn/docx/doxExistingRef#top">Ref</a>.</p>'
                            ),
                        }
                    },
                }
            if "doxSiblingB" in doc_arg:
                return {
                    "ok": True,
                    "data": {
                        "document": {
                            "document_id": "doxSiblingB",
                            "revision_id": 1,
                            "content": (
                                "<title>Sibling B</title>"
                                '<p>Back to <a href="https://feishu.cn/docx/doxSiblingA#overview">Sibling A</a>.</p>'
                            ),
                        }
                    },
                }
        raise AssertionError(f"Unexpected lark call: {args}")

    monkeypatch.setattr(mod, "_run_lark_json", fake_lark)

    # 1. Single-doc --write rewrites link to existing vault doc while preserving code
    rc = mod.main(["https://feishu.cn/docx/doxSingleLink", "--vault", str(vault), "--write", "--json"])
    assert rc == 0
    single_res = json.loads(capsys.readouterr().out)
    assert single_res["rewritten_links"] == 1
    assert single_res["lint"]["ok"] is True
    assert single_res["lint"]["broken_links"] == 0

    single_text = Path(single_res["written_path"]).read_text(encoding="utf-8")
    assert "[Existing](../guides/existing-ref.md#sec-2)" in single_text
    assert "[External](https://feishu.cn/docx/doxUnresolved)" in single_text
    assert "`https://feishu.cn/docx/doxExistingRef`" in single_text
    assert "[Keep](https://feishu.cn/docx/doxExistingRef)" in single_text

    # 2. Directory batch rewrites cross-links between sibling docs planned in the same batch
    rc_dir = mod.main(["https://feishu.cn/drive/folder/fldBatch01", "--vault", str(vault), "--json"])
    assert rc_dir == 0
    dir_res = json.loads(capsys.readouterr().out)
    assert dir_res["imported_count"] == 2
    assert dir_res["rewritten_links_count"] >= 3
    assert dir_res["lint"]["ok"] is True
    assert dir_res["lint"]["broken_links"] == 0

    doc_a_txt = (vault / "docs" / "batch-hub" / "feishu-sibling-a.md").read_text(encoding="utf-8")
    doc_b_txt = (vault / "docs" / "batch-hub" / "feishu-sibling-b.md").read_text(encoding="utf-8")
    assert "[Sibling B](feishu-sibling-b.md)" in doc_a_txt
    assert "[Ref](../guides/existing-ref.md#top)" in doc_a_txt
    assert "[Sibling A](feishu-sibling-a.md#overview)" in doc_b_txt


def test_p1_auto_wiki_subtree_detection_single_and_recursive_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    offline_providers: None,
) -> None:
    mod = _load_import_feishu()
    vault = tmp_path / "vault"
    scaffold(vault)
    fetch_docs: list[str] = []

    def fake_lark(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        cmd = tuple(args[:2])
        if cmd == ("wiki", "+node-get"):
            tok = args[args.index("--node-token") + 1]
            if "wikParent" in tok:
                return {
                    "ok": True,
                    "data": {
                        "node": {
                            "space_id": "spWiki",
                            "node_token": "wikParent",
                            "obj_token": "doxParentObj",
                            "obj_type": "docx",
                            "title": "Wiki Parent",
                            "has_child": True,
                        }
                    },
                }
            if "wikLeaf" in tok:
                return {
                    "ok": True,
                    "data": {
                        "node": {
                            "space_id": "spWiki",
                            "node_token": "wikLeaf",
                            "obj_token": "doxLeafObj",
                            "obj_type": "docx",
                            "title": "Wiki Leaf",
                            "has_child": False,
                        }
                    },
                }
        if cmd == ("wiki", "+node-list"):
            ptok = args[args.index("--parent-node-token") + 1]
            if ptok == "wikParent":
                return {
                    "ok": True,
                    "data": {
                        "items": [
                            {
                                "node_token": "wikChild1",
                                "obj_token": "doxChild1Obj",
                                "obj_type": "docx",
                                "title": "Child One",
                                "has_child": False,
                            }
                        ]
                    },
                }
            return {"ok": True, "data": {"items": []}}
        if cmd == ("docs", "+fetch"):
            doc_arg = args[args.index("--doc") + 1]
            fetch_docs.append(doc_arg)
            tok = doc_arg.rsplit("/", 1)[-1]
            return {
                "ok": True,
                "data": {
                    "document": {
                        "document_id": tok,
                        "revision_id": 5,
                        "content": f"<title>Doc {tok}</title><p>Content of {tok}.</p>",
                    }
                },
            }
        raise AssertionError(f"Unexpected lark call: {args}")

    monkeypatch.setattr(mod, "_run_lark_json", fake_lark)

    # 1. Auto-detect Wiki parent node (has_child=True) without --recursive -> directory import
    rc_auto = mod.main(["https://feishu.cn/wiki/wikParent", "--vault", str(vault), "--json"])
    assert rc_auto == 0
    auto_res = json.loads(capsys.readouterr().out)
    assert auto_res["root_dir"] == "wiki-parent"
    assert auto_res["imported_count"] == 2
    assert auto_res["lint"]["ok"] is True
    assert (vault / "docs" / "wiki-parent" / "feishu-wiki-parent.md").is_file()
    assert (vault / "docs" / "wiki-parent" / "feishu-child-one.md").is_file()
    child_fm, _ = split_frontmatter((vault / "docs" / "wiki-parent" / "feishu-child-one.md").read_text(encoding="utf-8"))
    assert child_fm["feishu_wiki_token"] == "wikChild1"

    # 2. --single overrides has_child=True -> imports single doc using obj_token and persists feishu_wiki_token
    fetch_docs.clear()
    rc_single = mod.main([
        "https://feishu.cn/wiki/wikParent",
        "--single",
        "--write",
        "--dir", "single-wiki",
        "--vault", str(vault),
        "--json",
    ])
    assert rc_single == 0
    single_res = json.loads(capsys.readouterr().out)
    assert fetch_docs == ["doxParentObj"]
    assert single_res["doc_token"] == "doxParentObj"
    assert single_res["wiki_token"] == "wikParent"
    single_fm, _ = split_frontmatter(Path(single_res["written_path"]).read_text(encoding="utf-8"))
    assert single_fm["feishu_doc_token"] == "doxParentObj"
    assert single_fm["feishu_wiki_token"] == "wikParent"
    assert single_fm["source_url"] == "https://feishu.cn/wiki/wikParent"

    # 3. Wiki leaf (has_child=False) -> single doc using obj_token
    fetch_docs.clear()
    rc_leaf = mod.main(["https://feishu.cn/wiki/wikLeaf", "--write", "--vault", str(vault), "--json"])
    assert rc_leaf == 0
    leaf_res = json.loads(capsys.readouterr().out)
    assert fetch_docs == ["doxLeafObj"]
    leaf_fm, _ = split_frontmatter(Path(leaf_res["written_path"]).read_text(encoding="utf-8"))
    assert leaf_fm["feishu_doc_token"] == "doxLeafObj"
    assert leaf_fm["feishu_wiki_token"] == "wikLeaf"

    # 4. Bare wiki token with --recursive forces tree import even when has_child=False
    rc_rec = mod.main(["wikLeaf", "--recursive", "--dir", "forced-leaf-tree", "--vault", str(vault), "--json"])
    assert rc_rec == 0
    rec_res = json.loads(capsys.readouterr().out)
    assert rec_res["root_dir"] == "forced-leaf-tree"
    assert rec_res["imported_count"] == 1


def test_p1_incremental_sync_skip_and_force_across_single_directory_and_reimport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    offline_providers: None,
) -> None:
    mod = _load_import_feishu()
    vault = tmp_path / "vault"
    scaffold(vault)

    revisions = {"doxSync1": "10", "doxSync2": "20"}
    media_downloads: list[str] = []

    def fake_lark(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        cmd = tuple(args[:2])
        if cmd == ("drive", "+inspect"):
            return {"ok": True, "data": {"title": "Sync Dir", "token": "fldSync", "type": "folder"}}
        if cmd == ("drive", "files"):
            return {
                "ok": True,
                "data": {
                    "files": [
                        {"token": "doxSync1", "name": "Sync One", "type": "docx"},
                        {"token": "doxSync2", "name": "Sync Two", "type": "docx"},
                    ],
                    "has_more": False,
                },
            }
        if cmd == ("docs", "+fetch"):
            doc_arg = args[args.index("--doc") + 1]
            tok = doc_arg.rsplit("/", 1)[-1]
            rev = revisions[tok]
            return {
                "ok": True,
                "data": {
                    "document": {
                        "document_id": tok,
                        "revision_id": rev,
                        "modified_time": "2026-12-09T12:00:00Z",
                        "content": f'<title>{tok} v{rev}</title><p><img src="img_{tok}_{rev}" alt="fig"/></p>',
                    }
                },
            }
        if cmd == ("docs", "+media-download"):
            tok = args[args.index("--token") + 1]
            media_downloads.append(tok)
            out_p = Path(args[args.index("--output") + 1]).with_suffix(".png")
            _make_png_bytes(out_p)
            return {"ok": True, "data": {"saved_path": str(out_p)}}
        raise AssertionError(f"Unexpected lark call: {args}")

    monkeypatch.setattr(mod, "_run_lark_json", fake_lark)

    # 1. Single-doc initial import -> imported
    rc1 = mod.main(["https://feishu.cn/docx/doxSync1", "--vault", str(vault), "--write", "--json"])
    assert rc1 == 0
    r1 = json.loads(capsys.readouterr().out)
    assert r1["status"] == "imported"
    assert len(media_downloads) == 1

    # 2. Single-doc repeat with same revision -> skipped_unchanged, zero media downloads
    media_downloads.clear()
    rc2 = mod.main(["https://feishu.cn/docx/doxSync1", "--vault", str(vault), "--write", "--json"])
    assert rc2 == 0
    r2 = json.loads(capsys.readouterr().out)
    assert r2["status"] == "skipped_unchanged"
    assert r2["skipped_unchanged"] is True
    assert media_downloads == []

    # 3. Single-doc repeat with --force -> re-imports even with matching revision
    rc3 = mod.main(["https://feishu.cn/docx/doxSync1", "--vault", str(vault), "--write", "--force", "--json"])
    assert rc3 == 0
    r3 = json.loads(capsys.readouterr().out)
    assert r3["status"] == "updated"

    # 4. Directory import: doxSync1 unchanged (kept at docs/sources/feishu-doxsync1-v10.md), doxSync2 new
    rc_dir1 = mod.main(["https://feishu.cn/drive/folder/fldSync", "--vault", str(vault), "--json"])
    assert rc_dir1 == 0
    d_res1 = json.loads(capsys.readouterr().out)
    assert d_res1["imported_count"] == 1
    assert d_res1["skipped_unchanged_count"] == 1
    assert d_res1["documents"][0]["doc_token"] == "doxSync2"

    # 5. --reimport-vault: bump doxSync2 revision, leave doxSync1 unchanged -> 1 skipped, 1 reimported
    revisions["doxSync2"] = "21"
    rc_re = mod.main(["--reimport-vault", "--vault", str(vault), "--workers", "2", "--json"])
    assert rc_re == 0
    re_res = json.loads(capsys.readouterr().out)
    assert re_res["reimported_count"] == 1
    assert re_res["skipped_unchanged_count"] == 1
    assert re_res["changed_docs"] == ["feishu-sync-two"]
    assert re_res["lint"]["ok"] is True

    # 6. --reimport-vault --force reimports both
    rc_re_force = mod.main(["--reimport-vault", "--force", "--vault", str(vault), "--workers", "2", "--json"])
    assert rc_re_force == 0
    re_force = json.loads(capsys.readouterr().out)
    assert re_force["reimported_count"] == 2
    assert re_force["skipped_unchanged_count"] == 0


def test_p1_file_attachments_rich_xml_blocks_and_extended_frontmatter_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    offline_providers: None,
) -> None:
    mod = _load_import_feishu()
    vault = tmp_path / "vault"
    scaffold(vault)

    xml = (
        "<title>Rich Blocks &amp; Files</title>"
        '<p>Diagram <img src="imgRich1" alt="Arch"/> and whiteboard <whiteboard token="wbRich1"/>.</p>'
        '<file token="filSpec1" name="design spec.pdf"/>'
        '<attachment file_token="filData2">metrics.csv</attachment>'
        '<toggle title="Implementation Details">'
        "<p>Hidden explanation</p>"
        "<ul><li>Item A</li></ul>"
        "</toggle>"
        '<p>Contact <mention-user name="Alice"/> and check <mention-doc token="doxRef9" title="Ref Doc"/>.</p>'
        '<sheet token="shtRich1" title="Q4 KPIs"/>'
        '<bitable token="basRich1" title="Issue Tracker"/>'
        "<table><tr><th>Item</th></tr><tr><td><p>Done</p></td></tr></table>"
    )
    table_cnt, legacy_tasks = mod._collect_media_tasks(xml)
    assert table_cnt == 1
    assert legacy_tasks == [
        ("imgRich1", "media"),
        ("wbRich1", "whiteboard"),
        ("filSpec1", "file"),
        ("filData2", "file"),
    ]

    dl_calls: list[tuple[str, bool]] = []

    def fake_lark(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        cmd = tuple(args[:2])
        if cmd == ("wiki", "+node-get"):
            return {
                "ok": True,
                "data": {
                    "node": {
                        "space_id": "sp1",
                        "node_token": "wikRichNode",
                        "obj_token": "doxRich01",
                        "obj_type": "docx",
                        "title": "Rich Blocks & Files",
                        "has_child": False,
                    }
                },
            }
        if cmd == ("docs", "+fetch"):
            return {
                "ok": True,
                "data": {
                    "document": {
                        "document_id": "doxRich01",
                        "revision_id": 99,
                        "modified_time": "2026-12-09T14:30:00Z",
                        "content": xml,
                    }
                },
            }
        if cmd == ("docs", "+media-download"):
            tok = args[args.index("--token") + 1]
            is_wb = "--type" in args and args[args.index("--type") + 1] == "whiteboard"
            dl_calls.append((tok, is_wb))
            out_prefix = Path(args[args.index("--output") + 1])
            if tok == "filSpec1":
                out_f = out_prefix.with_suffix(".pdf")
                out_f.write_bytes(b"%PDF-1.4 spec")
            elif tok == "filData2":
                out_f = out_prefix.with_suffix(".csv")
                out_f.write_bytes(b"col1,col2\n1,2\n")
            else:
                out_f = out_prefix.with_suffix(".png")
                _make_png_bytes(out_f)
            return {"ok": True, "data": {"saved_path": str(out_f)}}
        raise AssertionError(f"Unexpected lark call: {args}")

    monkeypatch.setattr(mod, "_run_lark_json", fake_lark)

    rc = mod.main([
        "https://feishu.cn/wiki/wikRichNode",
        "--vault", str(vault),
        "--write",
        "--json",
    ])
    assert rc == 0
    res = json.loads(capsys.readouterr().out)

    assert res["lint"]["ok"] is True
    assert res["lint"]["errors"] == 0
    assert res["lint"]["missing_attachments"] == 0
    assert ("wbRich1", True) in dl_calls
    assert ("filSpec1", False) in dl_calls
    assert ("filData2", False) in dl_calls

    written_text = Path(res["written_path"]).read_text(encoding="utf-8")
    fm, body = split_frontmatter(written_text)
    assert fm["feishu_doc_token"] == "doxRich01"
    assert fm["feishu_wiki_token"] == "wikRichNode"
    assert str(fm["feishu_revision_id"]) == "99"
    assert fm["feishu_modified_time"] == "2026-12-09T14:30:00Z"

    assert "[📎 design spec.pdf](../attachments/feishu-doxRich01/file-3-filSpec1-design-spec-" in body
    assert ".pdf)" in body
    assert "[📎 metrics.csv](../attachments/feishu-doxRich01/file-4-filData2-metrics-" in body
    assert ".csv)" in body
    assert "<details>\n<summary>Implementation Details</summary>" in body
    assert "@Alice" in body
    assert "[Ref Doc](https://feishu.cn/docx/doxRef9)" in body
    assert "> [!info] 飞书表格\n> [Q4 KPIs](https://feishu.cn/sheets/shtRich1)" in body
    assert "> [!info] 飞书多维表格\n> [Issue Tracker](https://feishu.cn/base/basRich1)" in body
    assert run_lint(vault)["ok"] is True
