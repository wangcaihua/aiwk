"""Unit tests for metadata fetch, file media download, and wiki detection in lark_client.py."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "skills" / "aiwiki-import-feishu" / "scripts"
for _p in (str(SCRIPTS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import feishu_lib.lark_client as lc  # noqa: E402


# ---------------------------------------------------------------------------
# fetch_feishu_doc_with_meta & fetch_feishu_doc backwards compatibility
# ---------------------------------------------------------------------------


def test_fetch_feishu_doc_with_meta_full_metadata() -> None:
    seen_args: list[list[str]] = []

    def fake_run(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        seen_args.append(args)
        return {
            "ok": True,
            "data": {
                "document": {
                    "document_id": "doxcnFull01",
                    "revision_id": 42,
                    "modified_time": "1733700000",
                    "url": "https://bytedance.larkoffice.com/docx/doxcnFull01",
                    "content": "<title><b>Kernel</b> Design Spec</title><p>Hello</p>",
                }
            },
        }

    res = lc.fetch_feishu_doc_with_meta("doxcnFull01", run_lark_fn=fake_run)
    assert seen_args == [
        ["docs", "+fetch", "--as", "user", "--doc", "doxcnFull01", "--format", "json"]
    ]
    assert res["doc_token"] == "doxcnFull01"
    assert res["title"] == "Kernel Design Spec"
    assert res["revision_id"] == "42"
    assert res["modified_time"] == "1733700000"
    assert res["url"] == "https://bytedance.larkoffice.com/docx/doxcnFull01"
    assert "<p>Hello</p>" in res["xml_content"]
    assert res["raw"]["ok"] is True


def test_fetch_feishu_doc_with_meta_variant_and_minimal_fields() -> None:
    # Minimal response without revision/modified/title/url
    minimal = lc.fetch_feishu_doc_with_meta(
        "doxcnMin01",
        run_lark_fn=lambda *_a, **_kw: {
            "ok": True,
            "data": {"document": {"document_id": "doxcnMin01", "content": "<p>Body only</p>"}},
        },
    )
    assert minimal["doc_token"] == "doxcnMin01"
    assert minimal["title"] is None
    assert minimal["revision_id"] is None
    assert minimal["modified_time"] is None
    assert minimal["url"] == "https://feishu.cn/docx/doxcnMin01"
    assert minimal["xml_content"] == "<p>Body only</p>"

    # Variant metadata keys + malformed XML title fallback + input URL preservation
    variant = lc.fetch_feishu_doc_with_meta(
        "https://feishu.cn/wiki/wikcnVar02",
        run_lark_fn=lambda *_a, **_kw: {
            "ok": True,
            "data": {
                "latest_modify_time": "2026-12-09T12:00:00Z",
                "document": {
                    "document_id": "doxcnVar02",
                    "revision": 7,
                    "content": "<title>Raw <i>Fallback</i></title><p>unclosed",
                },
            },
        },
    )
    assert variant["doc_token"] == "doxcnVar02"
    assert variant["title"] == "Raw Fallback"
    assert variant["revision_id"] == "7"
    assert variant["modified_time"] == "2026-12-09T12:00:00Z"
    assert variant["url"] == "https://feishu.cn/wiki/wikcnVar02"

    # Rejects non-dict response
    with pytest.raises(RuntimeError, match="Unexpected lark-cli response type"):
        lc.fetch_feishu_doc_with_meta("doxcnBad", run_lark_fn=lambda *_a, **_kw: ["bad"])  # type: ignore[return-value]


def test_fetch_feishu_doc_backwards_compatible_tuple() -> None:
    tok, xml, url = lc.fetch_feishu_doc(
        "https://bytedance.larkoffice.com/wiki/wikcnCompat01",
        run_lark_fn=lambda *_a, **_kw: {
            "ok": True,
            "data": {
                "document": {
                    "document_id": "doxcnCompat01",
                    "revision_id": 9,
                    "url": "https://feishu.cn/docx/doxcnCompat01",
                    "content": "<title>Compat</title><p>Hi</p>",
                }
            },
        },
    )
    assert tok == "doxcnCompat01"
    assert xml == "<title>Compat</title><p>Hi</p>"
    assert url == "https://bytedance.larkoffice.com/wiki/wikcnCompat01"

    tok2, xml2, url2 = lc.fetch_feishu_doc(
        "doxcnBare02",
        run_lark_fn=lambda *_a, **_kw: {
            "ok": True,
            "data": {"document": {"document_id": "doxcnBare02", "content": ""}},
        },
    )
    assert (tok2, xml2, url2) == ("doxcnBare02", "", "https://feishu.cn/docx/doxcnBare02")


# ---------------------------------------------------------------------------
# download_media_item: file, image, whiteboard, sanitization, errors
# ---------------------------------------------------------------------------


def test_download_media_item_file_sanitization_extensions_and_cache(tmp_path: Path) -> None:
    dl_tmp = tmp_path / "dl_tmp"
    dl_tmp.mkdir()
    bucket_dir = tmp_path / "vault" / "docs" / "attachments" / "feishu-doc1"
    calls: list[list[str]] = []

    def fake_run(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        calls.append(args)
        tok = args[args.index("--token") + 1]
        out_prefix = Path(args[args.index("--output") + 1])
        if tok == "filPdf001":
            saved = out_prefix.with_suffix(".pdf")
            saved.write_bytes(b"%PDF-1.4 payload")
            return {"ok": True, "data": {"saved_path": str(saved)}}
        if tok == "filXlsx02":
            # Simulate lark-cli writing an extensionless or .bin temp file while attachment name has .xlsx
            saved = out_prefix.with_suffix(".bin")
            saved.write_bytes(b"PK\x03\x04 xlsx payload")
            return {"ok": True, "data": {"saved_path": str(saved)}}
        if tok == "filZip003":
            saved = out_prefix.with_suffix(".zip")
            saved.write_bytes(b"PK\x03\x04 zip payload")
            return {"ok": True, "data": {"saved_path": str(saved), "file_name": "Release Bundle.ZIP"}}
        if tok == "filNoExt4":
            saved = out_prefix
            saved.write_bytes(b"opaque-binary-data")
            return {"ok": True, "data": {"saved_path": str(saved)}}
        raise AssertionError(f"Unexpected token: {tok}")

    # 1. Path traversal filename + .pdf preserved + --type whiteboard omitted
    tok1, rel1 = lc.download_media_item(
        "filPdf001",
        "file",
        1,
        dl_tmp,
        bucket_dir,
        "feishu-doc1",
        filename="../../etc/Q4 Report (Final).PDF",
        run_lark_fn=fake_run,
    )
    assert tok1 == "filPdf001"
    assert "--type" not in calls[-1]
    assert rel1.startswith("../attachments/feishu-doc1/file-1-filPdf00-Q4-Report-Final-")
    assert rel1.endswith(".pdf")
    assert ".." not in Path(rel1).name
    assert (bucket_dir / Path(rel1).name).is_file()

    # 2. .bin download upgraded to .xlsx from sanitized attachment filename
    _, rel2 = lc.download_media_item(
        "filXlsx02",
        "file",
        2,
        dl_tmp,
        bucket_dir,
        "feishu-doc1",
        filename="C:\\fakepath\\预算表 2026.xlsx",
        run_lark_fn=fake_run,
    )
    assert rel2.endswith(".xlsx")
    assert rel2.startswith("../attachments/feishu-doc1/file-2-filXlsx0-2026-")

    # 3. Filename extracted from response metadata when caller didn't pass filename
    _, rel3 = lc.download_media_item(
        "filZip003",
        "file",
        3,
        dl_tmp,
        bucket_dir,
        "feishu-doc1",
        run_lark_fn=fake_run,
    )
    assert rel3.endswith(".zip")
    assert "Release-Bundle" in rel3

    # 4. Extensionless file attachment must NOT gain bogus .png extension
    _, rel4 = lc.download_media_item(
        "filNoExt4",
        "file",
        4,
        dl_tmp,
        bucket_dir,
        "feishu-doc1",
        run_lark_fn=fake_run,
    )
    assert "." not in Path(rel4).name
    assert rel4.startswith("../attachments/feishu-doc1/file-4-filNoExt-")

    # 5. Cache hit skips runner completely
    _, rel1_cached = lc.download_media_item(
        "filPdf001",
        "file",
        1,
        dl_tmp,
        bucket_dir,
        "feishu-doc1",
        filename="ignored.pdf",
        run_lark_fn=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("cache miss")),
    )
    assert rel1_cached == rel1


def test_download_media_item_image_whiteboard_and_errors(tmp_path: Path) -> None:
    dl_tmp = tmp_path / "dl_tmp"
    dl_tmp.mkdir()
    bucket_dir = tmp_path / "att" / "feishu-wb"
    recorded: list[list[str]] = []

    def fake_run(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        recorded.append(args)
        tok = args[args.index("--token") + 1]
        out_prefix = Path(args[args.index("--output") + 1])
        if tok == "imgTok001":
            # Extensionless image still defaults to .png
            out_prefix.write_bytes(b"raw-img-bytes")
            return {"ok": True, "data": {"saved_path": str(out_prefix)}}
        if tok == "wbTok0002":
            out_file = out_prefix.with_suffix(".png")
            canvas = Image.new("RGB", (600, 600), (255, 255, 255))
            ImageDraw.Draw(canvas).rectangle([100, 100, 300, 220], fill=(30, 90, 210))
            canvas.save(out_file, format="PNG")
            return {"ok": True, "data": {"saved_path": str(out_file)}}
        return {"ok": True, "data": {}}

    # Image behavior
    _, rel_img = lc.download_media_item(
        "imgTok001", "image", 1, dl_tmp, bucket_dir, "feishu-wb", run_lark_fn=fake_run
    )
    assert "--type" not in recorded[-1]
    assert rel_img.endswith(".png")

    # Whiteboard behavior passes --type whiteboard and trims whitespace
    _, rel_wb = lc.download_media_item(
        "wbTok0002", "whiteboard", 2, dl_tmp, bucket_dir, "feishu-wb", run_lark_fn=fake_run
    )
    assert "--type" in recorded[-1]
    assert recorded[-1][recorded[-1].index("--type") + 1] == "whiteboard"
    archived_wb = bucket_dir / Path(rel_wb).name
    with Image.open(archived_wb) as im:
        assert im.width < 600 and im.height < 600

    # Validation & missing-file errors
    with pytest.raises(ValueError, match="Media token must not be empty"):
        lc.download_media_item("  ", "file", 1, dl_tmp, bucket_dir, "feishu-wb", run_lark_fn=fake_run)

    with pytest.raises(ValueError, match="Unsupported media_type"):
        lc.download_media_item("tok12345", "video", 1, dl_tmp, bucket_dir, "feishu-wb", run_lark_fn=fake_run)

    with pytest.raises(RuntimeError, match="Downloaded file not found"):
        lc.download_media_item("missingTok", "file", 3, dl_tmp, bucket_dir, "feishu-wb", run_lark_fn=fake_run)


# ---------------------------------------------------------------------------
# detect_feishu_wiki_target
# ---------------------------------------------------------------------------


def test_detect_feishu_wiki_target_has_child_true_and_false() -> None:
    def fake_wiki(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        assert args[:2] == ["wiki", "+node-get"]
        tok = args[args.index("--node-token") + 1]
        if "wikParent" in tok:
            return {
                "ok": True,
                "data": {
                    "node": {
                        "space_id": "sp1",
                        "node_token": "wikParent",
                        "obj_token": "doxParent",
                        "obj_type": "docx",
                        "title": "Parent Wiki",
                        "has_child": True,
                    }
                },
            }
        return {
            "ok": True,
            "data": {
                "node": {
                    "space_id": "sp1",
                    "node_token": "wikLeaf",
                    "obj_token": "doxLeaf",
                    "obj_type": "docx",
                    "title": "Leaf Wiki",
                    "has_child": False,
                }
            },
        }

    parent = lc.detect_feishu_wiki_target("https://feishu.cn/wiki/wikParent", run_lark_fn=fake_wiki)
    assert parent == {
        "is_wiki": True,
        "node_token": "wikParent",
        "obj_token": "doxParent",
        "obj_type": "docx",
        "title": "Parent Wiki",
        "has_child": True,
        "should_recurse": True,
    }

    leaf = lc.detect_feishu_wiki_target("wikLeaf", run_lark_fn=fake_wiki)
    assert leaf == {
        "is_wiki": True,
        "node_token": "wikLeaf",
        "obj_token": "doxLeaf",
        "obj_type": "docx",
        "title": "Leaf Wiki",
        "has_child": False,
        "should_recurse": False,
    }


def test_detect_feishu_wiki_target_non_wiki_and_edge_cases() -> None:
    def fail_if_called(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise AssertionError("get_wiki_node should not be called for non-wiki URLs")

    # Non-wiki docx URL
    docx_res = lc.detect_feishu_wiki_target(
        "https://bytedance.larkoffice.com/docx/doxcnOnly01", run_lark_fn=fail_if_called
    )
    assert docx_res == {
        "is_wiki": False,
        "node_token": "",
        "obj_token": "doxcnOnly01",
        "obj_type": "docx",
        "title": None,
        "has_child": False,
        "should_recurse": False,
    }

    # Non-wiki Drive folder URL & arbitrary non-Feishu URL
    folder_res = lc.detect_feishu_wiki_target(
        "https://feishu.cn/drive/folder/fldRoot01", run_lark_fn=fail_if_called
    )
    assert folder_res["is_wiki"] is False
    assert folder_res["obj_type"] == "folder"
    assert folder_res["should_recurse"] is False

    other_res = lc.detect_feishu_wiki_target("https://example.com/article", run_lark_fn=fail_if_called)
    assert other_res == {
        "is_wiki": False,
        "node_token": "",
        "obj_token": None,
        "obj_type": None,
        "title": None,
        "has_child": False,
        "should_recurse": False,
    }

    # Empty input
    assert lc.detect_feishu_wiki_target("   ", run_lark_fn=fail_if_called)["is_wiki"] is False

    # Bare token not mounted in wiki (lark-cli raises RuntimeError)
    def raise_not_wiki(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise RuntimeError("lark-cli error: 131014 document is not mounted in Wiki")

    not_mounted = lc.detect_feishu_wiki_target("doxcnUnmounted", run_lark_fn=raise_not_wiki)
    assert not_mounted["is_wiki"] is False
    assert not_mounted["should_recurse"] is False

    # Non-docx obj_type edge cases (sheet leaf vs bitable with children) + variant fields
    sheet_leaf = lc.detect_feishu_wiki_target(
        "https://feishu.cn/wiki/wikSheet1",
        run_lark_fn=lambda *_a, **_kw: {
            "ok": True,
            "data": {"node": {"obj_token": "sht123", "type": "SHEET", "name": "Metrics"}},
        },
    )
    assert sheet_leaf == {
        "is_wiki": True,
        "node_token": "wikSheet1",
        "obj_token": "sht123",
        "obj_type": "sheet",
        "title": "Metrics",
        "has_child": False,
        "should_recurse": False,
    }

    bitable_parent = lc.detect_feishu_wiki_target(
        "wikBase1",
        run_lark_fn=lambda *_a, **_kw: {
            "node_token": "wikBase1",
            "obj_token": "bas123",
            "obj_type": "bitable",
            "has_children": "true",
        },
    )
    assert bitable_parent == {
        "is_wiki": True,
        "node_token": "wikBase1",
        "obj_token": "bas123",
        "obj_type": "bitable",
        "title": None,
        "has_child": True,
        "should_recurse": True,
    }

    # Empty response dict from wiki +node-get
    empty_resp = lc.detect_feishu_wiki_target(
        "https://feishu.cn/wiki/wikEmpty", run_lark_fn=lambda *_a, **_kw: {"ok": True, "data": {}}
    )
    assert empty_resp["is_wiki"] is False
    assert empty_resp["should_recurse"] is False

    # Bare token where node lacks node_token/wiki_token/token
    no_tok = lc.detect_feishu_wiki_target(
        "bareTok", run_lark_fn=lambda *_a, **_kw: {"ok": True, "data": {"node": {"title": "NoTok"}}}
    )
    assert no_tok["is_wiki"] is False


def test_lark_client_helper_edge_cases(tmp_path: Path) -> None:
    # _extract_xml_title edge cases & empty doc_ref -> url=None
    assert lc._extract_xml_title("<title>Unclosed</p>") is None
    assert lc._extract_xml_title("<title-bar>Not a title</title-bar>") is None
    empty_doc = lc.fetch_feishu_doc_with_meta(
        "",
        run_lark_fn=lambda *_a, **_kw: {"ok": True, "data": {"document": {"content": ""}}},
    )
    assert empty_doc["url"] is None

    # _extract_safe_basename_parts leaf '.' / '..' and _build_file_archive_name fallbacks
    assert lc._extract_safe_basename_parts("/..") == ("", "")
    dl_tmp = tmp_path / "dl"
    dl_tmp.mkdir()
    bucket_dir = tmp_path / "att" / "feishu-edge"

    def fake_dl_edge(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        tok = args[args.index("--token") + 1]
        if tok == "tokRespExt":
            p = dl_tmp / "custom_dl_name.bin"
            p.write_bytes(b"resp-ext-bytes")
            return {"ok": True, "data": {"saved_path": str(p), "file_name": "spec.csv"}}
        p = dl_tmp / "raw.bin"
        p.write_bytes(b"bin-only-bytes")
        return {"ok": True, "data": {"saved_path": str(p)}}

    _, rel_csv = lc.download_media_item(
        "tokRespExt", "file", 1, dl_tmp, bucket_dir, "feishu-edge", run_lark_fn=fake_dl_edge
    )
    assert rel_csv.endswith(".csv")
    _, rel_bin = lc.download_media_item(
        "tokBinOnly", "file", 2, dl_tmp, bucket_dir, "feishu-edge", run_lark_fn=fake_dl_edge
    )
    assert rel_bin.endswith(".bin")

    # get_wiki_node / inspect_feishu_resource / list_* defensive shape handling
    assert lc.get_wiki_node("x", run_lark_fn=lambda *_a, **_kw: ["bad"]) == {}  # type: ignore[return-value]
    assert lc.get_wiki_node("x", run_lark_fn=lambda *_a, **_kw: {"node": {"node_token": "w1"}}) == {"node_token": "w1"}
    assert lc.get_wiki_node("x", run_lark_fn=lambda *_a, **_kw: {"other": 1}) == {}
    assert lc.inspect_feishu_resource("https://feishu.cn/docx/d1", run_lark_fn=lambda *_a, **_kw: {"data": {"type": "docx"}}) == {"type": "docx"}
    assert lc.list_drive_folder_items("fld1", run_lark_fn=lambda *_a, **_kw: ["bad"]) == []  # type: ignore[return-value]
    assert lc.list_drive_folder_items(
        "fld1", run_lark_fn=lambda *_a, **_kw: {"files": [{"token": "a"}], "has_more": True, "next_page_token": ""}
    ) == [{"token": "a"}]
    assert lc.list_wiki_child_nodes("sp1", "p1", run_lark_fn=lambda *_a, **_kw: ["bad"]) == []  # type: ignore[return-value]
