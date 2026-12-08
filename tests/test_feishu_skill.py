"""Offline unit tests for skills/aiwiki-import-feishu/scripts/import_feishu.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "skills" / "aiwiki-import-feishu" / "scripts" / "import_feishu.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("aiwiki_import_feishu_script", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_convert_feishu_xml_callout_latex_table_and_grid() -> None:
    mod = _load_module()
    xml = (
        '<title>KV 优化笔记</title>'
        '<callout emoji="💡"><p><b>核心：</b>按 SLO 权衡。</p></callout>'
        '<img src="imgTok1" alt="架构图"/>'
        '<h1>一、公式</h1>'
        '<p><latex>S = 2L \\cdot H</latex></p>'
        '<p>其中 <latex>L</latex> 为层数。</p>'
        '<grid cols="2">'
        '<column><img src="imgTok2" alt="左图"/><p>左图说明</p></column>'
        '<column><img src="imgTok3" alt="右图"/><p>右图说明</p></column>'
        '</grid>'
        '<table><thead><tr><th><p>方法</p></th><th><p>结论</p></th></tr></thead>'
        '<tbody><tr><td><p>MLA</p></td><td><p>省显存</p></td></tr></tbody></table>'
    )
    title, md = mod.convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxcnTest123",
        source_url="https://feishu.cn/docx/doxcnTest123",
        img_map={
            "imgTok1": "../attachments/feishu-doxcnTest123/a.png",
            "imgTok2": "../attachments/feishu-doxcnTest123/b.png",
            "imgTok3": "../attachments/feishu-doxcnTest123/c.png",
        },
    )
    assert title == "KV 优化笔记"
    assert "feishu_doc_token: doxcnTest123" in md
    assert "> [!NOTE] 💡" in md
    assert "$$\nS = 2L \\cdot H\n$$" in md
    assert "其中 $L$ 为层数。" in md
    assert "| ![左图](../attachments/feishu-doxcnTest123/b.png) | ![右图](../attachments/feishu-doxcnTest123/c.png) |" in md
    assert "| :---: | :---: |" in md
    assert "| 左图说明 | 右图说明 |" in md
    assert "| 方法 | 结论 |" in md


def test_import_feishu_doc_offline_concurrent_media_and_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_module()
    vault = tmp_path / "vault"
    (vault / "docs").mkdir(parents=True)

    def fake_run_lark_json(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        if args[1] == "+fetch":
            return {
                "ok": True,
                "data": {
                    "document": {
                        "document_id": "doxcnMock99",
                        "content": (
                            "<title>Fast Feishu Import</title>"
                            '<img src="imgA" alt="A"/>'
                            '<whiteboard token="wbB"/>'
                        ),
                    }
                },
            }
        if args[1] == "+media-download":
            tok = args[args.index("--token") + 1]
            out_prefix = Path(args[args.index("--output") + 1])
            out_file = out_prefix.with_suffix(".png")
            out_file.write_bytes(b"png-bytes-" + tok.encode("utf-8"))
            return {"ok": True, "data": {"saved_path": str(out_file)}}
        raise AssertionError(f"Unexpected lark-cli call: {args}")

    monkeypatch.setattr(mod, "_run_lark_json", fake_run_lark_json)

    res1 = mod.import_feishu_doc(
        "https://bytedance.larkoffice.com/docx/doxcnMock99",
        vault_root=vault,
    )
    assert res1["doc_token"] == "doxcnMock99"
    assert res1["slug"] == "feishu-fast-feishu-import"
    assert len(res1["downloaded_images"]) == 2
    prepared = Path(res1["prepared_md_path"]).read_text(encoding="utf-8")
    assert "../attachments/feishu-doxcnMock99/" in prepared
    att_files = list((vault / "docs" / "attachments" / "feishu-doxcnMock99").iterdir())
    assert len(att_files) == 2

    # Second run deduplicates existing attachment files cleanly
    res2 = mod.import_feishu_doc("doxcnMock99", vault_root=vault)
    assert res2["downloaded_images"] == res1["downloaded_images"]
    assert len(list((vault / "docs" / "attachments" / "feishu-doxcnMock99").iterdir())) == 2
