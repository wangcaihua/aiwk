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

    # Second run hits local media cache directly without spawning media-download subprocesses
    res2 = mod.import_feishu_doc("doxcnMock99", vault_root=vault)
    assert res2["downloaded_images"] == res1["downloaded_images"]
    assert len(list((vault / "docs" / "attachments" / "feishu-doxcnMock99").iterdir())) == 2


def test_pre_code_blocks_lang_normalization_stripping_and_no_broken_links() -> None:
    from aiwiki.parser import _extract_links

    mod = _load_module()
    xml = (
        "<title>CUDA 内存与 Lambda 测试</title>"
        "<h1>一、Host Mapped Memory</h1>"
        '<pre lang="C++"><code>'
        "void* raw_ptr = nullptr;   <br/>"
        "<b>cudaHostAlloc</b>(&amp;raw_ptr, 4096, <b>cudaHostAllocMapped</b>);<br/>"
        "auto deleter = [managed_ptr](void* p) { <i>cudaFreeHost</i>(p); };<br/>"
        "</code></pre>"
    )
    _, md = mod.convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxcnCuda01",
        source_url="https://feishu.cn/docx/doxcnCuda01",
        img_map={},
    )

    expected_block = (
        "```cpp\n"
        "void* raw_ptr = nullptr;\n"
        "cudaHostAlloc(&raw_ptr, 4096, cudaHostAllocMapped);\n"
        "auto deleter = [managed_ptr](void* p) { cudaFreeHost(p); };\n"
        "```"
    )
    assert expected_block in md
    assert "**cudaHostAlloc**" not in md
    assert "*cudaFreeHost*" not in md
    assert "  \n" not in md
    # Verify [managed_ptr](void*) inside fenced code is NOT parsed as a Markdown link
    assert _extract_links(md) == []


def test_untagged_and_plaintext_code_smart_language_inference() -> None:
    mod = _load_module()
    xml = (
        "<title>GPU Kernel Snippets</title>"
        "<pre><code>@triton.jit<br/>def add_kernel(x_ptr, y_ptr):<br/>    pid = tl.program_id(0)</code></pre>"
        '<pre lang="PlainText"><code>__global__ void vec_add(float* a, float* b) {}</code></pre>'
        '<pre lang="plain_text"><code>.version 8.0<br/>.target sm_90a<br/>mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32</code></pre>'
        '<pre lang="Shell"><code>nsys profile -o report python bench.py</code></pre>'
        "<pre><code>plain ascii diagram<br/>A ---&gt; B</code></pre>"
    )
    _, md = mod.convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxcnInfer02",
        source_url="https://feishu.cn/docx/doxcnInfer02",
        img_map={},
    )
    assert "```python\n@triton.jit\ndef add_kernel(x_ptr, y_ptr):\n    pid = tl.program_id(0)\n```" in md
    assert "```cuda\n__global__ void vec_add(float* a, float* b) {}\n```" in md
    assert "```ptx\n.version 8.0\n.target sm_90a\nmma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\n```" in md
    assert "```bash\nnsys profile -o report python bench.py\n```" in md
    assert "```text\nplain ascii diagram\nA ---> B\n```" in md


def test_pre_inside_callout_and_list_items_and_nested_fences() -> None:
    mod = _load_module()
    xml = (
        "<title>Nested Containers</title>"
        '<callout emoji="🔥">'
        "<p>注意以下实现：</p>"
        '<pre lang="C++"><code>int x = 1;<br/>int y = 2;</code></pre>'
        "</callout>"
        "<ul>"
        '<li><p>步骤一：执行内核</p><pre lang="CUDA"><code>my_kernel&lt;&lt;&lt;1, 128&gt;&gt;&gt;(d_out);<br/>cudaDeviceSynchronize();</code></pre></li>'
        "<li>单行内联 <code><b>cudaStream_t</b></code> 与含反引号 <code>a`b</code></li>"
        "</ul>"
        '<pre lang="Markdown"><code>示例：<br/>```python<br/>print(1)<br/>```</code></pre>'
    )
    _, md = mod.convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxcnNest03",
        source_url="https://feishu.cn/docx/doxcnNest03",
        img_map={},
    )

    # Callout prefixes every line of the fenced block with '> '
    assert (
        "> [!NOTE] 🔥\n"
        "> 注意以下实现：\n"
        "> ```cpp\n"
        "> int x = 1;\n"
        "> int y = 2;\n"
        "> ```"
    ) in md

    # List item indents continuation fenced block cleanly under '- '
    assert (
        "- 步骤一：执行内核\n"
        "  ```cuda\n"
        "  my_kernel<<<1, 128>>>(d_out);\n"
        "  cudaDeviceSynchronize();\n"
        "  ```"
    ) in md

    # Inline code strips <b> without ** and wraps backtick-containing spans in double backticks
    assert "`cudaStream_t`" in md
    assert "`**cudaStream_t**`" not in md
    assert "``a`b``" in md

    # Code containing ``` upgrades outer fence to ````
    assert "````markdown\n示例：\n```python\nprint(1)\n```\n````" in md


def test_multiline_code_paragraph_converted_to_fenced_block() -> None:
    mod = _load_module()
    xml = (
        "<title>Paragraph Code Export</title>"
        "<p><code>import torch<br/><b>x</b> = torch.randn(4, 4)<br/>print(x.shape)</code></p>"
        "<p>普通段落包含 <code>inline_call()</code><br/>以及第二行文本。</p>"
    )
    _, md = mod.convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxcnPara04",
        source_url="https://feishu.cn/docx/doxcnPara04",
        img_map={},
    )

    assert "```python\nimport torch\nx = torch.randn(4, 4)\nprint(x.shape)\n```" in md
    # Mixed prose paragraph stays an inline paragraph with line break, not a fenced block
    assert "普通段落包含 `inline_call()`  \n以及第二行文本。" in md


def test_local_media_cache_hit_skips_lark_cli_media_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_module()
    vault = tmp_path / "vault"
    (vault / "docs").mkdir(parents=True)
    media_download_calls: list[str] = []

    def fake_run_lark_json(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        if args[1] == "+fetch":
            return {
                "ok": True,
                "data": {
                    "document": {
                        "document_id": "doxcnCache77",
                        "content": (
                            "<title>Media Cache Hit</title>"
                            '<img src="boxcnAbc123456789" alt="diagram"/>'
                            '<whiteboard token="wbtokXyz987654321"/>'
                        ),
                    }
                },
            }
        if args[1] == "+media-download":
            tok = args[args.index("--token") + 1]
            media_download_calls.append(tok)
            out_prefix = Path(args[args.index("--output") + 1])
            out_file = out_prefix.with_suffix(".png")
            out_file.write_bytes(b"cached-image-payload-" + tok.encode("utf-8"))
            return {"ok": True, "data": {"saved_path": str(out_file)}}
        raise AssertionError(f"Unexpected lark-cli call: {args}")

    monkeypatch.setattr(mod, "_run_lark_json", fake_run_lark_json)

    res1 = mod.import_feishu_doc("doxcnCache77", vault_root=vault)
    assert len(media_download_calls) == 2

    # Second import must hit local bucket_dir cache (0 +media-download calls)
    media_download_calls.clear()
    res2 = mod.import_feishu_doc("doxcnCache77", vault_root=vault)
    assert media_download_calls == []
    assert res2["downloaded_images"] == res1["downloaded_images"]


def test_trim_whiteboard_whitespace_crops_light_gray_card_and_is_idempotent(
    tmp_path: Path,
) -> None:
    from PIL import Image, ImageDraw

    mod = _load_module()
    img_path = tmp_path / "whiteboard-card.jpg"

    canvas = Image.new("RGB", (1600, 1600), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    card_x0, card_y0 = 160, 80
    card_w, card_h = 640, 352
    card_x1 = card_x0 + card_w - 1
    card_y1 = card_y0 + card_h - 1

    # Subtle Feishu outer card fill (#F5F6F7) and border (#D8DCE2), plus inner diagram box
    draw.rectangle([card_x0, card_y0, card_x1, card_y1], fill=(245, 246, 247), outline=(216, 220, 226), width=2)
    draw.rectangle([card_x0 + 48, card_y0 + 48, card_x0 + 240, card_y0 + 140], fill=(30, 110, 220))
    canvas.save(img_path, format="JPEG", quality=95)

    res1 = mod.trim_whiteboard_whitespace(img_path, padding=24, bg_tolerance=6)
    assert res1["trimmed"] is True
    assert res1["old_size"] == [1600, 1600]
    assert res1["new_size"] == [card_w + 48, card_h + 48]

    with Image.open(img_path) as trimmed_im:
        rgb = trimmed_im.convert("RGB")
        assert rgb.size == (card_w + 48, card_h + 48)
        # Outer 24px margin remains clean white
        corner_px = rgb.getpixel((0, 0))
        assert min(corner_px) >= 250
        # Subtle light-gray card border & fill at (24, 24) / (28, 28) are preserved, not clipped
        border_px = rgb.getpixel((24, 24))
        fill_px = rgb.getpixel((28, 28))
        assert max(abs(255 - c) for c in border_px) > 6
        assert 235 <= fill_px[0] <= 250 and 235 <= fill_px[1] <= 250 and 235 <= fill_px[2] <= 251

    # Second run must be idempotent (trimmed=False, file untouched)
    bytes_after_first = img_path.read_bytes()
    res2 = mod.trim_whiteboard_whitespace(img_path, padding=24, bg_tolerance=6)
    assert res2["trimmed"] is False
    assert res2["old_size"] == [card_w + 48, card_h + 48]
    assert res2["new_size"] == [card_w + 48, card_h + 48]
    assert img_path.read_bytes() == bytes_after_first


def test_trim_vault_whiteboards_renames_sha8_and_updates_markdown_links(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import hashlib
    import json
    from PIL import Image, ImageDraw

    mod = _load_module()
    vault = tmp_path / "vault"
    bucket_dir = vault / "docs" / "attachments" / "feishu-doxcnWb01"
    sources_dir = vault / "docs" / "sources"
    bucket_dir.mkdir(parents=True)
    sources_dir.mkdir(parents=True)

    # Build untrimmed 1600x1600 whiteboard JPEG
    raw_tmp = tmp_path / "raw.jpg"
    canvas = Image.new("RGB", (1600, 1600), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([160, 64, 160 + 480 - 1, 64 + 320 - 1], fill=(245, 246, 247), outline=(216, 220, 226), width=2)
    draw.rectangle([200, 100, 400, 220], fill=(20, 140, 90))
    canvas.save(raw_tmp, format="JPEG", quality=95)

    old_sha = hashlib.sha256(raw_tmp.read_bytes()).hexdigest()[:8]
    old_name = f"whiteboard-1-tok12345-{old_sha}.jpg"
    old_img_path = bucket_dir / old_name
    old_img_path.write_bytes(raw_tmp.read_bytes())

    md_path = sources_dir / "feishu-sample-wb.md"
    md_path.write_text(
        "---\ntitle: Sample WB\n---\n\n# Sample WB\n\n"
        f"![白板](../attachments/feishu-doxcnWb01/{old_name})\n",
        encoding="utf-8",
    )

    rc = mod.main(["--trim-whiteboards", "--vault", str(vault), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["discovered_count"] == 1
    assert payload["trimmed_count"] == 1
    assert payload["updated_markdown_files"] == ["docs/sources/feishu-sample-wb.md"]

    assert not old_img_path.exists()
    remaining = list(bucket_dir.iterdir())
    assert len(remaining) == 1
    new_img_path = remaining[0]
    new_sha = hashlib.sha256(new_img_path.read_bytes()).hexdigest()[:8]
    assert new_sha != old_sha
    assert new_img_path.name == f"whiteboard-1-tok12345-{new_sha}.jpg"

    with Image.open(new_img_path) as im:
        assert im.size == (480 + 48, 320 + 48)

    updated_md = md_path.read_text(encoding="utf-8")
    assert f"![白板](../attachments/feishu-doxcnWb01/whiteboard-1-tok12345-{new_sha}.jpg)" in updated_md
    assert old_sha not in updated_md

    # Second run is idempotent
    res_again = mod.trim_vault_whiteboards(vault)
    assert res_again["trimmed_count"] == 0
    assert res_again["skipped_count"] == 1


def test_import_feishu_doc_auto_trims_whiteboard_on_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from PIL import Image, ImageDraw

    mod = _load_module()
    vault = tmp_path / "vault"
    (vault / "docs").mkdir(parents=True)

    def fake_run_lark_json(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        if args[1] == "+fetch":
            return {
                "ok": True,
                "data": {
                    "document": {
                        "document_id": "doxcnAutoTrim88",
                        "content": "<title>Auto Trim WB</title><whiteboard token=\"wbTokAuto88\"/>",
                    }
                },
            }
        if args[1] == "+media-download":
            out_prefix = Path(args[args.index("--output") + 1])
            out_file = out_prefix.with_suffix(".jpg")
            canvas = Image.new("RGB", (1800, 1800), (255, 255, 255))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([160, 80, 160 + 512 - 1, 80 + 256 - 1], fill=(35, 95, 190))
            canvas.save(out_file, format="JPEG", quality=95)
            return {"ok": True, "data": {"saved_path": str(out_file)}}
        raise AssertionError(f"Unexpected lark-cli call: {args}")

    monkeypatch.setattr(mod, "_run_lark_json", fake_run_lark_json)

    res = mod.import_feishu_doc("doxcnAutoTrim88", vault_root=vault)
    rel_path = res["downloaded_images"]["wbTokAuto88"]
    archived_path = (vault / "docs" / "sources" / rel_path).resolve()
    assert archived_path.is_file()
    with Image.open(archived_path) as im:
        assert abs(im.width - (512 + 48)) <= 2
        assert abs(im.height - (256 + 48)) <= 2
    expected_sha8 = hashlib.sha256(archived_path.read_bytes()).hexdigest()[:8]
    assert archived_path.stem.endswith(f"-{expected_sha8}")


def test_table_cells_preserve_multi_paragraph_and_br_line_breaks() -> None:
    mod = _load_module()
    xml = (
        "<title>Table Line Breaks</title>"
        "<table>"
        "<thead><tr><th><p>适合</p></th><th><p>不适合</p></th></tr></thead>"
        "<tbody><tr>"
        "<td><p>line1</p><p>line2</p><p>第一行<br/>第二行</p></td>"
        "<td><p><latex>T_{\\mathrm{lookup}} + T_{\\mathrm{transfer}}</latex></p><p>普通说明 A | B</p></td>"
        "</tr></tbody>"
        "</table>"
    )
    _, md = mod.convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxcnTblBr01",
        source_url="https://feishu.cn/docx/doxcnTblBr01",
        img_map={},
    )
    assert "| 适合 | 不适合 |" in md
    assert (
        "| line1<br>line2<br>第一行<br>第二行 | "
        "$T_{\\mathrm{lookup}} + T_{\\mathrm{transfer}}$<br>普通说明 A \\| B |"
    ) in md
    assert "  <br>" not in md


def test_table_cells_preserve_unordered_ordered_nested_and_checkbox_lists() -> None:
    mod = _load_module()
    xml = (
        "<title>Table Rich Lists</title>"
        "<table>"
        "<tr><th>特性列表</th><th>执行步骤</th><th>检查项</th></tr>"
        "<tr>"
        "<td>"
        "<ul>"
        "<li><p><b>Paged KV</b>：按 <code>Block</code> 管理，开销 <latex>O(1)</latex></p>"
        "<ul><li><p>支持 <code>RadixTree</code> 复用</p></li><li><p>减少碎片</p></li></ul>"
        "</li>"
        "<li><p>动态扩缩容</p></li>"
        "</ul>"
        "</td>"
        "<td>"
        "<ol>"
        "<li><p>初始化 descriptor</p><ol><li><p>校验对齐</p></li></ol></li>"
        "<li><p>提交异步 TMA</p></li>"
        "</ol>"
        "</td>"
        "<td>"
        '<checkbox done="true"><p>已完成 <b>FP8</b> 验证</p></checkbox>'
        '<checkbox done="false"><p>待补充 <code>NVFP4</code> 基准</p></checkbox>'
        "</td>"
        "</tr>"
        "</table>"
    )
    _, md = mod.convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxcnTblList02",
        source_url="https://feishu.cn/docx/doxcnTblList02",
        img_map={},
    )
    expected_ul = (
        "• **Paged KV**：按 `Block` 管理，开销 $O(1)$"
        "<br>&nbsp;&nbsp;◦ 支持 `RadixTree` 复用"
        "<br>&nbsp;&nbsp;◦ 减少碎片"
        "<br>• 动态扩缩容"
    )
    expected_ol = (
        "1. 初始化 descriptor"
        "<br>&nbsp;&nbsp;1) 校验对齐"
        "<br>2. 提交异步 TMA"
    )
    expected_cb = "☑ 已完成 **FP8** 验证<br>☐ 待补充 `NVFP4` 基准"
    assert f"| {expected_ul} | {expected_ol} | {expected_cb} |" in md
    assert "<ul>" not in md
    assert "<li>" not in md


def test_table_cells_preserve_pre_and_multiline_code_blocks_with_escaping() -> None:
    mod = _load_module()
    xml = (
        "<title>Table Code Blocks</title>"
        "<table>"
        "<thead><tr><th><p>C++ 示例</p></th><th><p>Shell / 多行段落代码</p></th></tr></thead>"
        "<tbody><tr>"
        "<td>"
        '<pre lang="C++"><code>int x = a || b &amp;&amp; c &lt; d;<br/>    return x;</code></pre>'
        "<p>返回值说明</p>"
        "</td>"
        "<td>"
        "<p><code>export PATH=$HOME/bin:$PATH<br/><br/>    nsys profile --stats=true python run.py | tee log.txt</code></p>"
        "</td>"
        "</tr></tbody>"
        "</table>"
    )
    _, md = mod.convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxcnTblCode03",
        source_url="https://feishu.cn/docx/doxcnTblCode03",
        img_map={},
    )

    expected_cpp = (
        '<pre><code class="language-cpp">'
        "int x = a &#124;&#124; b &amp;&amp; c &lt; d;<br>    return x;"
        "</code></pre><br>返回值说明"
    )
    expected_sh = (
        '<pre><code class="language-bash">'
        "export PATH=&#36;HOME/bin:&#36;PATH<br><br>    nsys profile --stats=true python run.py &#124; tee log.txt"
        "</code></pre>"
    )
    expected_row = f"| {expected_cpp} | {expected_sh} |"
    assert expected_row in md
    # Ensure the entire rendered table row lives on a single physical line with uncorrupted pipes
    matching_lines = [ln for ln in md.splitlines() if "language-cpp" in ln]
    assert len(matching_lines) == 1
    assert "\\|" not in matching_lines[0]


def test_table_nested_in_callout_and_colspan_header_does_not_truncate_columns() -> None:
    mod = _load_module()
    xml = (
        "<title>Nested &amp; Colspan Table</title>"
        '<callout emoji="📌">'
        "<p>并行度对比如下：</p>"
        "<table>"
        '<thead><tr><th colspan="2"><p>资源配置</p></th><th><p>结论</p></th></tr></thead>'
        "<tbody><tr><td><p>Prefill</p></td><td><p>TP4</p></td><td><p>计算密集</p></td></tr></tbody>"
        "</table>"
        "</callout>"
    )
    _, md = mod.convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxcnTblNest04",
        source_url="https://feishu.cn/docx/doxcnTblNest04",
        img_map={},
    )
    assert (
        "> [!NOTE] 📌\n"
        "> 并行度对比如下：\n"
        "> | 资源配置 |  | 结论 |\n"
        "> | --- | --- | --- |\n"
        "> | Prefill | TP4 | 计算密集 |"
    ) in md


def test_reimport_vault_feishu_docs_preserves_tags_aliases_and_skips_non_feishu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    mod = _load_module()
    vault = tmp_path / "vault"
    sources_dir = vault / "docs" / "sources"
    sources_dir.mkdir(parents=True)

    (sources_dir / "feishu-alpha.md").write_text(
        "---\n"
        "title: Alpha Old\n"
        "zone: sources\n"
        "kind: feishu\n"
        "aliases:\n"
        "  - Alpha Alias\n"
        "tags:\n"
        "  - llm-infra\n"
        "  - kv-cache\n"
        "source_url: https://bytedance.larkoffice.com/docx/doxcnAlpha01\n"
        "feishu_doc_token: doxcnAlpha01\n"
        "status: active\n"
        "updated_at: '2026-12-07'\n"
        "---\n\n"
        "# Alpha Old\n\n"
        "| A | B |\n| --- | --- |\n| line1 line2 | old |\n",
        encoding="utf-8",
    )
    (sources_dir / "paper-unrelated.md").write_text(
        "---\ntitle: Paper\nzone: sources\nkind: paper\nstatus: active\nupdated_at: '2026-12-07'\n---\n\n# Paper\n",
        encoding="utf-8",
    )

    def fake_run_lark_json(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        assert args[1] == "+fetch"
        return {
            "ok": True,
            "data": {
                "document": {
                    "document_id": "doxcnAlpha01",
                    "content": (
                        "<title>Alpha New</title>"
                        "<table><tr><th>A</th><th>B</th></tr>"
                        "<tr><td><p>line1</p><p>line2</p></td><td><p>new</p></td></tr></table>"
                    ),
                }
            },
        }

    monkeypatch.setattr(mod, "_run_lark_json", fake_run_lark_json)

    rc = mod.main(["--reimport-vault", "--vault", str(vault), "--workers", "2", "--json"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["reimported_count"] == 1
    assert summary["docs_with_tables"] == ["feishu-alpha"]
    assert summary["changed_docs"] == ["feishu-alpha"]
    assert summary["documents"][0]["table_count"] == 1
    assert summary["documents"][0]["slug"] == "feishu-alpha"

    updated = (sources_dir / "feishu-alpha.md").read_text(encoding="utf-8")
    assert "Alpha Alias" in updated
    assert "llm-infra" in updated
    assert "kv-cache" in updated
    assert "| line1<br>line2 | new |" in updated
    assert (sources_dir / "paper-unrelated.md").read_text(encoding="utf-8").endswith("# Paper\n")
