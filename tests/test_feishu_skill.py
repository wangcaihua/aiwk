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
    from aiwiki.parsing import extract_links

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
    assert extract_links(md) == []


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


# ---------------------------------------------------------------------------
# Expanded coverage for feishu_lib/* and import_feishu.py
# ---------------------------------------------------------------------------


def test_lark_client_env_run_json_token_and_download_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import feishu_lib.lark_client as lc

    _load_module()  # ensure sys.path includes feishu_lib

    monkeypatch.delenv("LARK_CLI_NO_PROXY", raising=False)
    env = lc._lark_env()
    assert env["LARK_CLI_NO_PROXY"] == "1"
    assert env["LARKSUITE_CLI_NO_UPDATE_NOTIFIER"] == "1"

    # run_lark_json: success with noise prefix before JSON
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a[0], 0, stdout='notice line\n{"ok": true, "data": {"x": 1}}\n', stderr=""
        ),
    )
    assert lc.run_lark_json(["docs", "+fetch"]) == {"ok": True, "data": {"x": 1}}

    # run_lark_json: non-zero exit code
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 2, stdout="", stderr="auth failed"),
    )
    with pytest.raises(RuntimeError, match="lark-cli failed"):
        lc.run_lark_json(["docs"])

    # run_lark_json: non-JSON stdout
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="plain text only", stderr=""),
    )
    with pytest.raises(RuntimeError, match="non-JSON"):
        lc.run_lark_json(["docs"])

    # run_lark_json: ok=false
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a[0], 0, stdout='{"ok": false, "error": "permission denied"}', stderr=""
        ),
    )
    with pytest.raises(RuntimeError, match="lark-cli error"):
        lc.run_lark_json(["docs"])

    # extract_doc_token variations
    assert lc.extract_doc_token("doxcnPlain99") == "doxcnPlain99"
    assert lc.extract_doc_token("https://feishu.cn/wiki/wikcnAbc123/") == "wikcnAbc123"
    assert lc.extract_doc_token("https://example.com/custom/tokXYZ/") == "tokXYZ"
    assert lc.extract_doc_token("https://example.com") == "https://example.com"

    # download_media_item: fallback glob in tmp_dir & missing file error & sanitized cache hit
    dl_tmp = tmp_path / "dl_tmp"
    dl_tmp.mkdir()
    bucket_dir = tmp_path / "att" / "feishu-test"

    def fake_dl_glob(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        out_prefix = Path(args[args.index("--output") + 1])
        (out_prefix.parent / f"{out_prefix.name}.png").write_bytes(b"globbed-png")
        return {"ok": True, "data": {}}

    tok, rel = lc.download_media_item(
        "tok:special", "media", 1, dl_tmp, bucket_dir, "feishu-test", run_lark_fn=fake_dl_glob
    )
    assert tok == "tok:special"
    assert rel.startswith("../attachments/feishu-test/")

    # Cache hit via sanitized prefix (tok:spec -> tok-spec)
    _, rel_cached = lc.download_media_item(
        "tok:special",
        "media",
        1,
        dl_tmp,
        bucket_dir,
        "feishu-test",
        run_lark_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should hit cache")),
    )
    assert rel_cached == rel

    # Missing file error when lark returns no saved_path and nothing in tmp_dir
    with pytest.raises(RuntimeError, match="Downloaded file not found"):
        lc.download_media_item(
            "tokMissing",
            "media",
            2,
            dl_tmp,
            bucket_dir,
            "feishu-test",
            run_lark_fn=lambda *a, **kw: {"ok": True, "data": {}},
        )


def test_whiteboard_edge_cases_formats_and_vault_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins
    from PIL import Image, ImageDraw
    import feishu_lib.whiteboard as wb

    _load_module()

    # Non-existent / corrupt image returns trimmed=False
    assert wb.trim_whiteboard_whitespace(tmp_path / "missing.png") == {"trimmed": False}
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not-an-image")
    assert wb.trim_whiteboard_whitespace(corrupt) == {"trimmed": False}

    # Zero-width/empty or blank canvas (bbox is None)
    blank = tmp_path / "blank.png"
    Image.new("RGB", (200, 200), (255, 255, 255)).save(blank, format="PNG")
    res_blank = wb.trim_whiteboard_whitespace(blank)
    assert res_blank == {"trimmed": False, "old_size": [200, 200], "new_size": [200, 200]}

    # RGBA transparent PNG + PNG save path
    rgba_path = tmp_path / "trans.png"
    rgba = Image.new("RGBA", (800, 800), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).rectangle([200, 200, 320, 320], fill=(20, 90, 200, 255))
    rgba.save(rgba_path, format="PNG")
    res_rgba = wb.trim_whiteboard_whitespace(rgba_path, padding=16)
    assert res_rgba["trimmed"] is True

    # WEBP save path & palette transparency ('P' mode)
    webp_path = tmp_path / "diagram.webp"
    pal = Image.new("P", (800, 800), 0)
    pal.putpalette([255, 255, 255, 10, 80, 160] + [0] * (254 * 3))
    pal.info["transparency"] = 0
    ImageDraw.Draw(pal).rectangle([200, 200, 320, 320], fill=1)
    pal.save(webp_path, format="WEBP")
    res_webp = wb.trim_whiteboard_whitespace(webp_path, padding=16)
    assert res_webp["trimmed"] is True

    # Unknown extension save fallback (e.g., .bmp) + median corner color (<2 identical among 3)
    bmp_path = tmp_path / "img.bmp"
    bmp = Image.new("RGB", (400, 400), (250, 250, 250))
    bmp.putpixel((0, 0), (251, 250, 250))
    bmp.putpixel((399, 0), (252, 250, 250))
    bmp.putpixel((0, 399), (253, 250, 250))
    bmp.putpixel((399, 399), (10, 10, 10))
    ImageDraw.Draw(bmp).rectangle([100, 100, 160, 160], fill=(10, 20, 200))
    bmp.save(bmp_path, format="BMP")
    assert wb.trim_whiteboard_whitespace(bmp_path, padding=10, bg_tolerance=6)["trimmed"] is True

    # <3 matching corners fallback to (255, 255, 255)
    diff_corners = Image.new("RGB", (20, 20), (255, 255, 255))
    diff_corners.putpixel((0, 0), (0, 0, 0))
    diff_corners.putpixel((19, 0), (100, 0, 0))
    diff_corners.putpixel((0, 19), (0, 100, 0))
    diff_corners.putpixel((19, 19), (0, 0, 100))
    assert wb._detect_corner_bg_color(diff_corners, 6) == (255, 255, 255)

    # PIL ImportError branch
    real_import = builtins.__import__

    def no_pil_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("no PIL")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pil_import)
    assert wb.trim_whiteboard_whitespace(rgba_path) == {"trimmed": False}
    monkeypatch.undo()

    # trim_vault_whiteboards: missing attachments dir
    empty_vault = tmp_path / "empty_vault"
    empty_vault.mkdir()
    assert wb.trim_vault_whiteboards(empty_vault)["discovered_count"] == 0

    # trim_vault_whiteboards: URL-encoded filename linked via ![白板](<...> "title") without whiteboard- prefix
    # plus non-sha8 whiteboard image (not renamed) and already-tight skipped image
    vault = tmp_path / "wb_vault"
    att_bucket = vault / "docs" / "attachments" / "feishu-wb2"
    notes_dir = vault / "docs" / "notes"
    att_bucket.mkdir(parents=True)
    notes_dir.mkdir(parents=True)

    enc_img = att_bucket / "my diagram-1234abcd.png"
    c1 = Image.new("RGB", (1000, 1000), (255, 255, 255))
    ImageDraw.Draw(c1).rectangle([300, 300, 500, 450], fill=(40, 100, 200))
    c1.save(enc_img, format="PNG")

    no_sha = att_bucket / "whiteboard-custom.png"
    c1.save(no_sha, format="PNG")

    tight = att_bucket / "whiteboard-tight-aabbccdd.png"
    c2 = Image.new("RGB", (120, 120), (255, 255, 255))
    ImageDraw.Draw(c2).rectangle([20, 20, 100, 100], fill=(40, 100, 200))
    c2.save(tight, format="PNG")

    md_note = notes_dir / "wb-note.md"
    md_note.write_text(
        "# WB\n\n"
        '![白板](<../attachments/feishu-wb2/my%20diagram-1234abcd.png> "title")\n'
        "![whiteboard](../not_in_attachments/outside.png)\n"
        "![other](../attachments/feishu-wb2/other.png)\n"
        "![whiteboard](https://example.com/x.png)\n",
        encoding="utf-8",
    )
    (notes_dir / "unrelated-note.md").write_text("# Unrelated\n\nNo whiteboard links.\n", encoding="utf-8")

    res = wb.trim_vault_whiteboards(vault, padding=20)
    assert res["discovered_count"] == 3
    assert res["trimmed_count"] == 2
    assert res["skipped_count"] == 1
    assert res["updated_markdown_files"] == ["docs/notes/wb-note.md"]
    assert "%20" in md_note.read_text(encoding="utf-8")

    monkeypatch.setattr(wb, "sha256_bytes", lambda _b: "aabbccdd00000000")
    assert wb._rename_trimmed_whiteboard(tight, att_bucket.parent, []) == tight


def test_xml_code_inline_lists_tables_and_converter_branches() -> None:
    import xml.etree.ElementTree as ET
    import feishu_lib.code_blocks as cb
    import feishu_lib.xml_converter as xc
    import feishu_lib.xml_inline_and_lists as xil
    import feishu_lib.xml_tables as xt

    _load_module()

    # code_blocks.py coverage
    el_div = ET.fromstring('<pre><code class="language-rust">\n\n<div>fn main() {}</div><div>let x = 1;</div>\n\n</code></pre>')
    assert cb.extract_element_raw_lang(el_div) == "rust"
    assert cb.extract_code_text(el_div) == "fn main() {}\nlet x = 1;"
    assert cb.extract_element_raw_lang(ET.fromstring('<pre><code lang="python">x=1</code></pre>')) == "python"
    assert cb.infer_code_lang("") == "text"
    assert cb.infer_code_lang("class Foo:\n    pass") == "python"
    assert cb.normalize_code_lang("!!!", "int main() { return 0; }") == "text"
    assert cb.normalize_code_lang("CustomLang!", "") == "customlang"
    assert cb.format_fenced_code("", raw_lang="python", caption="Empty Example") == "**Empty Example**\n```python\n```"
    assert "**Cap \\| 1 &lt; 2**" in cb.format_table_code_block("x = 1", raw_lang="py", caption="Cap | 1 < 2")
    assert cb.format_inline_code_span("") == ""
    assert cb.format_inline_code_span(" `x` ") == "``  `x`  ``"

    p_non_code = ET.fromstring("<p><a>x</a></p>")
    assert cb.try_format_multiline_code_paragraph(p_non_code) is None
    p_tail = ET.fromstring("<p><code>a</code>tail</p>")
    assert cb.try_format_multiline_code_paragraph(p_tail) is None
    p_single = ET.fromstring("<p><code>single_line</code></p>")
    assert cb.try_format_multiline_code_paragraph(p_single) is None
    assert cb.try_format_multiline_code_in_table(p_single) is None

    # Comprehensive XML -> Markdown covering top-level & nested containers, tables, grids, callouts, blockquotes, lists
    xml = (
        "<title></title>"
        "<h2>Sub Heading</h2>"
        '<callout emoji="⚡">Inline callout text</callout>'
        '<callout emoji="🔥"></callout>'
        "<blockquote><p>Quoted line 1</p><p>Quoted line 2</p></blockquote>"
        "<blockquote>Simple inline quote</blockquote>"
        '<checkbox done="true">Done task</checkbox>'
        '<checkbox done="false"></checkbox>'
        "<hr/>"
        "<unknown>Fallback text</unknown>"
        '<p>Inline <b>  </b> <i> </i> <a href="https://example.com">Link</a> <code></code> '
        '<code>line1<br/>line2</code> <pre lang="py">x=1</pre> '
        '<img src="img1" alt="inline_img"/> <whiteboard token="wb1"/> <span>spanned</span></p>'
        "<p></p>"
        "<ol>"
        "<li></li>"
        "<li><code>a = 1<br/>b = 2</code></li>"
        "<li><ul><li>sub</li></ul> inline <b>after</b></li>"
        '<li>Lead text<code lang="">single</code> <code lang="py">print(1)</code>tail<ul><li>Nested bullet</li></ul></li>'
        "</ol>"
        "<grid/>"
        '<grid cols="2">'
        '<column><img src="img1" alt="a"/></column>'
        '<column><img src="img1" alt="b"/></column>'
        "</grid>"
        '<grid cols="2">'
        '<column><pre lang="py"><code>print(1)</code></pre></column>'
        '<column><callout emoji="💡">In grid</callout><callout></callout></column>'
        "</grid>"
        "<table><tr><unknown/><td/></tr><tr></tr></table>"
        "<table>"
        "<thead><tr><th>H1</th><th>H2</th></tr></thead>"
        "<tfoot><tr><td>F1</td><td>F2</td></tr></tfoot>"
        "<tbody>"
        "<tr>"
        "<td>"
        '<p>inline code in p <code>m1<br/>m2</code> <pre lang="py">p=1</pre></p>'
        'lead <b>b</b> <code>m1<br/>m2</code> <pre lang="py">p=1</pre> <p>para</p> <custom>blk</custom> tail'
        '<callout emoji="">Inline empty emoji callout</callout>'
        '<callout emoji="💡"><p>Inside cell</p></callout>'
        "<blockquote><p>Cell quote</p></blockquote>"
        "<blockquote>Plain cell quote</blockquote>"
        '<grid cols="2"><column><p>G1</p></column><column><img src="img1" alt="g"/></column></grid>'
        "<table><tr><td>N1</td><td>N2</td></tr><tr></tr></table>"
        "</td>"
        "<td>"
        "<h3>Cell H3</h3><hr/>"
        '<whiteboard token="wb1"/>'
        '<pre lang="py" caption="Cap|1"><code>a = 1<br/>b = 2</code></pre>'
        "<ul>"
        '<checkbox done="true">CB inside UL</checkbox>'
        "<ul><li>Sub item</li></ul>"
        '<li done="false">Checked li</li>'
        "<li><code>p1<br/>p2</code></li>"
        "<li><p></p></li>"
        "<li><ul><li>Only nested</li></ul></li>"
        '<li><b>bold</b> <checkbox done="true">Nested CB</checkbox></li>'
        '<li>Lead<ul><li>Sub</li></ul><pre lang="py"><code>z = 3</code></pre>After</li>'
        "</ul>"
        "</td>"
        "</tr>"
        "<tr><td><code>cell_m1<br/>cell_m2</code></td><td><p><latex>a<br/>b</latex></p></td></tr>"
        "</tbody>"
        "</table>"
    )
    title, md = xc.convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxcnAll01",
        source_url="https://feishu.cn/docx/doxcnAll01",
        img_map={"img1": "a.png", "wb1": "wb.png"},
        fallback_title="Fallback Title",
    )
    assert title == "Fallback Title"
    assert "# Fallback Title" in md
    assert "> [!NOTE] ⚡\n> Inline callout text" in md
    assert "> Quoted line 1\n> Quoted line 2" in md
    assert "> Simple inline quote" in md
    assert "- [x] Done task" in md
    assert "- [ ] " in md or "- [ ]" in md
    assert "---" in md
    assert "[Link](https://example.com)" in md
    assert "N1 / N2" in md
    assert "**Cell H3**" in md
    assert "![白板](wb.png)" in md
    assert "☑ CB inside UL" in md
    assert "☐ Checked li" in md

    # Empty table returns "" and table with empty rows returns ""
    assert xt.render_table_element(ET.fromstring("<table/>"), {}) == ""
    assert xt.render_table_element(ET.fromstring("<table><tr></tr></table>"), {}) == ""

    # Empty xml_content triggers fallback title insertion
    _, empty_md = xc.convert_feishu_xml_to_markdown(
        "", doc_token="doxEmpty", source_url="https://feishu.cn/docx/doxEmpty", img_map={}, fallback_title="Empty Doc"
    )
    assert "# Empty Doc" in empty_md

    # render_list_element with default render_block_fn=None
    assert xil.render_list_element(ET.fromstring("<ul><li><p>Item</p></li></ul>"), {}) == ["- Item"]

    # count_markdown_tables ignores fenced code blocks
    md_with_fenced_table = (
        "---\ntitle: T\n---\n\n"
        "```markdown\n| A | B |\n| --- | --- |\n| 1 | 2 |\n```\n\n"
        "| Real | Table |\n| --- | --- |\n| x | y |\n"
    )
    assert xc.count_markdown_tables(md_with_fenced_table) == 1

    # render_markdown_with_frontmatter
    merged = xc.render_markdown_with_frontmatter(
        md_with_fenced_table, preserved_aliases=["A1"], preserved_tags=["t1"]
    )
    assert "A1" in merged and "t1" in merged

    # Test single_block_element callout/blockquote/table/grid/unknown directly
    assert xc.render_single_block_element(ET.fromstring("<checkbox>Task</checkbox>"), {}) == ["- [ ] Task"]
    assert xc.render_single_block_element(ET.fromstring("<hr/>"), {}) == ["---"]
    assert xc.render_single_block_element(ET.fromstring("<h3>H3</h3>"), {}) == ["#### H3"]
    assert xc.render_single_block_element(ET.fromstring("<grid><column><p>X</p></column></grid>"), {}) == ["X"]
    assert xc.render_single_block_element(ET.fromstring("<custom>hi</custom>"), {}) == ["hi"]


def test_import_feishu_reimport_errors_and_cli_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    mod = _load_module()

    # _resolve_feishu_dirs with out_dir and without vault_root
    w1, b1 = mod._resolve_feishu_dirs("feishu-x", None, tmp_path / "custom_out")
    assert w1 == (tmp_path / "custom_out").resolve()
    assert b1 == w1 / "attachments" / "feishu-x"
    w2, b2 = mod._resolve_feishu_dirs("feishu-x", None, None)
    assert "aiwiki-feishu-x" in str(w2)

    # reimport_vault_feishu_docs on empty/missing vault
    empty_v = tmp_path / "empty_v"
    empty_v.mkdir()
    res_empty = mod.reimport_vault_feishu_docs(empty_v)
    assert res_empty["reimported_count"] == 0

    # reimport_vault_feishu_docs isolates per-doc exception into "failed"
    vault = tmp_path / "reimport_v"
    sources = vault / "docs" / "sources"
    sources.mkdir(parents=True)
    (vault / "docs" / "catalog.md").write_text("---\nfeishu_doc_token: skip\n---\n", encoding="utf-8")
    (sources / "ok.md").write_text(
        "---\ntitle: OK\nkind: feishu\nsource_url: https://feishu.cn/docx/doxcnOK\n---\n\n# OK\n",
        encoding="utf-8",
    )
    (sources / "fail.md").write_text(
        "---\ntitle: Fail\nkind: feishu\nsource_url: https://feishu.cn/docx/doxcnFAIL\n---\n\n# Fail\n",
        encoding="utf-8",
    )

    def fake_lark(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        doc = args[args.index("--doc") + 1]
        if "FAIL" in doc:
            raise RuntimeError("fetch failed")
        return {
            "ok": True,
            "data": {"document": {"document_id": "doxcnOK", "content": "<title>OK New</title><p>Hi</p>"}},
        }

    monkeypatch.setattr(mod, "_run_lark_json", fake_lark)
    # Human-readable --reimport-vault output
    rc = mod.main(["--reimport-vault", "--vault", str(vault)])
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "Re-imported 1 Feishu docs" in out_txt

    # Human-readable normal import & --trim-whiteboards output
    rc2 = mod.main(["doxcnOK", "--vault", str(vault)])
    assert rc2 == 0
    assert "Prepared" in capsys.readouterr().out

    rc3 = mod.main(["--trim-whiteboards", "--vault", str(vault)])
    assert rc3 == 0
    assert "Trimmed 0/0 whiteboard images" in capsys.readouterr().out

    # Parser error branches
    for bad_argv in (["--trim-whiteboards"], ["--reimport-vault"], []):
        with pytest.raises(SystemExit) as se:
            mod.main(bad_argv)
        assert se.value.code == 2


def test_lark_client_resilience_retries_errors_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    _load_module()  # ensure sys.path includes feishu_lib
    import feishu_lib.lark_client as lc

    sleeps: list[float] = []
    monkeypatch.setattr(lc.time, "sleep", lambda d: sleeps.append(d))
    monkeypatch.setenv("AIWIKI_LARK_CLI", "custom-lark-cli")

    # 1. FileNotFoundError -> immediate RuntimeError without retry
    fnf_calls = 0

    def run_fnf(*args: Any, **kwargs: Any) -> Any:
        nonlocal fnf_calls
        fnf_calls += 1
        assert args[0][0] == "custom-lark-cli"
        raise FileNotFoundError("no such binary")

    monkeypatch.setattr(subprocess, "run", run_fnf)
    with pytest.raises(RuntimeError, match="lark-cli executable not found"):
        lc.run_lark_json(["docs"], max_retries=3)
    assert fnf_calls == 1
    assert sleeps == []

    # 2. TimeoutExpired -> retries and succeeds on recovery
    sleeps.clear()
    to_calls = 0

    def run_timeout_recover(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal to_calls
        to_calls += 1
        if to_calls <= 2:
            raise subprocess.TimeoutExpired(cmd=args[0], timeout=5.0)
        return subprocess.CompletedProcess(args[0], 0, stdout='{"ok": true, "n": 2}', stderr="")

    monkeypatch.setattr(subprocess, "run", run_timeout_recover)
    assert lc.run_lark_json(["docs"], timeout=5.0, max_retries=2) == {"ok": True, "n": 2}
    assert to_calls == 3
    assert len(sleeps) == 2

    # 3. TimeoutExpired -> exhausted raises RuntimeError
    sleeps.clear()
    to_exhaust = 0

    def run_timeout_fail(*args: Any, **kwargs: Any) -> Any:
        nonlocal to_exhaust
        to_exhaust += 1
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=10.0)

    monkeypatch.setattr(subprocess, "run", run_timeout_fail)
    with pytest.raises(RuntimeError, match="lark-cli timed out"):
        lc.run_lark_json(["docs"], timeout=10.0, max_retries=2)
    assert to_exhaust == 3
    assert len(sleeps) == 2

    # 4. OSError -> retries and recovers, and raises RuntimeError on exhaustion
    sleeps.clear()
    os_calls = 0

    def run_os_recover(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal os_calls
        os_calls += 1
        if os_calls == 1:
            raise OSError("temporary EAGAIN")
        return subprocess.CompletedProcess(args[0], 0, stdout='{"ok": true}', stderr="")

    monkeypatch.setattr(subprocess, "run", run_os_recover)
    assert lc.run_lark_json(["docs"], max_retries=2) == {"ok": True}
    assert os_calls == 2
    assert len(sleeps) == 1

    sleeps.clear()
    os_exhaust = 0

    def run_os_fail(*args: Any, **kwargs: Any) -> Any:
        nonlocal os_exhaust
        os_exhaust += 1
        raise OSError("broken pipe")

    monkeypatch.setattr(subprocess, "run", run_os_fail)
    with pytest.raises(RuntimeError, match="lark-cli OS error"):
        lc.run_lark_json(["docs"], max_retries=2)
    assert os_exhaust == 3
    assert len(sleeps) == 2

    # 5. Transient non-zero exit (429, 99991400, 503) retries and succeeds
    sleeps.clear()
    nz_calls = 0
    transient_msgs = ["429 rate limit", "99991400", "503 service unavailable"]

    def run_transient_nonzero(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal nz_calls
        nz_calls += 1
        if nz_calls <= len(transient_msgs):
            return subprocess.CompletedProcess(
                args[0], 1, stdout="", stderr=transient_msgs[nz_calls - 1]
            )
        return subprocess.CompletedProcess(args[0], 0, stdout='{"ok": true, "recovered": true}', stderr="")

    monkeypatch.setattr(subprocess, "run", run_transient_nonzero)
    assert lc.run_lark_json(["docs"], max_retries=3) == {"ok": True, "recovered": True}
    assert nz_calls == 4
    assert len(sleeps) == 3

    # Non-transient non-zero exit fails immediately without retry
    sleeps.clear()
    perm_nz_calls = 0

    def run_perm_nonzero(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal perm_nz_calls
        perm_nz_calls += 1
        return subprocess.CompletedProcess(args[0], 1, stdout="", stderr="invalid document token")

    monkeypatch.setattr(subprocess, "run", run_perm_nonzero)
    with pytest.raises(RuntimeError, match="lark-cli failed"):
        lc.run_lark_json(["docs"], max_retries=3)
    assert perm_nz_calls == 1
    assert sleeps == []

    # 6. Transient ok=false JSON error ("frequency limit", "timed out") retries & succeeds
    sleeps.clear()
    okf_calls = 0
    transient_json_errs = ['{"ok": false, "error": "frequency limit"}', '{"ok": false, "error": "timed out"}']

    def run_ok_false_recover(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal okf_calls
        okf_calls += 1
        if okf_calls <= len(transient_json_errs):
            return subprocess.CompletedProcess(
                args[0], 0, stdout=transient_json_errs[okf_calls - 1], stderr=""
            )
        return subprocess.CompletedProcess(args[0], 0, stdout='{"ok": true, "done": 1}', stderr="")

    monkeypatch.setattr(subprocess, "run", run_ok_false_recover)
    assert lc.run_lark_json(["docs"], max_retries=2) == {"ok": True, "done": 1}
    assert okf_calls == 3
    assert len(sleeps) == 2

    # Non-transient ok=false fails immediately without retry
    sleeps.clear()
    perm_okf_calls = 0

    def run_ok_false_perm(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal perm_okf_calls
        perm_okf_calls += 1
        return subprocess.CompletedProcess(
            args[0], 0, stdout='{"ok": false, "error": "doc deleted"}', stderr=""
        )

    monkeypatch.setattr(subprocess, "run", run_ok_false_perm)
    with pytest.raises(RuntimeError, match="lark-cli error"):
        lc.run_lark_json(["docs"], max_retries=3)
    assert perm_okf_calls == 1
    assert sleeps == []

    # Exhausted transient ok=false also raises RuntimeError
    sleeps.clear()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a[0], 0, stdout='{"ok": false, "error": "frequency limit"}', stderr=""
        ),
    )
    with pytest.raises(RuntimeError, match="lark-cli error"):
        lc.run_lark_json(["docs"], max_retries=1)
    assert len(sleeps) == 1

    # 7. Malformed JSON raises RuntimeError
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="{not: valid}", stderr=""),
    )
    with pytest.raises(RuntimeError, match="lark-cli returned malformed JSON"):
        lc.run_lark_json(["docs"])

    # 8. fetch_feishu_doc rejects non-dict response and normalizes non-dict document
    with pytest.raises(RuntimeError, match="Unexpected lark-cli response type"):
        lc.fetch_feishu_doc("doxcnBad", run_lark_fn=lambda *_a, **_kw: ["not-a-dict"])  # type: ignore[arg-type,return-value]

    tok, xml, url = lc.fetch_feishu_doc(
        "doxcnFallback",
        run_lark_fn=lambda *_a, **_kw: {"ok": True, "data": {"document": "bad-shape"}},
    )
    assert tok == "doxcnFallback"
    assert xml == ""
    assert url == "https://feishu.cn/docx/doxcnFallback"

    # 9. extract_doc_token URL with empty trailing path segment
    assert lc.extract_doc_token("https://example.com/") == "https://example.com/"


def test_table_code_gfm_escaping_rowspan_emphasis_latex_and_blockquote() -> None:
    from markdown_it import MarkdownIt

    mod = _load_module()
    xml = (
        "<title>Advanced Table Fidelity</title>"
        "<table>"
        "<thead><tr>"
        '<th rowspan="2"><p><b>模块 </b></p></th>'
        '<th colspan="2"><p><i> 细节 </i> / <s>旧版 </s> / <u>下划线</u></p></th>'
        "</tr>"
        "<tr>"
        "<th><p>说明与公式</p></th>"
        "<th><p>代码实现</p></th>"
        "</tr></thead>"
        "<tbody>"
        "<tr>"
        "<td><p>Kernel</p></td>"
        "<td>"
        "<p><latex>a + b<br/>= c</latex></p>"
        '<p>行内 <latex>x_0<br/>+ x_1</latex></p>'
        '<ol start="3"><li><p>第三步</p></li><li seq="5"><p>第五步</p></li></ol>'
        "<blockquote><p>关键提示</p></blockquote>"
        "</td>"
        "<td>"
        '<pre lang="Python"><code>def f(**kwargs):<br/>    s = "\\n" + `hi`<br/>    y = _foo_ + __global__ + my_var + ~~bar~~<br/>    return arr[0](x) * 2</code></pre>'
        "</td>"
        "</tr>"
        "<tr>"
        '<td rowspan="2"><p>SpanEnd</p></td>'
        "<td><p>R1C2</p></td>"
        "<td><p>R1C3</p></td>"
        "</tr>"
        "<tr>"
        "<td><p>R2C2</p></td>"
        "<td><p>R2C3</p></td>"
        "</tr>"
        "</tbody>"
        "</table>"
    )
    _, md = mod.convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxcnTblAdv01",
        source_url="https://feishu.cn/docx/doxcnTblAdv01",
        img_map={},
    )

    assert "| **模块** | *细节*  / ~~旧版~~  / <u>下划线</u> |  |" in md
    assert "|  | 说明与公式 | 代码实现 |" in md
    assert "| SpanEnd | R1C2 | R1C3 |" in md
    assert "|  | R2C2 | R2C3 |" in md
    assert "$a + b = c$" in md
    assert "行内 $x_0 + x_1$" in md
    assert "3. 第三步<br>5. 第五步" in md
    assert "▎ 关键提示" in md
    assert "**模块 **" not in md
    assert "~~旧版 ~~" not in md

    # Verify GFM renderer keeps <pre><code> intact without <em>/<code>/<s>/<a> corruption
    import html as html_mod

    rendered = MarkdownIt("gfm-like").render(md)
    assert "<em>foo</em>" not in rendered
    assert "<s>bar</s>" not in rendered
    assert "<code>hi</code>" not in rendered
    assert '<a href="x">' not in rendered
    unescaped = html_mod.unescape(rendered)
    assert "def f(**kwargs):" in unescaped
    assert 's = "\\n" + `hi`' in unescaped
    assert "y = _foo_ + __global__ + my_var + ~~bar~~" in unescaped
    assert "return arr[0](x) * 2" in unescaped


def test_attachments_prefix_and_nested_reimport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import feishu_lib.lark_client as lc

    mod = _load_module()
    assert lc.compute_attachments_rel_prefix(None) == "../attachments"
    assert lc.compute_attachments_rel_prefix("") == "attachments"
    assert lc.compute_attachments_rel_prefix(".") == "attachments"
    assert lc.compute_attachments_rel_prefix("triton") == "../attachments"
    assert lc.compute_attachments_rel_prefix("triton/cuda") == "../../attachments"

    vault = tmp_path / "vault"
    nested_dir = vault / "docs" / "triton" / "cuda"
    nested_dir.mkdir(parents=True)

    def fake_run(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        if args[1] == "+fetch":
            return {
                "ok": True,
                "data": {
                    "document": {
                        "document_id": "doxcnNested01",
                        "content": '<title>Nested Doc</title><p><img src="imgTok001" alt="arch"/></p>',
                    }
                },
            }
        if args[1] == "+media-download":
            out_p = Path(args[args.index("--output") + 1]).with_suffix(".png")
            out_p.write_bytes(b"png-payload")
            return {"ok": True, "data": {"saved_path": str(out_p)}}
        raise AssertionError(f"Unexpected args: {args}")

    monkeypatch.setattr(mod, "_run_lark_json", fake_run)
    res = mod.import_feishu_doc(
        "doxcnNested01", vault_root=vault, target_dir="triton/cuda", slug="feishu-nested"
    )
    assert res["target_dir"] == "triton/cuda"
    assert res["target_rel_path"] == "triton/cuda/feishu-nested.md"
    prep_txt = Path(res["prepared_md_path"]).read_text(encoding="utf-8")
    assert "](../../attachments/feishu-doxcnNested01/" in prep_txt

    # Re-importing a nested vault file preserves ../../attachments depth
    nested_file = nested_dir / "feishu-nested.md"
    nested_file.write_text(
        "---\ntitle: Old\nkind: feishu\nsource_url: https://feishu.cn/docx/doxcnNested01\n"
        "feishu_doc_token: doxcnNested01\n---\n\n# Old\n",
        encoding="utf-8",
    )
    re_res = mod.reimport_vault_feishu_docs(vault, workers=1)
    assert re_res["reimported_count"] == 1
    assert "](../../attachments/feishu-doxcnNested01/" in nested_file.read_text(encoding="utf-8")


def test_directory_import_drive_folder_and_wiki_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    offline_providers: None,
) -> None:
    import json
    from aiwiki.vault import run_lint, scaffold
    import feishu_lib.directory_import as di

    mod = _load_module()
    vault = tmp_path / "vault"
    scaffold(vault)

    # Mock Drive folder (with pagination, subfolder, shortcut, duplicate names, non-doc sheet, 1 failing doc)
    # and Wiki subtree (parent doc + leaf doc + nested child subtree + non-doc child)
    def fake_lark(args: list[str], timeout: float = 60.0) -> dict[str, Any]:
        cmd = tuple(args[:2])
        if cmd == ("drive", "+inspect"):
            url = args[args.index("--url") + 1]
            if "fldRoot01" in url:
                return {"ok": True, "data": {"title": "Triton Notes", "token": "fldRoot01", "type": "folder"}}
            return {"ok": True, "data": {}}
        if cmd == ("drive", "files"):
            ftok = args[args.index("--folder-token") + 1]
            ptok = args[args.index("--page-token") + 1] if "--page-token" in args else None
            if ftok == "fldRoot01" and ptok is None:
                return {
                    "ok": True,
                    "data": {
                        "files": [
                            {"token": "doxDocA", "name": "GEMM Guide", "type": "docx", "url": "https://feishu.cn/docx/doxDocA"},
                            {"token": "doxDocA_dup", "name": "GEMM Guide", "type": "docx"},
                            {"token": "scSub", "name": "Shortcut Doc", "type": "shortcut", "shortcut_info": {"target_token": "doxSc01", "target_type": "docx"}},
                            {"token": "shtSkip", "name": "Bench Sheet", "type": "sheet"},
                        ],
                        "has_more": True,
                        "next_page_token": "page2",
                    },
                }
            if ftok == "fldRoot01" and ptok == "page2":
                return {
                    "ok": True,
                    "data": {
                        "files": [
                            {"token": "fldSub01", "name": "CUDA Sub", "type": "folder"},
                        ],
                        "has_more": False,
                    },
                }
            if ftok == "fldSub01":
                return {
                    "ok": True,
                    "data": {
                        "files": [
                            {"token": "doxBadDoc", "name": "Broken Doc", "type": "docx"},
                            {"token": "doxSubDoc", "name": "Sub Doc", "type": "docx"},
                        ],
                        "has_more": False,
                    },
                }
        if cmd == ("wiki", "+node-get"):
            return {
                "ok": True,
                "data": {
                    "node": {
                        "space_id": "sp123",
                        "node_token": "wikRoot01",
                        "obj_token": "doxWikiRoot",
                        "obj_type": "docx",
                        "title": "Wiki Kernel Hub",
                        "has_child": True,
                    }
                },
            }
        if cmd == ("wiki", "+node-list"):
            ptok = args[args.index("--parent-node-token") + 1]
            if ptok == "wikRoot01":
                return {
                    "ok": True,
                    "data": {
                        "items": [
                            {"node_token": "wikLeaf1", "obj_token": "doxWikiLeaf1", "obj_type": "docx", "title": "Leaf One", "has_child": False},
                            {"node_token": "wikChildDir", "obj_token": "doxWikiSubRoot", "obj_type": "docx", "title": "Sub Topic", "has_child": True},
                            {"node_token": "wikSheet1", "obj_token": "shtW1", "obj_type": "sheet", "title": "Ignore Sheet", "has_child": False},
                        ]
                    },
                }
            if ptok == "wikChildDir":
                return {
                    "ok": True,
                    "data": {
                        "items": [
                            {"node_token": "wikNested", "obj_token": "doxWikiNested", "obj_type": "docx", "title": "Nested Leaf", "has_child": False},
                        ]
                    },
                }
        if cmd == ("docs", "+fetch"):
            doc_arg = args[args.index("--doc") + 1]
            if "doxBadDoc" in doc_arg:
                raise RuntimeError("permission denied")
            tok = doc_arg.rsplit("/", 1)[-1]
            return {
                "ok": True,
                "data": {
                    "document": {
                        "document_id": tok,
                        "content": f'<title>{tok}</title><p><img src="img_{tok}" alt="fig"/></p>',
                    }
                },
            }
        if cmd == ("docs", "+media-download"):
            out_p = Path(args[args.index("--output") + 1]).with_suffix(".png")
            out_p.write_bytes(b"fake-png-" + args[args.index("--token") + 1].encode("utf-8"))
            return {"ok": True, "data": {"saved_path": str(out_p)}}
        raise AssertionError(f"Unexpected lark call: {args}")

    monkeypatch.setattr(mod, "_run_lark_json", fake_lark)

    # 1. CLI Drive folder auto-detection (creates docs/triton-notes/ and docs/triton-notes/cuda-sub/)
    rc = mod.main(["https://feishu.cn/drive/folder/fldRoot01", "--vault", str(vault), "--workers", "2", "--json"])
    assert rc == 0
    drive_res = json.loads(capsys.readouterr().out)
    assert drive_res["root_dir"] == "triton-notes"
    assert (vault / "docs" / "triton-notes").is_dir()
    assert (vault / "docs" / "triton-notes" / "cuda-sub").is_dir()
    assert drive_res["imported_count"] == 4
    assert len(drive_res["failed"]) == 1
    assert drive_res["failed"][0]["path"] == "triton-notes/cuda-sub/feishu-broken-doc.md"
    assert len(drive_res["skipped"]) == 1
    assert drive_res["indexed"] is True
    # Duplicate slug disambiguation & nested ../../attachments link check
    assert (vault / "docs" / "triton-notes" / "feishu-gemm-guide.md").is_file()
    assert (vault / "docs" / "triton-notes" / "feishu-gemm-guide-2.md").is_file()
    sub_txt = (vault / "docs" / "triton-notes" / "cuda-sub" / "feishu-sub-doc.md").read_text(encoding="utf-8")
    assert "](../../attachments/feishu-doxSubDoc/" in sub_txt

    # 2. Wiki subtree import with --recursive and --no-index
    rc_w = mod.main(["https://feishu.cn/wiki/wikRoot01", "--recursive", "--vault", str(vault), "--no-index", "--json"])
    assert rc_w == 0
    wiki_res = json.loads(capsys.readouterr().out)
    assert wiki_res["root_dir"] == "wiki-kernel-hub"
    assert wiki_res["imported_count"] == 4
    assert wiki_res["indexed"] is False
    assert (vault / "docs" / "wiki-kernel-hub" / "feishu-leaf-one.md").is_file()
    assert (vault / "docs" / "wiki-kernel-hub" / "sub-topic" / "feishu-nested-leaf.md").is_file()

    # Validate entire vault has 0 lint errors (all nested attachment links resolve cleanly)
    lint_res = run_lint(vault)
    assert lint_res["ok"] is True

    # 3. Missing --vault error for folder import + direct import_feishu_directory --dir override
    with pytest.raises(SystemExit):
        mod.main(["https://feishu.cn/drive/folder/fldRoot01"])

    custom_res = di.import_feishu_directory(
        "https://feishu.cn/wiki/wikRoot01",
        vault_root=vault,
        target_dir="custom/wiki-dir",
        auto_index=False,
        run_lark_fn=fake_lark,
    )
    assert custom_res["root_dir"] == "custom/wiki-dir"
    assert (vault / "docs" / "custom" / "wiki-dir" / "feishu-leaf-one.md").is_file()


