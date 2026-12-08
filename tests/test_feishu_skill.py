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
