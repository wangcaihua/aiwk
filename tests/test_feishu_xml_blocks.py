"""Unit tests for Feishu XML block/inline extensions, table safety, and frontmatter metadata."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from markdown_it import MarkdownIt

from aiwiki.parsing.frontmatter import split_frontmatter

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "skills" / "aiwiki-import-feishu" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from feishu_lib.xml_converter import (  # noqa: E402
    convert_feishu_xml_to_markdown,
    count_markdown_tables,
    extract_file_tokens,
    extract_media_tasks,
    render_markdown_with_frontmatter,
    render_single_block_element,
)
from feishu_lib.xml_inline_and_lists import (  # noqa: E402
    render_inline,
    render_inline_child,
)
from feishu_lib.xml_tables import render_table_element  # noqa: E402


def test_file_and_attachment_rendering_and_media_extraction() -> None:
    xml = (
        "<title>Attachment Spec</title>"
        '<img src="img1" alt="Arch"/>'
        '<whiteboard token="wb1" title="Flow"/>'
        '<file token="fileTok1" name="design.pdf"/>'
        '<attachment file_token="fileTok2" title="budget.xlsx"/>'
        '<file token="fileTok1" name="design-dup.pdf"/>'
        '<p>查看 <file token="fileTok3">notes.txt</file> 和 <file token="fileTok4"/></p>'
        '<file name="local-only.zip"/>'
        '<file name="remote.zip" url="https://example.com/remote.zip"/>'
        "<file/>"
        "<toggle title='Inside'>"
        '<attachment token="fileTok5" name="nested.csv"/>'
        "</toggle>"
    )

    tasks = extract_media_tasks(xml)
    assert tasks == [
        {"type": "image", "token": "img1", "name": "Arch"},
        {"type": "whiteboard", "token": "wb1", "name": "Flow"},
        {"type": "file", "token": "fileTok1", "name": "design.pdf"},
        {"type": "file", "token": "fileTok2", "name": "budget.xlsx"},
        {"type": "file", "token": "fileTok3", "name": "notes.txt"},
        {"type": "file", "token": "fileTok4", "name": ""},
        {"type": "file", "token": "fileTok5", "name": "nested.csv"},
    ]

    file_only = extract_file_tokens(xml)
    assert [f["token"] for f in file_only] == [
        "fileTok1",
        "fileTok2",
        "fileTok3",
        "fileTok4",
        "fileTok5",
    ]

    collected: list[dict[str, str]] = []
    title, md = convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxFile01",
        source_url="https://feishu.cn/docx/doxFile01",
        img_map={
            "img1": "../attachments/feishu-doxFile01/img1.png",
            "wb1": "../attachments/feishu-doxFile01/wb1.png",
            "fileTok1": "../attachments/feishu-doxFile01/design-aabbccdd.pdf",
        },
        media_tasks=collected,
    )
    assert title == "Attachment Spec"
    assert collected == tasks
    assert "[📎 design.pdf](../attachments/feishu-doxFile01/design-aabbccdd.pdf)" in md
    assert "[📎 budget.xlsx](feishu-file://fileTok2)" in md
    assert "查看 [📎 notes.txt](feishu-file://fileTok3) 和 [📎 fileTok4](feishu-file://fileTok4)" in md
    assert "[文件: local-only.zip]" in md
    assert "[文件: remote.zip](https://example.com/remote.zip)" in md
    assert "[文件: 附件]" in md
    assert "[📎 nested.csv](feishu-file://fileTok5)" in md


def test_toggle_and_details_blocks_nested_mixed_and_containers() -> None:
    xml = (
        "<title>Toggle Blocks</title>"
        '<toggle title="展开查看">'
        "<p>说明段落</p>"
        "<ul><li>列表项 1</li><li>列表项 2</li></ul>"
        '<pre lang="py"><code>print("hello")</code></pre>'
        "<table><tr><th>K</th><th>V</th></tr><tr><td>a</td><td>1</td></tr></table>"
        "</toggle>"
        "<details>"
        "<summary><b>外层</b> 详情</summary>"
        "前导文本"
        '<toggle title="内层折叠"><p>深层内容</p></toggle>'
        "尾部文本"
        "</details>"
        "<toggle><header>Header 标题</header>紧跟文本<p>第二段</p></toggle>"
        "<toggle><p>无标题正文</p></toggle>"
        '<toggle title="空折叠"/>'
        "<toggle/>"
        '<callout emoji="💡"><toggle title="Callout 内折叠"><p>提示</p></toggle></callout>'
        '<blockquote><toggle title="Quote 内折叠"><p>引用</p></toggle></blockquote>'
        '<ul><li>列表前缀<toggle title="LI 内折叠"><p>子项</p></toggle></li></ul>'
        '<p>行内 <toggle title="Inline Toggle"><p>行内展开</p></toggle> 以及 <toggle/></p>'
    )
    _, md = convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxToggle01",
        source_url="https://feishu.cn/docx/doxToggle01",
        img_map={},
    )
    assert "<details>\n<summary>展开查看</summary>\n\n说明段落\n\n- 列表项 1\n- 列表项 2\n\n```python\nprint(\"hello\")\n```\n\n| K | V |\n| --- | --- |\n| a | 1 |\n\n</details>" in md
    assert "<details>\n<summary>**外层** 详情</summary>\n\n前导文本\n\n<details>\n<summary>内层折叠</summary>\n\n深层内容\n\n</details>\n\n尾部文本\n\n</details>" in md
    assert "<details>\n<summary>Header 标题</summary>\n\n紧跟文本\n\n第二段\n\n</details>" in md
    assert "<details>\n<summary>详情</summary>\n\n无标题正文\n\n</details>" in md
    assert "<details>\n<summary>空折叠</summary>\n</details>" in md
    assert "> [!NOTE] 💡\n> <details>\n> <summary>Callout 内折叠</summary>" in md
    assert "> <details>\n> <summary>Quote 内折叠</summary>" in md
    assert "- 列表前缀\n  <details>\n  <summary>LI 内折叠</summary>" in md
    assert "<details>\n<summary>Inline Toggle</summary>\n\n行内展开\n\n</details>" in md
    assert count_markdown_tables(md) == 1
    assert render_single_block_element(ET.fromstring("<toggle/>"), {}) == []


def test_mention_doc_and_mention_user_variants() -> None:
    xml = (
        "<title>Mentions</title>"
        '<p>参考 <mention-doc token="doxAbc1" title="架构设计"/> 和 '
        '<mention_doc token="wikXyz2" type="wiki">知识库页</mention_doc> 以及 '
        '<mention-doc url="https://bytedance.larkoffice.com/docx/doxCustom" title="外链文档"/> 和 '
        '<mention-doc href="https://feishu.cn/wiki/wikHref">Href页</mention-doc> 和 '
        '<mention-doc token="doxOnly"/> 和 '
        '<mention-doc title="纯文本引用"/> 和 <mention-doc/>。</p>'
        '<p>联系人：<mention-user name="张三"/>、<mention_user>李四</mention_user>、'
        '<mention-user name="@王五"/>、<mention-user open_id="ou_123"/>、<mention-user/>。</p>'
        '<mention-doc token="doxTop1" title="顶层文档"/>'
        '<mention-user name="顶层用户"/>'
        '<callout emoji="📌"><mention-doc token="doxCall1" title="Callout 文档"/><mention-user name="Callout 用户"/></callout>'
    )
    _, md = convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxMention01",
        source_url="https://feishu.cn/docx/doxMention01",
        img_map={},
    )
    assert "[架构设计](https://feishu.cn/docx/doxAbc1)" in md
    assert "[知识库页](https://feishu.cn/wiki/wikXyz2)" in md
    assert "[外链文档](https://bytedance.larkoffice.com/docx/doxCustom)" in md
    assert "[Href页](https://feishu.cn/wiki/wikHref)" in md
    assert "[doxOnly](https://feishu.cn/docx/doxOnly)" in md
    assert "纯文本引用" in md
    assert "联系人：@张三、@李四、@王五、@ou_123、。" in md
    assert "\n[顶层文档](https://feishu.cn/docx/doxTop1)\n" in md
    assert "\n@顶层用户\n" in md
    assert "> [!NOTE] 📌\n> [Callout 文档](https://feishu.cn/docx/doxCall1)\n> @Callout 用户" in md
    assert render_single_block_element(ET.fromstring("<mention-doc/>"), {}) == []
    assert render_single_block_element(ET.fromstring("<mention-user/>"), {}) == []


def test_sheet_and_bitable_embedded_blocks_and_grid_complex() -> None:
    xml = (
        "<title>Sheets and Bitables</title>"
        '<sheet token="sht123" title="Q4 预算表"/>'
        '<embedded-sheet url="https://feishu.cn/sheets/shtUrl9" name="指标大盘"/>'
        '<bitable token="bas456" title="研发排期"/>'
        "<embedded_bitable>内联多维表名称</embedded_bitable>"
        "<sheet/>"
        "<embedded-bitable/>"
        '<p>内嵌引用：<sheet token="shtIn1" title="行内表格"/> 与 <bitable>行内多维表</bitable></p>'
        '<grid cols="2">'
        '<column><img src="img1" alt="图"/></column>'
        '<column><toggle title="Grid 折叠"><p>复杂内容</p></toggle></column>'
        "</grid>"
        '<callout emoji="📊"><bitable token="basCall1" title="Callout 多维表"/></callout>'
    )
    _, md = convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxSheet01",
        source_url="https://feishu.cn/docx/doxSheet01",
        img_map={"img1": "a.png"},
    )
    assert "> [!info] 飞书表格\n> [Q4 预算表](https://feishu.cn/sheets/sht123) (`sht123`)" in md
    assert "> [!info] 飞书表格\n> [指标大盘](https://feishu.cn/sheets/shtUrl9)" in md
    assert "> [!info] 飞书多维表格\n> [研发排期](https://feishu.cn/base/bas456) (`bas456`)" in md
    assert "> [!info] 飞书多维表格\n> 内联多维表名称" in md
    assert "\n> [!info] 飞书表格\n" in md
    assert "\n> [!info] 飞书多维表格\n" in md
    assert "内嵌引用：📊 [行内表格](https://feishu.cn/sheets/shtIn1) 与 📋 行内多维表" in md
    assert "| ![图](a.png) |" not in md
    assert "<details>\n<summary>Grid 折叠</summary>" in md
    assert "> [!NOTE] 📊\n> > [!info] 飞书多维表格\n> > [Callout 多维表](https://feishu.cn/base/basCall1) (`basCall1`)" in md


def test_new_blocks_inside_gfm_table_cells_stay_single_line() -> None:
    xml = (
        "<title>Table With New Blocks</title>"
        "<table>"
        "<thead><tr><th><p>折叠与附件</p></th><th><p>引用与数据表</p></th></tr></thead>"
        "<tbody>"
        "<tr>"
        "<td>"
        '<toggle title="详情 | 展开">'
        "<p>第一行</p>"
        "<ul><li>子项 A</li><li>子项 B</li></ul>"
        '<pre lang="py"><code>x = a | b</code></pre>'
        '<toggle title="嵌套"><p>内层</p></toggle>'
        "</toggle>"
        "<toggle/>"
        '<file token="f1" name="report|v1.pdf"/>'
        "</td>"
        "<td>"
        '<p>见 <mention-doc token="doxT1" title="规范|文档"/> 联系 <mention-user name="Alice"/></p>'
        '<p><toggle title="段落内折叠"><p>内容</p></toggle></p>'
        '<sheet token="shtT1" title="数据表"/>'
        '<bitable url="https://feishu.cn/base/basT1" title="台账"/>'
        "</td>"
        "</tr>"
        "<tr>"
        '<td><toggle title="仅标题"/></td>'
        '<td><callout emoji="💡"><file token="f2" name="att.zip"/><mention-user name="Bob"/></callout></td>'
        "</tr>"
        "</tbody>"
        "</table>"
    )
    _, md = convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxTblNew01",
        source_url="https://feishu.cn/docx/doxTblNew01",
        img_map={"f1": "../attachments/feishu-doxTblNew01/report.pdf"},
    )
    assert count_markdown_tables(md) == 1
    table_lines = [ln for ln in md.splitlines() if ln.startswith("| ")]
    assert len(table_lines) == 4  # header, delim, row1, row2

    row1, row2 = table_lines[2], table_lines[3]
    assert "<details><summary>详情 \\| 展开</summary>" in row1
    assert "• 子项 A<br>• 子项 B" in row1
    assert '<pre><code class="language-python">x = a &#124; b</code></pre>' in row1
    assert "<details><summary>嵌套</summary>内层</details>" in row1
    assert "[📎 report\\|v1.pdf](../attachments/feishu-doxTblNew01/report.pdf)" in row1
    assert "[规范\\|文档](https://feishu.cn/docx/doxT1)" in row1
    assert "@Alice" in row1
    assert "<details><summary>段落内折叠</summary>内容</details>" in row1
    assert "📊 [数据表](https://feishu.cn/sheets/shtT1)" in row1
    assert "📋 [台账](https://feishu.cn/base/basT1)" in row1

    assert "<details><summary>仅标题</summary></details>" in row2
    assert "💡 [📎 att.zip](feishu-file://f2)<br>@Bob" in row2

    # GFM parser validates table integrity cleanly
    rendered_html = MarkdownIt("gfm-like").render(md)
    assert "<table>" in rendered_html
    assert rendered_html.count("<tr>") == 3

    # Direct inline/table helper checks for empty toggle & edge branches inside table
    assert render_inline(ET.fromstring("<p><toggle/></p>"), {}, in_table=True) == ""
    assert render_inline(ET.fromstring("<p><latex><span>a</span></latex></p>"), {}, in_table=True) == "$a$"
    assert render_inline_child(ET.fromstring("<toggle/>"), {}, in_table=False) == ""
    assert render_table_element(ET.fromstring("<table><tr><td><toggle/></td></tr></table>"), {}) == "|  |\n| --- |"
    # Table with trailing text after block, unknown element in callout, rowspan=3 & trailing spanned cols
    edge_tbl_xml = (
        "<table>"
        "<colgroup><col/></colgroup>"
        "<tr><th>A</th><th>B</th><th rowspan='3'>C</th></tr>"
        "<tr><td><p>P</p>tail_txt</td><td rowspan='2'>R2</td></tr>"
        "<tr><td><callout emoji=''><unknown>U</unknown></callout></td></tr>"
        "</table>"
    )
    edge_tbl_md = render_table_element(ET.fromstring(edge_tbl_xml), {})
    assert "| P<br>tail_txt | R2 |  |" in edge_tbl_md
    assert "| U |  |  |" in edge_tbl_md


def test_frontmatter_optional_metadata_and_preserve_frontmatter() -> None:
    xml = "<title>Meta Doc</title><p>Hello $x + y$.</p>"

    # 1. Backwards compatible default (omits empty/None wiki/revision/modified fields)
    _, md_default = convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxMeta1",
        source_url="https://feishu.cn/docx/doxMeta1",
        img_map={},
        feishu_wiki_token="",
        feishu_revision_id="   ",
        feishu_modified_time=None,
    )
    fm_def, _ = split_frontmatter(md_default)
    assert fm_def["feishu_doc_token"] == "doxMeta1"
    assert "feishu_wiki_token" not in fm_def
    assert "feishu_revision_id" not in fm_def
    assert "feishu_modified_time" not in fm_def

    # 2. Populated optional metadata + preserve_frontmatter
    _, md_full = convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxMeta2",
        source_url="https://feishu.cn/wiki/wikMeta2",
        img_map={},
        feishu_wiki_token="wikMeta2",
        feishu_revision_id=42,
        feishu_modified_time="2026-12-09T10:30:00Z",
        preserve_frontmatter={
            "title": "Old Title",
            "aliases": ["Alias 1"],
            "tags": ["infra", "feishu"],
            "zone": "sources",
            "kind": "feishu",
            "ignored_none": None,
        },
    )
    fm_full, _ = split_frontmatter(md_full)
    assert fm_full["title"] == "Meta Doc"
    assert fm_full["aliases"] == ["Alias 1"]
    assert fm_full["tags"] == ["infra", "feishu"]
    assert fm_full["zone"] == "sources"
    assert fm_full["kind"] == "feishu"
    assert "ignored_none" not in fm_full
    assert fm_full["feishu_doc_token"] == "doxMeta2"
    assert fm_full["feishu_wiki_token"] == "wikMeta2"
    assert str(fm_full["feishu_revision_id"]) == "42"
    assert fm_full["feishu_modified_time"] == "2026-12-09T10:30:00Z"

    # 3. render_markdown_with_frontmatter merges optional fields & preserve_frontmatter
    merged = render_markdown_with_frontmatter(
        md_default,
        feishu_wiki_token="wikMerged",
        feishu_revision_id="99",
        feishu_modified_time="2026-12-09T12:00:00Z",
        preserve_frontmatter={
            "aliases": ["Merged Alias"],
            "tags": ["merged-tag"],
            "zone": "notes",
            "feishu_doc_token": "should_not_overwrite",
        },
    )
    fm_merged, _ = split_frontmatter(merged)
    assert fm_merged["aliases"] == ["Merged Alias"]
    assert fm_merged["tags"] == ["merged-tag"]
    assert fm_merged["zone"] == "notes"
    assert fm_merged["feishu_doc_token"] == "doxMeta1"
    assert fm_merged["feishu_wiki_token"] == "wikMerged"
    assert str(fm_merged["feishu_revision_id"]) == "99"
    assert fm_merged["feishu_modified_time"] == "2026-12-09T12:00:00Z"

    # 4. Raw body without frontmatter returns normalized body, and preserve_frontmatter without aliases/tags
    raw_out = render_markdown_with_frontmatter("# Raw\n\n$$\nx=1\n$$\n")
    assert raw_out == "# Raw\n$$\nx=1\n$$\n"
    no_tags_merged = render_markdown_with_frontmatter(
        md_default,
        preserve_frontmatter={"zone": "notes"},
    )
    assert split_frontmatter(no_tags_merged)[0]["zone"] == "notes"


def test_multiline_latex_display_and_inline_preservation() -> None:
    xml = (
        "<title>Math Preservation</title>"
        "<p><latex>\\begin{array}{rcl}<br/>"
        "a &amp;=&amp; b \\\\\\\\<br/><br/>"
        "c &amp;=&amp; d<br/>"
        "\\end{array}<br/></latex></p>"
        "<ul><li>说明：<p><latex>\\begin{array}{rcl}<br/>"
        "x &amp;=&amp; 1<br/>"
        "\\end{array}<br/></latex></p></li></ul>"
        "<p>前缀 <latex>x_1<br/>+ x_2<br/></latex> 后缀</p>"
        "<latex>\\begin{cases}<br/>1, &amp; t &gt; 0 \\\\\\\\<br/>0, &amp; t \\le 0<br/>\\end{cases}<br/></latex>"
        '<callout emoji="💡"><latex>\\alpha + \\beta<br/>= \\gamma<br/></latex></callout>'
        "<p><latex><br/></latex></p>"
    )
    _, raw_md = convert_feishu_xml_to_markdown(
        xml,
        doc_token="doxMath1",
        source_url="https://feishu.cn/docx/doxMath1",
        img_map={},
    )
    final_md = render_markdown_with_frontmatter(raw_md)

    expected_top_block = (
        "$$\n"
        "\\begin{array}{rcl}\n"
        "a &=& b \\\\\\\\\n"
        "c &=& d\n"
        "\\end{array}\n"
        "$$"
    )
    assert expected_top_block in final_md

    expected_list_block = (
        "- 说明：\n"
        "  $$\n"
        "  \\begin{array}{rcl}\n"
        "  x &=& 1\n"
        "  \\end{array}\n"
        "  $$"
    )
    assert expected_list_block in final_md

    assert "前缀 $x_1 + x_2$ 后缀" in final_md

    expected_cases = (
        "$$\n"
        "\\begin{cases}\n"
        "1, & t > 0 \\\\\\\\\n"
        "0, & t \\le 0\n"
        "\\end{cases}\n"
        "$$"
    )
    assert expected_cases in final_md

    assert "> [!NOTE] 💡\n> $$\n> \\alpha + \\beta\n> = \\gamma\n> $$" in final_md
    assert "$$\n\n$$" not in final_md
    assert "$$\n$$" not in final_md
