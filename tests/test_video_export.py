"""TDD unit and integration tests for Stage 1.5 video export (aiwiki.video_export)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydub import AudioSegment

from aiwiki.video_export import (
    BeatSpec,
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_VOICE,
    SceneSpec,
    VideoScript,
    compile_video_script,
    estimate_narration_duration,
    lint_video_script,
    normalize_openai_base_url,
    parse_video_script,
    resolve_tts_endpoint,
)


def _write_png(path: Path, size: tuple[int, int] = (64, 36), color: tuple[int, int, int] = (20, 40, 80)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="PNG")
    return path


def _write_keyframe_html(path: Path, *, with_set_beat: bool = True, external_url: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra_head = f'<script src="{external_url}"></script>' if external_url else ""
    set_beat_js = (
        """
        window.setBeat = function(beatIndex, beatProgress) {
          const el = document.getElementById('status');
          if (el) el.textContent = 'beat:' + beatIndex + ' prog:' + beatProgress.toFixed(2);
        };
        """
        if with_set_beat
        else "// no hook"
    )
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  {extra_head}
  <style>
    body {{ margin: 0; width: 1920px; height: 1080px; background: #0f172a; color: #f8fafc; font-family: sans-serif; }}
  </style>
</head>
<body>
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1920 1080" width="1920" height="1080">
    <rect x="0" y="0" width="1920" height="1080" fill="#0f172a" />
    <text id="status" x="100" y="200" fill="#38bdf8" font-size="64">init</text>
  </svg>
  <script>
    {set_beat_js}
  </script>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
    return path


def _make_valid_vault_and_script(vault: Path, slug: str = "flash-attention") -> Path:
    """Create a complete valid storyboard script and its referenced vault assets."""
    source_page = vault / "docs" / "wiki" / "topics" / "flash-attention.md"
    source_page.parent.mkdir(parents=True, exist_ok=True)
    source_page.write_text("# FlashAttention\n\nContent.\n", encoding="utf-8")

    att_dir = vault / "docs" / "attachments" / f"video-{slug}"
    _write_png(att_dir / "fig1.png")
    _write_png(att_dir / "fig2.png")
    _write_keyframe_html(att_dir / "s03-tiling.html")

    script_path = vault / "docs" / "exports" / "video" / f"{slug}.md"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        f"""---
title: FlashAttention 核心原理精讲
zone: export
kind: video-script
source_pages:
  - wiki/topics/flash-attention.md
aspect_ratio: 16:9
fps: 30
theme: dark-tech
tts:
  provider: ark
  voice: zh-CN-YunxiNeural
  speed: 1.0
bgm: none
updated_at: 2026-12-07
---

## S01 | title | FlashAttention 核心原理精讲
<!-- scene:
subtitle: 从 GPU 显存带宽瓶颈讲起
transition: fade
pause_ms: 400
-->

> 旁白：很多人以为 Transformer 推理慢是因为算力不够，其实真正的瓶颈在显存带宽。

## S02 | code | 分块矩阵乘法伪代码
<!-- scene: {{"filename": "flash.py", "transition": "slide"}} -->

```python
## not a scene header
def flash_attn(Q, K, V):
    # $$ not math $$
    return Q @ K.T
```

### Beats & 旁白
- **[beat:0 | lines:1-2]** 定义分块注意力函数接口。
- **[beat:1 | lines:3-4 | focus:#return]** 在片上 SRAM 内完成矩阵乘法。

## S03 | keyframe | SRAM 分块融合计算
<!-- scene:
keyframe_src: ../../attachments/video-{slug}/s03-tiling.html
pause_ms: 350
-->

### Beats & 旁白
- **[beat:0 | focus:#node-hbm]** 标准 Attention 受限于 HBM 显存带宽。
- **[beat:1 | focus:#node-sram]** 分块后全程在 SRAM 中融合计算。

## S04 | math | Online Softmax 推导

$$
m^{{(new)}} = \\max(m, \\tilde{{m}})
$$

### Beats
- **[beat:0]** 利用局部最大值增量更新 Softmax 归一化因子。

## S05 | media | 对比示意图

| ![图一](../../attachments/video-{slug}/fig1.png) | ![图二](../../attachments/video-{slug}/fig2.png) |
|---|---|

### Beats & 旁白
- **[beat:0]** 对比标准实现与分块实现的显存访问量。

## S06 | diagram | 系统架构图

```mermaid
graph LR
  HBM --> SRAM
```

### Beats & 旁白
- **[beat:0]** 数据从 HBM 流向 SRAM。

## S07 | bullets | 核心要点总结
<!-- scene:
columns: 2
-->

- 减少 HBM 读写次数
- 保持数值完全等价

### Beats & 旁白
- **[beat:0]** 第一点是大幅降低显存带宽开销。
- **[beat:1]** 第二点是保持精确的数学等价性。
""",
        encoding="utf-8",
    )
    return script_path


def _fake_tts_writer(duration_ms: int = 1000):
    """Return a fake tts_provider that writes a real tiny silent MP3 file."""
    calls: list[dict[str, Any]] = []

    def _provider(*, text: str, provider: str, voice: str, speed: float, output_path: Path) -> None:
        calls.append({"text": text, "provider": provider, "voice": voice, "speed": speed, "output_path": output_path})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        seg = AudioSegment.silent(duration=duration_ms)
        seg.export(str(output_path), format="mp3")

    return _provider, calls


# ---------------------------------------------------------------------------
# 1. Parser Tests
# ---------------------------------------------------------------------------


def test_parse_video_script_full(temp_vault: Path) -> None:
    script_path = _make_valid_vault_and_script(temp_vault)
    parsed = parse_video_script(script_path)

    assert isinstance(parsed, VideoScript)
    assert parsed.slug == "flash-attention"
    assert parsed.frontmatter["title"] == "FlashAttention 核心原理精讲"
    assert parsed.frontmatter["zone"] == "export"
    assert parsed.frontmatter["fps"] == 30
    assert parsed.frontmatter_error is None
    assert len(parsed.scenes) == 7

    # S01: title + YAML meta + blockquote shorthand narration
    s1 = parsed.scenes[0]
    assert isinstance(s1, SceneSpec)
    assert s1.id == "S01"
    assert s1.layout == "title"
    assert s1.title == "FlashAttention 核心原理精讲"
    assert s1.meta["subtitle"] == "从 GPU 显存带宽瓶颈讲起"
    assert s1.meta["pause_ms"] == 400
    assert len(s1.beats) == 1
    assert s1.beats[0] == BeatSpec(
        index=0,
        text="很多人以为 Transformer 推理慢是因为算力不够，其实真正的瓶颈在显存带宽。",
        cues={},
    )
    assert "旁白" not in s1.payload.markdown

    # S02: code + JSON meta + fenced ## ignored + beats with cues
    s2 = parsed.scenes[1]
    assert s2.id == "S02"
    assert s2.layout == "code"
    assert s2.meta["filename"] == "flash.py"
    assert s2.meta["transition"] == "slide"
    assert s2.payload.code is not None
    assert s2.payload.code["lang"] == "python"
    assert "def flash_attn" in s2.payload.code["content"]
    assert s2.payload.math == []  # $$ inside code fence must be ignored
    assert len(s2.beats) == 2
    assert s2.beats[0].cues == {"lines": "1-2"}
    assert s2.beats[1].cues == {"lines": "3-4", "focus": "#return"}

    # S04: math
    s4 = parsed.scenes[3]
    assert s4.layout == "math"
    assert len(s4.payload.math) == 1
    assert "m^{(new)}" in s4.payload.math[0]

    # S05: media image table
    s5 = parsed.scenes[4]
    assert s5.layout == "media"
    assert len(s5.payload.images) == 2
    assert s5.payload.images[0].endswith("fig1.png")
    assert s5.payload.images[1].endswith("fig2.png")

    # S06: diagram mermaid (must not populate code)
    s6 = parsed.scenes[5]
    assert s6.layout == "diagram"
    assert s6.payload.mermaid is not None
    assert "HBM --> SRAM" in s6.payload.mermaid
    assert s6.payload.code is None

    # S07: bullets
    s7 = parsed.scenes[6]
    assert s7.layout == "bullets"
    assert s7.payload.bullets == ["减少 HBM 读写次数", "保持数值完全等价"]


# ---------------------------------------------------------------------------
# 2. Linter Tests (Section 9 Checklist)
# ---------------------------------------------------------------------------


def test_lint_valid_script_passes(temp_vault: Path) -> None:
    script_path = _make_valid_vault_and_script(temp_vault)
    result = lint_video_script(script_path, vault_root=temp_vault)

    assert result["ok"] is True
    assert result["errors"] == []
    assert result["warnings"] == []
    assert result["summary"]["scenes"] == 7
    assert result["summary"]["beats"] == 10
    assert result["summary"]["errors"] == 0
    assert result["summary"]["warnings"] == 0


def test_lint_frontmatter_and_enum_errors(temp_vault: Path) -> None:
    script_path = temp_vault / "docs" / "exports" / "video" / "bad-fm.md"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        """---
title: Bad FM
zone: wiki
kind: note
aspect_ratio: 4:3
fps: 25
theme: neon
tts:
  provider: invalid
  speed: 2.5
---

## S01 | title | Hello
> 旁白：测试。
""",
        encoding="utf-8",
    )
    result = lint_video_script(script_path, vault_root=temp_vault)
    assert result["ok"] is False
    joined = "\n".join(result["errors"])
    assert "zone" in joined
    assert "kind" in joined
    assert "source_pages" in joined
    assert "updated_at" in joined
    assert "aspect_ratio" in joined
    assert "fps" in joined
    assert "theme" in joined
    assert "provider" in joined
    assert "speed" in joined


def test_lint_scene_id_sequence_and_layout_errors(temp_vault: Path) -> None:
    script_path = temp_vault / "docs" / "exports" / "video" / "bad-scenes.md"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        """---
title: Bad Scenes
zone: export
kind: video-script
source_pages:
  - wiki/a.md
updated_at: 2026-12-07
---

## S01 | title | First
> 旁白：第一段。

## S03 | bogus_layout | Skipped S02
> 旁白：第二段。

## S03 | title | Duplicate S03
> 旁白：第三段。
""",
        encoding="utf-8",
    )
    result = lint_video_script(script_path, vault_root=temp_vault)
    assert result["ok"] is False
    joined = "\n".join(result["errors"])
    assert "bogus_layout" in joined
    assert "S03" in joined


def test_lint_invalid_scene_meta_comment(temp_vault: Path) -> None:
    script_path = temp_vault / "docs" / "exports" / "video" / "bad-meta.md"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        """---
title: Bad Meta
zone: export
kind: video-script
source_pages:
  - wiki/a.md
updated_at: 2026-12-07
---

## S01 | title | First
<!-- scene: {invalid: [json -->
> 旁白：第一段。
""",
        encoding="utf-8",
    )
    result = lint_video_script(script_path, vault_root=temp_vault)
    assert result["ok"] is False
    assert any("scene" in e.lower() or "meta" in e.lower() for e in result["errors"])


def test_lint_media_missing_image_vs_image_prompt(temp_vault: Path) -> None:
    script_path = temp_vault / "docs" / "exports" / "video" / "media-check.md"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        """---
title: Media Check
zone: export
kind: video-script
source_pages:
  - wiki/a.md
updated_at: 2026-12-07
---

## S01 | media | Pending AI Image
<!-- scene:
image_prompt: A clean diagram of GPU memory hierarchy
-->
> 旁白：待生成的插图。

## S02 | media | Missing Local Image
![missing](../../attachments/video-media-check/does-not-exist.png)
> 旁白：缺失图片。

## S03 | media | Remote Image
![remote](https://example.com/pic.png)
> 旁白：远程图片不允许。
""",
        encoding="utf-8",
    )
    result = lint_video_script(script_path, vault_root=temp_vault)
    assert result["ok"] is False
    joined = "\n".join(result["errors"])
    assert "S01" not in joined  # image_prompt without image is valid
    assert "does-not-exist.png" in joined
    assert "https://example.com/pic.png" in joined


def test_lint_keyframe_requires_setbeat_and_no_cdn(temp_vault: Path) -> None:
    att_dir = temp_vault / "docs" / "attachments" / "video-kf"
    _write_keyframe_html(att_dir / "no-hook.html", with_set_beat=False)
    _write_keyframe_html(att_dir / "with-cdn.html", with_set_beat=True, external_url="https://cdn.jsdelivr.net/npm/d3")

    script_path = temp_vault / "docs" / "exports" / "video" / "kf.md"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        """---
title: Keyframe Check
zone: export
kind: video-script
source_pages:
  - wiki/a.md
updated_at: 2026-12-07
---

## S01 | keyframe | Missing Hook
<!-- scene:
keyframe_src: ../../attachments/video-kf/no-hook.html
-->
> 旁白：缺少 setBeat。

## S02 | keyframe | External CDN
<!-- scene:
keyframe_src: ../../attachments/video-kf/with-cdn.html
-->
> 旁白：含外部 CDN。
""",
        encoding="utf-8",
    )
    result = lint_video_script(script_path, vault_root=temp_vault)
    assert result["ok"] is False
    joined = "\n".join(result["errors"])
    assert "setBeat" in joined
    assert "cdn.jsdelivr.net" in joined or "external" in joined.lower()


def test_lint_beats_contiguity_and_duration_sec_and_source_warning(temp_vault: Path) -> None:
    script_path = temp_vault / "docs" / "exports" / "video" / "beats-check.md"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        """---
title: Beats Check
zone: export
kind: video-script
source_pages:
  - wiki/missing-page.md
updated_at: 2026-12-07
---

## S01 | section | Silent Divider
<!-- scene:
duration_sec: 3.0
-->

## S02 | bullets | Non-contiguous Beats
- A
- B

### Beats & 旁白
- **[beat:0]** First
- **[beat:2]** Skipped 1

## S03 | title | No Beats And No Duration
""",
        encoding="utf-8",
    )
    result = lint_video_script(script_path, vault_root=temp_vault)
    assert result["ok"] is False
    joined_errors = "\n".join(result["errors"])
    assert "S01" not in joined_errors  # explicit duration_sec is valid
    assert "S02" in joined_errors  # beat indices 0, 2 not contiguous
    assert "S03" in joined_errors  # no beats and no duration_sec
    assert any("missing-page.md" in w for w in result["warnings"])


# ---------------------------------------------------------------------------
# 3. Compiler Tests
# ---------------------------------------------------------------------------


def test_estimate_narration_duration_zh_en_and_speed() -> None:
    # Short text clamps to minimum 2.0s at speed 1.0
    assert estimate_narration_duration("你好", speed=1.0) == pytest.approx(2.0)
    # 18 Chinese chars at 4.5 chars/s = 4.0s
    assert estimate_narration_duration("这是一段刚好包含十八个中文字符的句子", speed=1.0) == pytest.approx(4.0, abs=0.05)
    # Speed 2.0 halves duration (but wait: speed 1.25 scales by 1/1.25)
    assert estimate_narration_duration("这是一段刚好包含十八个中文字符的句子", speed=1.25) == pytest.approx(3.2, abs=0.05)
    # 13 English words at 2.6 words/s = 5.0s
    en = "one two three four five six seven eight nine ten eleven twelve thirteen"
    assert estimate_narration_duration(en, speed=1.0) == pytest.approx(5.0, abs=0.05)


def test_compile_no_tts_emits_valid_storyboard_and_bundle(temp_vault: Path) -> None:
    script_path = _make_valid_vault_and_script(temp_vault)

    res = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_override="none",
        skip_snapshots=True,
    )

    assert res["ok"] is True
    assert res["slug"] == "flash-attention"
    assert res["fps"] == 30
    assert res["scenes"] == 7
    assert res["total_frames"] > 0
    assert res["tts_generated"] == 0
    assert res["tts_cache_hits"] == 0

    storyboard_path = Path(res["storyboard_path"])
    bundle_dir = Path(res["bundle_dir"])
    assert storyboard_path.exists()
    assert (bundle_dir / "storyboard.json").exists()

    sb = json.loads(storyboard_path.read_text(encoding="utf-8"))
    assert sb["schema_version"] == "1.0"
    assert sb["slug"] == "flash-attention"
    assert sb["width"] == 1920
    assert sb["height"] == 1080
    assert sb["fps"] == 30
    assert sb["theme"] == "dark-tech"
    assert sb["bgm"] is None
    assert sb["totalDurationInFrames"] == res["total_frames"]
    assert len(sb["scenes"]) == 7

    # Verify sequential startFrame accumulation
    cursor = 0
    for sc in sb["scenes"]:
        assert sc["startFrame"] == cursor
        assert sc["durationInFrames"] > 0
        cursor += sc["durationInFrames"]
        for beat in sc["beats"]:
            assert beat["audio"] is None
    assert cursor == sb["totalDurationInFrames"]

    # Verify assets staged into bundle/assets/
    s3 = sb["scenes"][2]
    assert s3["meta"]["keyframe_src"] == "assets/s03-tiling.html"
    assert (bundle_dir / "assets" / "s03-tiling.html").exists()
    s5 = sb["scenes"][4]
    assert s5["payload"]["images"] == ["assets/fig1.png", "assets/fig2.png"]
    assert (bundle_dir / "assets" / "fig1.png").exists()
    assert (bundle_dir / "assets" / "fig2.png").exists()


def test_compile_tts_hash_cache_and_partial_invalidation(temp_vault: Path) -> None:
    script_path = _make_valid_vault_and_script(temp_vault)
    fake_tts, calls = _fake_tts_writer(duration_ms=1000)

    # First compile: all 10 beats generated
    res1 = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_provider=fake_tts,
        skip_snapshots=True,
    )
    assert res1["tts_generated"] == 10
    assert res1["tts_cache_hits"] == 0
    assert len(calls) == 10

    sb = json.loads(Path(res1["storyboard_path"]).read_text(encoding="utf-8"))
    first_audio = sb["scenes"][0]["beats"][0]["audio"]
    assert first_audio is not None and first_audio.startswith("audio/") and first_audio.endswith(".mp3")
    assert (Path(res1["bundle_dir"]) / first_audio).exists()

    # Second compile unchanged: 100% cache hit
    res2 = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_provider=fake_tts,
        skip_snapshots=True,
    )
    assert res2["tts_generated"] == 0
    assert res2["tts_cache_hits"] == 10
    assert len(calls) == 10

    # Edit ONE beat's text: only 1 beat regenerated, 9 cache hits
    text = script_path.read_text(encoding="utf-8")
    updated = text.replace("数据从 HBM 流向 SRAM。", "数据从高带宽 HBM 分块流向片上 SRAM。")
    script_path.write_text(updated, encoding="utf-8")

    res3 = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_provider=fake_tts,
        skip_snapshots=True,
    )
    assert res3["tts_generated"] == 1
    assert res3["tts_cache_hits"] == 9
    assert len(calls) == 11


def test_compile_image_prompt_writeback_idempotent_and_regen(temp_vault: Path) -> None:
    source_page = temp_vault / "docs" / "wiki" / "demo.md"
    source_page.parent.mkdir(parents=True, exist_ok=True)
    source_page.write_text("# Demo\n", encoding="utf-8")

    script_path = temp_vault / "docs" / "exports" / "video" / "img-demo.md"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        """---
title: Image Gen Demo
zone: export
kind: video-script
source_pages:
  - wiki/demo.md
updated_at: 2026-12-07
---

## S01 | media | 概念插图
<!-- scene:
image_prompt: Minimalist diagram of GPU SRAM and HBM
-->

> 旁白：这里展示概念插图。
""",
        encoding="utf-8",
    )

    gen_calls: list[tuple[str, Path]] = []

    def fake_image_provider(prompt: str, output_path: Path) -> None:
        gen_calls.append((prompt, output_path))
        _write_png(output_path)

    # First compile generates image and writes back to Markdown
    res1 = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_override="none",
        skip_snapshots=True,
        image_provider=fake_image_provider,
    )
    assert len(gen_calls) == 1
    assert len(res1["generated_images"]) == 1
    expected_png = temp_vault / "docs" / "attachments" / "video-img-demo" / "s01-gen.png"
    assert expected_png.exists()

    md_after_1 = script_path.read_text(encoding="utf-8")
    rel_ref = "../../attachments/video-img-demo/s01-gen.png"
    assert md_after_1.count(rel_ref) == 1

    # Second compile reuses existing image without calling provider or duplicating Markdown
    res2 = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_override="none",
        skip_snapshots=True,
        image_provider=fake_image_provider,
    )
    assert len(gen_calls) == 1
    assert res2["generated_images"] == []
    assert script_path.read_text(encoding="utf-8").count(rel_ref) == 1

    # Third compile with regen_images=True regenerates image, still no duplicate Markdown link
    res3 = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_override="none",
        skip_snapshots=True,
        regen_images=True,
        image_provider=fake_image_provider,
    )
    assert len(gen_calls) == 2
    assert len(res3["generated_images"]) == 1
    assert script_path.read_text(encoding="utf-8").count(rel_ref) == 1


def test_compile_keyframe_snapshot_writeback_and_staleness(temp_vault: Path) -> None:
    script_path = _make_valid_vault_and_script(temp_vault, slug="kf-snap")
    snap_calls: list[tuple[Path, Path, int, float]] = []

    def fake_snapshot_provider(html_path: Path, png_path: Path, beat_index: int, beat_progress: float) -> None:
        snap_calls.append((html_path, png_path, beat_index, beat_progress))
        _write_png(png_path, size=(1920, 1080))

    # First compile captures snapshot at last beat (index 1, progress 1.0)
    res1 = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_override="none",
        snapshot_provider=fake_snapshot_provider,
    )
    assert len(snap_calls) == 1
    assert snap_calls[0][2] == 1  # last beat of S03 (2 beats -> index 1)
    assert snap_calls[0][3] == pytest.approx(1.0)
    assert len(res1["generated_snapshots"]) == 1

    rel_png = "../../attachments/video-kf-snap/s03-tiling.png"
    assert script_path.read_text(encoding="utf-8").count(rel_png) == 1
    assert (Path(res1["bundle_dir"]) / "assets" / "s03-tiling.png").exists()

    # Second compile: PNG is fresh -> no recapture
    res2 = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_override="none",
        snapshot_provider=fake_snapshot_provider,
    )
    assert len(snap_calls) == 1
    assert res2["generated_snapshots"] == []
    assert script_path.read_text(encoding="utf-8").count(rel_png) == 1

    # Touch HTML so it is newer than PNG -> triggers recapture, no duplicate Markdown
    html_path = temp_vault / "docs" / "attachments" / "video-kf-snap" / "s03-tiling.html"
    future = time.time() + 10
    os.utime(html_path, (future, future))

    res3 = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_override="none",
        snapshot_provider=fake_snapshot_provider,
    )
    assert len(snap_calls) == 2
    assert len(res3["generated_snapshots"]) == 1
    assert script_path.read_text(encoding="utf-8").count(rel_png) == 1


def test_compile_invalid_script_raises_value_error(temp_vault: Path) -> None:
    script_path = temp_vault / "docs" / "exports" / "video" / "broken.md"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text("# Not a video script\n", encoding="utf-8")

    with pytest.raises(ValueError):
        compile_video_script(script_path, vault_root=temp_vault, tts_override="none")


def test_compile_real_playwright_snapshot(temp_vault: Path) -> None:
    """Verify the default Playwright snapshot provider captures a real 1920x1080 PNG."""
    source_page = temp_vault / "docs" / "wiki" / "pw.md"
    source_page.parent.mkdir(parents=True, exist_ok=True)
    source_page.write_text("# PW\n", encoding="utf-8")

    att_dir = temp_vault / "docs" / "attachments" / "video-pw-test"
    _write_keyframe_html(att_dir / "s01-demo.html")

    script_path = temp_vault / "docs" / "exports" / "video" / "pw-test.md"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        """---
title: Playwright Snapshot Test
zone: export
kind: video-script
source_pages:
  - wiki/pw.md
updated_at: 2026-12-07
---

## S01 | keyframe | Real Snapshot
<!-- scene:
keyframe_src: ../../attachments/video-pw-test/s01-demo.html
-->

### Beats & 旁白
- **[beat:0]** 第一拍。
- **[beat:1]** 第二拍。
""",
        encoding="utf-8",
    )

    res = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_override="none",
    )
    assert len(res["generated_snapshots"]) == 1
    png_path = Path(res["generated_snapshots"][0])
    assert png_path.exists()
    with Image.open(png_path) as im:
        assert im.size == (1920, 1080)


# ---------------------------------------------------------------------------
# 4. Local OpenAI-Compatible TTS Config & URL Normalization Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://localhost:8000", "http://localhost:8000/v1"),
        ("http://localhost:8000/", "http://localhost:8000/v1"),
        ("http://localhost:8000/v1", "http://localhost:8000/v1"),
        ("http://localhost:8000/v1/", "http://localhost:8000/v1"),
        ("http://localhost:8000/v1/v1", "http://localhost:8000/v1"),
        ("https://ark.cn-beijing.volces.com/api/v3", "https://ark.cn-beijing.volces.com/api/v3"),
        ("https://ark.cn-beijing.volces.com/api/v3/", "https://ark.cn-beijing.volces.com/api/v3"),
        ("", ""),
    ],
)
def test_normalize_openai_base_url(raw: str, expected: str) -> None:
    assert normalize_openai_base_url(raw) == expected


def test_resolve_tts_endpoint_local_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    import envcfg

    monkeypatch.setattr(envcfg, "base_url", None, raising=False)
    monkeypatch.setattr(envcfg, "api_key", None, raising=False)
    monkeypatch.setattr(envcfg, "tts_model", None, raising=False)
    monkeypatch.setenv("TTS_BASE_URL", "http://localhost:8000")
    monkeypatch.delenv("TTS_API_KEY", raising=False)
    monkeypatch.delenv("TTS_MODEL", raising=False)

    ep = resolve_tts_endpoint()
    assert ep["base_url"] == "http://localhost:8000/v1"
    assert ep["api_key"] == "sk-local"
    assert ep["model"] == DEFAULT_TTS_MODEL == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


@pytest.mark.parametrize("provider", ["ark", "openai", "local", "edge", "none"])
def test_lint_and_compile_accept_all_tts_providers_and_default_voice(
    temp_vault: Path, provider: str
) -> None:
    source_page = temp_vault / "docs" / "wiki" / "tts.md"
    source_page.parent.mkdir(parents=True, exist_ok=True)
    source_page.write_text("# TTS\n", encoding="utf-8")

    script_path = temp_vault / "docs" / "exports" / "video" / f"tts-{provider}.md"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        f"""---
title: TTS Provider {provider}
zone: export
kind: video-script
source_pages:
  - wiki/tts.md
tts:
  provider: {provider}
updated_at: 2026-12-07
---

## S01 | title | Hello
> 旁白：测试语音合成。
""",
        encoding="utf-8",
    )

    lint_res = lint_video_script(script_path, vault_root=temp_vault)
    assert lint_res["ok"] is True

    fake_tts, calls = _fake_tts_writer(duration_ms=500)
    compile_res = compile_video_script(
        script_path,
        vault_root=temp_vault,
        tts_provider=fake_tts,
        skip_snapshots=True,
    )
    assert compile_res["ok"] is True
    if provider == "none":
        assert calls == []
    else:
        assert len(calls) == 1
        assert calls[0]["provider"] == provider
        assert calls[0]["voice"] == DEFAULT_TTS_VOICE == "Vivian"

