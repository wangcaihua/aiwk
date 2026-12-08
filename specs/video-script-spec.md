# AIWiki Video Script & Remotion Storyboard Specification

> Deterministic format contract for AIWiki's two-stage video export pipeline (**Stage 1**: Agent-authored Markdown storyboard editable in Obsidian → **Stage 2**: deterministic compilation to `storyboard.json` and Remotion rendering).
> Compliance is verified by `aiwiki export video lint <script.md>`.

---

## 1. Storage Location & Vault Isolation

- **Storyboard Markdown**: `docs/exports/video/<slug>.md`
- **Generated / Scene-Local Visual Assets**: `docs/attachments/video-<slug>/`
  - Generative HTML/SVG keyframes: `s03-<name>.html`
  - Auto-captured static PNG previews (for Obsidian): `s03-<name>.png`
  - `image_prompt` generated illustrations: `s04-<name>.png`
- **Build & TTS Cache (derived, gitignored)**: `.aiwiki/video_cache/<slug>/`
  - Per-beat audio cache keyed by `sha256(provider + voice + speed + text)`
  - Compiled `storyboard.json` and staged Remotion `public/` bundle
- **Vault Isolation Rule**: `docs/exports/` MUST be ignored by `aiwiki-daemon` (Watchdog, SQLite indexing, Qdrant RAG, and slow-track `wiki/` fusion) so exported video scripts never pollute knowledge retrieval or create feedback loops.

---

## 2. Frontmatter Schema

Every video script Markdown file MUST begin with a YAML frontmatter block:

```yaml
---
title: FlashAttention 核心原理精讲
zone: export                  # Required: must be "export"
kind: video-script            # Required: must be "video-script"
source_pages:                 # Required: list of source docs/ relative paths
  - wiki/topics/flash-attention.md
  - sources/paper-flash-attention.md
aspect_ratio: 16:9            # Default: 16:9 (1920x1080)
fps: 30                       # Default: 30 (allowed: 24, 30, 60)
theme: dark-tech              # Default: dark-tech | light-clean | academic
tts:
  provider: ark               # ark (envcfg.TTS_MODEL) | edge (edge-tts) | none
  voice: zh-CN-YunxiNeural    # Provider-specific voice identifier
  speed: 1.05                 # Default: 1.0 (range 0.75 - 1.5)
bgm: none                     # none | subtle-tech | ambient | relative audio path
updated_at: 2026-12-07        # Required: YYYY-MM-DD
---
```

---

## 3. Scene Block Grammar

Each scene is represented by a top-level `##` heading using a pipe-delimited header:

```markdown
## <SCENE_ID> | <LAYOUT> | <Scene Title>
```

- **`SCENE_ID`**: Unique identifier in the script, e.g. `S01`, `S02`, `S03` (regex `^S\d{2,3}$`).
- **`LAYOUT`**: One of the 9 supported layouts listed in Section 4.
- **`Scene Title`**: Display heading for the scene (rendered in header/title area depending on layout).

### Optional Scene Metadata Comment
Immediately following the `##` heading, a scene MAY include an HTML comment containing YAML (or single-line JSON) parameters:

```markdown
<!-- scene:
subtitle: 从 GPU 显存带宽瓶颈讲起
transition: fade
pause_ms: 400
-->
```

Common optional keys across all layouts:
- `transition`: `none` | `fade` (default) | `slide` | `wipe`
- `pause_ms`: Trailing silence/hold after the final beat in milliseconds (default `350`).
- `duration_sec`: Optional explicit duration override (used when a scene has no narration or `--no-tts`).

---

## 4. Supported Scene Layouts (16:9)

| Layout | Purpose | Expected Markdown Visual Payload | Key Scene Metadata Options |
|---|---|---|---|
| `title` | Opening title card | Optional cover image or subtitle | `subtitle`, `author`, `badge` |
| `section` | Chapter divider / transition | Optional brief teaser text | `chapter_num`, `subtitle` |
| `bullets` | Progressive key-point cards | Bullet list (`- ...`), optionally mapped 1-to-1 with beats | `columns` (`1` \| `2`), `icon_style` |
| `code` | Syntax-highlighted code walkthrough | Fenced code block (` ```python `) | `filename`, `highlight_lines` (per-beat line ranges) |
| `math` | KaTeX formula derivation / highlight | One or more display `$$ ... $$` blocks | `highlight_step`, `caption` |
| `media` | Local attachment / multi-image / AI illustration | Standard `![alt](../../attachments/...)` or 2-col image table | `zoom` (`none` \| `in` \| `center` \| `pan`), `image_prompt` |
| `diagram` | Mermaid architecture / flowchart | Fenced ` ```mermaid ` block | `direction`, `scale` |
| `summary` | Takeaway / comparison / evolution card | Markdown table or structured bullet groups | `variant` (`comparison` \| `takeaways`) |
| `keyframe` | **Generative HTML/SVG interactive keyframe** | `keyframe_src` pointing to self-contained `.html` + embedded static `.png` preview | `keyframe_src`, `fallback_image`, `bg_transparent` |

---

## 5. Generative HTML/SVG Keyframe Contract (`layout: keyframe`)

To combine maximum visual clarity (publication-grade diagrams, custom data charts, memory-layout animations) with deterministic frame-by-frame Remotion rendering, a `keyframe` scene links to a self-contained HTML/SVG file under `docs/attachments/video-<slug>/`.

### Authoring Rules
1. **Canvas**: Design for `16:9` (`1920x1080` logical space or responsive `viewBox="0 0 1920 1080"` / `0 0 960 540`) with readable typography (minimum equivalent `24px` at 1080p).
2. **Self-Contained**: Inline CSS, SVG, and JS only. Do NOT depend on external CDN scripts or remote images at render time.
3. **Deterministic Frame Hook (REQUIRED)**: The HTML file MUST expose a global synchronous function:
   ```js
   window.setBeat = function (beatIndex, beatProgress) {
     // beatIndex: integer 0 .. N-1 corresponding to the scene's beats
     // beatProgress: float 0.0 .. 1.0 progress within the current beat
     // Deterministically update DOM/SVG attributes (opacity, transform, stroke-dashoffset, etc.)
   };
   ```
   - Avoid wall-clock `requestAnimationFrame`, `setInterval`, or CSS `@keyframes` infinite loops so Remotion captures identical frames deterministically.
4. **Obsidian Static Preview Write-Back**:
   - During `aiwiki export video compile`, if `keyframe_src` exists and its static preview PNG (`fallback_image`) is missing or older than the `.html` file, the compiler captures a 16:9 PNG snapshot (default at the final beat or `preview_beat`) into `docs/attachments/video-<slug>/` and ensures `![关键帧预览](../../attachments/video-<slug>/<file>.png)` is embedded in the scene block for Obsidian viewing.

---

## 6. Beats, Narration & Timing Contract

### Beat-Level Narration (Recommended)
Each scene defines an ordered `### Beats & 旁白` (or `### Beats`) list. Every item pairs a beat index (and optional visual cue) with spoken narration:

```markdown
### Beats & 旁白
- **[beat:0 | focus:#node-hbm]** 标准 Attention 的瓶颈在于 HBM 带宽：N×N 中间矩阵反复读写显存。
- **[beat:1 | focus:#flow-load]** FlashAttention 把 Q、K、V 切成小块，按块从 HBM 搬运到高速片上 SRAM。
- **[beat:2 | focus:#node-sram | lines:12-18]** 在 SRAM 内融合完成矩阵乘与 Online Softmax，全程不把 S/P 写回 HBM。
```

### Single-Block Narration Shorthand
For simple scenes (e.g. `title`, `section`), a single blockquote is also valid and compiles as `beat:0`:

```markdown
> 旁白：很多人以为 Transformer 推理慢是因为算力不够，其实真正的瓶颈往往卡在显存带宽上。
```

### Audio & Frame Calculation Rules
- **TTS Mode (`tts.provider: ark | edge`)**:
  - Each beat's narration text is hashed (`sha256(provider, voice, speed, text)`) and cached under `.aiwiki/video_cache/<slug>/audio/<hash>.mp3`.
  - Editing one beat invalidates ONLY that beat's audio cache.
  - Beat frame length = `ceil((audio_duration_sec + beat_gap_sec) * fps)`.
  - Scene `durationInFrames` = `sum(beat.durationInFrames) + ceil(pause_ms / 1000 * fps)`.
- **No-TTS Fallback (`tts.provider: none` or `--no-tts`)**:
  - Duration is estimated deterministically from character/word count (default Chinese: `4.5 chars/sec`, English: `2.6 words/sec`, minimum `2.0s` per beat), scaled by `tts.speed`.
- **Subtitles**: Each beat emits timed subtitle segments (`startFrame`, `endFrame`, `text`) synced to the beat's audio range.

---

## 7. Image Assets & `image_prompt` Write-Back

1. **Existing Vault Images**: Reference directly with relative Markdown paths (e.g. `../../attachments/paper-xxx/fig1.png`). Never use absolute filesystem paths or remote URLs.
2. **AI Concept Illustrations (`image_prompt`)**:
   - A `media` scene may declare `image_prompt` in its `<!-- scene: ... -->` metadata when no suitable attachment exists yet.
   - During `aiwiki export video compile`, if no local image is embedded in the scene yet (or `--regen-images` is passed), the compiler calls `envcfg.IMG_MODEL`, saves the generated image to `docs/attachments/video-<slug>/<scene_id>-gen.png`, and **writes back** `![alt](../../attachments/video-<slug>/<scene_id>-gen.png)` into the storyboard Markdown so the user can review or replace it in Obsidian.
   - Once an image path is present in the scene, subsequent `compile` runs reuse it without re-invoking `IMG_MODEL`.

---

## 8. Compiled `storyboard.json` Schema (Stage 1 → Stage 2 Interface)

`aiwiki export video compile` deterministically outputs `.aiwiki/video_cache/<slug>/storyboard.json` consumed by `video-renderer/`:

```json
{
  "schema_version": "1.0",
  "slug": "flash-attention",
  "title": "FlashAttention 核心原理精讲",
  "fps": 30,
  "width": 1920,
  "height": 1080,
  "theme": "dark-tech",
  "bgm": null,
  "totalDurationInFrames": 3600,
  "scenes": [
    {
      "id": "S03",
      "layout": "keyframe",
      "title": "SRAM 分块融合计算",
      "transition": "fade",
      "startFrame": 540,
      "durationInFrames": 510,
      "pauseFrames": 12,
      "meta": {
        "keyframe_src": "assets/s03-tiling.html",
        "fallback_image": "assets/s03-tiling.png"
      },
      "payload": {
        "markdown": "",
        "images": ["assets/s03-tiling.png"],
        "code": null,
        "math": [],
        "mermaid": null,
        "bullets": []
      },
      "beats": [
        {
          "index": 0,
          "startFrame": 0,
          "durationInFrames": 120,
          "text": "标准 Attention 的瓶颈在于 HBM 带宽：N×N 中间矩阵反复读写显存。",
          "audio": "audio/a1b2c3d4.mp3",
          "cues": { "focus": "#node-hbm" }
        }
      ]
    }
  ]
}
```

---

## 9. Deterministic Validation Checklist (`aiwiki export video lint`)

1. Required frontmatter (`title`, `zone: export`, `kind: video-script`, `source_pages`, `updated_at`) and valid enum values (`aspect_ratio`, `fps`, `theme`, `tts.provider`).
2. Unique sequential `SCENE_ID` (`S01`, `S02`, ...) and valid `LAYOUT` names.
3. Valid YAML/JSON inside `<!-- scene: ... -->` comments.
4. Every referenced local image and `keyframe_src` exists on disk under `docs/attachments/` (unless `image_prompt` is present for pending generation).
5. Every `keyframe_src` HTML file defines `window.setBeat` and contains no external CDN URLs.
6. Every scene has at least one beat or explicit `duration_sec`, and beat indices are contiguous starting at `0`.
7. All `source_pages` exist in the Vault (warning if moved/missing).
