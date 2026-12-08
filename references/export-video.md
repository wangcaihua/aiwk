# Reference: Export to Remotion Video (`export-video`)

> Portable, runtime-agnostic procedure for turning AIWiki knowledge pages into an editable **Remotion-ready Markdown storyboard** (`docs/exports/video/<slug>.md`) with generative HTML/SVG keyframes, embedded images, and beat-synced narration — followed by deterministic compilation and video rendering.

## Prerequisites
- AIWiki CLI (`aiwiki`) or MCP (`wiki_*`) pointing at the target Vault.
- Full storyboard & keyframe contract: [specs/video-script-spec.md](../specs/video-script-spec.md).
- Vault Markdown conventions: [specs/markdown-spec.md](../specs/markdown-spec.md).

---

## Mode A: Single-Page Tech Explainer Video

### 1. Read Source Page & Inspect Visual Assets
```bash
aiwiki read <rel-path> --json
aiwiki links <rel-path> --hops 1 --direction both --json
```
Identify:
- Core thesis, key equations (`$$`), code snippets, Mermaid diagrams, and existing local images under `docs/attachments/`.
- Related 1-hop `wiki/` concepts worth referencing briefly for context.

---

## Mode B: Topic-Synthesized Explainer Video

### 1. Gather Cross-Vault Context
```bash
aiwiki search "<topic>" --scope all -k 10 --json
aiwiki links <primary-wiki-page> --hops 1 --direction both --json
```
Read targeted H2 sections to stay focused:
```bash
aiwiki read <rel-path> --section "<H2-title>" --json
```
Record every consulted page in frontmatter `source_pages`.

---

## Stage 1: Author the Storyboard Markdown (`docs/exports/video/<slug>.md`)

### 2. Design a 2–8 Minute 16:9 Narrative Arc
Target **8–14 scenes** (~15–35 seconds per scene):
1. **Hook & Title (`title`)**: Open with a concrete pain point or surprising metric — avoid generic "Hello everyone, today we talk about X".
2. **Problem Framing (`bullets` / `media` / `math`)**: Show why existing approaches hit a wall.
3. **Core Mechanism (`keyframe` / `diagram` / `code`)**: Use **generative HTML/SVG keyframes** for high-value architectural flows, memory layouts, or step-by-step algorithms; reuse existing paper/Feishu figures via `media` where already crisp.
4. **Evidence & Trade-offs (`media` / `summary`)**: Compare benchmarks, complexity, or design trade-offs.
5. **Takeaways (`summary`)**: Close with 3 memorable conclusions.

### 3. Choose the Right Visual Carrier Per Scene
- **`keyframe` (Preferred for core explanations)**: Create a self-contained HTML/SVG file at `docs/attachments/video-<slug>/<scene_id>-<name>.html`:
  - Design cleanly for 16:9 (`1920x1080` or scalable `viewBox`).
  - Implement deterministic `window.setBeat(beatIndex, beatProgress)` matching the scene's beats (0..N-1).
  - Never use external CDNs, `setInterval`, or non-deterministic CSS animations.
  - Link via `keyframe_src: ../../attachments/video-<slug>/<scene_id>-<name>.html`.
- **`media` (Existing Vault figures or AI concept art)**:
  - Reuse existing local figures (`../../attachments/<bucket>/fig.png`) whenever available.
  - If a scene needs a conceptual illustration and no figure exists, add `image_prompt` in `<!-- scene: ... -->` (compilation will generate via `IMG_MODEL` and write the relative image path back into the Markdown).
- **`code` / `math` / `diagram` / `bullets` / `summary`**:
  - Keep on-screen text scannable: max 4 bullets per scene, max 14 lines per code block, and use beat cues (`lines:4-9`, `focus:#id`) to direct viewer attention.

### 4. Write Spoken Beat-Level Narration
- Convert dense wiki prose into **natural spoken Chinese/English** (short sentences, active voice, clear transitions).
- Split each scene's narration into `### Beats & 旁白` bullets (`- **[beat:0 | ...]** ...`), 1–2 sentences per beat so visual state changes stay tightly synchronized with speech.
- Never paste raw Markdown links, URLs, or unpronounceable symbols into spoken narration.

---

## Stage 2: Validate, Compile, Preview & Render

### 5. Lint the Storyboard
```bash
aiwiki export video lint docs/exports/video/<slug>.md --json
```
Fix any schema, broken asset, beat-index, or `window.setBeat` contract errors before compiling.

### 6. Compile Storyboard, TTS & Keyframe Previews
```bash
aiwiki export video compile docs/exports/video/<slug>.md --json
```
This deterministically:
1. Captures static PNG snapshots of any `keyframe_src` HTML files and embeds them in the Markdown for Obsidian preview.
2. Generates any pending `image_prompt` illustrations via `envcfg.IMG_MODEL` into `docs/attachments/video-<slug>/` and writes back relative Markdown image links.
3. Synthesizes per-beat TTS audio (`envcfg.TTS_MODEL`, or `--tts edge` / `--no-tts`) with hash caching in `.aiwiki/video_cache/<slug>/`.
4. Emits `.aiwiki/video_cache/<slug>/storyboard.json` with exact `startFrame`, `durationInFrames`, and beat-synced subtitles.

### 7. Human Review in Obsidian & Remotion Studio
- Open `docs/exports/video/<slug>.md` in **Obsidian** to inspect generated images, keyframe snapshots, formulas, and refine narration wording.
- Launch interactive timeline preview in **Remotion Studio**:
  ```bash
  aiwiki export video preview docs/exports/video/<slug>.md
  ```
- Re-running `compile` / `preview` after editing a single beat only regenerates that beat's TTS audio.

### 8. Render Final MP4
```bash
aiwiki export video render docs/exports/video/<slug>.md -o docs/exports/video/<slug>.mp4
```
