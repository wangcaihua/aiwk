---
name: aiwiki-export-video
description: >
  Turn AIWiki knowledge pages or cross-Vault topics into an editable Remotion-ready
  Markdown video storyboard (docs/exports/video/<slug>.md) with generative HTML/SVG
  keyframes, localized visual assets, and beat-synced narration, then deterministically
  validate, compile, preview, and render MP4 via aiwiki video lint/compile/preview/render.
  Use whenever the user asks to create a tech explainer video, storyboard, or Remotion
  video from AIWiki pages or topics.
---

# AIWiki Export to Remotion Video (`aiwiki-export-video`)

Portable, runtime-agnostic skill for turning AIWiki knowledge pages into an editable **Remotion-ready Markdown storyboard** (`docs/exports/video/<slug>.md`) with generative HTML/SVG keyframes, embedded Vault images, and beat-synced narration — followed by deterministic compilation, Studio preview, and 1080p MP4 rendering via `aiwiki video`.

Works in any Agent runtime (Antigravity, Claude Code, Codex, Cursor, OpenCode).

## Bundled References

- Storyboard & keyframe contract: `references/video-script-spec.md` (symlink to `specs/video-script-spec.md`)
- Vault Markdown conventions: `references/markdown-spec.md` (symlink to `specs/markdown-spec.md`)

Always consult `references/video-script-spec.md` for exact frontmatter fields, scene layouts, `window.setBeat` requirements, and beat cue syntax.

## Prerequisites

- AIWiki CLI (`aiwiki`) or MCP (`wiki_*`) pointing at the target Vault.
- For Remotion preview/render (`aiwiki video preview` / `aiwiki video render`): Node.js with `video-renderer/` dependencies installed.

---

## Mode A: Single-Page Tech Explainer Video

### Step 1: Read Source Page & Inspect Visual Assets

```bash
aiwiki read <rel-path> --json
aiwiki links <rel-path> --hops 1 --direction both --json
```

Identify:
- Core thesis, key equations (`$$`), code snippets, Mermaid diagrams, and existing local images under `docs/attachments/`.
- Related 1-hop `wiki/` concepts worth referencing briefly for viewer context.

---

## Mode B: Topic-Synthesized Explainer Video

### Step 1: Gather Cross-Vault Context

```bash
aiwiki search "<topic>" --scope all -k 10 --json
aiwiki links <primary-wiki-page> --hops 1 --direction both --json
```

Read targeted `## H2` sections to stay focused:

```bash
aiwiki read <rel-path> --section "<H2-title>" --json
```

Record every consulted page in frontmatter `source_pages`.

---

## Stage 1: Author the Storyboard Markdown (`docs/exports/video/<slug>.md`)

### Step 2: Design a 2–8 Minute 16:9 Narrative Arc

Target **8–14 scenes** (~15–35 seconds per scene) following `references/video-script-spec.md`:
1. **Hook & Title (`title`)**: Open with a concrete pain point or surprising metric — avoid generic "Hello everyone, today we talk about X".
2. **Problem Framing (`bullets` / `media` / `math`)**: Show why existing approaches hit a wall.
3. **Core Mechanism (`keyframe` / `diagram` / `code`)**: Use **generative HTML/SVG keyframes** for high-value architectural flows, memory layouts, or step-by-step algorithms; reuse existing paper/Feishu figures via `media` where already crisp.
4. **Evidence & Trade-offs (`media` / `summary`)**: Compare benchmarks, complexity, or design trade-offs.
5. **Takeaways (`summary`)**: Close with 3 memorable conclusions.

### Step 3: Choose the Right Visual Carrier Per Scene

- **`keyframe` (Preferred for core explanations)**: Create a self-contained HTML/SVG file at `docs/attachments/video-<slug>/<scene_id>-<name>.html`:
  - Design cleanly for 16:9 (`1920x1080` or scalable `viewBox`).
  - Implement deterministic `window.setBeat(beatIndex, beatProgress)` matching the scene's beats (`0..N-1`).
  - Never use external CDNs, `setInterval`, `requestAnimationFrame`, or non-deterministic CSS animations.
  - Link via `keyframe_src: ../../attachments/video-<slug>/<scene_id>-<name>.html`.
- **`media` (Existing Vault figures or AI concept art)**:
  - Reuse existing local figures (`../../attachments/<bucket>/fig.png`) whenever available.
  - If a scene needs a conceptual illustration and no figure exists, declare `image_prompt` in `<!-- scene: ... -->` (compilation generates via `IMG_MODEL` and writes the relative image path back into the Markdown).
- **`code` / `math` / `diagram` / `bullets` / `summary`**:
  - Keep on-screen text scannable: max 4 bullets per scene, max 14 lines per code block, and use beat cues (`lines:4-9`, `focus:#id`) to direct viewer attention.

### Step 4: Write Spoken Beat-Level Narration

- Convert dense wiki prose into **natural spoken Chinese/English** (short sentences, active voice, clear transitions).
- Split each scene's narration into `### Beats & 旁白` bullets (`- **[beat:0 | ...]** ...`), 1–2 sentences per beat so visual state changes stay tightly synchronized with speech.
- Never paste raw Markdown links, URLs, or unpronounceable symbols into spoken narration.

---

## Stage 2: Validate, Compile, Preview & Render

### Step 5: Lint the Storyboard

```bash
aiwiki video lint docs/exports/video/<slug>.md --json
```

Fix any schema, broken asset, beat-index, or `window.setBeat` contract errors before compiling.

### Step 6: Compile Storyboard, TTS & Keyframe Previews

```bash
aiwiki video compile docs/exports/video/<slug>.md --json
```

This deterministically:
1. Captures static PNG snapshots of any `keyframe_src` HTML files and embeds them in the Markdown for Obsidian preview.
2. Generates any pending `image_prompt` illustrations via `envcfg.IMG_MODEL` into `docs/attachments/video-<slug>/` and writes back relative Markdown image links.
3. Synthesizes per-beat TTS audio (`envcfg.TTS_MODEL`, or `--tts edge` / `--no-tts`) with hash caching in `.aiwiki/video_cache/<slug>/`.
4. Emits `.aiwiki/video_cache/<slug>/storyboard.json` with exact `startFrame`, `durationInFrames`, and beat-synced subtitles.

### Step 7: Human Review in Obsidian & Remotion Studio

- Open `docs/exports/video/<slug>.md` in **Obsidian** to inspect generated images, keyframe snapshots, formulas, and refine narration wording.
- Launch interactive timeline preview in **Remotion Studio**:
  ```bash
  aiwiki video preview docs/exports/video/<slug>.md
  ```
- Re-running `aiwiki video compile` / `aiwiki video preview` after editing a single beat only regenerates that beat's TTS audio.

### Step 8: Render Final MP4

```bash
aiwiki video render docs/exports/video/<slug>.md -o docs/exports/video/<slug>.mp4
```
