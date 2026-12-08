"""AIWiki Stage 1.5 Video Export: Storyboard parser, deterministic linter, and compiler.

Implements the contract defined in ``skills/aiwiki-export-video/references/video-script-spec.md``:
- ``parse_video_script``: Parse Markdown storyboard into structured dataclasses.
- ``lint_video_script``: Enforce all 7 deterministic checks in Section 9.
- ``compile_video_script``: Generate TTS (hash-cached), AI images, Playwright keyframe
  snapshots (with idempotent Markdown write-back), and emit ``storyboard.json`` + staged
  Remotion bundle under ``.aiwiki/video_cache/<slug>/``.
"""

from __future__ import annotations

import asyncio
import base64
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

# ---------------------------------------------------------------------------
# Spec Constants
# ---------------------------------------------------------------------------

VALID_LAYOUTS: tuple[str, ...] = (
    "title",
    "section",
    "bullets",
    "code",
    "math",
    "media",
    "diagram",
    "summary",
    "keyframe",
)
VALID_ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
}
VALID_FPS: set[int] = {24, 30, 60}
VALID_THEMES: set[str] = {"dark-tech", "light-clean", "academic"}
OPENAI_COMPAT_TTS_PROVIDERS: set[str] = {"ark", "openai", "local"}
VALID_TTS_PROVIDERS: set[str] = {"ark", "openai", "local", "edge", "none"}
VALID_TRANSITIONS: set[str] = {"none", "fade", "slide", "wipe"}

DEFAULT_TTS_MODEL: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_TTS_VOICE: str = "Vivian"
DEFAULT_PAUSE_MS: int = 350
DEFAULT_BEAT_GAP_SEC: float = 0.25
TTS_SPEED_MIN: float = 0.75
TTS_SPEED_MAX: float = 1.5

SCENE_ID_RE = re.compile(r"^S\d{2,3}$")
DATE_STR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
SCENE_META_RE = re.compile(r"^\s*<!--\s*scene\s*:(.*?)-->", re.DOTALL)
BEATS_HEADING_RE = re.compile(r"^###\s+Beats(?:\s*&\s*旁白)?\s*$", re.IGNORECASE)
BEAT_ITEM_RE = re.compile(
    r"^\s*[-*]\s+(?:\*\*)?\[beat:(\d+)(?:\s*\|\s*([^\]]+))?\](?:\*\*)?\s*(.+)$"
)
NARRATION_QUOTE_RE = re.compile(r"^>\s*旁白[：:]\s*(.*)$")
IMAGE_MD_RE = re.compile(r'!\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)')
BULLET_RE = re.compile(r"^\s*[-*]\s+(.+)$")
URL_RE = re.compile(r"https?://[^\s'\"<>()]+", re.IGNORECASE)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
EN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BeatSpec:
    index: int
    text: str
    cues: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScenePayload:
    markdown: str = ""
    images: list[str] = field(default_factory=list)
    code: dict[str, Any] | None = None
    math: list[str] = field(default_factory=list)
    mermaid: str | None = None
    bullets: list[str] = field(default_factory=list)


@dataclass
class SceneSpec:
    id: str
    layout: str
    title: str
    meta: dict[str, Any] = field(default_factory=dict)
    meta_error: str | None = None
    payload: ScenePayload = field(default_factory=ScenePayload)
    beats: list[BeatSpec] = field(default_factory=list)
    raw_body: str = ""
    line_no: int = 1


@dataclass
class VideoScript:
    frontmatter: dict[str, Any]
    scenes: list[SceneSpec]
    raw_text: str
    slug: str
    frontmatter_error: str | None = None
    script_path: Path | None = None


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _resolve_vault_root(script_path: Path, vault_root: Path | None) -> Path:
    if vault_root is not None:
        return Path(vault_root).resolve()
    resolved = Path(script_path).resolve()
    for parent in resolved.parents:
        if parent.name == "docs":
            return parent.parent
        if (parent / "docs").is_dir():
            return parent
    return resolved.parent


def _split_frontmatter(raw_text: str) -> tuple[dict[str, Any], str, str | None, int]:
    """Return (frontmatter_dict, body_text, error_or_none, body_start_line_1based)."""
    lines = raw_text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, raw_text, "Missing YAML frontmatter block starting with '---'.", 1

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return {}, raw_text, "Unterminated YAML frontmatter block (missing closing '---').", 1

    fm_text = "".join(lines[1:end_idx])
    body = "".join(lines[end_idx + 1 :])
    try:
        parsed = yaml.safe_load(fm_text)
    except yaml.YAMLError as exc:
        return {}, body, f"Invalid YAML frontmatter: {exc}", end_idx + 2

    if parsed is None:
        return {}, body, "YAML frontmatter is empty.", end_idx + 2
    if not isinstance(parsed, dict):
        return {}, body, "YAML frontmatter must be a mapping.", end_idx + 2

    # PyYAML (YAML 1.1) decodes unquoted `16:9` as sexagesimal int 969 (16*60+9).
    # Restore the raw ratio string when present.
    if isinstance(parsed.get("aspect_ratio"), int):
        ratio_match = re.search(
            r"^\s*aspect_ratio\s*:\s*([0-9]+:[0-9]+)\s*(?:#.*)?$",
            fm_text,
            re.MULTILINE,
        )
        if ratio_match:
            parsed["aspect_ratio"] = ratio_match.group(1)

    return parsed, body, None, end_idx + 2


def _parse_cues(raw_cues: str | None) -> dict[str, Any]:
    if not raw_cues:
        return {}
    cues: dict[str, Any] = {}
    for part in raw_cues.split("|"):
        token = part.strip()
        if not token:
            continue
        if ":" in token:
            key, val = token.split(":", 1)
            cues[key.strip()] = val.strip()
        else:
            cues[token] = True
    return cues


def _parse_scene_body(raw_body: str) -> tuple[dict[str, Any], str | None, ScenePayload, list[BeatSpec]]:
    meta: dict[str, Any] = {}
    meta_error: str | None = None
    body_remaining = raw_body

    # 1. Optional <!-- scene: ... --> metadata comment at the start of the scene body
    meta_match = SCENE_META_RE.match(body_remaining)
    if meta_match:
        inner = meta_match.group(1).strip()
        if inner:
            try:
                parsed_meta = yaml.safe_load(inner)
                if parsed_meta is None:
                    meta = {}
                elif isinstance(parsed_meta, dict):
                    meta = parsed_meta
                else:
                    meta_error = "Scene metadata comment must parse to a YAML/JSON mapping."
            except yaml.YAMLError as exc:
                meta_error = f"Invalid YAML/JSON in scene metadata comment: {exc}"
        body_remaining = body_remaining[meta_match.end() :]

    # 2. Split visual section vs ### Beats section (respecting fenced code blocks)
    lines = body_remaining.splitlines()
    visual_lines: list[str] = []
    beats_lines: list[str] = []

    in_fence = False
    fence_char = ""
    fence_len = 0
    in_beats = False

    for line in lines:
        fm = FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and fm.group(2).strip() == "":
                in_fence = False
                fence_char = ""
                fence_len = 0

        if not in_fence:
            if BEATS_HEADING_RE.match(line):
                in_beats = True
                continue
            if in_beats and line.startswith("### "):
                in_beats = False

        if in_beats:
            beats_lines.append(line)
        else:
            visual_lines.append(line)

    # 3. Parse beats from ### Beats section
    beats: list[BeatSpec] = []
    for line in beats_lines:
        bm = BEAT_ITEM_RE.match(line)
        if bm:
            idx = int(bm.group(1))
            cues = _parse_cues(bm.group(2))
            text = bm.group(3).strip()
            beats.append(BeatSpec(index=idx, text=text, cues=cues))

    # 4. Fallback: parse > 旁白： shorthand blockquote from visual_lines
    cleaned_visual_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    i = 0
    while i < len(visual_lines):
        line = visual_lines[i]
        fm = FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and fm.group(2).strip() == "":
                in_fence = False
                fence_char = ""
                fence_len = 0
            cleaned_visual_lines.append(line)
            i += 1
            continue

        if not in_fence:
            qm = NARRATION_QUOTE_RE.match(line)
            if qm:
                quote_parts = [qm.group(1).strip()]
                i += 1
                while i < len(visual_lines) and visual_lines[i].startswith(">"):
                    cont = visual_lines[i][1:].strip()
                    if cont:
                        quote_parts.append(cont)
                    i += 1
                if not beats:
                    narration_text = " ".join(p for p in quote_parts if p).strip()
                    if narration_text:
                        beats.append(BeatSpec(index=0, text=narration_text, cues={}))
                continue

        cleaned_visual_lines.append(line)
        i += 1

    # 5. Extract visual payload (code, mermaid, math, images, bullets, markdown)
    payload = _extract_visual_payload(cleaned_visual_lines)
    return meta, meta_error, payload, beats


def _extract_visual_payload(lines: list[str]) -> ScenePayload:
    images: list[str] = []
    math_blocks: list[str] = []
    bullets: list[str] = []
    code_block: dict[str, Any] | None = None
    mermaid_block: str | None = None

    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_lang = ""
    fence_buf: list[str] = []

    in_math = False
    math_buf: list[str] = []

    for line in lines:
        fm = FENCE_RE.match(line)
        if fm and not in_math:
            marker = fm.group(1)
            info = fm.group(2).strip()
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                fence_lang = info.split()[0].lower() if info else ""
                fence_buf = []
                continue
            elif marker[0] == fence_char and len(marker) >= fence_len and info == "":
                content = "\n".join(fence_buf)
                if fence_lang == "mermaid":
                    if mermaid_block is None:
                        mermaid_block = content
                else:
                    if code_block is None:
                        code_block = {"lang": fence_lang, "content": content}
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_lang = ""
                fence_buf = []
                continue

        if in_fence:
            fence_buf.append(line)
            continue

        stripped = line.strip()
        # Handle display math $$ ... $$
        if in_math:
            if stripped == "$$":
                math_blocks.append("\n".join(math_buf).strip())
                math_buf = []
                in_math = False
            elif stripped.endswith("$$"):
                math_buf.append(line[: line.rfind("$$")])
                math_blocks.append("\n".join(math_buf).strip())
                math_buf = []
                in_math = False
            else:
                math_buf.append(line)
            continue

        if stripped.startswith("$$"):
            if stripped == "$$":
                in_math = True
                math_buf = []
                continue
            if stripped.endswith("$$") and len(stripped) > 4:
                math_blocks.append(stripped[2:-2].strip())
                continue
            in_math = True
            math_buf = [stripped[2:]]
            continue

        # Extract images (including inside Markdown tables)
        for img_match in IMAGE_MD_RE.finditer(line):
            images.append(img_match.group(1).strip())

        # Extract bullet items (skip horizontal rules like --- or ***)
        if stripped not in ("---", "***", "___"):
            bm = BULLET_RE.match(line)
            if bm:
                bullets.append(bm.group(1).strip())

    markdown_text = "\n".join(lines).strip()
    return ScenePayload(
        markdown=markdown_text,
        images=images,
        code=code_block,
        math=math_blocks,
        mermaid=mermaid_block,
        bullets=bullets,
    )


# ---------------------------------------------------------------------------
# 1. Public API: parse_video_script
# ---------------------------------------------------------------------------


def parse_video_script(script_path: Path) -> VideoScript:
    """Parse an AIWiki video storyboard Markdown file into a ``VideoScript``."""
    path = Path(script_path)
    raw_text = path.read_text(encoding="utf-8")
    slug = path.stem

    frontmatter, body, fm_error, body_start_line = _split_frontmatter(raw_text)

    # Split body into scenes by top-level `## ` headings (ignoring fenced code blocks)
    body_lines = body.splitlines()
    scene_headers: list[tuple[int, str, int]] = []  # (line_idx_in_body, header_text, 1based_line_no)
    in_fence = False
    fence_char = ""
    fence_len = 0

    for idx, line in enumerate(body_lines):
        fm = FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and fm.group(2).strip() == "":
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue

        if not in_fence and line.startswith("## "):
            scene_headers.append((idx, line[3:].strip(), body_start_line + idx))

    scenes: list[SceneSpec] = []
    for pos, (start_idx, header_text, line_no) in enumerate(scene_headers):
        end_idx = scene_headers[pos + 1][0] if pos + 1 < len(scene_headers) else len(body_lines)
        raw_scene_body = "\n".join(body_lines[start_idx + 1 : end_idx])

        parts = [p.strip() for p in header_text.split("|", 2)]
        scene_id = parts[0] if len(parts) >= 1 else ""
        layout = parts[1] if len(parts) >= 2 else ""
        title = parts[2] if len(parts) >= 3 else ""

        meta, meta_error, payload, beats = _parse_scene_body(raw_scene_body)
        scenes.append(
            SceneSpec(
                id=scene_id,
                layout=layout,
                title=title,
                meta=meta,
                meta_error=meta_error,
                payload=payload,
                beats=beats,
                raw_body=raw_scene_body,
                line_no=line_no,
            )
        )

    return VideoScript(
        frontmatter=frontmatter,
        scenes=scenes,
        raw_text=raw_text,
        slug=slug,
        frontmatter_error=fm_error,
        script_path=path,
    )


# ---------------------------------------------------------------------------
# 2. Public API: lint_video_script
# ---------------------------------------------------------------------------


def _is_valid_date(value: Any) -> bool:
    if isinstance(value, datetime.datetime):
        return True
    if isinstance(value, datetime.date):
        return True
    if isinstance(value, str):
        if not DATE_STR_RE.match(value.strip()):
            return False
        try:
            datetime.date.fromisoformat(value.strip())
            return True
        except ValueError:
            return False
    return False


def _is_under_dir(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _validate_local_attachment(
    ref: str,
    script_dir: Path,
    attachments_root: Path,
    scene_id: str,
    kind_label: str,
    errors: list[str],
) -> Path | None:
    if re.match(r"^https?://", ref, re.IGNORECASE):
        errors.append(f"[{scene_id}] Remote URL not allowed for {kind_label}: {ref}")
        return None
    if Path(ref).is_absolute():
        errors.append(f"[{scene_id}] Absolute path not allowed for {kind_label}: {ref}")
        return None
    resolved = (script_dir / ref).resolve()
    if not _is_under_dir(resolved, attachments_root):
        errors.append(
            f"[{scene_id}] {kind_label} must reside under docs/attachments/: {ref}"
        )
        return None
    if not resolved.exists():
        errors.append(f"[{scene_id}] Missing {kind_label} file on disk: {ref}")
        return None
    return resolved


def _find_external_urls(html_text: str) -> list[str]:
    found: list[str] = []
    for match in URL_RE.finditer(html_text):
        url = match.group(0)
        # Allow standard XML/SVG/XHTML namespace URIs
        if url.lower().startswith("http://www.w3.org/") or url.lower().startswith("https://www.w3.org/"):
            continue
        found.append(url)
    return found


def lint_video_script(script_path: Path, vault_root: Path | None = None) -> dict[str, Any]:
    """Validate a video storyboard Markdown file against Section 9 of the spec."""
    path = Path(script_path)
    root = _resolve_vault_root(path, vault_root)
    attachments_root = (root / "docs" / "attachments").resolve()
    script_dir = path.resolve().parent

    script = parse_video_script(path)
    errors: list[str] = []
    warnings: list[str] = []

    # Check 1: Frontmatter schema & enums
    fm = script.frontmatter
    if script.frontmatter_error:
        errors.append(f"[frontmatter] {script.frontmatter_error}")
    else:
        title = fm.get("title")
        if not isinstance(title, str) or not title.strip():
            errors.append("[frontmatter] Missing or empty required field 'title'.")

        if fm.get("zone") != "export":
            errors.append(f"[frontmatter] 'zone' must be 'export' (got {fm.get('zone')!r}).")

        if fm.get("kind") != "video-script":
            errors.append(f"[frontmatter] 'kind' must be 'video-script' (got {fm.get('kind')!r}).")

        source_pages = fm.get("source_pages")
        if not isinstance(source_pages, list) or not source_pages or not all(
            isinstance(p, str) and p.strip() for p in source_pages
        ):
            errors.append("[frontmatter] 'source_pages' must be a non-empty list of relative paths.")

        updated_at = fm.get("updated_at")
        if not _is_valid_date(updated_at):
            errors.append(f"[frontmatter] 'updated_at' must be a valid YYYY-MM-DD date (got {updated_at!r}).")

        aspect_ratio = fm.get("aspect_ratio", "16:9")
        if aspect_ratio not in VALID_ASPECT_RATIOS:
            errors.append(
                f"[frontmatter] Invalid 'aspect_ratio': {aspect_ratio!r} (allowed: {sorted(VALID_ASPECT_RATIOS)})."
            )

        fps = fm.get("fps", 30)
        if not isinstance(fps, int) or isinstance(fps, bool) or fps not in VALID_FPS:
            errors.append(f"[frontmatter] Invalid 'fps': {fps!r} (allowed: {sorted(VALID_FPS)}).")

        theme = fm.get("theme", "dark-tech")
        if theme not in VALID_THEMES:
            errors.append(f"[frontmatter] Invalid 'theme': {theme!r} (allowed: {sorted(VALID_THEMES)}).")

        tts = fm.get("tts", {})
        if tts is not None and not isinstance(tts, dict):
            errors.append("[frontmatter] 'tts' must be a mapping.")
        elif isinstance(tts, dict):
            tts_provider = tts.get("provider", "ark")
            if tts_provider not in VALID_TTS_PROVIDERS:
                errors.append(
                    f"[frontmatter] Invalid 'tts.provider': {tts_provider!r} (allowed: {sorted(VALID_TTS_PROVIDERS)})."
                )
            tts_speed = tts.get("speed", 1.0)
            if (
                not isinstance(tts_speed, (int, float))
                or isinstance(tts_speed, bool)
                or not (TTS_SPEED_MIN <= float(tts_speed) <= TTS_SPEED_MAX)
            ):
                errors.append(
                    f"[frontmatter] Invalid 'tts.speed': {tts_speed!r} (range {TTS_SPEED_MIN}-{TTS_SPEED_MAX})."
                )

    # Check 2: Unique sequential SCENE_ID & valid LAYOUT
    if not script.scenes:
        errors.append("[scenes] Storyboard must contain at least one '## <SCENE_ID> | <LAYOUT> | <Title>' scene.")

    seen_ids: set[str] = set()
    for idx, scene in enumerate(script.scenes):
        expected_num = idx + 1
        sid = scene.id
        if not SCENE_ID_RE.match(sid):
            errors.append(f"[line {scene.line_no}] Invalid SCENE_ID {sid!r} (must match ^S\\d{{2,3}}$).")
        else:
            if sid in seen_ids:
                errors.append(f"[{sid}] Duplicate SCENE_ID.")
            seen_ids.add(sid)
            if int(sid[1:]) != expected_num:
                errors.append(
                    f"[{sid}] Non-sequential SCENE_ID at position {expected_num} (expected S{expected_num:02d})."
                )

        if scene.layout not in VALID_LAYOUTS:
            errors.append(
                f"[{sid or f'line {scene.line_no}'}] Invalid layout {scene.layout!r} (allowed: {', '.join(VALID_LAYOUTS)})."
            )

        # Check 3: Valid scene meta comment
        if scene.meta_error:
            errors.append(f"[{sid}] {scene.meta_error}")
        transition = scene.meta.get("transition")
        if transition is not None and transition not in VALID_TRANSITIONS:
            errors.append(
                f"[{sid}] Invalid transition {transition!r} (allowed: {sorted(VALID_TRANSITIONS)})."
            )

        # Check 4: Local images & keyframe_src exist under docs/attachments/
        for img_ref in scene.payload.images:
            _validate_local_attachment(
                img_ref, script_dir, attachments_root, sid, "image", errors
            )

        if scene.layout == "keyframe":
            kf_src = scene.meta.get("keyframe_src")
            if not kf_src or not isinstance(kf_src, str):
                errors.append(f"[{sid}] 'keyframe' layout requires 'keyframe_src' in scene metadata.")
            else:
                kf_path = _validate_local_attachment(
                    kf_src, script_dir, attachments_root, sid, "keyframe_src", errors
                )
                # Check 5: keyframe_src defines window.setBeat & has no external CDN URLs
                if kf_path is not None:
                    html_text = kf_path.read_text(encoding="utf-8")
                    if not re.search(r"window\.setBeat\s*=", html_text):
                        errors.append(
                            f"[{sid}] Keyframe HTML '{kf_src}' must define 'window.setBeat = function(beatIndex, beatProgress)'."
                        )
                    ext_urls = _find_external_urls(html_text)
                    if ext_urls:
                        errors.append(
                            f"[{sid}] Keyframe HTML '{kf_src}' contains external CDN/remote URLs: {', '.join(ext_urls[:3])}"
                        )

        # Check 6: At least one beat or explicit duration_sec; beats contiguous starting at 0
        if not scene.beats:
            dur = scene.meta.get("duration_sec")
            if not isinstance(dur, (int, float)) or isinstance(dur, bool) or float(dur) <= 0:
                errors.append(
                    f"[{sid}] Scene has no beats and no positive 'duration_sec' in scene metadata."
                )
        else:
            indices = [b.index for b in scene.beats]
            expected_indices = list(range(len(scene.beats)))
            if indices != expected_indices:
                errors.append(
                    f"[{sid}] Beat indices must be contiguous starting at 0 (got {indices}, expected {expected_indices})."
                )

    # Check 7: source_pages existence (warning only)
    if isinstance(fm.get("source_pages"), list):
        for rel_page in fm["source_pages"]:
            if not isinstance(rel_page, str) or not rel_page.strip():
                continue
            cand_docs = root / "docs" / rel_page
            cand_root = root / rel_page
            if not cand_docs.exists() and not cand_root.exists():
                warnings.append(f"[source_pages] Referenced source page not found in vault: {rel_page}")

    total_beats = sum(len(s.beats) for s in script.scenes)
    return {
        "ok": len(errors) == 0,
        "script": str(path),
        "errors": errors,
        "warnings": warnings,
        "summary": {
            "scenes": len(script.scenes),
            "beats": total_beats,
            "errors": len(errors),
            "warnings": len(warnings),
        },
    }


# ---------------------------------------------------------------------------
# 3. Timing, Providers & Markdown Write-Back Helpers
# ---------------------------------------------------------------------------


def estimate_narration_duration(text: str, *, speed: float = 1.0) -> float:
    """Deterministic no-TTS duration estimator.

    Chinese: 4.5 chars/sec, English: 2.6 words/sec, minimum 2.0s before speed scaling.
    """
    zh_chars = len(CJK_RE.findall(text))
    non_zh = CJK_RE.sub(" ", text)
    en_words = len(EN_WORD_RE.findall(non_zh))
    base_sec = max(2.0, (zh_chars / 4.5) + (en_words / 2.6))
    effective_speed = max(float(speed), 0.1)
    return base_sec / effective_speed


def measure_audio_duration(audio_path: Path) -> float:
    """Measure audio file duration in seconds via ffprobe, with pydub fallback."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                return float(proc.stdout.strip())
            except ValueError:
                pass

    from pydub import AudioSegment

    seg = AudioSegment.from_file(str(audio_path))
    return len(seg) / 1000.0


def normalize_openai_base_url(raw_url: str) -> str:
    """Normalize an OpenAI-compatible base URL so the SDK hits ``/v1/audio/speech`` cleanly.

    - ``http://localhost:8000`` -> ``http://localhost:8000/v1``
    - ``http://localhost:8000/v1/`` -> ``http://localhost:8000/v1``
    - ``http://localhost:8000/v1/v1`` -> ``http://localhost:8000/v1``
    - Versioned endpoints like ``https://host/api/v3`` are preserved as-is.
    """
    cleaned = (raw_url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    while cleaned.endswith("/v1/v1"):
        cleaned = cleaned[:-3]
    if re.search(r"/v\d+$", cleaned):
        return cleaned
    return f"{cleaned}/v1"


def resolve_tts_endpoint() -> dict[str, str]:
    """Resolve OpenAI-compatible TTS base_url, api_key, and model from env / envcfg."""
    try:
        import envcfg

        cfg_base = getattr(envcfg, "base_url", None) or ""
        cfg_key = getattr(envcfg, "api_key", None) or ""
        cfg_model = getattr(envcfg, "tts_model", None) or ""
    except Exception:
        cfg_base, cfg_key, cfg_model = "", "", ""

    env_base = os.getenv("TTS_BASE_URL", "").strip()
    env_key = os.getenv("TTS_API_KEY", "").strip()
    env_model = os.getenv("TTS_MODEL", "").strip()

    base_url = normalize_openai_base_url(env_base or cfg_base)
    api_key = env_key or cfg_key or ("sk-local" if env_base else "")
    model = env_model or cfg_model or DEFAULT_TTS_MODEL
    return {"base_url": base_url, "api_key": api_key, "model": model}


def _default_tts_provider(
    *,
    text: str,
    provider: str,
    voice: str,
    speed: float,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if provider in OPENAI_COMPAT_TTS_PROVIDERS:
        from openai import OpenAI

        ep = resolve_tts_endpoint()
        with OpenAI(base_url=ep["base_url"], api_key=ep["api_key"]) as client:
            resp = client.audio.speech.create(
                model=ep["model"],
                voice=voice,
                input=text,
                speed=speed,
                response_format="mp3",
            )
            output_path.write_bytes(resp.content)
        return

    if provider == "edge":
        try:
            import edge_tts
        except ImportError as exc:
            raise RuntimeError(
                "edge-tts is not installed. Install `edge-tts` or switch tts.provider to 'ark' or 'none'."
            ) from exc

        pct = int(round((speed - 1.0) * 100))
        rate_str = f"{pct:+d}%"

        async def _run() -> None:
            communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
            await communicate.save(str(output_path))

        asyncio.run(_run())
        return

    raise ValueError(f"Unsupported TTS provider: {provider!r}")


def _default_image_provider(prompt: str, output_path: Path) -> None:
    from openai import OpenAI

    import envcfg

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with OpenAI(base_url=envcfg.base_url, api_key=envcfg.api_key) as client:
        resp = client.images.generate(
            model=envcfg.img_model,
            prompt=prompt,
            size="1792x1024",
            response_format="b64_json",
        )
        item = resp.data[0]
        if getattr(item, "b64_json", None):
            output_path.write_bytes(base64.b64decode(item.b64_json))
        elif getattr(item, "url", None):
            with urllib.request.urlopen(item.url) as dl:
                output_path.write_bytes(dl.read())
        else:
            raise RuntimeError("Image generation API returned neither b64_json nor url.")


def _launch_chromium(playwright_obj: Any) -> Any:
    """Launch Playwright Chromium, falling back to system Chrome/Chromium if bundled binary is missing."""
    try:
        return playwright_obj.chromium.launch()
    except Exception as first_exc:
        try:
            return playwright_obj.chromium.launch(channel="chrome")
        except Exception:
            pass
        for candidate in (
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            shutil.which("google-chrome"),
            shutil.which("chromium"),
            shutil.which("chromium-browser"),
        ):
            if candidate and Path(candidate).exists():
                return playwright_obj.chromium.launch(executable_path=str(candidate))
        raise first_exc


def _default_snapshot_provider(
    html_path: Path,
    png_path: Path,
    beat_index: int,
    beat_progress: float,
) -> None:
    from playwright.sync_api import sync_playwright

    png_path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            page.goto(html_path.resolve().as_uri(), wait_until="load")
            page.evaluate(
                "([idx, prog]) => { if (typeof window.setBeat === 'function') window.setBeat(idx, prog); }",
                [beat_index, beat_progress],
            )
            page.screenshot(path=str(png_path), type="png")
        finally:
            browser.close()


def _insert_image_into_scene(
    raw_text: str,
    scene_id: str,
    alt_text: str,
    rel_path: str,
) -> tuple[str, bool]:
    """Idempotently insert ``![alt](rel_path)`` into the specified scene block."""
    lines = raw_text.splitlines(keepends=True)
    in_fence = False
    fence_char = ""
    fence_len = 0

    scene_start: int | None = None
    scene_end: int = len(lines)

    for idx, line in enumerate(lines):
        fm = FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and fm.group(2).strip() == "":
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue

        if not in_fence and line.startswith("## "):
            header_id = line[3:].split("|", 1)[0].strip()
            if scene_start is None:
                if header_id == scene_id:
                    scene_start = idx
            else:
                scene_end = idx
                break

    if scene_start is None:
        return raw_text, False

    block_text = "".join(lines[scene_start:scene_end])
    if rel_path in block_text:
        return raw_text, False

    # Insert right after <!-- scene: ... --> if present, otherwise right after ## heading
    insert_idx = scene_start + 1
    body_after_header = "".join(lines[scene_start + 1 : scene_end])
    meta_match = SCENE_META_RE.match(body_after_header)
    if meta_match:
        consumed = body_after_header[: meta_match.end()]
        insert_idx = scene_start + 1 + consumed.count("\n")
        if not consumed.endswith("\n"):
            insert_idx += 1

    img_block = f"\n![{alt_text}]({rel_path})\n"
    new_lines = lines[:insert_idx] + [img_block] + lines[insert_idx:]
    return "".join(new_lines), True


def _stage_file(src_path: Path, dest_dir: Path, staged_map: dict[Path, str], prefix: str) -> str:
    resolved = src_path.resolve()
    if resolved in staged_map:
        return staged_map[resolved]

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_name = resolved.name
    dest_path = dest_dir / dest_name
    if dest_path.exists() and any(
        k != resolved and v == f"{prefix}/{dest_name}" for k, v in staged_map.items()
    ):
        stem = resolved.stem
        suffix = resolved.suffix
        short_hash = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
        dest_name = f"{stem}-{short_hash}{suffix}"
        dest_path = dest_dir / dest_name

    shutil.copy2(resolved, dest_path)
    rel_staged = f"{prefix}/{dest_name}"
    staged_map[resolved] = rel_staged
    return rel_staged


# ---------------------------------------------------------------------------
# 4. Public API: compile_video_script
# ---------------------------------------------------------------------------


def compile_video_script(
    script_path: Path,
    vault_root: Path | None = None,
    *,
    tts_override: str | None = None,
    regen_images: bool = False,
    skip_snapshots: bool = False,
    tts_provider: Callable[..., Any] | None = None,
    image_provider: Callable[[str, Path], Any] | None = None,
    snapshot_provider: Callable[[Path, Path, int, float], Any] | None = None,
) -> dict[str, Any]:
    """Compile a validated storyboard Markdown into ``storyboard.json`` and a Remotion bundle."""
    path = Path(script_path).resolve()
    root = _resolve_vault_root(path, vault_root)

    lint_result = lint_video_script(path, vault_root=root)
    if not lint_result["ok"]:
        raise ValueError(
            "Video script failed lint validation:\n- " + "\n- ".join(lint_result["errors"])
        )

    script = parse_video_script(path)
    slug = script.slug
    fm = script.frontmatter

    cache_dir = root / ".aiwiki" / "video_cache" / slug
    audio_cache_dir = cache_dir / "audio"
    bundle_dir = cache_dir / "bundle"
    bundle_assets_dir = bundle_dir / "assets"
    bundle_audio_dir = bundle_dir / "audio"
    attachments_dir = root / "docs" / "attachments" / f"video-{slug}"

    audio_cache_dir.mkdir(parents=True, exist_ok=True)
    bundle_assets_dir.mkdir(parents=True, exist_ok=True)
    bundle_audio_dir.mkdir(parents=True, exist_ok=True)

    active_tts = tts_provider or _default_tts_provider
    active_image = image_provider or _default_image_provider
    active_snapshot = snapshot_provider or _default_snapshot_provider

    raw_text = script.raw_text
    md_dirty = False
    generated_images: list[str] = []
    generated_snapshots: list[str] = []

    # Step 1: AI Image Generation (image_prompt) + idempotent Markdown write-back
    for scene in script.scenes:
        if scene.layout == "media" and scene.meta.get("image_prompt"):
            if not scene.payload.images or regen_images:
                target_png = attachments_dir / f"{scene.id.lower()}-gen.png"
                attachments_dir.mkdir(parents=True, exist_ok=True)
                active_image(str(scene.meta["image_prompt"]), target_png)
                generated_images.append(str(target_png))

                rel_md = Path(os.path.relpath(target_png, path.parent)).as_posix()
                raw_text, changed = _insert_image_into_scene(
                    raw_text, scene.id, scene.title or scene.id, rel_md
                )
                md_dirty = md_dirty or changed
                if rel_md not in scene.payload.images:
                    scene.payload.images.append(rel_md)

    # Step 2: Keyframe Snapshot capture + idempotent Markdown write-back
    if not skip_snapshots:
        for scene in script.scenes:
            if scene.layout == "keyframe" and scene.meta.get("keyframe_src"):
                html_path = (path.parent / str(scene.meta["keyframe_src"])).resolve()
                fallback_rel = scene.meta.get("fallback_image")
                if fallback_rel:
                    png_path = (path.parent / str(fallback_rel)).resolve()
                else:
                    png_path = attachments_dir / f"{html_path.stem}.png"

                needs_capture = (
                    not png_path.exists()
                    or png_path.stat().st_mtime < html_path.stat().st_mtime
                )
                if needs_capture:
                    png_path.parent.mkdir(parents=True, exist_ok=True)
                    preview_beat = scene.meta.get("preview_beat")
                    if preview_beat is None:
                        preview_beat = max(len(scene.beats) - 1, 0)
                    active_snapshot(html_path, png_path, int(preview_beat), 1.0)
                    generated_snapshots.append(str(png_path))

                rel_png = Path(os.path.relpath(png_path, path.parent)).as_posix()
                raw_text, changed = _insert_image_into_scene(
                    raw_text, scene.id, "关键帧预览", rel_png
                )
                md_dirty = md_dirty or changed
                scene.meta["fallback_image"] = rel_png
                if rel_png not in scene.payload.images:
                    scene.payload.images.append(rel_png)

    if md_dirty:
        path.write_text(raw_text, encoding="utf-8")

    # Step 3: TTS, timing, and asset staging
    fps = int(fm.get("fps", 30))
    aspect_ratio = str(fm.get("aspect_ratio", "16:9"))
    width, height = VALID_ASPECT_RATIOS.get(aspect_ratio, (1920, 1080))
    theme = str(fm.get("theme", "dark-tech"))

    tts_cfg = fm.get("tts") if isinstance(fm.get("tts"), dict) else {}
    effective_provider = (
        tts_override if tts_override is not None else str(tts_cfg.get("provider", "ark"))
    )
    if effective_provider not in VALID_TTS_PROVIDERS:
        raise ValueError(f"Invalid TTS provider override: {effective_provider!r}")
    tts_voice = str(tts_cfg.get("voice", DEFAULT_TTS_VOICE))
    tts_speed = float(tts_cfg.get("speed", 1.0))

    staged_assets: dict[Path, str] = {}
    staged_audio: dict[Path, str] = {}

    bgm_raw = fm.get("bgm", "none")
    bgm_value: str | None = None
    if bgm_raw and str(bgm_raw) != "none":
        bgm_str = str(bgm_raw)
        cand_bgm = (path.parent / bgm_str).resolve()
        if cand_bgm.is_file():
            bgm_value = _stage_file(cand_bgm, bundle_audio_dir, staged_audio, "audio")
        else:
            bgm_value = bgm_str

    tts_cache_hits = 0
    tts_generated = 0
    compiled_scenes: list[dict[str, Any]] = []
    scene_start_frame = 0

    for scene in script.scenes:
        pause_ms = int(scene.meta.get("pause_ms", DEFAULT_PAUSE_MS))
        pause_frames = math.ceil(pause_ms / 1000.0 * fps) if pause_ms > 0 else 0
        transition = str(scene.meta.get("transition", "fade"))

        compiled_beats: list[dict[str, Any]] = []
        beat_cursor = 0

        for beat in scene.beats:
            if effective_provider == "none":
                duration_sec = estimate_narration_duration(beat.text, speed=tts_speed)
                audio_rel: str | None = None
                beat_frames = math.ceil(duration_sec * fps)
            else:
                hash_input = f"{effective_provider}|{tts_voice}|{tts_speed:.4f}|{beat.text}"
                audio_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()
                cached_mp3 = audio_cache_dir / f"{audio_hash}.mp3"

                if cached_mp3.exists() and cached_mp3.stat().st_size > 0:
                    tts_cache_hits += 1
                else:
                    active_tts(
                        text=beat.text,
                        provider=effective_provider,
                        voice=tts_voice,
                        speed=tts_speed,
                        output_path=cached_mp3,
                    )
                    tts_generated += 1

                duration_sec = measure_audio_duration(cached_mp3)
                audio_rel = _stage_file(cached_mp3, bundle_audio_dir, staged_audio, "audio")
                beat_frames = math.ceil((duration_sec + DEFAULT_BEAT_GAP_SEC) * fps)

            compiled_beats.append(
                {
                    "index": beat.index,
                    "startFrame": beat_cursor,
                    "durationInFrames": beat_frames,
                    "text": beat.text,
                    "audio": audio_rel,
                    "cues": dict(beat.cues),
                }
            )
            beat_cursor += beat_frames

        if compiled_beats:
            scene_duration_frames = beat_cursor + pause_frames
        else:
            scene_duration_frames = math.ceil(float(scene.meta["duration_sec"]) * fps)

        # Stage referenced assets and rewrite paths in meta & payload
        compiled_meta = dict(scene.meta)
        if scene.layout == "keyframe" and compiled_meta.get("keyframe_src"):
            kf_src_path = (path.parent / str(compiled_meta["keyframe_src"])).resolve()
            compiled_meta["keyframe_src"] = _stage_file(
                kf_src_path, bundle_assets_dir, staged_assets, "assets"
            )
        if compiled_meta.get("fallback_image"):
            fb_path = (path.parent / str(compiled_meta["fallback_image"])).resolve()
            if fb_path.exists():
                compiled_meta["fallback_image"] = _stage_file(
                    fb_path, bundle_assets_dir, staged_assets, "assets"
                )

        staged_images: list[str] = []
        for img_rel in scene.payload.images:
            img_path = (path.parent / img_rel).resolve()
            if img_path.exists():
                staged_images.append(
                    _stage_file(img_path, bundle_assets_dir, staged_assets, "assets")
                )

        compiled_scenes.append(
            {
                "id": scene.id,
                "layout": scene.layout,
                "title": scene.title,
                "transition": transition,
                "startFrame": scene_start_frame,
                "durationInFrames": scene_duration_frames,
                "pauseFrames": pause_frames,
                "meta": compiled_meta,
                "payload": {
                    "markdown": scene.payload.markdown,
                    "images": staged_images,
                    "code": scene.payload.code,
                    "math": list(scene.payload.math),
                    "mermaid": scene.payload.mermaid,
                    "bullets": list(scene.payload.bullets),
                },
                "beats": compiled_beats,
            }
        )
        scene_start_frame += scene_duration_frames

    storyboard = {
        "schema_version": "1.0",
        "slug": slug,
        "title": str(fm.get("title", slug)),
        "fps": fps,
        "width": width,
        "height": height,
        "theme": theme,
        "bgm": bgm_value,
        "totalDurationInFrames": scene_start_frame,
        "scenes": compiled_scenes,
    }

    storyboard_json = json.dumps(storyboard, ensure_ascii=False, indent=2) + "\n"
    storyboard_path = cache_dir / "storyboard.json"
    storyboard_path.write_text(storyboard_json, encoding="utf-8")
    (bundle_dir / "storyboard.json").write_text(storyboard_json, encoding="utf-8")

    return {
        "ok": True,
        "slug": slug,
        "storyboard_path": str(storyboard_path),
        "bundle_dir": str(bundle_dir),
        "total_frames": scene_start_frame,
        "fps": fps,
        "scenes": len(compiled_scenes),
        "generated_images": generated_images,
        "generated_snapshots": generated_snapshots,
        "tts_cache_hits": tts_cache_hits,
        "tts_generated": tts_generated,
    }
