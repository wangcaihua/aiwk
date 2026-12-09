"""Whiteboard image whitespace trimming and vault-wide link rewriting."""

from __future__ import annotations

import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any

from aiwiki.fs_utils import atomic_write_text, iter_indexable_docs, sha256_bytes

_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)\n]+)\)")
_SHA8_STEM_RE = re.compile(r"^(.*)-([0-9a-f]{8})$")


def _load_rgb_for_trim(img_path: Path) -> tuple[Any, str] | None:
    from PIL import Image

    try:
        with Image.open(img_path) as im:
            im.load()
            orig_format = (im.format or "").upper()
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                return Image.alpha_composite(white_bg, rgba).convert("RGB"), orig_format
            return im.convert("RGB"), orig_format
    except (OSError, ValueError) as exc:
        print(f"Warning: unable to read image for whiteboard trim ({img_path}): {exc}", file=sys.stderr)
        return None


def _detect_corner_bg_color(rgb: Any, bg_tolerance: int) -> tuple[int, int, int]:
    w, h = rgb.size
    corners: list[tuple[int, int, int]] = [
        rgb.getpixel((0, 0)),
        rgb.getpixel((w - 1, 0)),
        rgb.getpixel((0, h - 1)),
        rgb.getpixel((w - 1, h - 1)),
    ]
    best_cluster: list[tuple[int, int, int]] = []
    for c in corners:
        cluster = [
            other for other in corners
            if max(abs(c[0] - other[0]), abs(c[1] - other[1]), abs(c[2] - other[2])) <= bg_tolerance
        ]
        if len(cluster) > len(best_cluster):
            best_cluster = cluster
    if len(best_cluster) < 3:
        return (255, 255, 255)

    counts: dict[tuple[int, int, int], int] = {}
    for px in best_cluster:
        counts[px] = counts.get(px, 0) + 1
    top_color, top_count = max(counts.items(), key=lambda kv: kv[1])
    if top_count >= 2:
        return top_color

    def _median_ch(ch: int) -> int:
        vals = sorted(px[ch] for px in best_cluster)
        mid = len(vals) // 2
        return vals[mid] if len(vals) % 2 == 1 else (vals[mid - 1] + vals[mid] + 1) // 2

    return (_median_ch(0), _median_ch(1), _median_ch(2))


def _save_trimmed_image(padded: Any, img_path: Path, orig_format: str) -> None:
    ext = img_path.suffix.lower()
    if ext in (".jpg", ".jpeg") or (not ext and orig_format == "JPEG"):
        padded.save(img_path, format="JPEG", quality=92, optimize=True)
    elif ext == ".png" or (not ext and orig_format == "PNG"):
        padded.save(img_path, format="PNG", optimize=True)
    elif ext == ".webp" or (not ext and orig_format == "WEBP"):
        padded.save(img_path, format="WEBP", quality=92)
    else:
        padded.save(img_path)


def trim_whiteboard_whitespace(
    img_path: Path,
    *,
    padding: int = 24,
    bg_tolerance: int = 6,
) -> dict[str, Any]:
    """Deterministically and idempotently crop excessive blank canvas margins on whiteboard images."""
    try:
        from PIL import Image, ImageChops, ImageOps
    except ImportError:
        print("Warning: Pillow (PIL) is not installed; skipping whiteboard whitespace trim.", file=sys.stderr)
        return {"trimmed": False}

    img_path = Path(img_path)
    loaded = _load_rgb_for_trim(img_path)
    if loaded is None:
        return {"trimmed": False}
    rgb, orig_format = loaded
    w, h = rgb.size
    if w <= 0 or h <= 0:
        return {"trimmed": False, "old_size": [w, h], "new_size": [w, h]}

    bg_color = _detect_corner_bg_color(rgb, bg_tolerance)
    r, g, b = ImageChops.difference(rgb, Image.new("RGB", rgb.size, bg_color)).split()
    mask = ImageChops.lighter(ImageChops.lighter(r, g), b).point(lambda v: 255 if v > bg_tolerance else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return {"trimmed": False, "old_size": [w, h], "new_size": [w, h]}

    padded = ImageOps.expand(rgb.crop(bbox), border=padding, fill=bg_color)
    should_save = (
        padded.width * padded.height < int(w * h * 0.92)
        or (w - padded.width > 16)
        or (h - padded.height > 16)
    )
    if not should_save:
        return {"trimmed": False, "old_size": [w, h], "new_size": [w, h]}

    _save_trimmed_image(padded, img_path, orig_format)
    return {
        "trimmed": True, "old_size": [w, h], "new_size": [padded.width, padded.height],
        "bbox": list(bbox), "bg_color": list(bg_color),
    }


def _extract_md_link_path(raw_target: str) -> str:
    cleaned = raw_target.strip()
    if cleaned.startswith("<") and ">" in cleaned:
        cleaned = cleaned[1 : cleaned.index(">")].strip()
    else:
        cleaned = cleaned.split()[0] if cleaned else ""
    return cleaned.split("#", 1)[0].split("?", 1)[0].strip()


def _discover_whiteboard_candidates(
    attachments_dir: Path, md_files: list[Path]
) -> list[Path]:
    candidate_set: set[Path] = {
        p.resolve() for p in attachments_dir.rglob("*")
        if p.is_file() and p.name.lower().startswith("whiteboard-")
    }
    att_root = attachments_dir.resolve()
    for md_path in md_files:
        try:
            text = md_path.read_text(encoding="utf-8")
        except OSError:
            continue
        for match in _MD_IMAGE_RE.finditer(text):
            alt_text, raw_target = match.group(1), match.group(2)
            if "白板" not in alt_text and "whiteboard" not in alt_text.lower():
                continue
            link_path = _extract_md_link_path(raw_target)
            if not link_path or link_path.startswith(("http://", "https://", "data:")):
                continue
            resolved = (md_path.parent / urllib.parse.unquote(link_path)).resolve()
            if resolved.is_file() and resolved.is_relative_to(att_root):
                candidate_set.add(resolved)
    return sorted(candidate_set)


def _rename_trimmed_whiteboard(
    img_path: Path, att_root: Path, replacements: list[tuple[re.Pattern[str], str]]
) -> Path:
    stem_match = _SHA8_STEM_RE.match(img_path.stem)
    if not stem_match:
        return img_path
    new_sha8 = sha256_bytes(img_path.read_bytes())[:8]
    target_path = img_path.with_name(f"{stem_match.group(1)}-{new_sha8}{img_path.suffix}")
    if target_path == img_path:
        return img_path
    old_rel_att = img_path.relative_to(att_root).as_posix()
    img_path.replace(target_path)
    new_rel_att = target_path.relative_to(att_root).as_posix()
    old_tok, new_tok = f"attachments/{old_rel_att}", f"attachments/{new_rel_att}"
    replacements.append((re.compile(re.escape(old_tok) + r"(?![A-Za-z0-9._-])"), new_tok))
    q_old = f"attachments/{urllib.parse.quote(old_rel_att, safe='/')}"
    q_new = f"attachments/{urllib.parse.quote(new_rel_att, safe='/')}"
    if q_old != old_tok:
        replacements.append((re.compile(re.escape(q_old) + r"(?![A-Za-z0-9._%-])"), q_new))
    return target_path


def _rewrite_vault_md_links(
    vault_path: Path, md_files: list[Path], replacements: list[tuple[re.Pattern[str], str]]
) -> list[str]:
    updated_md_files: list[str] = []
    if not replacements:
        return updated_md_files
    for md_path in md_files:
        try:
            orig_text = md_path.read_text(encoding="utf-8")
        except OSError:
            continue
        updated_text = orig_text
        for pat, repl in replacements:
            updated_text = pat.sub(repl, updated_text)
        if updated_text != orig_text:
            atomic_write_text(md_path, updated_text)
            updated_md_files.append(md_path.relative_to(vault_path).as_posix())
    return updated_md_files


def trim_vault_whiteboards(vault_root: Path, *, padding: int = 24) -> dict[str, Any]:
    """Discover and batch-trim all whiteboard images in an AIWiki Vault, updating SHA-8 filenames & links."""
    vault_path = Path(vault_root).expanduser().resolve()
    attachments_dir = vault_path / "docs" / "attachments"
    if not attachments_dir.is_dir():
        return {
            "vault_root": str(vault_path), "discovered_count": 0, "trimmed_count": 0,
            "skipped_count": 0, "updated_markdown_files": [], "trimmed": [], "skipped": [],
        }

    md_files = [abs_p for abs_p, _ in iter_indexable_docs(vault_path)]
    candidates = _discover_whiteboard_candidates(attachments_dir, md_files)
    att_root = attachments_dir.resolve()
    trimmed_items: list[dict[str, Any]] = []
    skipped_items: list[dict[str, Any]] = []
    replacements: list[tuple[re.Pattern[str], str]] = []

    for img_path in candidates:
        old_rel_vault = img_path.relative_to(vault_path).as_posix()
        res = trim_whiteboard_whitespace(img_path, padding=padding)
        if not res.get("trimmed"):
            skipped_items.append({"path": old_rel_vault, "old_size": res.get("old_size"), "new_size": res.get("new_size")})
            continue
        new_path = _rename_trimmed_whiteboard(img_path, att_root, replacements)
        trimmed_items.append({
            "old_path": old_rel_vault, "new_path": new_path.relative_to(vault_path).as_posix(),
            "renamed": new_path != img_path, "old_size": res.get("old_size"), "new_size": res.get("new_size"),
        })

    updated_md_files = _rewrite_vault_md_links(vault_path, md_files, replacements)
    return {
        "vault_root": str(vault_path), "discovered_count": len(candidates),
        "trimmed_count": len(trimmed_items), "skipped_count": len(skipped_items),
        "updated_markdown_files": updated_md_files, "trimmed": trimmed_items, "skipped": skipped_items,
    }
