"""Media archival with SHA-256 deduplication and atomic writes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aiwiki.fs_utils import (
    archive_bytes_dedup,
    download_url_bytes,
    is_http_url,
    sanitize_segment,
)
from aiwiki.settings import Settings


def put_media(vault_root: Path | str, src_path_or_url: str, bucket: str) -> dict[str, Any]:
    """Archive a local file or HTTP(S) URL into `docs/attachments/<bucket>/` with SHA-256 dedup."""
    vault = Path(vault_root).resolve()
    safe_bucket = sanitize_segment(bucket)
    bucket_dir = vault / "docs" / "attachments" / safe_bucket

    if is_http_url(src_path_or_url):
        cfg = Settings.load(vault).providers
        try:
            data, orig_name = download_url_bytes(
                src_path_or_url,
                timeout=cfg.http_timeout_sec,
                max_retries=cfg.http_max_retries,
            )
        except TypeError:
            data, orig_name = download_url_bytes(src_path_or_url)
    else:
        src = Path(src_path_or_url).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Media source not found: {src_path_or_url}")
        data = src.read_bytes()
        orig_name = src.name

    dest, digest, dedup = archive_bytes_dedup(data, orig_name, bucket_dir)
    return {
        "rel_path": f"attachments/{safe_bucket}/{dest.name}",
        "abs_path": str(dest),
        "bucket": safe_bucket,
        "sha256": digest,
        "size": len(data),
        "deduplicated": dedup,
        "source": src_path_or_url,
    }
