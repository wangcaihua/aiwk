"""L1 embedding input formatting, float32 packing, and cosine similarity."""

from __future__ import annotations

from array import array
import math
from typing import Any

_UNSET: Any = object()
np: Any = _UNSET


def _get_np() -> Any:
    global np
    if np is _UNSET:
        try:
            import numpy as _np
        except ImportError:  # pragma: no cover
            _np = None
        np = _np
    return np

from aiwiki.errors import EmbeddingMismatchError
from aiwiki.storage import DocRecord, SectionRecord


def build_l1_embed_input(
    *,
    title: str,
    aliases: list[str],
    tags: list[str],
    h2_titles: list[str],
    doc_summary: str,
) -> str:
    """Compose the single concise L1 text string sent to the embedding model."""
    lines = [f"标题: {title}"]
    if aliases:
        lines.append(f"别名: {', '.join(aliases)}")
    if tags:
        lines.append(f"标签: {', '.join(tags)}")
    if h2_titles:
        lines.append(f"章节大纲: {' / '.join(h2_titles)}")
    lines.append(f"摘要: {doc_summary}")
    return "\n".join(lines)


def pack_embedding(vec: list[float] | None) -> bytes | None:
    """Unit-normalize a float vector and pack as compact little-endian float32 bytes."""
    if not vec:
        return None
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm > 0.0:
        normed = [float(x) / norm for x in vec]
    else:
        normed = [0.0 for _ in vec]
    return array("f", normed).tobytes()


def unpack_embedding(blob: bytes | None) -> array[float] | None:
    """Unpack little-endian float32 bytes into an array('f')."""
    if not blob:
        return None
    arr = array("f")
    arr.frombytes(blob)
    return arr


def _dot_normalized(
    q_blob: bytes,
    q_arr: array[float],
    valid_blobs: list[bytes],
    valid_arrays: list[array[float]],
) -> list[float]:
    np_mod = _get_np()
    if np_mod is not None:
        q_np = np_mod.frombuffer(q_blob, dtype=np_mod.float32).astype(np_mod.float64)
        mat = np_mod.vstack([np_mod.frombuffer(b, dtype=np_mod.float32).astype(np_mod.float64) for b in valid_blobs])
        dots = mat @ q_np
        return [float(v) for v in dots.tolist()]
    return [float(sum(a * b for a, b in zip(q_arr, d_arr))) for d_arr in valid_arrays]


def score_cosine_batch(
    query_vec: list[float],
    docs: list[DocRecord],
) -> dict[str, float]:
    """Compute cosine similarity between query_vec and stored unit-normalized embeddings."""
    scores: dict[str, float] = {d.doc_path: 0.0 for d in docs}
    q_blob = pack_embedding(query_vec)
    q_arr = unpack_embedding(q_blob)
    if q_blob is None or q_arr is None or not docs:
        return scores

    q_dims = len(q_arr)
    valid_paths: list[str] = []
    valid_blobs: list[bytes] = []
    valid_arrays: list[array[float]] = []

    for doc in docs:
        blob = doc.embedding_blob
        if not blob:
            continue
        if len(blob) % 4 != 0:
            raise EmbeddingMismatchError(
                f"Stored embedding dim 0 != query dim {q_dims} for {doc.doc_path}; "
                "run `aiwiki index` to re-embed."
            )
        d_arr = unpack_embedding(blob)
        assert d_arr is not None
        if len(d_arr) != q_dims:
            raise EmbeddingMismatchError(
                f"Stored embedding dim {len(d_arr)} != query dim {q_dims} "
                f"for {doc.doc_path}; run `aiwiki index` to re-embed."
            )
        valid_paths.append(doc.doc_path)
        valid_blobs.append(blob)
        valid_arrays.append(d_arr)

    if not valid_paths:
        return scores

    for path, val in zip(valid_paths, _dot_normalized(q_blob, q_arr, valid_blobs, valid_arrays)):
        scores[path] = val

    return scores


def score_section_cosine_batch(
    query_vec: list[float],
    sections: list[tuple[str, SectionRecord]],
) -> dict[tuple[str, str], float]:
    """Compute cosine similarity for sections with populated matching-dimension embeddings."""
    scores: dict[tuple[str, str], float] = {}
    q_blob = pack_embedding(query_vec)
    q_arr = unpack_embedding(q_blob)
    if q_blob is None or q_arr is None or not sections:
        return scores

    q_dims = len(q_arr)
    valid_keys: list[tuple[str, str]] = []
    valid_blobs: list[bytes] = []
    valid_arrays: list[array[float]] = []

    for doc_path, sec in sections:
        blob = sec.embedding_blob
        if not blob or len(blob) % 4 != 0:
            continue
        d_arr = unpack_embedding(blob)
        if d_arr is None or len(d_arr) != q_dims:
            continue
        valid_keys.append((doc_path, sec.section_key))
        valid_blobs.append(blob)
        valid_arrays.append(d_arr)

    if not valid_keys:
        return scores

    for key, val in zip(valid_keys, _dot_normalized(q_blob, q_arr, valid_blobs, valid_arrays)):
        scores[key] = val

    return scores
