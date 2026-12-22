from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class Embedder:
    def __init__(self, model_name: str, device: str = "cpu"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("sentence-transformers is not installed.") from exc
        name, _, revision = model_name.partition("@")
        if name == DEFAULT_MODEL and not revision:
            revision = DEFAULT_REVISION
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Use model@commit for custom embeddings")
        self.revision = revision
        self.model = SentenceTransformer(
            name, revision=revision, device=device, trust_remote_code=False
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            ),
            dtype=np.float32,
        )


def save_index(directory: Path, ids: list[str], vectors: np.ndarray) -> None:
    if (
        vectors.ndim != 2
        or not ids
        or len(ids) != len(set(ids))
        or len(ids) != len(vectors)
        or not vectors.shape[1]
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Invalid embedding matrix or IDs")
    np.save(directory / "vectors.npy", vectors)
    (directory / "vector_ids.json").write_text(json.dumps(ids), encoding="utf-8")


def search_index(
    directory: Path, query: np.ndarray, limit: int
) -> list[tuple[str, float]]:
    vectors_path, ids_path = directory / "vectors.npy", directory / "vector_ids.json"
    if not vectors_path.exists() or not ids_path.exists():
        raise RuntimeError("This paper has no embedding index. Re-add it with --force.")
    vectors = np.load(vectors_path)
    ids = json.loads(ids_path.read_text(encoding="utf-8"))
    if (
        limit < 1
        or vectors.ndim != 2
        or vectors.shape != (len(ids), query.size)
        or query.ndim != 1
        or not np.isfinite(query).all()
    ):
        raise ValueError("Invalid query dimension, values or limit")
    scores = vectors @ query
    indices = np.argsort(-scores)[:limit]
    return [(ids[int(i)], float(scores[int(i)])) for i in indices]
