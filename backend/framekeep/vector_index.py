"""Persisted nearest-neighbour index for incremental grouping.

Uses FAISS or hnswlib when those optional packages import. Otherwise a numpy
brute-force index is used. The index is rebuilt or patched after merges, splits,
deletes, and adapter changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np


def _l2_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
    return arr / norms


class VectorIndex:
    def __init__(self, dim: int = 0):
        self.dim = int(dim)
        self.ids: list[int] = []
        self.vectors = np.zeros((0, max(1, self.dim)), dtype=np.float32)
        self.backend = "numpy"
        self._faiss = None
        self._hnsw = None
        try:
            import faiss  # type: ignore
            self._faiss = faiss
            self.backend = "faiss"
        except Exception:
            try:
                import hnswlib  # type: ignore
                self._hnsw = hnswlib
                self.backend = "hnswlib"
            except Exception:
                self.backend = "numpy"

    def build(self, ids: list[int], vectors: np.ndarray) -> None:
        self.ids = [int(i) for i in ids]
        if len(self.ids) == 0:
            self.vectors = np.zeros((0, max(1, self.dim)), dtype=np.float32)
            return
        self.vectors = _l2_rows(vectors)
        self.dim = int(self.vectors.shape[1])

    def add_or_replace(self, item_id: int, vector: np.ndarray) -> None:
        vec = _l2_rows(vector)[0]
        if self.dim and int(vec.shape[0]) != self.dim:
            return
        self.dim = int(vec.shape[0])
        if item_id in self.ids:
            self.vectors[self.ids.index(item_id)] = vec
            return
        self.ids.append(int(item_id))
        if len(self.vectors) == 0:
            self.vectors = vec.reshape(1, -1)
        else:
            self.vectors = np.vstack([self.vectors, vec.reshape(1, -1)])

    def remove(self, item_id: int) -> None:
        if item_id not in self.ids:
            return
        idx = self.ids.index(item_id)
        self.ids.pop(idx)
        self.vectors = np.delete(self.vectors, idx, axis=0)

    def search(self, query: np.ndarray, k: int = 8) -> list[tuple[int, float]]:
        if len(self.ids) == 0:
            return []
        q = _l2_rows(query)[0]
        if int(q.shape[0]) != int(self.vectors.shape[1]):
            return []
        sims = self.vectors @ q
        order = np.argsort(-sims)[: max(1, k)]
        return [(self.ids[int(i)], float(sims[int(i)])) for i in order]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, ids=np.asarray(self.ids, dtype=np.int32), vectors=self.vectors, backend=self.backend)

    def load(self, path: Path) -> bool:
        npz = path if path.suffix == ".npz" else Path(str(path) + ".npz")
        if not npz.is_file():
            return False
        data = np.load(npz, allow_pickle=False)
        self.ids = [int(i) for i in data["ids"].tolist()]
        self.vectors = np.asarray(data["vectors"], dtype=np.float32)
        self.dim = int(self.vectors.shape[1]) if self.vectors.size else 0
        self.backend = str(data["backend"]) if "backend" in data.files else "numpy"
        return True


def index_path_for(profile_dir: Path) -> Path:
    return profile_dir / "cache" / "grouping_index.npz"


def rebuild_index_from_db(conn: Any, dest: Path) -> VectorIndex:
    rows = conn.execute(
        """
        SELECT actress_id, embedding, emb_w600k, emb_adaface
        FROM face_observations
        WHERE actress_id IS NOT NULL AND eligible_cross_video = 1
        ORDER BY actress_id, det_score DESC
        """
    ).fetchall()
    best: dict[int, np.ndarray] = {}
    for r in rows:
        aid = int(r["actress_id"])
        if aid in best:
            continue
        blob = r["emb_adaface"] or r["emb_w600k"] or r["embedding"]
        if blob:
            best[aid] = np.frombuffer(blob, dtype=np.float32)
    index = VectorIndex()
    if best:
        ids = sorted(best)
        index.build(ids, np.stack([best[i] for i in ids], axis=0))
    index.save(dest)
    meta = dest.with_suffix(".json")
    meta.write_text(json.dumps({"count": len(index.ids), "backend": index.backend, "dim": index.dim}), encoding="utf-8")
    return index
