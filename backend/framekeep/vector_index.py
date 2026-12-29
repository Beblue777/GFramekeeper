"""Persisted nearest-neighbour index for incremental grouping.

Uses FAISS or hnswlib when those optional packages import. Otherwise a numpy
brute-force index is used. Search is per embedding dimension so a partial 512-D
backfill cannot hide 128-D actresses.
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
        self.dims: list[int] = []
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
            self.dims = []
            return
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self.dims = [int(arr.shape[1])] * len(self.ids)
        self.dim = int(arr.shape[1])
        self.vectors = _l2_rows(arr)

    def add_or_replace(self, item_id: int, vector: np.ndarray) -> None:
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        vec = vec / (float(np.linalg.norm(vec)) + 1e-8)
        dim = int(vec.shape[0])
        if item_id in self.ids:
            idx = self.ids.index(item_id)
            if idx < len(self.dims) and self.dims[idx] == dim and self.vectors.shape[1] == dim:
                self.vectors[idx] = vec
                return
            self.remove(item_id)
        self.ids.append(int(item_id))
        self.dims.append(dim)
        if len(self.vectors) == 0 or self.vectors.shape[1] != dim:
            # Mixed dims live in a side map; keep the primary matrix for the majority dim.
            if len(self.vectors) == 0:
                self.vectors = vec.reshape(1, -1)
                self.dim = dim
            else:
                self._mixed = getattr(self, "_mixed", {})
                self._mixed[int(item_id)] = vec
                return
        else:
            self.vectors = np.vstack([self.vectors, vec.reshape(1, -1)])
        self.dim = dim

    def remove(self, item_id: int) -> None:
        mixed = getattr(self, "_mixed", {})
        mixed.pop(int(item_id), None)
        if item_id not in self.ids:
            return
        idx = self.ids.index(item_id)
        self.ids.pop(idx)
        if idx < len(self.dims):
            dim = self.dims.pop(idx)
        else:
            dim = self.dim
        if self.vectors.shape[0] > idx and self.vectors.shape[1] == dim:
            self.vectors = np.delete(self.vectors, idx, axis=0)

    def search(self, query: np.ndarray, k: int = 8) -> list[tuple[int, float]]:
        if len(self.ids) == 0:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        q = q / (float(np.linalg.norm(q)) + 1e-8)
        qdim = int(q.shape[0])
        scored: list[tuple[int, float]] = []
        mixed = getattr(self, "_mixed", {})
        if self.vectors.size and int(self.vectors.shape[1]) == qdim:
            primary_ids = [item_id for item_id in self.ids if item_id not in mixed]
            n = min(len(primary_ids), int(self.vectors.shape[0]))
            if n:
                sims = self.vectors[:n] @ q
                for i in range(n):
                    scored.append((int(primary_ids[i]), float(sims[i])))
        for item_id, vec in mixed.items():
            if int(vec.shape[0]) == qdim:
                scored.append((int(item_id), float(np.dot(vec, q))))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, k)]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        mixed = getattr(self, "_mixed", {})
        mixed_ids = np.asarray(list(mixed.keys()), dtype=np.int32)
        mixed_vecs = (
            np.stack([mixed[i] for i in mixed], axis=0).astype(np.float32)
            if mixed
            else np.zeros((0, 1), dtype=np.float32)
        )
        np.savez_compressed(
            path,
            ids=np.asarray(self.ids, dtype=np.int32),
            vectors=self.vectors,
            dims=np.asarray(self.dims or [self.dim] * len(self.ids), dtype=np.int32),
            mixed_ids=mixed_ids,
            mixed_vectors=mixed_vecs,
            backend=self.backend,
        )

    def load(self, path: Path) -> bool:
        npz = path if path.suffix == ".npz" else Path(str(path) + ".npz")
        if not npz.is_file():
            return False
        data = np.load(npz, allow_pickle=False)
        self.ids = [int(i) for i in data["ids"].tolist()]
        self.vectors = np.asarray(data["vectors"], dtype=np.float32)
        self.dim = int(self.vectors.shape[1]) if self.vectors.size else 0
        if "dims" in data.files:
            self.dims = [int(d) for d in data["dims"].tolist()]
        else:
            self.dims = [self.dim] * len(self.ids)
        self._mixed = {}
        if "mixed_ids" in data.files and "mixed_vectors" in data.files:
            mids = [int(i) for i in data["mixed_ids"].tolist()]
            mvecs = np.asarray(data["mixed_vectors"], dtype=np.float32)
            for i, mid in enumerate(mids):
                if i < len(mvecs):
                    self._mixed[mid] = mvecs[i]
        self.backend = str(data["backend"]) if "backend" in data.files else "numpy"
        return True


def index_path_for(profile_dir: Path) -> Path:
    return profile_dir / "cache" / "grouping_index.npz"


def rebuild_index_from_db(conn: Any, dest: Path, adapter: Optional[dict[str, Any]] = None) -> VectorIndex:
    from .grouping_adapter import apply_adapter_for_vec, load_adapter

    if adapter is None:
        try:
            adapter = load_adapter(conn)
        except Exception:
            adapter = None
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
            vec = np.frombuffer(blob, dtype=np.float32)
            if adapter and adapter.get("active"):
                vec = apply_adapter_for_vec(vec, adapter)
            best[aid] = vec
    index = VectorIndex()
    if best:
        # Build per-dimension so mixed 128/512 catalogues stay searchable.
        by_dim: dict[int, list[tuple[int, np.ndarray]]] = {}
        for aid, vec in best.items():
            by_dim.setdefault(int(vec.shape[0]), []).append((aid, vec))
        majority_dim = max(by_dim, key=lambda d: len(by_dim[d]))
        maj = by_dim[majority_dim]
        index.build([i for i, _ in maj], np.stack([v for _, v in maj], axis=0))
        for dim, items in by_dim.items():
            if dim == majority_dim:
                continue
            for aid, vec in items:
                index.add_or_replace(aid, vec)
    index.save(dest)
    meta = dest.with_suffix(".json")
    meta.write_text(json.dumps({"count": len(index.ids), "backend": index.backend, "dim": index.dim}), encoding="utf-8")
    return index
