"""Multi-prototype actress profiles for makeup, era, lighting, and pose."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

MAX_PROTOTYPES = 5
MIN_PROTOTYPE_SPLIT = 0.42


def _l2(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def build_prototypes(
    embeddings: np.ndarray,
    *,
    pinned_mask: Optional[np.ndarray] = None,
    max_k: int = MAX_PROTOTYPES,
) -> np.ndarray:
    """Return up to max_k L2-normalized prototypes. Pinned rows seed the set."""
    mat = np.asarray(embeddings, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    if len(mat) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    mat = np.stack([_l2(row) for row in mat], axis=0)
    seeds: list[np.ndarray] = []
    if pinned_mask is not None and len(pinned_mask) == len(mat):
        for i, flag in enumerate(pinned_mask):
            if flag:
                seeds.append(mat[i])
    k = int(min(max_k, max(1, len(mat))))
    if len(mat) <= k and not seeds:
        return mat
    # Greedy farthest-point medoids, starting from pinned seeds when present.
    chosen: list[int] = []
    if seeds:
        for seed in seeds[:max_k]:
            sims = mat @ seed
            idx = int(np.argmax(sims))
            if idx not in chosen:
                chosen.append(idx)
    if not chosen:
        chosen.append(int(np.argmax(np.linalg.norm(mat, axis=1))))
    while len(chosen) < k:
        sims = mat @ mat[chosen].T
        nearest = np.max(sims, axis=1)
        nxt = int(np.argmin(nearest))
        if nxt in chosen or float(nearest[nxt]) > (1.0 - MIN_PROTOTYPE_SPLIT):
            break
        chosen.append(nxt)
    return mat[chosen]


def prototype_similarity(query: np.ndarray, prototypes: np.ndarray) -> float:
    if prototypes is None or len(prototypes) == 0:
        return 0.0
    q = _l2(query)
    proto = np.asarray(prototypes, dtype=np.float32)
    if proto.ndim == 1:
        proto = proto.reshape(1, -1)
    if proto.shape[1] != q.shape[0]:
        return 0.0
    return float(np.max(proto @ q))


def consensus_prototype_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Best prototype match, but require a second prototype agreement when both sides have 2+."""
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return 0.0
    sims = np.asarray(a, dtype=np.float32) @ np.asarray(b, dtype=np.float32).T
    best = float(np.max(sims))
    if len(a) >= 2 and len(b) >= 2:
        flat = np.sort(sims.reshape(-1))
        second = float(flat[-2]) if flat.size >= 2 else best
        # One lucky prototype cannot bridge two people.
        return min(best, max(second, best - 0.08))
    return best


def persist_actress_prototypes(conn: Any, actress_id: int, prototypes: np.ndarray, crops: Optional[list[str]] = None) -> None:
    conn.execute("DELETE FROM actress_prototypes WHERE actress_id = ?", (actress_id,))
    for i, proto in enumerate(np.asarray(prototypes, dtype=np.float32)):
        crop = None
        if crops and i < len(crops):
            crop = crops[i]
        conn.execute(
            """
            INSERT INTO actress_prototypes (actress_id, proto_index, embedding, crop_asset_rel, created_at)
            VALUES (?, ?, ?, ?, strftime('%s','now'))
            """,
            (actress_id, i, _l2(proto).astype(np.float32).tobytes(), crop),
        )


def load_actress_prototypes(conn: Any, actress_id: int) -> list[dict[str, Any]]:
    if not _table_exists(conn, "actress_prototypes"):
        return []
    rows = conn.execute(
        "SELECT proto_index, embedding, crop_asset_rel FROM actress_prototypes WHERE actress_id = ? ORDER BY proto_index",
        (actress_id,),
    ).fetchall()
    out = []
    for r in rows:
        out.append({
            "proto_index": int(r["proto_index"]),
            "embedding": np.frombuffer(r["embedding"], dtype=np.float32),
            "crop_asset_rel": r["crop_asset_rel"],
        })
    return out


def _table_exists(conn: Any, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (name,)).fetchone()
    return row is not None
