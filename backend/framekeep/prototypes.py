"""Multi-prototype actress profiles for makeup, era, lighting, and pose."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

MAX_PROTOTYPES = 5
MIN_PROTOTYPE_SPLIT = 0.42
CONSENSUS_SECOND_MIN = 0.46
CONSENSUS_SLACK = 0.04


def _l2(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def build_prototypes(
    embeddings: np.ndarray,
    *,
    pinned_mask: Optional[np.ndarray] = None,
    max_k: int = MAX_PROTOTYPES,
    return_indices: bool = False,
) -> Any:
    """Return up to max_k L2-normalized diverse prototypes. Pinned rows seed the set.

    When `return_indices=True`, returns `(prototypes, chosen_indices)` so callers
    can persist matching crop asset references.
    """
    mat = np.asarray(embeddings, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    if len(mat) == 0:
        empty = np.zeros((0, 0), dtype=np.float32)
        return (empty, []) if return_indices else empty
    mat = np.stack([_l2(row) for row in mat], axis=0)
    k = int(min(max_k, max(1, len(mat))))
    chosen: list[int] = []
    # Map pinned indices directly instead of argmax lookup (handles exact duplicates cleanly).
    if pinned_mask is not None and len(pinned_mask) == len(mat):
        for i, flag in enumerate(pinned_mask):
            if flag and i not in chosen:
                chosen.append(i)
                if len(chosen) >= max_k:
                    break
    centroid = _l2(np.mean(mat, axis=0))
    medoid_idx = int(np.argmax(mat @ centroid))
    # Always place medoid at proto[0] when not already pinned; keep pinned items after or insert medoid first.
    if not chosen:
        chosen.append(medoid_idx)
    elif medoid_idx not in chosen:
        if len(chosen) < max_k:
            chosen.insert(0, medoid_idx)
        else:
            chosen[0] = medoid_idx
    elif chosen[0] != medoid_idx:
        chosen.remove(medoid_idx)
        chosen.insert(0, medoid_idx)
    # Precompute pairwise similarity for neighbor support gate on larger groups.
    gram = (mat @ mat.T) if len(mat) >= 6 else None
    while len(chosen) < k:
        sims = mat @ mat[chosen].T
        nearest = np.max(sims, axis=1)
        # Mask already chosen indices so argmin always inspects remaining candidates.
        masked_nearest = nearest.copy()
        for ci in chosen:
            masked_nearest[ci] = 2.0
        # Gate farthest-point additions with a cohesion floor so single outlier crops cannot become Prototype #2!
        cent_sims = mat @ centroid
        valid = np.flatnonzero(
            (masked_nearest <= (1.0 - MIN_PROTOTYPE_SPLIT))
            & (cent_sims >= 0.35)
        )
        if valid.size == 0:
            break
        if gram is not None:
            # Require >= 2 peers within 0.65 (including self) so isolated mislabeled crops are rejected.
            supported = [
                int(vi) for vi in valid
                if int(np.count_nonzero(gram[int(vi)] >= 0.65)) >= 2
            ]
            if not supported:
                break
            nxt = min(supported, key=lambda idx: float(masked_nearest[idx]))
        else:
            nxt = int(valid[int(np.argmin(masked_nearest[valid]))])
        if nxt in chosen:
            break
        chosen.append(nxt)
    out = mat[chosen]
    return (out, chosen) if return_indices else out


def prototype_similarity(query: np.ndarray, prototypes: np.ndarray) -> float:
    """Best prototype cosine. Callers that merge identities must use consensus instead."""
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
    """True consensus: a single lucky prototype cannot carry a merge.

    When both sides have 2+ prototypes, the second-best pair must also agree.
    A one-prototype side still cannot beat the other side's centroid by more
    than CONSENSUS_SLACK.
    """
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return 0.0
    left = np.asarray(a, dtype=np.float32)
    right = np.asarray(b, dtype=np.float32)
    if left.ndim == 1:
        left = left.reshape(1, -1)
    if right.ndim == 1:
        right = right.reshape(1, -1)
    if left.shape[1] != right.shape[1]:
        return 0.0
    sims = left @ right.T
    best = float(np.max(sims))
    left_cent = _l2(np.mean(left, axis=0))
    right_cent = _l2(np.mean(right, axis=0))
    centroid = float(np.dot(left_cent, right_cent))
    if len(left) >= 2 and len(right) >= 2:
        flat = np.sort(sims.reshape(-1))
        second = float(flat[-2]) if flat.size >= 2 else best
        if second < CONSENSUS_SECOND_MIN:
            return min(best, centroid, second)
        return min(best, max(second, centroid))
    # One prototype may not outrun the centroid match.
    return min(best, centroid + CONSENSUS_SLACK)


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


def load_prototype_matrix(conn: Any, actress_id: int) -> Optional[np.ndarray]:
    rows = load_actress_prototypes(conn, actress_id)
    if not rows:
        return None
    mats = [np.asarray(r["embedding"], dtype=np.float32).reshape(-1) for r in rows]
    dim = mats[0].shape[0]
    mats = [m for m in mats if m.shape[0] == dim]
    if not mats:
        return None
    return np.stack([_l2(m) for m in mats], axis=0)


def _table_exists(conn: Any, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (name,)).fetchone()
    return row is not None
