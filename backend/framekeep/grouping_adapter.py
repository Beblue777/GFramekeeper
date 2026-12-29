"""On-device grouping adapter learned from the user's corrections."""

from __future__ import annotations

import json
import time
from typing import Any, Optional

import numpy as np

MIN_SAME_LABELS = 6
MIN_DIFF_LABELS = 6
ADAPTER_VERSION = 2


def _l2(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def collect_training_pairs(conn: Any, *, holdout_calibration: bool = True) -> list[dict[str, Any]]:
    """Turn Same / Different / Split / Not this person / vision_veto / pins into pairs.

    Calibration labels are held out of adapter training so the threshold sweep
    can score them without leakage. Pass holdout_calibration=False only for tests
    that explicitly want those rows.
    """
    pairs: list[dict[str, Any]] = []

    def _video_emb(video_id: int) -> Optional[np.ndarray]:
        row = conn.execute(
            """
            SELECT embedding, emb_w600k, emb_adaface FROM face_observations
            WHERE video_id = ? AND eligible_cross_video = 1
            ORDER BY det_score DESC LIMIT 1
            """,
            (video_id,),
        ).fetchone()
        if not row:
            return None
        blob = row["emb_adaface"] or row["emb_w600k"] or row["embedding"]
        return _l2(np.frombuffer(blob, dtype=np.float32)) if blob else None

    if not holdout_calibration and _table_exists(conn, "grouping_calibration_labels"):
        for r in conn.execute(
            "SELECT video_a, video_b, label FROM grouping_calibration_labels WHERE label IN ('same', 'different')"
        ):
            ea, eb = _video_emb(int(r["video_a"])), _video_emb(int(r["video_b"]))
            if ea is not None and eb is not None and ea.shape == eb.shape:
                pairs.append({"a": ea, "b": eb, "same": r["label"] == "same", "source": "calibration"})

    if _table_exists(conn, "borderline_suggestions"):
        for r in conn.execute(
            "SELECT actress_a, actress_b, status FROM borderline_suggestions WHERE status IN ('same', 'different')"
        ):
            ea = _actress_emb(conn, int(r["actress_a"]))
            eb = _actress_emb(conn, int(r["actress_b"]))
            if ea is not None and eb is not None and ea.shape == eb.shape:
                pairs.append({"a": ea, "b": eb, "same": r["status"] == "same", "source": "review"})

    if _table_exists(conn, "actress_exclusions"):
        for r in conn.execute(
            "SELECT actress_a, actress_b, reason FROM actress_exclusions WHERE reason IN ('manual_separation', 'vision_veto')"
        ):
            ea = _actress_emb(conn, int(r["actress_a"]))
            eb = _actress_emb(conn, int(r["actress_b"]))
            if ea is not None and eb is not None and ea.shape == eb.shape:
                pairs.append({"a": ea, "b": eb, "same": False, "source": str(r["reason"])})

    if _table_exists(conn, "actress_anchor_faces"):
        by_actress: dict[int, list[np.ndarray]] = {}
        for r in conn.execute(
            """
            SELECT a.actress_id, fo.embedding, fo.emb_w600k, fo.emb_adaface
            FROM actress_anchor_faces a
            JOIN face_observations fo ON fo.id = a.observation_id
            """
        ):
            blob = r["emb_adaface"] or r["emb_w600k"] or r["embedding"]
            if blob:
                by_actress.setdefault(int(r["actress_id"]), []).append(_l2(np.frombuffer(blob, dtype=np.float32)))
        for embs in by_actress.values():
            for i in range(len(embs)):
                for j in range(i + 1, len(embs)):
                    if embs[i].shape == embs[j].shape:
                        pairs.append({"a": embs[i], "b": embs[j], "same": True, "source": "pinned"})
    return pairs


def _actress_emb(conn: Any, actress_id: int) -> Optional[np.ndarray]:
    row = conn.execute(
        """
        SELECT embedding, emb_w600k, emb_adaface FROM face_observations
        WHERE actress_id = ? AND eligible_cross_video = 1
        ORDER BY det_score DESC LIMIT 1
        """,
        (actress_id,),
    ).fetchone()
    if not row:
        return None
    blob = row["emb_adaface"] or row["emb_w600k"] or row["embedding"]
    return _l2(np.frombuffer(blob, dtype=np.float32)) if blob else None


def _pair_score(a: np.ndarray, b: np.ndarray, weights: Optional[np.ndarray]) -> float:
    if weights is None:
        return float(np.dot(_l2(a), _l2(b)))
    wa = _l2(a * weights)
    wb = _l2(b * weights)
    return float(np.dot(wa, wb))


def _train_one_dim(pairs: list[dict[str, Any]], *, holdout_ratio: float = 0.2) -> dict[str, Any]:
    same = [p for p in pairs if p["same"]]
    diff = [p for p in pairs if not p["same"]]
    dim = int(pairs[0]["a"].shape[0]) if pairs else 0
    status = {
        "version": ADAPTER_VERSION,
        "dim": dim,
        "same_labels": len(same),
        "diff_labels": len(diff),
        "active": False,
        "reason": "",
        "held_out_false_merges_adapter": None,
        "held_out_false_merges_baseline": None,
    }
    if len(same) < MIN_SAME_LABELS or len(diff) < MIN_DIFF_LABELS:
        status["reason"] = f"Need at least {MIN_SAME_LABELS} Same and {MIN_DIFF_LABELS} Different labels"
        return {"status": status, "weights": None}

    rng = np.random.default_rng(11)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n_hold = max(2, int(round(len(pairs) * holdout_ratio)))
    hold = [pairs[int(i)] for i in idx[:n_hold]]
    train = [pairs[int(i)] for i in idx[n_hold:]] or pairs

    same_var = np.zeros(dim, dtype=np.float32)
    diff_var = np.zeros(dim, dtype=np.float32)
    ns = nd = 0
    for p in train:
        if int(p["a"].shape[0]) != dim or int(p["b"].shape[0]) != dim:
            continue
        delta = np.abs(p["a"] - p["b"])
        if p["same"]:
            same_var += delta
            ns += 1
        else:
            diff_var += delta
            nd += 1
    same_var = same_var / float(max(1, ns))
    diff_var = diff_var / float(max(1, nd))
    weights = (diff_var + 1e-3) / (same_var + 1e-3)
    weights = np.clip(weights, 0.35, 2.8).astype(np.float32)

    def _false_merges(use_adapter: bool) -> int:
        fp = 0
        w = weights if use_adapter else None
        thresh = 0.54 if dim >= 512 else 0.62
        for p in hold:
            score = _pair_score(p["a"], p["b"], w)
            pred_same = score >= thresh
            if pred_same and not p["same"]:
                fp += 1
        return fp

    base_fp = _false_merges(False)
    adap_fp = _false_merges(True)
    status["held_out_false_merges_baseline"] = base_fp
    status["held_out_false_merges_adapter"] = adap_fp
    if adap_fp > base_fp:
        status["reason"] = "Held-out false merges rose versus no adapter"
        return {"status": status, "weights": None}
    status["active"] = True
    status["reason"] = "Adapter validated on held-out labels"
    return {"status": status, "weights": weights}


def train_adapter(pairs: list[dict[str, Any]], *, holdout_ratio: float = 0.2) -> dict[str, Any]:
    """Train one adapter per embedding dimension. Mixed 128/512 pairs never share a model."""
    by_dim: dict[int, list[dict[str, Any]]] = {}
    skipped_mixed = 0
    for p in pairs:
        da = int(np.asarray(p["a"]).reshape(-1).shape[0])
        db = int(np.asarray(p["b"]).reshape(-1).shape[0])
        if da != db:
            skipped_mixed += 1
            continue
        by_dim.setdefault(da, []).append(p)

    models: dict[int, dict[str, Any]] = {}
    reasons = []
    any_active = False
    same_total = sum(1 for p in pairs if p.get("same"))
    diff_total = sum(1 for p in pairs if not p.get("same"))
    for dim, group in sorted(by_dim.items()):
        trained = _train_one_dim(group, holdout_ratio=holdout_ratio)
        models[dim] = trained
        if trained["status"].get("active"):
            any_active = True
        reasons.append(f"{dim}D: {trained['status'].get('reason')}")

    status = {
        "version": ADAPTER_VERSION,
        "same_labels": same_total,
        "diff_labels": diff_total,
        "active": any_active,
        "reason": "; ".join(reasons) if reasons else "No usable training pairs",
        "dims": {str(dim): models[dim]["status"] for dim in models},
        "skipped_mixed_dim_pairs": skipped_mixed,
        "held_out_false_merges_adapter": None,
        "held_out_false_merges_baseline": None,
    }
    weights_by_dim = {
        dim: models[dim]["weights"]
        for dim in models
        if models[dim].get("weights") is not None and models[dim]["status"].get("active")
    }
    # Backward-compatible single weights field: prefer 512-D, else the only active dim.
    weights = None
    if 512 in weights_by_dim:
        weights = weights_by_dim[512]
    elif len(weights_by_dim) == 1:
        weights = next(iter(weights_by_dim.values()))
    return {"status": status, "weights": weights, "weights_by_dim": weights_by_dim}


def save_adapter(conn: Any, trained: dict[str, Any]) -> dict[str, Any]:
    status = dict(trained["status"])
    weights_by_dim = dict(trained.get("weights_by_dim") or {})
    conn.execute("DELETE FROM grouping_adapter")
    now = time.time()
    if not weights_by_dim and trained.get("weights") is not None:
        w = np.asarray(trained["weights"], dtype=np.float32)
        weights_by_dim[int(w.shape[0])] = w
    if not weights_by_dim:
        conn.execute(
            """
            INSERT INTO grouping_adapter (id, version, active, weights, status_json, updated_at, dim)
            VALUES (1, ?, 0, NULL, ?, ?, 0)
            """,
            (ADAPTER_VERSION, json.dumps(status), now),
        )
        return status
    row_id = 1
    for dim, weights in sorted(weights_by_dim.items()):
        conn.execute(
            """
            INSERT INTO grouping_adapter (id, version, active, weights, status_json, updated_at, dim)
            VALUES (?, ?, 1, ?, ?, ?, ?)
            """,
            (
                row_id,
                ADAPTER_VERSION,
                np.asarray(weights, dtype=np.float32).tobytes(),
                json.dumps(status),
                now,
                int(dim),
            ),
        )
        row_id += 1
    return status


def load_adapter(conn: Any) -> dict[str, Any]:
    empty = {"active": False, "weights": None, "weights_by_dim": {}, "status": {"active": False, "reason": "No adapter trained"}}
    if not _table_exists(conn, "grouping_adapter"):
        return empty
    cols = {r[1] for r in conn.execute("PRAGMA table_info(grouping_adapter)").fetchall()}
    if "dim" in cols:
        rows = conn.execute("SELECT version, active, weights, status_json, dim FROM grouping_adapter ORDER BY id").fetchall()
    else:
        rows = conn.execute("SELECT version, active, weights, status_json, 0 AS dim FROM grouping_adapter ORDER BY id").fetchall()
    if not rows:
        return empty
    status = json.loads(rows[0]["status_json"] or "{}")
    weights_by_dim: dict[int, np.ndarray] = {}
    active = False
    fallback = None
    version = ADAPTER_VERSION
    for row in rows:
        version = int(row["version"] or ADAPTER_VERSION)
        if not row["weights"]:
            continue
        vec = np.frombuffer(row["weights"], dtype=np.float32)
        dim = int(row["dim"] or vec.shape[0])
        if dim <= 0:
            dim = int(vec.shape[0])
        if bool(row["active"]):
            weights_by_dim[dim] = vec
            active = True
            fallback = vec
    primary = weights_by_dim.get(512)
    if primary is None:
        primary = weights_by_dim.get(128, fallback)
    return {
        "active": active and bool(weights_by_dim),
        "weights": primary,
        "weights_by_dim": weights_by_dim,
        "status": status,
        "version": version,
    }


def reset_adapter(conn: Any) -> dict[str, Any]:
    if _table_exists(conn, "grouping_adapter"):
        conn.execute("DELETE FROM grouping_adapter")
    return {"active": False, "reason": "Adapter reset"}


def weights_for_dim(adapter: dict[str, Any], dim: int) -> Optional[np.ndarray]:
    by_dim = adapter.get("weights_by_dim") or {}
    if dim in by_dim:
        return by_dim[dim]
    weights = adapter.get("weights")
    if weights is not None and int(np.asarray(weights).shape[0]) == int(dim):
        return np.asarray(weights, dtype=np.float32)
    return None


def apply_adapter(vec: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    if weights is None or int(weights.shape[0]) != int(np.asarray(vec).reshape(-1).shape[0]):
        return _l2(vec)
    return _l2(np.asarray(vec, dtype=np.float32).reshape(-1) * weights)


def apply_adapter_for_vec(vec: np.ndarray, adapter: Optional[dict[str, Any]]) -> np.ndarray:
    if not adapter or not adapter.get("active"):
        return _l2(vec)
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    return apply_adapter(arr, weights_for_dim(adapter, int(arr.shape[0])))


def _table_exists(conn: Any, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (name,)).fetchone()
    return row is not None
