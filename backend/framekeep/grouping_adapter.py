"""On-device grouping adapter learned from the user's corrections."""

from __future__ import annotations

import json
import time
from typing import Any, Optional

import numpy as np

MIN_SAME_LABELS = 6
MIN_DIFF_LABELS = 6
ADAPTER_VERSION = 1


def _l2(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def collect_training_pairs(conn: Any) -> list[dict[str, Any]]:
    """Turn Same / Different / Split / Not this person / vision_veto / pins / calibration into pairs."""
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

    if _table_exists(conn, "grouping_calibration_labels"):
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


def train_adapter(pairs: list[dict[str, Any]], *, holdout_ratio: float = 0.2) -> dict[str, Any]:
    same = [p for p in pairs if p["same"]]
    diff = [p for p in pairs if not p["same"]]
    status = {
        "version": ADAPTER_VERSION,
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

    dim = int(train[0]["a"].shape[0])
    same_var = np.zeros(dim, dtype=np.float32)
    diff_var = np.zeros(dim, dtype=np.float32)
    ns = nd = 0
    for p in train:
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
        for p in hold:
            score = _pair_score(p["a"], p["b"], w)
            # Conservative threshold: treat high similarity as a predicted merge.
            pred_same = score >= 0.54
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


def save_adapter(conn: Any, trained: dict[str, Any]) -> dict[str, Any]:
    status = dict(trained["status"])
    weights = trained.get("weights")
    conn.execute("DELETE FROM grouping_adapter")
    conn.execute(
        """
        INSERT INTO grouping_adapter (id, version, active, weights, status_json, updated_at)
        VALUES (1, ?, ?, ?, ?, ?)
        """,
        (
            ADAPTER_VERSION,
            1 if status.get("active") else 0,
            weights.astype(np.float32).tobytes() if weights is not None else None,
            json.dumps(status),
            time.time(),
        ),
    )
    return status


def load_adapter(conn: Any) -> dict[str, Any]:
    if not _table_exists(conn, "grouping_adapter"):
        return {"active": False, "weights": None, "status": {"active": False, "reason": "No adapter trained"}}
    row = conn.execute("SELECT version, active, weights, status_json FROM grouping_adapter WHERE id = 1").fetchone()
    if not row:
        return {"active": False, "weights": None, "status": {"active": False, "reason": "No adapter trained"}}
    status = json.loads(row["status_json"] or "{}")
    weights = np.frombuffer(row["weights"], dtype=np.float32) if row["weights"] else None
    return {"active": bool(row["active"]) and weights is not None, "weights": weights, "status": status, "version": int(row["version"])}


def reset_adapter(conn: Any) -> dict[str, Any]:
    if _table_exists(conn, "grouping_adapter"):
        conn.execute("DELETE FROM grouping_adapter")
    return {"active": False, "reason": "Adapter reset"}


def apply_adapter(vec: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    if weights is None or int(weights.shape[0]) != int(vec.shape[0]):
        return _l2(vec)
    return _l2(np.asarray(vec, dtype=np.float32) * weights)


def _table_exists(conn: Any, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (name,)).fetchone()
    return row is not None
