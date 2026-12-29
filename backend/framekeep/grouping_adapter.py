"""On-device grouping adapter learned from the user's corrections."""

from __future__ import annotations

import json
import time
from typing import Any, Optional

import numpy as np

MIN_SAME_LABELS = 6
MIN_DIFF_LABELS = 6
ADAPTER_VERSION = 3
SPACES = ("adaface", "w600k", "sface")
SPACE_DIM = {"adaface": 512, "w600k": 512, "sface": 128}
SPACE_COL = {"adaface": "emb_adaface", "w600k": "emb_w600k", "sface": "embedding"}


def _l2(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _pair_space(pair: dict[str, Any]) -> str:
    sp = pair.get("space")
    if sp in SPACES:
        return str(sp)
    dim = int(np.asarray(pair["a"]).reshape(-1).shape[0])
    return f"dim{dim}"


def _filter_clean_rows(rows: list[Any]) -> list[dict[str, Any]]:
    from .grouping import _is_clean_saved_obs
    dicts = [dict(r) for r in rows]
    clean = [d for d in dicts if _is_clean_saved_obs(d)]
    return clean if clean else dicts


def _actress_embs_by_space(conn: Any, actress_id: int) -> dict[str, np.ndarray]:
    """Return multi-observation L2-normalized centroid per backbone space."""
    try:
        rows = conn.execute(
            """
            SELECT embedding, emb_w600k, emb_adaface,
                   det_score, sharpness, pose_yaw, pose_pitch, bbox_json,
                   occlusion_score, detector_kind
            FROM face_observations
            WHERE actress_id = ? AND eligible_cross_video = 1
            ORDER BY det_score DESC LIMIT 32
            """,
            (actress_id,),
        ).fetchall()
    except Exception:
        rows = conn.execute(
            """
            SELECT embedding, emb_w600k, emb_adaface FROM face_observations
            WHERE actress_id = ? AND eligible_cross_video = 1
            ORDER BY det_score DESC LIMIT 32
            """,
            (actress_id,),
        ).fetchall()
    pool = _filter_clean_rows(rows) if (rows and "det_score" in dict(rows[0])) else [dict(r) for r in rows]
    out: dict[str, np.ndarray] = {}
    for sp in SPACES:
        col = SPACE_COL[sp]
        vecs = [_l2(np.frombuffer(r[col], dtype=np.float32)) for r in pool if r.get(col)]
        if vecs:
            dim = vecs[0].shape[0]
            same_dim = [v for v in vecs if v.shape[0] == dim]
            if same_dim:
                out[sp] = _l2(np.mean(np.stack(same_dim, axis=0), axis=0))
    return out


def _video_embs_by_space(conn: Any, video_id: int) -> dict[str, np.ndarray]:
    try:
        rows = conn.execute(
            """
            SELECT embedding, emb_w600k, emb_adaface,
                   det_score, sharpness, pose_yaw, pose_pitch, bbox_json,
                   occlusion_score, detector_kind
            FROM face_observations
            WHERE video_id = ? AND eligible_cross_video = 1
            ORDER BY det_score DESC LIMIT 16
            """,
            (video_id,),
        ).fetchall()
    except Exception:
        rows = conn.execute(
            """
            SELECT embedding, emb_w600k, emb_adaface FROM face_observations
            WHERE video_id = ? AND eligible_cross_video = 1
            ORDER BY det_score DESC LIMIT 16
            """,
            (video_id,),
        ).fetchall()
    pool = _filter_clean_rows(rows) if (rows and "det_score" in dict(rows[0])) else [dict(r) for r in rows]
    out: dict[str, np.ndarray] = {}
    for sp in SPACES:
        col = SPACE_COL[sp]
        vecs = [_l2(np.frombuffer(r[col], dtype=np.float32)) for r in pool if r.get(col)]
        if vecs:
            dim = vecs[0].shape[0]
            same_dim = [v for v in vecs if v.shape[0] == dim]
            if same_dim:
                out[sp] = _l2(np.mean(np.stack(same_dim, axis=0), axis=0))
    return out


def _emit_matching_space_pairs(
    pairs: list[dict[str, Any]],
    embs_a: dict[str, np.ndarray],
    embs_b: dict[str, np.ndarray],
    *,
    same: bool,
    source: str,
) -> None:
    for sp in SPACES:
        ea, eb = embs_a.get(sp), embs_b.get(sp)
        if ea is None or eb is None or ea.shape != eb.shape:
            continue
        if np.allclose(ea, eb, atol=1e-6):
            continue
        pairs.append({"a": ea, "b": eb, "same": same, "space": sp, "source": source})


def collect_training_pairs(conn: Any, *, holdout_calibration: bool = True) -> list[dict[str, Any]]:
    """Turn Same / Different / Split / Not this person / vision_veto / pins into space-tagged pairs.

    Calibration labels are held out of adapter training so the threshold sweep
    can score them without leakage. Never mixes AdaFace IR-101 and ArcFace W600K.
    """
    pairs: list[dict[str, Any]] = []
    actress_cache: dict[int, dict[str, np.ndarray]] = {}

    def _get_actress(aid: int) -> dict[str, np.ndarray]:
        if aid not in actress_cache:
            actress_cache[aid] = _actress_embs_by_space(conn, aid)
        return actress_cache[aid]

    if not holdout_calibration and _table_exists(conn, "grouping_calibration_labels"):
        for r in conn.execute(
            "SELECT video_a, video_b, label FROM grouping_calibration_labels WHERE label IN ('same', 'different')"
        ):
            va, vb = int(r["video_a"]), int(r["video_b"])
            if va == vb:
                continue
            _emit_matching_space_pairs(
                pairs,
                _video_embs_by_space(conn, va),
                _video_embs_by_space(conn, vb),
                same=(r["label"] == "same"),
                source="calibration",
            )

    seen_actress_pairs: set[tuple[int, int]] = set()
    if _table_exists(conn, "borderline_suggestions"):
        for r in conn.execute(
            "SELECT actress_a, actress_b, status, reason FROM borderline_suggestions WHERE status IN ('same', 'different')"
        ):
            aa, ab = int(r["actress_a"]), int(r["actress_b"])
            if aa == ab:
                continue
            pkey = (min(aa, ab), max(aa, ab))
            if pkey in seen_actress_pairs:
                continue
            embs_a: dict[str, np.ndarray] = {}
            embs_b: dict[str, np.ndarray] = {}
            reason_s = str(r["reason"] or "")
            if "|vids=" in reason_s:
                try:
                    vid_part = reason_s.split("|vids=", 1)[1].split("|", 1)[0].split(" ", 1)[0]
                    va_s, vb_s = vid_part.split(",", 1)
                    va_i, vb_i = int(va_s), int(vb_s)
                    if va_i != vb_i:
                        embs_a = _video_embs_by_space(conn, va_i)
                        embs_b = _video_embs_by_space(conn, vb_i)
                except Exception:
                    embs_a = {}
                    embs_b = {}
            if not embs_a or not embs_b:
                embs_a, embs_b = _get_actress(aa), _get_actress(ab)
            if not embs_a or not embs_b:
                continue
            seen_actress_pairs.add(pkey)
            # Tag pairs with entity key so _stratified_split groups related pairs without leakage.
            pre_len = len(pairs)
            _emit_matching_space_pairs(
                pairs,
                embs_a,
                embs_b,
                same=(r["status"] == "same"),
                source="review",
            )
            for item in pairs[pre_len:]:
                item["entity_key"] = f"a:{pkey[0]}:{pkey[1]}"

    if _table_exists(conn, "actress_exclusions"):
        for r in conn.execute(
            "SELECT actress_a, actress_b, reason FROM actress_exclusions WHERE reason IN ('manual_separation', 'vision_veto')"
        ):
            aa, ab = int(r["actress_a"]), int(r["actress_b"])
            if aa == ab:
                continue
            pkey = (min(aa, ab), max(aa, ab))
            # Prevent double-counting & train/holdout leakage across borderline_suggestions + actress_exclusions.
            if pkey in seen_actress_pairs:
                continue
            embs_a, embs_b = _get_actress(aa), _get_actress(ab)
            if not embs_a or not embs_b:
                continue
            seen_actress_pairs.add(pkey)
            _emit_matching_space_pairs(
                pairs,
                embs_a,
                embs_b,
                same=False,
                source=str(r["reason"]),
            )

    if _table_exists(conn, "actress_anchor_faces"):
        by_actress_space: dict[tuple[int, str], list[np.ndarray]] = {}
        for r in conn.execute(
            """
            SELECT a.actress_id, fo.embedding, fo.emb_w600k, fo.emb_adaface
            FROM actress_anchor_faces a
            JOIN face_observations fo ON fo.id = a.observation_id
            """
        ):
            aid = int(r["actress_id"])
            for sp in SPACES:
                blob = r[SPACE_COL[sp]]
                if blob:
                    by_actress_space.setdefault((aid, sp), []).append(_l2(np.frombuffer(blob, dtype=np.float32)))
        for (_aid, sp), embs in by_actress_space.items():
            # Cap pinned-anchor pairs per actress per space to avoid dominating the adapter.
            emitted = 0
            for i in range(len(embs)):
                for j in range(i + 1, len(embs)):
                    if emitted >= 2:
                        break
                    if embs[i].shape != embs[j].shape or np.allclose(embs[i], embs[j], atol=1e-6):
                        continue
                    pairs.append({"a": embs[i], "b": embs[j], "same": True, "space": sp, "source": "pinned"})
                    emitted += 1
                if emitted >= 2:
                    break
    return pairs


def _pair_score(a: np.ndarray, b: np.ndarray, weights: Optional[np.ndarray]) -> float:
    if weights is None:
        return float(np.dot(_l2(a), _l2(b)))
    wa = _l2(a * weights)
    wb = _l2(b * weights)
    return float(np.dot(wa, wb))


def _stratified_split(
    same: list[dict[str, Any]],
    diff: list[dict[str, Any]],
    holdout_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group-aware stratified split so pairs from the same entity never leak between train and holdout."""
    rng = np.random.default_rng(11)

    def _split_bucket(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for i, item in enumerate(items):
            key = str(item.get("entity_key") or f"idx:{i}")
            groups.setdefault(key, []).append(item)
        keys = list(groups.keys())
        rng.shuffle(keys)
        n_hold_g = max(1, int(round(len(keys) * holdout_ratio)))
        if len(keys) >= 10:
            n_hold_g = max(2, n_hold_g)
        hold_k = set(keys[:n_hold_g])
        tr_out: list[dict[str, Any]] = []
        ho_out: list[dict[str, Any]] = []
        for k in keys:
            (ho_out if k in hold_k else tr_out).extend(groups[k])
        return tr_out, ho_out

    tr_s, ho_s = _split_bucket(same)
    tr_d, ho_d = _split_bucket(diff)
    train = tr_s + tr_d
    hold = ho_s + ho_d
    if not train:
        train = same + diff
    return train, hold


def _train_one_space(space: str, pairs: list[dict[str, Any]], *, holdout_ratio: float = 0.2) -> dict[str, Any]:
    same = [p for p in pairs if p["same"]]
    diff = [p for p in pairs if not p["same"]]
    dim = int(pairs[0]["a"].shape[0]) if pairs else 0
    status: dict[str, Any] = {
        "version": ADAPTER_VERSION,
        "space": space,
        "dim": dim,
        "same_labels": len(same),
        "diff_labels": len(diff),
        "active": False,
        "reason": "",
        "held_out_false_merges_adapter": None,
        "held_out_false_merges_baseline": None,
        "held_out_true_pairs_adapter": None,
        "held_out_true_pairs_baseline": None,
    }
    if len(same) < MIN_SAME_LABELS or len(diff) < MIN_DIFF_LABELS:
        status["reason"] = f"Need at least {MIN_SAME_LABELS} Same and {MIN_DIFF_LABELS} Different labels"
        return {"status": status, "weights": None}

    train, hold = _stratified_split(same, diff, holdout_ratio)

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
    raw_weights = (diff_var + 1e-3) / (same_var + 1e-3)
    raw_weights = np.clip(raw_weights, 0.6, 1.6).astype(np.float32)
    # Stronger L2 shrinkage toward 1.0 prevents 512-D overfitting on small label sets.
    n_train = max(1, ns + nd)
    alpha = float(min(1.0, n_train / (n_train + 50.0)))
    weights = np.clip((1.0 - alpha) + alpha * raw_weights, 0.6, 1.6).astype(np.float32)

    thresh = 0.54 if dim >= 512 else 0.62

    def _eval(use_adapter: bool) -> tuple[int, int, float]:
        fp = tp = 0
        pos_scores: list[float] = []
        neg_scores: list[float] = []
        w = weights if use_adapter else None
        for p in hold:
            score = _pair_score(p["a"], p["b"], w)
            pred_same = score >= thresh
            if p["same"]:
                pos_scores.append(score)
                if pred_same:
                    tp += 1
            else:
                neg_scores.append(score)
                if pred_same:
                    fp += 1
        margin = (
            (float(np.mean(pos_scores)) - float(np.mean(neg_scores)))
            if (pos_scores and neg_scores)
            else 0.0
        )
        return fp, tp, margin

    base_fp, base_tp, base_margin = _eval(False)
    adap_fp, adap_tp, adap_margin = _eval(True)
    hold_same = sum(1 for p in hold if p["same"])
    status["held_out_false_merges_baseline"] = base_fp
    status["held_out_false_merges_adapter"] = adap_fp
    status["held_out_true_pairs_baseline"] = base_tp
    status["held_out_true_pairs_adapter"] = adap_tp
    if adap_fp > base_fp:
        status["reason"] = "Held-out false merges rose versus no adapter"
        return {"status": status, "weights": None}
    if adap_tp < base_tp:
        status["reason"] = "Held-out true pairs dropped versus no adapter"
        return {"status": status, "weights": None}
    # Require strict improvement when baseline has errors; if baseline is already perfect
    # (0 FP, 100% TP), allow activation only when held-out separation margin does not regress.
    if (base_fp > 0 or base_tp < hold_same) and (adap_fp == base_fp and adap_tp == base_tp):
        status["reason"] = "No held-out improvement over unadapted embeddings"
        return {"status": status, "weights": None}
    if base_fp == 0 and base_tp == hold_same and adap_margin < base_margin - 0.01:
        status["reason"] = "Held-out separation margin regressed versus no adapter"
        return {"status": status, "weights": None}
    status["active"] = True
    status["reason"] = "Adapter validated on held-out labels"
    return {"status": status, "weights": weights}


def train_adapter(pairs: list[dict[str, Any]], *, holdout_ratio: float = 0.2) -> dict[str, Any]:
    """Train one adapter per backbone space (`adaface`, `w600k`, `sface`, or legacy `dimN`)."""
    by_space: dict[str, list[dict[str, Any]]] = {}
    skipped_mixed = 0
    for p in pairs:
        da = int(np.asarray(p["a"]).reshape(-1).shape[0])
        db = int(np.asarray(p["b"]).reshape(-1).shape[0])
        if da != db:
            skipped_mixed += 1
            continue
        by_space.setdefault(_pair_space(p), []).append(p)

    models: dict[str, dict[str, Any]] = {}
    reasons = []
    any_active = False
    same_total = sum(1 for p in pairs if p.get("same"))
    diff_total = sum(1 for p in pairs if not p.get("same"))
    for space, group in sorted(by_space.items()):
        trained = _train_one_space(space, group, holdout_ratio=holdout_ratio)
        models[space] = trained
        if trained["status"].get("active"):
            any_active = True
        reasons.append(f"{space}: {trained['status'].get('reason')}")

    weights_by_space: dict[str, np.ndarray] = {
        sp: models[sp]["weights"]
        for sp in models
        if models[sp].get("weights") is not None and models[sp]["status"].get("active")
    }
    weights_by_dim: dict[int, np.ndarray] = {}
    for sp, w in weights_by_space.items():
        d = int(w.shape[0])
        # Avoid silently overwriting adaface with w600k in legacy dim map; prefer adaface > w600k > sface.
        if d not in weights_by_dim or sp == "adaface":
            weights_by_dim[d] = w

    status: dict[str, Any] = {
        "version": ADAPTER_VERSION,
        "same_labels": same_total,
        "diff_labels": diff_total,
        "active": any_active,
        "reason": "; ".join(reasons) if reasons else "No usable training pairs",
        "spaces": {sp: models[sp]["status"] for sp in models},
        "dims": {str(models[sp]["status"]["dim"]): models[sp]["status"] for sp in models},
        "skipped_mixed_dim_pairs": skipped_mixed,
        "held_out_false_merges_adapter": None,
        "held_out_false_merges_baseline": None,
        "weights_by_space": {sp: [round(float(x), 6) for x in w.tolist()] for sp, w in weights_by_space.items()},
    }
    primary = weights_by_space.get("adaface")
    if primary is None:
        primary = weights_by_space.get("w600k")
    if primary is None and weights_by_space:
        primary = next(iter(weights_by_space.values()))
    return {
        "status": status,
        "weights": primary,
        "weights_by_dim": weights_by_dim,
        "weights_by_space": weights_by_space,
    }


def save_adapter(conn: Any, trained: dict[str, Any]) -> dict[str, Any]:
    status = dict(trained["status"])
    weights_by_space: dict[str, np.ndarray] = dict(trained.get("weights_by_space") or {})
    weights_by_dim: dict[int, np.ndarray] = dict(trained.get("weights_by_dim") or {})
    if weights_by_space and "weights_by_space" not in status:
        status["weights_by_space"] = {
            sp: [round(float(x), 6) for x in np.asarray(w, dtype=np.float32).tolist()]
            for sp, w in weights_by_space.items()
        }
    conn.execute("DELETE FROM grouping_adapter")
    now = time.time()
    if not weights_by_dim and weights_by_space:
        for sp, w in weights_by_space.items():
            arr = np.asarray(w, dtype=np.float32)
            d = int(arr.shape[0])
            if d not in weights_by_dim or sp == "adaface":
                weights_by_dim[d] = arr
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
        return _public_status(status)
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
    return _public_status(status)


def _public_status(status: dict[str, Any]) -> dict[str, Any]:
    out = dict(status)
    out.pop("weights_by_space", None)
    return out


def load_adapter(conn: Any) -> dict[str, Any]:
    empty = {
        "active": False,
        "weights": None,
        "weights_by_dim": {},
        "weights_by_space": {},
        "status": {"active": False, "reason": "No adapter trained"},
    }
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
    weights_by_space: dict[str, np.ndarray] = {}
    raw_by_space = status.get("weights_by_space")
    if isinstance(raw_by_space, dict):
        for sp, vals in raw_by_space.items():
            if isinstance(vals, list) and vals:
                weights_by_space[str(sp)] = np.asarray(vals, dtype=np.float32)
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
    if weights_by_space:
        active = True
    primary = weights_by_space.get("adaface")
    if primary is None:
        primary = weights_by_space.get("w600k")
    if primary is None:
        primary = weights_by_dim.get(512)
    if primary is None:
        primary = weights_by_dim.get(128, fallback)
    return {
        "active": active and bool(weights_by_space or weights_by_dim),
        "weights": primary,
        "weights_by_dim": weights_by_dim,
        "weights_by_space": weights_by_space,
        "status": _public_status(status),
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


def weights_for_space(adapter: dict[str, Any], space: str, dim: int) -> Optional[np.ndarray]:
    by_space = adapter.get("weights_by_space") or {}
    if by_space:
        w = by_space.get(space)
        if w is not None and int(np.asarray(w).shape[0]) == int(dim):
            return np.asarray(w, dtype=np.float32)
        # Never substitute a different 512-D backbone's adapter weights.
        if space in ("adaface", "w600k"):
            return None
        w_legacy = by_space.get(f"dim{dim}")
        if w_legacy is not None and int(np.asarray(w_legacy).shape[0]) == int(dim):
            return np.asarray(w_legacy, dtype=np.float32)
        return None
    # Legacy DB without weights_by_space: only apply if dim matches.
    return weights_for_dim(adapter, dim)


def apply_adapter(vec: np.ndarray, weights: Optional[np.ndarray]) -> np.ndarray:
    if weights is None or int(weights.shape[0]) != int(np.asarray(vec).reshape(-1).shape[0]):
        return _l2(vec)
    return _l2(np.asarray(vec, dtype=np.float32).reshape(-1) * weights)


def apply_adapter_for_vec(
    vec: np.ndarray,
    adapter: Optional[dict[str, Any]],
    *,
    space: Optional[str] = None,
) -> np.ndarray:
    if not adapter or not adapter.get("active"):
        return _l2(vec)
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    dim = int(arr.shape[0])
    if space:
        return apply_adapter(arr, weights_for_space(adapter, space, dim))
    if dim == 128:
        return apply_adapter(arr, weights_for_space(adapter, "sface", dim))
    by_space = adapter.get("weights_by_space") or {}
    if by_space and f"dim{dim}" in by_space:
        return apply_adapter(arr, by_space[f"dim{dim}"])
    if by_space:
        # Refuse to guess between adaface and w600k when space is unspecified.
        return _l2(arr)
    return apply_adapter(arr, weights_for_dim(adapter, dim))


def _table_exists(conn: Any, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (name,)).fetchone()
    return row is not None
