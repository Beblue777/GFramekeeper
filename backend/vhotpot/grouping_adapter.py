"""On-device grouping adapter learned from the user's corrections."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from typing import Any, Optional

import numpy as np

MIN_SAME_LABELS = 6
MIN_DIFF_LABELS = 6
ADAPTER_VERSION = 5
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


def _valid_embedding(blob: Any, space: str) -> Optional[np.ndarray]:
    if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != 4 * SPACE_DIM[space]:
        return None
    vec = np.frombuffer(blob, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if np.isfinite(norm) and norm > 1e-8 else None


def _centroids(rows: list[Any]) -> dict[str, np.ndarray]:
    pool = _filter_clean_rows(rows) if rows and "det_score" in dict(rows[0]) else [dict(r) for r in rows]
    out: dict[str, np.ndarray] = {}
    for sp in SPACES:
        vecs = [v for row in pool if (v := _valid_embedding(row.get(SPACE_COL[sp]), sp)) is not None]
        if vecs:
            mean = np.mean(vecs, axis=0)
            if np.linalg.norm(mean) > 1e-8:
                out[sp] = _l2(mean)
    return out


def _actress_embs_by_space(
    conn: Any, actress_id: int, held_out: frozenset[int] = frozenset(), *,
    source_videos: Optional[set[int]] = None,
) -> dict[str, np.ndarray]:
    """Return multi-observation L2-normalized centroid per backbone space."""
    try:
        rows = conn.execute(
            """
            SELECT video_id, embedding, emb_w600k, emb_adaface,
                   det_score, sharpness, pose_yaw, pose_pitch, bbox_json,
                   occlusion_score, detector_kind
            FROM face_observations
            WHERE actress_id = ? AND eligible_cross_video = 1
            ORDER BY det_score DESC
            """,
            (actress_id,),
        ).fetchall()
    except Exception:
        rows = conn.execute(
            """
            SELECT video_id, embedding, emb_w600k, emb_adaface FROM face_observations
            WHERE actress_id = ? AND eligible_cross_video = 1
            ORDER BY det_score DESC
            """,
            (actress_id,),
        ).fetchall()
    usable = [r for r in rows if r["video_id"] not in held_out][:32]
    if source_videos is not None:
        source_videos.update(int(r["video_id"]) for r in usable if r["video_id"])
    return _centroids(usable)


def _video_embs_by_space(conn: Any, video_id: int) -> dict[str, np.ndarray]:
    """Return L2-normalized centroid per space, preferring the video's primary actress observations."""
    rows: list[Any] = []
    try:
        rows = conn.execute(
            """
            SELECT fo.embedding, fo.emb_w600k, fo.emb_adaface,
                   fo.det_score, fo.sharpness, fo.pose_yaw, fo.pose_pitch, fo.bbox_json,
                   fo.occlusion_score, fo.detector_kind
            FROM face_observations fo
            JOIN videos v ON v.id = fo.video_id
            WHERE fo.video_id = ? AND fo.eligible_cross_video = 1
              AND v.primary_actress_id IS NOT NULL
              AND fo.actress_id = v.primary_actress_id
            ORDER BY fo.det_score DESC LIMIT 16
            """,
            (video_id,),
        ).fetchall()
    except Exception:
        # Older observation schemas may lack quality columns. Keep the identity constraint.
        rows = conn.execute(
            """
            SELECT fo.embedding, fo.emb_w600k, fo.emb_adaface
            FROM face_observations fo JOIN videos v ON v.id = fo.video_id
            WHERE fo.video_id = ? AND fo.eligible_cross_video = 1
              AND fo.actress_id = v.primary_actress_id
            ORDER BY fo.det_score DESC LIMIT 16
            """,
            (video_id,),
        ).fetchall()
    return _centroids(rows)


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


def _review_video_ids(reason: str) -> tuple[int, int]:
    raw = reason.split("|vids=", 1)[1].split("|", 1)[0].split(" ", 1)[0]
    va, vb = map(int, raw.split(","))
    if va == vb or not (0 < va < 2**63 and 0 < vb < 2**63):
        raise ValueError("Invalid review video IDs")
    return va, vb


def _separation_video_id(reason: str) -> int:
    raw = reason.split("|vid=", 1)[1].split("|", 1)[0].split(" ", 1)[0]
    vid = int(raw)
    if not (0 < vid < 2**63):
        raise ValueError("Invalid separation video ID")
    return vid


def collect_training_pairs(conn: Any, *, holdout_calibration: bool = True) -> list[dict[str, Any]]:
    """Turn Same / Different / Split / Not this person / pins into space-tagged pairs.

    Calibration labels are held out of adapter training so the threshold sweep
    can score them without leakage. Never mixes AdaFace IR-101 and ArcFace W600K.
    """
    pairs: list[dict[str, Any]] = []
    actress_cache: dict[int, dict[str, np.ndarray]] = {}
    actress_videos: dict[int, set[int]] = {}
    video_cache: dict[int, dict[str, np.ndarray]] = {}
    owner_cache: dict[int, Optional[int]] = {}

    def _owner(vid: int) -> Optional[int]:
        if vid not in owner_cache:
            row = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (vid,)).fetchone()
            owner_cache[vid] = row[0] if row else None
        return owner_cache[vid]

    held_out: frozenset[int] = frozenset()
    if holdout_calibration and _table_exists(conn, "grouping_calibration_labels"):
        held_out = frozenset(int(v) for row in conn.execute(
            "SELECT video_a, video_b FROM grouping_calibration_labels WHERE label IN ('same', 'different')"
        ) for v in row)

    def _get_video(vid: int) -> dict[str, np.ndarray]:
        if vid not in video_cache:
            video_cache[vid] = _video_embs_by_space(conn, vid)
        return video_cache[vid]

    def _get_actress(aid: int) -> dict[str, np.ndarray]:
        if aid not in actress_cache:
            actress_videos[aid] = set()
            actress_cache[aid] = _actress_embs_by_space(conn, aid, held_out, source_videos=actress_videos[aid])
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
    seen_video_pairs: set[tuple[int, int]] = set()
    if _table_exists(conn, "borderline_suggestions"):
        for r in conn.execute(
            "SELECT actress_a, actress_b, status, reason FROM borderline_suggestions WHERE status IN ('same', 'different') "
            "ORDER BY COALESCE(resolved_at, created_at) DESC, id DESC"
        ):
            aa, ab = int(r["actress_a"]), int(r["actress_b"])
            if aa == ab:
                continue
            pkey = (min(aa, ab), max(aa, ab))
            if pkey in seen_actress_pairs:
                continue
            embs_a: dict[str, np.ndarray] = {}
            embs_b: dict[str, np.ndarray] = {}
            vpair: Optional[tuple[int, int]] = None
            sep_videos: Optional[tuple[int, ...]] = None
            reason_s = str(r["reason"] or "")
            if "|vids=" in reason_s:
                try:
                    va_i, vb_i = _review_video_ids(reason_s)
                    vpair = (min(va_i, vb_i), max(va_i, vb_i))
                    if vpair in seen_video_pairs or va_i in held_out or vb_i in held_out:
                        seen_actress_pairs.add(pkey)
                        continue
                    # Merging locks both primary credits. A later split invalidates the old
                    # positive even if the split used different representative videos.
                    owner_a, owner_b = _owner(va_i), _owner(vb_i)
                    if not owner_a or not owner_b:
                        continue
                    if r["status"] == "same" and owner_a != owner_b:
                        continue
                    if r["status"] == "different" and owner_a == owner_b and conn.execute(
                        "SELECT COUNT(*) FROM actresses WHERE id IN (?, ?)", (aa, ab)
                    ).fetchone()[0] < 2:
                        continue
                    embs_a = _get_video(va_i)
                    embs_b = _get_video(vb_i)
                except (ValueError, IndexError):
                    continue
            if vpair is None and "|vid=" in reason_s:
                try:
                    removed_vid = _separation_video_id(reason_s)
                    if removed_vid in held_out:
                        seen_actress_pairs.add(pkey)
                        continue
                    owner = _owner(removed_vid)
                    if not owner:
                        continue
                    # The removed clip now belongs to the singleton. Train against
                    # leftover faces on the original card, not the clip's new owner.
                    kept_aid = ab if owner == aa else aa if owner == ab else None
                    if kept_aid is None:
                        continue
                    embs_removed = _get_video(removed_vid)
                    embs_kept = _get_actress(kept_aid)
                    if owner == aa:
                        embs_a, embs_b = embs_removed, embs_kept
                    else:
                        embs_a, embs_b = embs_kept, embs_removed
                    sep_videos = (removed_vid,)
                    vpair = (removed_vid, removed_vid)
                except (ValueError, IndexError):
                    continue
            if vpair is None:
                embs_a, embs_b = _get_actress(aa), _get_actress(ab)
            if not embs_a or not embs_b:
                continue
            seen_actress_pairs.add(pkey)
            if vpair is not None:
                seen_video_pairs.add(vpair)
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
                item["video_ids"] = sep_videos or vpair or tuple(actress_videos[aa] | actress_videos[ab])

    if _table_exists(conn, "actress_exclusions"):
        for r in conn.execute(
            "SELECT actress_a, actress_b, reason FROM actress_exclusions WHERE reason = 'manual_separation'"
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
            pre_len = len(pairs)
            _emit_matching_space_pairs(
                pairs,
                embs_a,
                embs_b,
                same=False,
                source=str(r["reason"]),
            )
            for item in pairs[pre_len:]:
                item["entity_key"] = f"a:{pkey[0]}:{pkey[1]}"
                item["video_ids"] = tuple(actress_videos[aa] | actress_videos[ab])

    if _table_exists(conn, "actress_anchor_faces"):
        by_actress_space: dict[tuple[int, str], list[tuple[int, np.ndarray]]] = {}
        for r in conn.execute(
            """
            SELECT a.actress_id, fo.video_id, fo.embedding, fo.emb_w600k, fo.emb_adaface
            FROM actress_anchor_faces a
            JOIN face_observations fo ON fo.id = a.observation_id AND fo.actress_id = a.actress_id
            ORDER BY a.actress_id, a.id
            """
        ):
            if r["video_id"] in held_out:
                continue
            aid = int(r["actress_id"])
            for sp in SPACES:
                vec = _valid_embedding(r[SPACE_COL[sp]], sp)
                if vec is not None:
                    by_actress_space.setdefault((aid, sp), []).append((int(r["video_id"] or 0), vec))
        for (_aid, sp), embs in by_actress_space.items():
            # Cap pinned-anchor pairs per actress per space to avoid dominating the adapter.
            pin_pairs: set[tuple[int, int]] = set()
            emitted = 0
            for i in range(len(embs)):
                for j in range(i + 1, len(embs)):
                    if emitted >= 2:
                        break
                    vi, left = embs[i]
                    vj, right = embs[j]
                    key = (min(vi, vj), max(vi, vj))
                    if vi and vj and (vi == vj or key in seen_video_pairs or key in pin_pairs):
                        continue
                    if np.allclose(left, right, atol=1e-6):
                        continue
                    pairs.append({
                        "a": left,
                        "b": right,
                        "video_ids": tuple(v for v in key if v),
                        "same": True,
                        "space": sp,
                        "source": "pinned",
                        "entity_key": f"pin:{_aid}",
                    })
                    pin_pairs.add(key)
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
    """Choose validation groups by source overlap only, never by prediction results."""
    rng = np.random.default_rng(11)
    # Batch corrections often share a single reference. Holding out even one such
    # pair removes the whole batch from training, so prefer isolated examples.
    frequency = Counter(v for p in same + diff for v in set(p.get("video_ids", ())))
    hold_videos: set[int] = set()
    hold_entities: set[str] = set()
    hold: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for items in (same, diff):
        groups: dict[str, list[dict[str, Any]]] = {}
        for i, item in enumerate(items):
            key = str(item.get("entity_key") or f"idx:{item['same']}:{i}")
            groups.setdefault(key, []).append(item)
        keys = list(groups)
        rng.shuffle(keys)
        videos = {k: {v for p in groups[k] for v in p.get("video_ids", ())} for k in keys}
        cost = {k: sum(frequency[v] - 1 for v in videos[k]) for k in keys}
        target = max(2 if len(keys) >= 10 else 1, round(len(keys) * holdout_ratio))
        selected = 0
        for key in sorted(keys, key=cost.get):
            # Do not discard a batch just to round up the validation fraction.
            if selected >= target or (selected and (cost[key] or key in hold_entities)):
                candidates.extend(groups[key])
                continue
            hold.extend(groups[key])
            hold_entities.add(key)
            hold_videos.update(videos[key])
            selected += 1

    train = [p for p in candidates if str(p.get("entity_key")) not in hold_entities
             and hold_videos.isdisjoint(p.get("video_ids", ()))]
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
    status["training_pairs"] = len(train)
    status["validation_pairs"] = len(hold)
    status["overlapping_pairs_excluded"] = len(pairs) - len(train) - len(hold)
    sufficient = True
    for label, prefix, minimum in ((True, "same", MIN_SAME_LABELS), (False, "diff", MIN_DIFF_LABELS)):
        n_train = sum(p["same"] == label for p in train)
        n_hold = sum(p["same"] == label for p in hold)
        status[f"training_{prefix}"] = n_train
        status[f"validation_{prefix}"] = n_hold
        if n_train < minimum // 2 or n_hold == 0 or n_train + n_hold < minimum:
            sufficient = False
    if not sufficient:
        status["reason"] = "Need independent Same and Different examples for validation"
        return {"status": status, "weights": None}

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
        a, b = (np.asarray(p[k], dtype=np.float32).reshape(-1) for k in ("a", "b"))
        da, db = a.size, b.size
        if da != db or not da or SPACE_DIM.get(_pair_space(p), da) != da:
            skipped_mixed += 1
            continue
        if any(not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8 for v in (a, b)):
            continue
        by_space.setdefault(_pair_space(p), []).append({**p, "a": a, "b": b})

    models: dict[str, dict[str, Any]] = {}
    reasons = []
    any_active = False
    same_total = sum(1 for group in by_space.values() for p in group if p.get("same"))
    diff_total = sum(len(group) for group in by_space.values()) - same_total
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
    out.pop("feedback_snapshot", None)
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
    now = time.time()
    status = {"active": False, "reset": True, "reason": "Adapter reset", "feedback_snapshot": _feedback_snapshot(conn)}
    if _table_exists(conn, "grouping_adapter"):
        cols = {r[1] for r in conn.execute("PRAGMA table_info(grouping_adapter)").fetchall()}
        conn.execute("DELETE FROM grouping_adapter")
        if "dim" in cols:
            conn.execute(
                """
                INSERT INTO grouping_adapter (id, version, active, weights, status_json, updated_at, dim)
                VALUES (1, ?, 0, NULL, ?, ?, 0)
                """,
                (ADAPTER_VERSION, json.dumps(status), now),
            )
        else:
            conn.execute(
                """
                INSERT INTO grouping_adapter (id, version, active, weights, status_json, updated_at)
                VALUES (1, ?, 0, NULL, ?, ?)
                """,
                (ADAPTER_VERSION, json.dumps(status), now),
            )
    return _public_status(status)


def _feedback_snapshot(conn: Any) -> dict[str, list[Any]]:
    # A correction can replace a label in place or reassign one of its videos
    # without changing the newest timestamp. Hash only feedback metadata and
    # the referenced videos, never embeddings or unrelated catalogue rows.
    sources = {
        "borderline_suggestions": ("COALESCE(resolved_at, created_at), actress_a, actress_b, status, reason",
                                   "status IN ('same', 'different')"),
        "actress_exclusions": ("created_at, actress_a, actress_b, video_id", "reason = 'manual_separation'"),
        "actress_anchor_faces": ("created_at, actress_id, observation_id", "1"),
        "grouping_calibration_labels": ("created_at, video_a, video_b, label", "label IN ('same', 'different')"),
    }
    result = {}
    for table, (fields, predicate) in sources.items():
        if not _table_exists(conn, table):
            continue
        digest = hashlib.sha256()
        videos: set[int] = set()
        count, latest = 0, 0.0
        for row in conn.execute(f"SELECT {fields} FROM {table} WHERE {predicate} ORDER BY rowid"):
            count += 1
            latest = max(latest, float(row[0] or 0))
            digest.update(repr(tuple(row)).encode())
            reason_s = str(row[4]) if table == "borderline_suggestions" else ""
            if "|vids=" in reason_s:
                try:
                    videos.update(_review_video_ids(reason_s))
                except ValueError:
                    pass
            elif "|vid=" in reason_s:
                try:
                    videos.add(_separation_video_id(reason_s))
                except ValueError:
                    pass
        ids = sorted(videos)
        for i in range(0, len(ids), 500):
            batch = ids[i:i + 500]
            ph = ",".join("?" for _ in batch)
            for row in conn.execute(
                # A forced rescan can replace observations without changing the file signature.
                f"""SELECT v.id, v.primary_actress_id, v.face_scanned_sig,
                           (SELECT MAX(f.id) FROM face_observations f WHERE f.video_id = v.id)
                    FROM videos v WHERE v.id IN ({ph}) ORDER BY v.id""", batch
            ):
                digest.update(repr(tuple(row)).encode())
        result[table] = [count, latest, digest.hexdigest()]
    return result


def retrain_adapter(db: Any, *, force: bool = False) -> dict[str, Any]:
    """Train outside the write transaction. A concurrent correction or reset wins."""
    with db.read() as conn:
        row = conn.execute("SELECT updated_at, status_json FROM grouping_adapter ORDER BY updated_at DESC LIMIT 1").fetchone()
        previous = float(row[0]) if row else None
        status = json.loads(row[1]) if row else {}
        feedback = _feedback_snapshot(conn)
        if not force:
            if status.get("reset"):
                # Calibration is held out. It must not turn a deliberately reset adapter back on.
                saved = status.get("feedback_snapshot", {})
                changed = any(
                    (count > saved[name][0] or stamp > saved[name][1]) if name in saved else stamp > previous
                    for name, (count, stamp, _) in feedback.items() if name != "grouping_calibration_labels"
                )
            elif "feedback_snapshot" in status:
                changed = feedback != status["feedback_snapshot"] or status.get("version") != ADAPTER_VERSION
            else:
                changed = any(count for name, (count, _, _) in feedback.items() if name != "grouping_calibration_labels")
            if not changed:
                return {"retrained": False, "reason": "up_to_date"}
        pairs = collect_training_pairs(conn, holdout_calibration=True)

    trained = train_adapter(pairs)
    trained["status"]["feedback_snapshot"] = feedback
    with db.tx() as conn:
        current = conn.execute("SELECT MAX(updated_at) FROM grouping_adapter").fetchone()[0]
        if current != previous or _feedback_snapshot(conn) != feedback:
            return {"retrained": False, "reason": "feedback_changed"}
        saved = save_adapter(conn, trained)
    return {"retrained": True, "active": bool(saved.get("active")), "status": saved}


def maybe_retrain_adapter(db: Any) -> dict[str, Any]:
    """Grouping can continue with the previous adapter if training is unavailable."""
    try:
        return retrain_adapter(db)
    except Exception as exc:
        return {"retrained": False, "reason": f"error: {exc}"}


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
