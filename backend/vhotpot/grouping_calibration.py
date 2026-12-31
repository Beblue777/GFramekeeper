"""In-app grouping calibration: sample pairs, store labels, sweep thresholds."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import ConfigStore
from .db import ProfileDatabase
from .grouping import _bytes_to_emb, auto_group_saved_faces


DEFAULT_THRESHOLDS = {
    "strong_single_merge_cos": 0.62,
    "folder_coherent_max_min": 0.55,
    "seq_exact_max_min": 0.52,
    "graph_edge_min_sface": 0.62,
    "graph_edge_min_512": 0.50,
    "incremental_match_cos": 0.62,
    "incremental_match_cos_512": 0.54,
}


def list_calibration_labels(conn: Any) -> list[dict[str, Any]]:
    if not _table_exists(conn, "grouping_calibration_labels"):
        return []
    rows = conn.execute(
        """
        SELECT id, video_a, video_b, actress_a, actress_b, label, score, crop_a, crop_b, created_at
        FROM grouping_calibration_labels
        ORDER BY id DESC
        """
    ).fetchall()
    return [dict(r) for r in rows]


def save_calibration_label(
    conn: Any,
    *,
    video_a: int,
    video_b: int,
    label: str,
    actress_a: Optional[int] = None,
    actress_b: Optional[int] = None,
    score: Optional[float] = None,
    crop_a: Optional[str] = None,
    crop_b: Optional[str] = None,
) -> dict[str, Any]:
    if label not in ("same", "different", "skip"):
        raise ValueError("label must be same, different, or skip")
    if video_a <= video_b:
        a, b = video_a, video_b
        aa, ab = actress_a, actress_b
        ca, cb = crop_a, crop_b
    else:
        a, b = video_b, video_a
        aa, ab = actress_b, actress_a
        ca, cb = crop_b, crop_a
    now = time.time()
    conn.execute(
        """
        INSERT INTO grouping_calibration_labels (
            video_a, video_b, actress_a, actress_b, label, score, crop_a, crop_b, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(video_a, video_b) DO UPDATE SET
            actress_a = excluded.actress_a,
            actress_b = excluded.actress_b,
            label = excluded.label,
            score = excluded.score,
            crop_a = excluded.crop_a,
            crop_b = excluded.crop_b,
            created_at = excluded.created_at
        """,
        (a, b, aa, ab, label, score, ca, cb, now),
    )
    # Keep calibration labels isolated from actress_exclusions so threshold sweeps
    # evaluate holdout 'different' pairs without exclusion leakage.
    row = conn.execute(
        "SELECT * FROM grouping_calibration_labels WHERE video_a = ? AND video_b = ?",
        (a, b),
    ).fetchone()
    return dict(row)


def sample_calibration_pairs(
    conn: Any,
    *,
    limit: int = 12,
    use_adapter: bool = True,
    include_named: bool = False,
) -> list[dict[str, Any]]:
    """Sample video pairs across the similarity range (vectorized, boundary-stratified, excluding locked)."""
    adapter: Optional[dict[str, Any]] = None
    if use_adapter:
        try:
            from .grouping_adapter import load_adapter
            adapter = load_adapter(conn)
        except Exception:
            adapter = None
    _apply_ad = None
    if adapter and adapter.get("active"):
        try:
            from .grouping_adapter import apply_adapter_for_vec
            _apply_ad = apply_adapter_for_vec
        except Exception:
            _apply_ad = None

    rows = conn.execute(
        """
        SELECT v.id AS video_id, v.filename, v.primary_actress_id AS actress_id,
               fo.embedding, fo.emb_w600k, fo.emb_adaface, fo.crop_asset_rel,
               a.name AS actress_name, COALESCE(a.is_named, 0) AS is_named
        FROM videos v
        JOIN face_observations fo ON fo.video_id = v.id AND fo.actress_id = v.primary_actress_id
        LEFT JOIN actresses a ON a.id = v.primary_actress_id
        WHERE v.probe_status = 'ok' AND v.is_missing = 0 AND fo.eligible_cross_video = 1
          AND COALESCE(v.primary_actress_locked, 0) = 0
          AND (? = 1 OR COALESCE(a.is_named, 0) = 0)
        ORDER BY v.id, fo.det_score DESC
        """,
        (1 if include_named else 0,),
    ).fetchall()
    best: dict[int, dict[str, Any]] = {}
    for r in rows:
        vid = int(r["video_id"])
        if vid in best or not r["embedding"]:
            continue

        def _prep(blob: Any, space: str) -> Optional[np.ndarray]:
            if not blob:
                return None
            vec = _bytes_to_emb(blob)
            if _apply_ad is not None and adapter is not None:
                try:
                    vec = _apply_ad(vec, adapter, space=space)
                except TypeError:
                    vec = _apply_ad(vec, adapter)
            return vec

        best[vid] = {
            "video_id": vid,
            "filename": r["filename"],
            "actress_id": int(r["actress_id"]) if r["actress_id"] is not None else None,
            "actress_name": r["actress_name"] or (f"Unidentified #{int(r['actress_id'])}" if r["actress_id"] is not None else "Unidentified"),
            "is_named": bool(r["is_named"]),
            "sface": _prep(r["embedding"], "sface"),
            "w600k": _prep(r["emb_w600k"], "w600k"),
            "adaface": _prep(r["emb_adaface"], "adaface"),
            "crop": r["crop_asset_rel"],
        }
    labeled: set[tuple[int, int]] = set()
    if _table_exists(conn, "grouping_calibration_labels"):
        for r in conn.execute("SELECT video_a, video_b FROM grouping_calibration_labels WHERE label != 'skip'"):
            va, vb = int(r["video_a"]), int(r["video_b"])
            labeled.add((min(va, vb), max(va, vb)))
    vids = sorted(best)
    if len(vids) < 2:
        return []
    # Cap pool deterministically for very large catalogues while staying vectorized.
    if len(vids) > 512:
        step_v = len(vids) / 512.0
        vids = [vids[int(i * step_v)] for i in range(512)]

    # Vectorized tiled similarity matrix on richest shared backbone (AdaFace -> W600K -> SFace).
    n_v = len(vids)
    ada_cnt = sum(1 for v in vids if best[v]["adaface"] is not None)
    w_cnt = sum(1 for v in vids if best[v]["w600k"] is not None)
    if ada_cnt >= 2 and ada_cnt >= w_cnt:
        use_key = "adaface"
        b_lo, b_hi = 0.42, 0.62
    elif w_cnt >= 2:
        use_key = "w600k"
        b_lo, b_hi = 0.42, 0.62
    else:
        use_key = "sface"
        b_lo, b_hi = 0.44, 0.68

    sub_vids = [v for v in vids if best[v][use_key] is not None]
    if len(sub_vids) < 2:
        use_key = "sface"
        b_lo, b_hi = 0.44, 0.68
        sub_vids = [v for v in vids if best[v]["sface"] is not None]
    if len(sub_vids) < 2:
        return []

    mat = np.stack([best[v][use_key] for v in sub_vids], axis=0).astype(np.float32)
    m = len(sub_vids)
    scored: list[tuple[float, int, int]] = []
    block = 128
    per_row_cap = min(m, max(4, limit * 2))
    for i0 in range(0, m, block):
        i1 = min(m, i0 + block)
        for j0 in range(i0, m, block):
            j1 = min(m, j0 + block)
            tile = mat[i0:i1] @ mat[j0:j1].T
            if i0 == j0:
                tri = np.tril(np.ones_like(tile, dtype=bool))
                tile = np.where(tri, -2.0, tile)
            bi, bj = tile.shape
            k_sel = min(bj, per_row_cap)
            if bj > k_sel:
                # Favor pairs closest to the decision boundary + top matches.
                dist = np.abs(tile - 0.5 * (b_lo + b_hi))
                pick_cols = np.argpartition(dist, k_sel - 1, axis=1)[:, :k_sel]
            else:
                pick_cols = np.broadcast_to(np.arange(bj)[None, :], (bi, bj))
            for li in range(bi):
                va = sub_vids[i0 + li]
                for lj in pick_cols[li]:
                    sc = float(tile[li, int(lj)])
                    if sc <= -1.5:
                        continue
                    vb = sub_vids[j0 + int(lj)]
                    if va == vb:
                        continue
                    pa, pb = (va, vb) if va < vb else (vb, va)
                    if (pa, pb) in labeled:
                        continue
                    scored.append((sc, pa, pb))
    if not scored:
        return []
    # Deduplicate and stratify: 60% inside boundary band, 40% outside across range.
    uniq: dict[tuple[int, int], float] = {}
    for sc, pa, pb in scored:
        uniq[(pa, pb)] = sc
    all_pairs = sorted((sc, pa, pb) for (pa, pb), sc in uniq.items())
    if len(all_pairs) <= limit:
        picks = all_pairs
    else:
        band = [p for p in all_pairs if b_lo <= p[0] <= b_hi]
        outer = [p for p in all_pairs if not (b_lo <= p[0] <= b_hi)]
        target_band = min(len(band), max(1, int(round(limit * 0.6))))
        target_outer = min(len(outer), limit - target_band)
        if target_band + target_outer < limit and len(band) > target_band:
            target_band = min(len(band), limit - target_outer)
        picks: list[tuple[float, int, int]] = []
        if target_band > 0:
            step_b = len(band) / float(target_band)
            picks.extend(band[int(i * step_b)] for i in range(target_band))
        if target_outer > 0:
            step_o = len(outer) / float(target_outer)
            picks.extend(outer[int(i * step_o)] for i in range(target_outer))
        picks.sort()
    out = []
    for sim, a, b in picks[:limit]:
        out.append({
            "video_a": a,
            "video_b": b,
            "filename_a": best[a]["filename"],
            "filename_b": best[b]["filename"],
            "actress_a": best[a]["actress_id"],
            "actress_b": best[b]["actress_id"],
            "name_a": best[a]["actress_name"],
            "name_b": best[b]["actress_name"],
            "crop_a": best[a]["crop"],
            "crop_b": best[b]["crop"],
            "score": round(sim, 4),
        })
    return out


def remap_calibration_after_merges(conn: Any, merges: list[tuple[int, int, float]], committed: set[int]) -> None:
    if not committed or not _table_exists(conn, "grouping_calibration_labels"):
        return
    raw_map = {int(absorbed): int(winner) for winner, absorbed, _score in merges if int(absorbed) in committed}

    def _resolve(aid: int) -> int:
        cur = aid
        seen: set[int] = set()
        while cur in raw_map and cur not in seen:
            seen.add(cur)
            cur = raw_map[cur]
        return cur

    rows = conn.execute(
        "SELECT id, actress_a, actress_b FROM grouping_calibration_labels WHERE actress_a IS NOT NULL AND actress_b IS NOT NULL"
    ).fetchall()
    for row in rows:
        a = _resolve(int(row["actress_a"]))
        b = _resolve(int(row["actress_b"]))
        if a == b:
            continue
        if (a, b) != (int(row["actress_a"]), int(row["actress_b"])):
            conn.execute(
                "UPDATE grouping_calibration_labels SET actress_a = ?, actress_b = ? WHERE id = ?",
                (a, b, int(row["id"])),
            )


def _table_exists(conn: Any, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (name,)).fetchone()
    return row is not None


def _pair_metrics(conn: Any, labels: list[dict[str, Any]]) -> dict[str, Any]:
    assign = {
        int(r["id"]): (int(r["primary_actress_id"]) if r["primary_actress_id"] is not None else None)
        for r in conn.execute("SELECT id, primary_actress_id FROM videos").fetchall()
    }
    tp = fp = fn = tn = 0
    false_pairs = []
    missed = []
    for lab in labels:
        if lab["label"] not in ("same", "different"):
            continue
        a, b = int(lab["video_a"]), int(lab["video_b"])
        same_pred = assign.get(a) is not None and assign.get(a) == assign.get(b)
        if lab["label"] == "same":
            if same_pred:
                tp += 1
            else:
                fn += 1
                missed.append([a, b])
        else:
            if same_pred:
                fp += 1
                false_pairs.append([a, b])
            else:
                tn += 1
    precision = (tp / float(tp + fp)) if (tp or fp) else 1.0
    recall = (tp / float(tp + fn)) if (tp or fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "true_pairs": tp,
        "false_merges": fp,
        "missed_pairs": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_merge_pairs": false_pairs,
        "missed_pair_list": missed,
    }


def _held_out_split(labels: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(labels) < 4:
        return labels, labels
    rng = np.random.default_rng(19)
    idx = np.arange(len(labels))
    rng.shuffle(idx)
    n_hold = max(2, int(round(len(labels) * 0.34)))
    hold = [labels[int(i)] for i in idx[:n_hold]]
    train = [labels[int(i)] for i in idx[n_hold:]] or labels
    return train, hold


def _backup_sqlite_snapshot(db: ProfileDatabase, dest: Path) -> None:
    """Use SQLite online backup API so WAL-mode live databases snapshot safely."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if db.encrypted:
        # Hold db._lock across TRUNCATE checkpoint + copy so concurrent writes cannot tear the snapshot.
        # Never copy live -shm files.
        import shutil
        with db._lock:
            try:
                db._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except Exception:
                pass
            shutil.copy2(db.db_path, dest)
            wal = Path(str(db.db_path) + "-wal")
            if wal.is_file() and wal.stat().st_size > 0:
                shutil.copy2(wal, Path(str(dest) + "-wal"))
        return
    src_conn = sqlite3.connect(str(db.db_path), timeout=30.0)
    dst_conn = sqlite3.connect(str(dest), timeout=30.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()


def _reset_unlocked_to_singletons(conn: Any) -> None:
    """Split unlocked multi-video actresses back into per-video singletons in the trial DB
    so each threshold scale is evaluated cleanly from the same starting point."""
    now = time.time()
    rows = conn.execute(
        """
        SELECT v.id AS video_id, v.primary_actress_id AS actress_id
        FROM videos v
        JOIN actresses a ON a.id = v.primary_actress_id
        WHERE v.probe_status = 'ok' AND v.is_missing = 0
          AND v.primary_actress_locked = 0
          AND a.is_named = 0 AND a.is_favorite = 0
          AND a.cover_locked = 0 AND a.reference_embedding IS NULL
        ORDER BY v.primary_actress_id, v.id
        """
    ).fetchall()
    by_aid: dict[int, list[int]] = {}
    for r in rows:
        by_aid.setdefault(int(r["actress_id"]), []).append(int(r["video_id"]))
    for aid, vids in by_aid.items():
        if len(vids) <= 1:
            continue
        for vid in vids[1:]:
            crop = conn.execute(
                "SELECT crop_asset_rel FROM face_observations WHERE video_id = ? AND actress_id = ? AND crop_asset_rel IS NOT NULL LIMIT 1",
                (vid, aid),
            ).fetchone()
            cur = conn.execute(
                """
                INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, created_at, updated_at)
                VALUES (NULL, 0, 0, ?, 'scan', 0, ?, ?)
                """,
                (crop["crop_asset_rel"] if crop else None, now, now),
            )
            new_aid = int(cur.lastrowid)
            conn.execute(
                "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'",
                (new_aid, vid, aid),
            )
            conn.execute(
                "UPDATE videos SET primary_actress_id = ?, updated_at = ? WHERE id = ?",
                (new_aid, now, vid),
            )
            # Transfer video-scoped exclusions (same_frame / manual_separation) onto the new singleton.
            ex_rows = conn.execute(
                """
                SELECT actress_a, actress_b, reason, video_id, created_at
                FROM actress_exclusions
                WHERE video_id = ? AND (actress_a = ? OR actress_b = ?)
                """,
                (vid, aid, aid),
            ).fetchall()
            for er in ex_rows:
                other = int(er["actress_b"]) if int(er["actress_a"]) == aid else int(er["actress_a"])
                if other == new_aid:
                    continue
                pa, pb = (new_aid, other) if new_aid < other else (other, new_aid)
                conn.execute(
                    "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, ?, ?, ?)",
                    (pa, pb, er["reason"], vid, er["created_at"]),
                )
            conn.execute(
                "DELETE FROM actress_exclusions WHERE video_id = ? AND (actress_a = ? OR actress_b = ?)",
                (vid, aid, aid),
            )


def run_threshold_sweep(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    profile: str,
    cancel_check: Optional[Any] = None,
) -> dict[str, Any]:
    """Sweep threshold scales on isolated SQLite backups reset to singletons. Prefer zero false merges."""
    with db.read() as conn:
        labels = [lab for lab in list_calibration_labels(conn) if lab["label"] in ("same", "different")]
    if len(labels) < 2:
        raise ValueError("Need at least two Same/Different labels before sweeping")

    # Evaluate across ALL valid labels so small calibration sets never discard 66% of ground truth.
    eval_labels = labels
    scales = (0.94, 1.0, 1.06, 1.12)
    results = []
    ai = config_store.config.ai
    clustering_mode = str(getattr(ai, "clustering_mode", "legacy_pairwise") or "legacy_pairwise")
    incremental = bool(getattr(ai, "enable_incremental_grouping", False))
    with tempfile.TemporaryDirectory(prefix="gframekeep-cal-") as tmp:
        for scale in scales:
            if cancel_check and cancel_check():
                raise RuntimeError("Calibration sweep cancelled")
            dest = Path(tmp) / f"scale_{scale:.2f}.db"
            _backup_sqlite_snapshot(db, dest)
            trial_db = ProfileDatabase(
                profile,
                dest,
                encrypted=bool(db.encrypted),
                db_key_hex=getattr(db, "_db_key_hex", None),
            )
            try:
                overrides = {
                    k: round(float(max(0.20, min(0.99, float(v) * scale))), 4)
                    for k, v in DEFAULT_THRESHOLDS.items()
                }
                with trial_db.tx() as tconn:
                    _reset_unlocked_to_singletons(tconn)
                    # Write overrides directly into trial_db sync_meta so Super User active_thresholds()
                    # reads the candidate scale instead of falling back to DEFAULT_THRESHOLDS!
                    tconn.execute(
                        "INSERT OR REPLACE INTO sync_meta (key, value) VALUES ('grouping_thresholds_json', ?)",
                        (json.dumps(overrides),),
                    )
                trial_cfg = ConfigStore(Path(tmp) / f"cfg_{scale:.2f}")
                trial_cfg.update_ai(
                    clustering_mode=clustering_mode,
                    enable_incremental_grouping=incremental,
                    enable_folder_assisted_grouping=bool(getattr(ai, "enable_folder_assisted_grouping", True)),
                    prefer_512d_backbone=bool(getattr(ai, "prefer_512d_backbone", True)),
                    enable_grouping_adapter=bool(getattr(ai, "enable_grouping_adapter", True)),
                    enable_multi_prototypes=bool(getattr(ai, "enable_multi_prototypes", True)),
                    enable_body_cues=bool(getattr(ai, "enable_body_cues", True)),
                    enable_asnorm_graph_clustering=bool(getattr(ai, "enable_asnorm_graph_clustering", True)),
                    enable_exemplar_quality_gate=bool(getattr(ai, "enable_exemplar_quality_gate", True)),
                    filter_male_costars=bool(getattr(ai, "filter_male_costars", True)),
                    grouping_thresholds_json=json.dumps(overrides),
                )
                if incremental:
                    from .incremental_grouping import incremental_group_saved_faces
                    incremental_group_saved_faces(
                        db=trial_db,
                        config_store=trial_cfg,
                        profile=profile,
                        preview_key=None,
                        full_regroup=False,
                        save_index=False,
                        cancel_check=cancel_check,
                    )
                else:
                    auto_group_saved_faces(
                        db=trial_db,
                        config_store=trial_cfg,
                        profile=profile,
                        preview_key=None,
                        cancel_check=cancel_check,
                    )
                with trial_db.read() as conn:
                    metrics = _pair_metrics(conn, eval_labels)
                results.append({"scale": scale, "thresholds": overrides, **metrics})
            finally:
                trial_db.close()

    zero_fp = [r for r in results if int(r["false_merges"]) == 0]
    pool = zero_fp or results
    # Tie-break toward baseline scale=1.0 and stricter higher scales instead of loosest 0.94.
    best = max(pool, key=lambda r: (r["recall"], r["f1"], -r["false_merges"], 1 if r["scale"] == 1.0 else 0, r["scale"]))
    return {
        "label_count": len(labels),
        "holdout_count": len(eval_labels),
        "evaluated_mode": "incremental" if incremental else clustering_mode,
        "candidates": results,
        "recommended": best,
        "prioritized": "zero_false_merges_then_recall",
    }


def validate_thresholds_dict(raw: dict[str, Any]) -> dict[str, float]:
    import math
    out: dict[str, float] = {}
    for k, v in raw.items():
        if k not in DEFAULT_THRESHOLDS:
            continue
        fv = float(v)
        if not math.isfinite(fv) or not (0.20 <= fv <= 0.99):
            raise ValueError(f"Threshold '{k}' must be a finite number between 0.20 and 0.99")
        out[k] = round(fv, 4)
    return out


def apply_recommended_thresholds(
    config_store: ConfigStore,
    thresholds: dict[str, Any],
    *,
    db: Optional[ProfileDatabase] = None,
) -> dict[str, Any]:
    payload = validate_thresholds_dict(thresholds or {})
    if not payload:
        payload = dict(DEFAULT_THRESHOLDS)
    encoded = json.dumps(payload)
    if db is not None:
        # Per-profile isolated storage in sync_meta (keeps Super User out of plaintext config.json).
        with db.tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO sync_meta (key, value) VALUES ('grouping_thresholds_json', ?)",
                (encoded,),
            )
        return payload
    config_store.update_ai(grouping_thresholds_json=encoded)
    return payload


def revert_thresholds(
    config_store: ConfigStore,
    *,
    db: Optional[ProfileDatabase] = None,
) -> dict[str, Any]:
    if db is not None:
        with db.tx() as conn:
            conn.execute("DELETE FROM sync_meta WHERE key = 'grouping_thresholds_json'")
        # Clear legacy plaintext config.json fallback when reverting Default so defaults actually take effect.
        if getattr(db, "profile", None) == "default" and str(getattr(config_store.config.ai, "grouping_thresholds_json", "") or "").strip():
            config_store.update_ai(grouping_thresholds_json="")
        return dict(DEFAULT_THRESHOLDS)
    config_store.update_ai(grouping_thresholds_json="")
    return dict(DEFAULT_THRESHOLDS)


def active_thresholds(
    config_store: ConfigStore,
    *,
    db: Optional[ProfileDatabase] = None,
) -> dict[str, float]:
    import math
    raw = ""
    if db is not None:
        try:
            with db.read() as conn:
                row = conn.execute("SELECT value FROM sync_meta WHERE key = 'grouping_thresholds_json'").fetchone()
                if row and row["value"]:
                    raw = str(row["value"]).strip()
        except Exception:
            raw = ""
    # Never fall back to plaintext config.json when reading Super User thresholds.
    if not raw and (db is None or getattr(db, "profile", None) != "superuser"):
        raw = str(getattr(config_store.config.ai, "grouping_thresholds_json", "") or "").strip()
    if not raw:
        return dict(DEFAULT_THRESHOLDS)
    try:
        data = json.loads(raw)
        out = dict(DEFAULT_THRESHOLDS)
        if isinstance(data, dict):
            for k, v in data.items():
                if k in out:
                    fv = float(v)
                    if math.isfinite(fv) and 0.20 <= fv <= 0.99:
                        out[k] = fv
        return out
    except Exception:
        return dict(DEFAULT_THRESHOLDS)
