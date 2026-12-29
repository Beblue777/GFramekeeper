"""In-app grouping calibration: sample pairs, store labels, sweep thresholds."""

from __future__ import annotations

import json
import shutil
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
    a, b = (video_a, video_b) if video_a < video_b else (video_b, video_a)
    now = time.time()
    conn.execute(
        """
        INSERT INTO grouping_calibration_labels (
            video_a, video_b, actress_a, actress_b, label, score, crop_a, crop_b, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(video_a, video_b) DO UPDATE SET
            label = excluded.label,
            score = excluded.score,
            crop_a = excluded.crop_a,
            crop_b = excluded.crop_b,
            created_at = excluded.created_at
        """,
        (a, b, actress_a, actress_b, label, score, crop_a, crop_b, now),
    )
    if label == "different" and actress_a and actress_b and actress_a != actress_b:
        pair = (actress_a, actress_b) if actress_a < actress_b else (actress_b, actress_a)
        conn.execute(
            "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', 0, ?)",
            (*pair, now),
        )
    row = conn.execute(
        "SELECT * FROM grouping_calibration_labels WHERE video_a = ? AND video_b = ?",
        (a, b),
    ).fetchone()
    return dict(row)


def sample_calibration_pairs(conn: Any, *, limit: int = 12) -> list[dict[str, Any]]:
    """Sample video pairs across the similarity range for Same/Different labeling."""
    rows = conn.execute(
        """
        SELECT v.id AS video_id, v.filename, v.primary_actress_id AS actress_id,
               fo.embedding, fo.crop_asset_rel
        FROM videos v
        JOIN face_observations fo ON fo.video_id = v.id AND fo.actress_id = v.primary_actress_id
        WHERE v.probe_status = 'ok' AND v.is_missing = 0 AND fo.eligible_cross_video = 1
        ORDER BY v.id, fo.det_score DESC
        """
    ).fetchall()
    best: dict[int, dict[str, Any]] = {}
    for r in rows:
        vid = int(r["video_id"])
        if vid not in best and r["embedding"]:
            best[vid] = {
                "video_id": vid,
                "filename": r["filename"],
                "actress_id": int(r["actress_id"]) if r["actress_id"] is not None else None,
                "embedding": _bytes_to_emb(r["embedding"]),
                "crop": r["crop_asset_rel"],
            }
    labeled = set()
    if _table_exists(conn, "grouping_calibration_labels"):
        for r in conn.execute("SELECT video_a, video_b FROM grouping_calibration_labels WHERE label != 'skip'"):
            labeled.add((int(r["video_a"]), int(r["video_b"])))
    vids = sorted(best)
    scored: list[tuple[float, int, int]] = []
    for a, b in combinations(vids, 2):
        key = (a, b)
        if key in labeled:
            continue
        sim = float(np.dot(best[a]["embedding"], best[b]["embedding"]))
        scored.append((sim, a, b))
    if not scored:
        return []
    scored.sort()
    picks: list[tuple[float, int, int]] = []
    if len(scored) <= limit:
        picks = scored
    else:
        step = max(1, len(scored) // limit)
        picks = scored[::step][:limit]
    out = []
    for sim, a, b in picks:
        out.append({
            "video_a": a,
            "video_b": b,
            "filename_a": best[a]["filename"],
            "filename_b": best[b]["filename"],
            "actress_a": best[a]["actress_id"],
            "actress_b": best[b]["actress_id"],
            "crop_a": best[a]["crop"],
            "crop_b": best[b]["crop"],
            "score": round(sim, 4),
        })
    return out


def remap_calibration_after_merges(conn: Any, merges: list[tuple[int, int, float]], committed: set[int]) -> None:
    if not committed or not _table_exists(conn, "grouping_calibration_labels"):
        return
    absorbed_to_winner = {int(absorbed): int(winner) for winner, absorbed, _score in merges if int(absorbed) in committed}
    rows = conn.execute(
        "SELECT id, actress_a, actress_b FROM grouping_calibration_labels WHERE actress_a IS NOT NULL AND actress_b IS NOT NULL"
    ).fetchall()
    for row in rows:
        a = absorbed_to_winner.get(int(row["actress_a"]), int(row["actress_a"]))
        b = absorbed_to_winner.get(int(row["actress_b"]), int(row["actress_b"]))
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


def run_threshold_sweep(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    profile: str,
) -> dict[str, Any]:
    """Sweep a few threshold scales on a disposable DB copy. Prefer zero false merges."""
    with db.read() as conn:
        labels = [lab for lab in list_calibration_labels(conn) if lab["label"] in ("same", "different")]
    if len(labels) < 2:
        raise ValueError("Need at least two Same/Different labels before sweeping")

    _train, holdout = _held_out_split(labels)
    src = Path(db.db_path)
    scales = (0.94, 1.0, 1.06, 1.12)
    results = []
    clustering_mode = str(getattr(config_store.config.ai, "clustering_mode", "legacy_pairwise") or "legacy_pairwise")
    incremental = bool(getattr(config_store.config.ai, "enable_incremental_grouping", False))
    with tempfile.TemporaryDirectory(prefix="gframekeep-cal-") as tmp:
        for scale in scales:
            dest = Path(tmp) / f"scale_{scale:.2f}.db"
            shutil.copy2(src, dest)
            for suffix in ("-wal", "-shm"):
                side = Path(str(src) + suffix)
                if side.is_file():
                    shutil.copy2(side, Path(str(dest) + suffix))
            trial_db = ProfileDatabase(
                profile,
                dest,
                encrypted=bool(db.encrypted),
                db_key_hex=getattr(db, "_db_key_hex", None),
            )
            trial_cfg = ConfigStore(Path(tmp) / f"cfg_{scale:.2f}")
            trial_cfg.update_ai(
                clustering_mode=clustering_mode,
                enable_incremental_grouping=incremental,
                enable_folder_assisted_grouping=bool(getattr(config_store.config.ai, "enable_folder_assisted_grouping", True)),
                prefer_512d_backbone=bool(getattr(config_store.config.ai, "prefer_512d_backbone", True)),
            )
            overrides = {k: round(float(v) * scale, 4) for k, v in DEFAULT_THRESHOLDS.items()}
            trial_cfg.update_ai(grouping_thresholds_json=json.dumps(overrides))
            # Sweep must-links are disabled by evaluating hold-out labels only.
            if incremental:
                from .incremental_grouping import incremental_group_saved_faces
                incremental_group_saved_faces(
                    db=trial_db,
                    config_store=trial_cfg,
                    profile=profile,
                    preview_key=None,
                    full_regroup=False,
                )
            else:
                auto_group_saved_faces(
                    db=trial_db,
                    config_store=trial_cfg,
                    profile=profile,
                    preview_key=None,
                )
            with trial_db.read() as conn:
                metrics = _pair_metrics(conn, holdout)
            trial_db.close()
            results.append({"scale": scale, "thresholds": overrides, **metrics})

    zero_fp = [r for r in results if int(r["false_merges"]) == 0]
    pool = zero_fp or results
    best = max(pool, key=lambda r: (r["recall"], r["f1"], -r["false_merges"]))
    return {
        "label_count": len(labels),
        "holdout_count": len(holdout),
        "evaluated_mode": "incremental" if incremental else clustering_mode,
        "candidates": results,
        "recommended": best,
        "prioritized": "zero_false_merges_then_recall",
    }


def apply_recommended_thresholds(config_store: ConfigStore, thresholds: dict[str, Any]) -> dict[str, Any]:
    payload = {k: float(thresholds[k]) for k in DEFAULT_THRESHOLDS if k in thresholds}
    if not payload:
        payload = dict(DEFAULT_THRESHOLDS)
    config_store.update_ai(grouping_thresholds_json=json.dumps(payload))
    return payload


def revert_thresholds(config_store: ConfigStore) -> dict[str, Any]:
    config_store.update_ai(grouping_thresholds_json="")
    return dict(DEFAULT_THRESHOLDS)


def active_thresholds(config_store: ConfigStore) -> dict[str, float]:
    raw = str(getattr(config_store.config.ai, "grouping_thresholds_json", "") or "").strip()
    if not raw:
        return dict(DEFAULT_THRESHOLDS)
    try:
        data = json.loads(raw)
        out = dict(DEFAULT_THRESHOLDS)
        for k, v in data.items():
            if k in out:
                out[k] = float(v)
        return out
    except Exception:
        return dict(DEFAULT_THRESHOLDS)
