"""0.15.3 Sheet-Aware & 15,000+ Group Scalable Actress Grouping Engine.

Implements:
- Three distinct face operations:
    1. scan_new_videos_for_faces (unscanned or changed video signatures / sheet_sig / settings)
    2. scan_folder_for_faces (revisits selected folder with current face-review settings)
    3. auto_group_saved_faces (cross-video grouping using saved observations; works offline!)
- Multi-source evidence extraction:
    * Selected catalogue thumbnail
    * Diverse video frames
    * Accompanying stills
    * Individual FULL-RESOLUTION tiles of generated & legacy screenshot sheets
      (excluding captions & blank cells; overlapping native-res windows for legacy sheets;
      profile-scoped cache invalidation on same-filename sheet regeneration; retry unreadable sheets)
- Within-video anchoring guard:
    * Sheet faces match detected groups WITHIN their own video first.
    * Require a meaningful lead over competing groups before promoting a sheet crop to
      cross-video exemplar evidence (unrelated people on the sheet cannot contaminate primary actress).
    * Repeated copies of one shot (cosine >= 0.96) count as ONE view.
- Scalable 0.15.3 clustering algorithm engineered for 15,000+ groups:
    * Blocked exact anchor comparisons (bounded memory, never allocates N x N).
    * Indexed nearest-neighbor retrieval for alternate poses (IVF multi-probe + exact cosine rescoring).
    * Rival margin & direct close-rival comparisons + optional Vision Review on borderline pairs.
    * Anti-chaining community verification (weak A-B-C chains never merge A and C).
    * Hard constraints enforced before every automatic merge:
        - same_frame exclusions
        - manual_separation exclusions
        - distinct user-assigned canonical names
    * Iterative multi-pass convergence in short DB transactions.
- Exclusive primary actress ownership per video (at most one primary actress in browsing;
  secondary appearances retained internally; two co-appearing people are NEVER merged).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import combinations, groupby
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .config import ConfigStore
from .crypto import is_encrypted_asset_name, read_profile_asset, resolve_encrypted_asset_path, strip_encrypted_suffix, write_profile_asset
from .db import ProfileDatabase
from .media import check_source_root_availability
from .sheets import iter_sheet_fullres_tiles, load_sheet_bytes_safe, resolve_sheet_path
from .appearance import appearance_descriptor, appearance_from_bytes, appearance_to_bytes, body_cue_can_link
from .face_quality import face_quality_score, observation_is_exemplar_quality
from .face_sampling import plan_costar_sample_times, plan_scene_sample_times
from .hwaccel import extract_frame_hwaccel
from .thumbnails import (
    DetectedFace,
    FaceEngine,
    _crop_role_context,
    _extract_frame_ffmpeg,
    _safe_unlink_profile_asset,
    _warp_xseg_context_crop,
    extract_frame_at,
    refresh_thumbnails_from_face_scan,
)


# ---- Tuned 0.23.0 Precision-First SFace + ArcFace thresholds & constituent anti-chaining ----
DEDUP_SHOT_COSINE = 0.96          # Repeated copies of the same shot count as one view
WITHIN_VIDEO_MATCH_COS = 0.52     # Link multi-angle observations inside one video without cross-costar drift
SHEET_ANCHOR_MIN_COS = 0.50       # Sheet face must match an in-video group at least this well
SHEET_ANCHOR_LEAD_MARGIN = 0.08   # Lead over competing in-video group before cross-video promotion
TRACKLET_ATTACH_MIN_COS = 0.28    # Temporal tracklets must agree with the track centroid (bridges head-turn ~0.30, blocks cuts)
WITHIN_VIDEO_CONSOLIDATE_MIN = 0.54
WITHIN_VIDEO_CONSOLIDATE_CENT = 0.50
STEP_A_KEEP_COS = 0.48            # Saved-track decontamination keep floor

CANDIDATE_FLOOR_COS = 0.42        # Shortlist retrieval floor
STRONG_SINGLE_MERGE_COS = 0.62    # Unambiguous verified single-pair SFace agreement (0 FP on Olivetti & 15k)
MULTI_POSE_MIN_BEST = 0.53        # Multi-pose agreement: best view cosine
MULTI_POSE_MIN_SECOND = 0.50      # Multi-pose agreement: distinct disjoint second pose cosine
CONSENSUS_MULTI_VIEW_MIN = 0.50   # Second-best / median consensus when both groups have >=2 views
SHEET_THUMB_BOOST_BONUS = 0.02    # Modest boost only when strong verified thumbnail/sheet evidence agrees
RIVAL_LEAD_MARGIN = 0.08          # Required lead over best non-compatible rival
BORDERLINE_VISION_LOW = 0.44      # Band where optional Vision Review can adjudicate
BORDERLINE_VISION_HIGH = 0.56
CHAIN_FLOOR_COS = 0.45            # Minimum pairwise compatibility across merged clusters (prevents weak A-B-C)
CHAIN_MEAN_COS = 0.50             # Minimum mean cross-cluster support for >2-member merges
CHAIN_ORIG_ANCHOR_HARD_MIN = 0.45 # Hard minimum similarity between any two constituent original anchors
CHAIN_ORIG_ANCHOR_P10 = 0.48      # 10th-percentile constituent anchor similarity floor
CHAIN_ORIG_ANCHOR_MEAN = 0.52     # Mean constituent anchor similarity floor across clusters
CHAIN_CLUSTER_ANCHOR_MIN = 0.52   # Cluster centroid-to-centroid minimum
OUTLIER_VIEW_ANCHOR_MIN = 0.46    # Trim outlier frames when rebuilding merged group exemplars
GRAPH_SINGLETON_DENSITY_MIN = 0.34  # Cross-edge density when merging a singleton into a cluster
VIDEO_CENTROID_OUTLIER_COS = 0.48  # Actress-detail outlier flag vs actress centroid
MAX_EXEMPLARS_PER_GROUP = 16      # Diverse views retained across combined video frames + screenshot sheet

# 0.25.0 Centroid-MNN, Gallery-Centroid, and Corroborated Filename/Sequence thresholds
CENTROID_MNN_ANCHOR_MIN = 0.545
CENTROID_MNN_SYM_MIN = 0.50
CENTROID_MNN_SECOND_MIN = 0.495
CENTROID_MNN_MAX_MIN = 0.515
CENTROID_MNN_LEAD_MIN = 0.035
CENTROID_MNN_ANCHOR_LEAD_MIN = 0.055
GALLERY_CENTROID_ANCHOR_MIN = 0.58

SEQ_EXACT_MAX_MIN = 0.52
SEQ_EXACT_ANCHOR_MIN = 0.48
SEQ_SIMILAR_MAX_MIN = 0.54
SEQ_SIMILAR_ANCHOR_MIN = 0.50
NAME_MATCH_MAX_MIN = 0.52
NAME_MATCH_ANCHOR_MIN = 0.48
FILENAME_RIVAL_CEILING = 0.56

# Folder-structure & structured filename-pattern thresholds (unboosted visual agreement)
FOLDER_COHERENT_MAX_MIN = 0.55
FOLDER_COHERENT_ANCHOR_MIN = 0.50
PATTERN_SLOT_SAME_DIR_MAX_MIN = 0.55
PATTERN_SLOT_SAME_DIR_ANCHOR_MIN = 0.50
PATTERN_SLOT_CROSS_DIR_MAX_MIN = 0.56
PATTERN_SLOT_CROSS_DIR_ANCHOR_MIN = 0.51
CROSS_FOLDER_LABEL_MAX_MIN = 0.55
CROSS_FOLDER_LABEL_ANCHOR_MIN = 0.50
BUCKET_COHESION_MIN_RATIO = 0.75
BUCKET_COHESION_EDGE_COS = 0.50
BUCKET_TWO_VIDEO_COHERENCE = 0.50


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _emb_to_bytes(vec: np.ndarray) -> bytes:
    return _l2_normalize(vec).astype(np.float32).tobytes()


def _bytes_to_emb(blob: bytes) -> np.ndarray:
    return _l2_normalize(np.frombuffer(blob, dtype=np.float32))


def _canon_pair(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


PINNED_ANCHOR_QUALITY = 48.0
MAX_PINNED_ANCHORS = 5
MAX_BORDERLINE_PAIRS = 80
BORDERLINE_NEAR_MARGIN = 0.06
FACE_FIRST_MAX_EXTRA = 8
FACE_FIRST_OFFSETS = (-1.2, -0.6, 0.6, 1.2)


def frame_is_dark_or_blurry(bgr: np.ndarray) -> bool:
    """Cheap pre-check so Face Scan can skip dark, empty, or blurry dense samples."""
    if bgr is None or getattr(bgr, "size", 0) == 0:
        return True
    h, w = bgr.shape[:2]
    work = bgr
    if max(h, w) > 640:
        scale = 640.0 / float(max(h, w))
        work = cv2.resize(bgr, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work
    if float(np.mean(gray)) < 18.0:
        return True
    # Recalibrated on max-640px frame so 4K bokeh / shallow DOF is not penalized.
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 6.0


def _det_min_for_kind(obs: dict[str, Any], yunet_min: float, scrfd_min: float) -> float:
    dk = str(obs.get("detector_kind") or "yunet").lower()
    return scrfd_min if dk.startswith("scrfd") else yunet_min


def observation_is_clear_frontal(obs: dict[str, Any]) -> bool:
    """True when a coarse Face Scan hit is sharp and close to frontal."""
    det_min = _det_min_for_kind(obs, 0.80, 0.60)
    return (
        float(obs.get("sharpness") or 0.0) >= 18.0
        and float(obs.get("det_score") or 0.0) >= det_min
        and abs(float(obs.get("pose_yaw") or 0.0)) <= 0.35
        and abs(float(obs.get("pose_pitch") or 0.0)) <= 0.30
    )


def plan_face_first_sample_times(
    duration: float,
    quality_times: list[float],
    already: set[float],
    *,
    max_extra: int = FACE_FIRST_MAX_EXTRA,
) -> list[float]:
    """Plan denser timestamps around clear frontal windows without repeating coarse samples."""
    planned: list[float] = []
    seen = {round(float(t), 2) for t in already}
    lo_bound = 0.5
    hi_bound = max(lo_bound, float(duration) - 0.5)
    for base in quality_times:
        for dt in FACE_FIRST_OFFSETS:
            ts = round(min(hi_bound, max(lo_bound, float(base) + dt)), 2)
            if ts in seen:
                continue
            seen.add(ts)
            planned.append(ts)
            if len(planned) >= max_extra:
                return planned
    return planned


def _borderline_hold_reason(
    ev: dict[str, Any],
    *,
    lead: float,
    suppressed: bool,
    both_multi: bool,
    strong_single_cos: float = STRONG_SINGLE_MERGE_COS,
) -> Optional[str]:
    """Return a review reason when a pair is close to a merge floor but was held back."""
    if lead < -0.02:
        return None
    mx = float(ev.get("max_sim") or 0.0)
    anc = float(ev.get("anchor_sim") or 0.0)
    second = float(ev.get("second_disjoint") or 0.0)
    reasons: list[str] = []
    if (float(strong_single_cos) - BORDERLINE_NEAR_MARGIN) <= mx < float(strong_single_cos) and anc >= 0.50:
        reasons.append("near_strong_merge")
    if (
        both_multi
        and mx >= (MULTI_POSE_MIN_BEST - BORDERLINE_NEAR_MARGIN)
        and second >= (MULTI_POSE_MIN_SECOND - BORDERLINE_NEAR_MARGIN)
        and anc >= 0.46
    ):
        reasons.append("near_multipose")
    if anc >= (CENTROID_MNN_ANCHOR_MIN - BORDERLINE_NEAR_MARGIN) and mx >= (CENTROID_MNN_MAX_MIN - BORDERLINE_NEAR_MARGIN):
        reasons.append("near_centroid")
    ada_max = ev.get("adaface_max_sim")
    w_max = ev.get("w600k_max_sim")
    ada_anc = ev.get("adaface_anchor_sim")
    w_anc = ev.get("w600k_anchor_sim")
    if (
        (ada_max is not None and 0.45 <= float(ada_max) < 0.55 and (ada_anc is None or float(ada_anc) >= 0.38))
        or (w_max is not None and 0.45 <= float(w_max) < 0.55 and (w_anc is None or float(w_anc) >= 0.38))
    ):
        reasons.append("near_512d_match")
    if suppressed:
        reasons.append("asnorm_held")
    if not reasons:
        return None
    return ",".join(reasons)


def _table_exists(conn: Any, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
        (name,),
    ).fetchone()
    return row is not None


def persist_vision_vetoes(conn: Any, vetoes: list[dict[str, Any]]) -> int:
    """Persist Vision Review no_match pairs so later Auto Grouping runs cannot re-merge them."""
    if not vetoes:
        return 0
    now = time.time()
    written = 0
    has_borderline = _table_exists(conn, "borderline_suggestions")
    for item in vetoes:
        a, b = _canon_pair(int(item["actress_a"]), int(item["actress_b"]))
        if a == b:
            continue
        conn.execute(
            "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'vision_veto', 0, ?)",
            (a, b, now),
        )
        if has_borderline:
            conn.execute(
                "DELETE FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ? AND status = 'pending'",
                (a, b),
            )
        written += 1
    return written


def persist_merge_provenance(conn: Any, events: list[dict[str, Any]]) -> int:
    """Record why two actress groups were merged."""
    if not events or not _table_exists(conn, "grouping_merge_events"):
        return 0
    now = time.time()
    written = 0
    for ev in events:
        conn.execute(
            """
            INSERT INTO grouping_merge_events (
                winner_id, absorbed_id, rule, score, max_sim, anchor_sim, consensus_sim, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(ev["winner_id"]),
                int(ev["absorbed_id"]),
                str(ev.get("rule") or "visual"),
                float(ev.get("score") or 0.0),
                float(ev.get("max_sim") or 0.0),
                float(ev.get("anchor_sim") or 0.0),
                float(ev.get("consensus_sim") or 0.0),
                json.dumps({k: ev[k] for k in ev if k not in {"winner_id", "absorbed_id"}}, default=str),
                now,
            ),
        )
        written += 1
    return written


def persist_borderline_suggestions(conn: Any, pairs: list[dict[str, Any]]) -> int:
    """Store pending borderline pairs. Resolved Different/Skip decisions are never reopened."""
    if not pairs or not _table_exists(conn, "borderline_suggestions"):
        return 0
    now = time.time()
    written = 0

    def _priority(p: dict[str, Any]) -> float:
        sc = float(p.get("score") or 0.0)
        rsn = str(p.get("reason") or "")
        # Boost 512-D near-threshold scores onto a comparable ranking scale with SFace (~+0.08)
        # so 512-D close matches aren't crowded out when capping at MAX_BORDERLINE_PAIRS.
        if p.get("is_512") or "near_512d_match" in rsn:
            return sc + 0.08
        return sc

    eligible: list[tuple[float, int, int, dict[str, Any], Optional[Any]]] = []
    best: dict[tuple[int, int], dict[str, Any]] = {}
    for pair in pairs:
        a, b = int(pair["actress_a"]), int(pair["actress_b"])
        if a == b:
            continue
        if a > b:
            a, b = b, a
            pair = {**pair, "crop_a": pair.get("crop_b"), "crop_b": pair.get("crop_a")}
        if (a, b) not in best or _priority(pair) > _priority(best[a, b]):
            best[a, b] = pair

    for (a, b), pair in sorted(best.items(), key=lambda item: -_priority(item[1])):
        if len(eligible) >= MAX_BORDERLINE_PAIRS:
            break
        excluded = conn.execute(
            "SELECT 1 FROM actress_exclusions WHERE actress_a = ? AND actress_b = ? LIMIT 1",
            (a, b),
        ).fetchone()
        ra = conn.execute("SELECT id FROM actresses WHERE id = ?", (a,)).fetchone()
        rb = conn.execute("SELECT id FROM actresses WHERE id = ?", (b,)).fetchone()
        if not ra or not rb:
            continue
        if not _actress_is_reviewable(conn, a) or not _actress_is_reviewable(conn, b):
            continue
        existing = conn.execute(
            "SELECT * FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
            (a, b),
        ).fetchone()
        if existing and str(existing["status"]) in ("skipped", "same"):
            continue
        reopen_different = False
        if existing and str(existing["status"]) == "different":
            if str(existing["reason"] or "").startswith("manual_separation"):
                continue
            has_hard_excl = conn.execute(
                "SELECT 1 FROM actress_exclusions WHERE actress_a = ? AND actress_b = ? "
                "AND NOT (reason = 'manual_separation' AND COALESCE(video_id, 0) = 0) LIMIT 1",
                (a, b),
            ).fetchone()
            if has_hard_excl:
                continue
            from .review_ops import different_evidence_changed, pair_prototype_similarity
            new_score = float(pair.get("score") or 0.0)
            new_evidence = pair_prototype_similarity(conn, a, b)
            keys = existing.keys()
            stored_score = existing["decision_score"] if "decision_score" in keys else None
            stored_evidence = existing["decision_evidence"] if "decision_evidence" in keys else None
            if not different_evidence_changed(
                new_score=new_score,
                new_evidence=new_evidence,
                decision_score=stored_score,
                decision_evidence=stored_evidence,
            ):
                continue
            reopen_different = True
        elif excluded:
            continue
        if excluded and not reopen_different:
            continue
        eligible.append((_priority(pair), a, b, pair, existing, reopen_different))

    for _prio, a, b, pair, existing, reopen_different in eligible:
        if reopen_different:
            conn.execute(
                "DELETE FROM actress_exclusions WHERE actress_a = ? AND actress_b = ? AND reason = 'manual_separation' AND COALESCE(video_id, 0) = 0",
                (a, b),
            )
        if existing:
            conn.execute(
                """
                UPDATE borderline_suggestions
                SET score = ?, reason = ?, crop_a = ?, crop_b = ?, status = 'pending', created_at = ?
                WHERE id = ?
                """,
                (
                    float(pair.get("score") or 0.0),
                    str(pair.get("reason") or "near_threshold"),
                    pair.get("crop_a"),
                    pair.get("crop_b"),
                    now,
                    int(existing["id"]),
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO borderline_suggestions
                    (actress_a, actress_b, score, reason, status, crop_a, crop_b, created_at)
                VALUES (?, ?, ?, ?, 'pending', ?, ?, ?)
                """,
                (
                    a,
                    b,
                    float(pair.get("score") or 0.0),
                    str(pair.get("reason") or "near_threshold"),
                    pair.get("crop_a"),
                    pair.get("crop_b"),
                    now,
                ),
            )
        written += 1
    return written


def cleanup_orphaned_borderline_suggestions(conn: Any) -> int:
    """Drop pending review rows whose actress records are already gone.

    Closed Same / Different / Skip rows stay so a later Auto Grouping pass cannot
    reopen a decision after one actress id disappears.
    """
    if not _table_exists(conn, "borderline_suggestions"):
        return 0
    cur = conn.execute(
        """
        DELETE FROM borderline_suggestions
        WHERE status = 'pending'
          AND (
            actress_a NOT IN (SELECT id FROM actresses)
            OR actress_b NOT IN (SELECT id FROM actresses)
          )
        """
    )
    return int(cur.rowcount or 0)


def remap_borderline_after_merges(conn: Any, merges: list[tuple[int, int, float]], committed: set[int]) -> None:
    """Remap open and deferred matches to the surviving cards, preserving the review state."""
    if not committed or not _table_exists(conn, "borderline_suggestions"):
        return
    raw_map = {int(absorbed): int(winner) for winner, absorbed, _score in merges if int(absorbed) in committed}

    def _resolve(aid: int) -> int:
        cur = aid
        seen: set[int] = set()
        while cur in raw_map and cur not in seen:
            seen.add(cur)
            cur = raw_map[cur]
        return cur

    # Most merges touch only two cards. Avoid inspecting every queued and skipped pair
    # for each individual merge in a long grouping job.
    changed = sorted(raw_map)
    rows = []
    for start in range(0, len(changed), 400):
        chunk = changed[start:start + 400]
        slots = ",".join("?" for _ in chunk)
        rows.extend(conn.execute(
            f"""
            SELECT id, actress_a, actress_b, crop_a, crop_b, status
            FROM borderline_suggestions
            WHERE status IN ('pending', 'skipped')
              AND (actress_a IN ({slots}) OR actress_b IN ({slots}))
            """,
            chunk + chunk,
        ))
    visited: set[int] = set()
    for row in rows:
        if row["id"] in visited:
            continue
        visited.add(row["id"])
        a = _resolve(int(row["actress_a"]))
        b = _resolve(int(row["actress_b"]))
        if a == b:
            conn.execute("DELETE FROM borderline_suggestions WHERE id = ?", (int(row["id"]),))
            continue
        ra = conn.execute("SELECT id FROM actresses WHERE id = ?", (a,)).fetchone()
        rb = conn.execute("SELECT id FROM actresses WHERE id = ?", (b,)).fetchone()
        if not ra or not rb:
            conn.execute("DELETE FROM borderline_suggestions WHERE id = ?", (int(row["id"]),))
            continue
        na, nb = _canon_pair(a, b)
        if conn.execute(
            "SELECT 1 FROM actress_exclusions WHERE actress_a = ? AND actress_b = ? LIMIT 1",
            (na, nb),
        ).fetchone():
            conn.execute("DELETE FROM borderline_suggestions WHERE id = ?", (int(row["id"]),))
            continue
        crop_a, crop_b = row["crop_a"], row["crop_b"]
        if a > b:
            # Keep each crop aligned with its actress when swapping to canonical (na, nb) order.
            crop_a, crop_b = crop_b, crop_a
        if (na, nb) != (int(row["actress_a"]), int(row["actress_b"])) or crop_a != row["crop_a"] or crop_b != row["crop_b"]:
            clash = conn.execute(
                "SELECT id, status FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ? AND id != ?",
                (na, nb, int(row["id"])),
            ).fetchone()
            if clash:
                if row["status"] == "skipped" and clash["status"] == "pending":
                    conn.execute(
                        "UPDATE borderline_suggestions SET status = 'skipped', resolved_at = "
                        "(SELECT resolved_at FROM borderline_suggestions WHERE id = ?) WHERE id = ?",
                        (row["id"], clash["id"]),
                    )
                conn.execute("DELETE FROM borderline_suggestions WHERE id = ?", (int(row["id"]),))
            else:
                conn.execute(
                    "UPDATE borderline_suggestions SET actress_a = ?, actress_b = ?, crop_a = ?, crop_b = ? WHERE id = ?",
                    (na, nb, crop_a, crop_b, int(row["id"])),
                )


_BORDERLINE_REASON_LABELS = {
    "near_strong_merge": "Close to the automatic merge line",
    "near_multipose": "Several poses look similar, but not enough to merge",
    "near_centroid": "The group averages look alike",
    "near_512d_match": "Close 512-D facial embedding match",
    "graph_borderline": "Close match found during graph clustering",
    "incremental_borderline": "Close match found during incremental grouping",
    "asnorm_held": "Held back because another actress is almost as close",
    "near_threshold": "Close match that Auto Grouping would not decide alone",
    "borderline": "Close match that Auto Grouping would not decide alone",
}


def humanize_borderline_reason(reason: str) -> str:
    raw = str(reason or "").split("|", 1)[0].strip()
    if not raw:
        return _BORDERLINE_REASON_LABELS["borderline"]
    labels = [_BORDERLINE_REASON_LABELS.get(part.strip(), part.strip().replace("_", " ")) for part in raw.split(",") if part.strip()]
    return "; ".join(labels) if labels else _BORDERLINE_REASON_LABELS["borderline"]


REVIEW_PAGE_SIZE = 80


def _actress_is_reviewable(conn: Any, actress_id: int) -> bool:
    """Named cards, cards with a playable video, and cards with eligible faces can be reviewed."""
    row = conn.execute(
        """
        SELECT 1 FROM actresses a
        WHERE a.id = ?
          AND (
              COALESCE(a.is_named, 0) = 1
              OR EXISTS (
                  SELECT 1 FROM videos v
                  WHERE v.primary_actress_id = a.id AND v.probe_status = 'ok' AND v.is_missing = 0
              )
              OR EXISTS (
                  SELECT 1 FROM face_observations fo
                  WHERE fo.actress_id = a.id AND fo.eligible_cross_video = 1
              )
          )
        LIMIT 1
        """,
        (int(actress_id),),
    ).fetchone()
    return row is not None


_REVIEWABLE_PAIRS = """
        FROM borderline_suggestions s
        JOIN actresses aa ON aa.id = s.actress_a
        JOIN actresses ab ON ab.id = s.actress_b
        WHERE s.status = ? AND s.actress_a != s.actress_b
          AND NOT EXISTS (
              SELECT 1 FROM actress_exclusions ae
              WHERE ae.actress_a = MIN(s.actress_a, s.actress_b)
                AND ae.actress_b = MAX(s.actress_a, s.actress_b)
          )
          AND (
              COALESCE(aa.is_named, 0) = 1
              OR EXISTS (SELECT 1 FROM videos v WHERE v.primary_actress_id = s.actress_a AND v.probe_status = 'ok' AND v.is_missing = 0)
              OR EXISTS (SELECT 1 FROM face_observations fo WHERE fo.actress_id = s.actress_a AND fo.eligible_cross_video = 1)
          )
          AND (
              COALESCE(ab.is_named, 0) = 1
              OR EXISTS (SELECT 1 FROM videos v WHERE v.primary_actress_id = s.actress_b AND v.probe_status = 'ok' AND v.is_missing = 0)
              OR EXISTS (SELECT 1 FROM face_observations fo WHERE fo.actress_id = s.actress_b AND fo.eligible_cross_video = 1)
          )
"""


def count_borderline_suggestions(conn: Any, *, skipped: bool = False) -> int:
    if not _table_exists(conn, "borderline_suggestions"):
        return 0
    status = "skipped" if skipped else "pending"
    return int(conn.execute("SELECT COUNT(*) " + _REVIEWABLE_PAIRS, (status,)).fetchone()[0])


def list_borderline_suggestions(
    conn: Any, *, skipped: bool = False, page: int = 1, suggestion_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    if not _table_exists(conn, "borderline_suggestions"):
        return []
    by_id = "AND s.id = ?" if suggestion_id is not None else ""
    params = [suggestion_id] if suggestion_id is not None else []
    rows = conn.execute(
        f"""
        SELECT s.id, s.actress_a, s.actress_b, s.score, s.reason, s.crop_a, s.crop_b, s.created_at,
               s.resolved_at, aa.updated_at AS changed_a, ab.updated_at AS changed_b,
               aa.name AS name_a, ab.name AS name_b,
               aa.is_named AS named_a, ab.is_named AS named_b,
               (SELECT COUNT(*) FROM videos v WHERE v.primary_actress_id = s.actress_a AND v.probe_status = 'ok' AND v.is_missing = 0) AS videos_a,
               (SELECT COUNT(*) FROM videos v WHERE v.primary_actress_id = s.actress_b AND v.probe_status = 'ok' AND v.is_missing = 0) AS videos_b
        {_REVIEWABLE_PAIRS} {by_id}
        ORDER BY s.score DESC, s.id ASC
        """,
        ("skipped" if skipped else "pending", *params),
    ).fetchall()
    if not rows:
        return []
    unique_aids = sorted({int(r["actress_a"]) for r in rows} | {int(r["actress_b"]) for r in rows})
    crops_by_aid: dict[int, list[str]] = defaultdict(list)
    video_by_aid: dict[int, dict[str, Any]] = {}
    for start in range(0, len(unique_aids), 500):
        chunk = unique_aids[start:start + 500]
        ph = ",".join("?" for _ in chunk)
        for cr in conn.execute(
            f"""
            WITH distinct_crops AS (
                SELECT actress_id, crop_asset_rel, MIN(video_id) AS video_id, MAX(det_score) AS quality, MIN(id) AS first_id
                FROM face_observations
                WHERE actress_id IN ({ph}) AND crop_asset_rel IS NOT NULL AND crop_asset_rel != ''
                  AND eligible_cross_video = 1
                GROUP BY actress_id, crop_asset_rel
            ), per_video AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY actress_id, video_id ORDER BY quality DESC, first_id
                ) AS video_rank FROM distinct_crops
            ), ranked AS (
                SELECT actress_id, crop_asset_rel,
                       ROW_NUMBER() OVER (PARTITION BY actress_id ORDER BY video_rank, quality DESC, first_id) AS rn
                FROM per_video
            )
            SELECT actress_id, crop_asset_rel FROM ranked WHERE rn <= 6 ORDER BY actress_id, rn
            """,
            chunk,
        ):
            crops_by_aid[int(cr["actress_id"])].append(str(cr["crop_asset_rel"]))
        for vr in conn.execute(
            f"""
            SELECT id, primary_actress_id, filename, title
            FROM videos WHERE id IN (
                SELECT MIN(id) FROM videos
                WHERE primary_actress_id IN ({ph}) AND probe_status = 'ok' AND is_missing = 0
                GROUP BY primary_actress_id
            )
            """,
            chunk,
        ).fetchall():
            aid_v = int(vr["primary_actress_id"])
            if aid_v not in video_by_aid:
                video_by_aid[aid_v] = {
                    "id": int(vr["id"]),
                    "filename": vr["filename"],
                    "title": vr["title"] or vr["filename"],
                }

    # The original match can be outside the four samples or have moved after a split.
    # Look up only this page's paths using the crop index, including co-star clips.
    paths = {path for samples in crops_by_aid.values() for path in samples}
    paths.update(r[key] for r in rows for key in ("crop_a", "crop_b") if r[key])
    known: set[str] = set()
    valid: set[tuple[int, str]] = set()
    sources: dict[tuple[int, str], dict[str, Any]] = {}
    primary_sources: set[tuple[int, str]] = set()
    if paths:
        paths_list = sorted(paths)
        for start in range(0, len(paths_list), 400):
            chunk_paths = paths_list[start:start + 400]
            ph = ",".join("?" for _ in chunk_paths)
            for cr in conn.execute(
                f"""
                SELECT fo.crop_asset_rel, fo.actress_id, fo.eligible_cross_video, v.id, v.filename, v.title, v.primary_actress_id
                FROM face_observations fo
                LEFT JOIN videos v ON v.id = fo.video_id AND v.probe_status = 'ok' AND v.is_missing = 0
                WHERE fo.crop_asset_rel IN ({ph}) ORDER BY fo.id
                """,
                tuple(chunk_paths),
            ):
                path = cr["crop_asset_rel"]
                known.add(path)
                if cr["eligible_cross_video"] and cr["actress_id"]:
                    key = (cr["actress_id"], path)
                    valid.add(key)
                    if cr["id"] and key not in sources:
                        sources[key] = {"id": cr["id"], "filename": cr["filename"], "title": cr["title"] or cr["filename"]}
                        if cr["primary_actress_id"] == cr["actress_id"]:
                            primary_sources.add(key)

    def portraits(aid: int, original: Optional[str]) -> dict[str, Any]:
        if original in known and (aid, original) not in valid:
            original = None
        samples = crops_by_aid.get(aid, [])
        cover = original or (samples[0] if samples else None)
        clips = {path: sources[aid, path] for path in [cover, *samples] if path and (aid, path) in sources}
        video = clips[cover] if (aid, cover) in primary_sources else video_by_aid.get(aid)
        return {"crop": cover, "crops": samples, "crop_videos": clips, "video": video}

    items = []
    for r in rows:
        actress_a = int(r["actress_a"])
        actress_b = int(r["actress_b"])
        evidence = {
            f"{key}_{side}": value
            for side, aid in (("a", actress_a), ("b", actress_b))
            for key, value in portraits(aid, r[f"crop_{side}"]).items()
        }
        from .review_ops import match_crops_by_pose, review_uncertainty
        pose_a = _crop_pose_rows(conn, actress_a, evidence.get("crops_a") or [])
        pose_b = _crop_pose_rows(conn, actress_b, evidence.get("crops_b") or [])
        compare_pairs = match_crops_by_pose(pose_a, pose_b)
        evidence["compare_pairs"] = compare_pairs
        evidence["crop_poses_a"] = pose_a
        evidence["crop_poses_b"] = pose_b
        # Derive the same revision for a paged read and a single-pair check in the write transaction.
        snapshot = json.dumps([dict(r), evidence], sort_keys=True)
        revision = hashlib.sha256(snapshot.encode()).hexdigest()
        items.append({
            "id": int(r["id"]),
            "actress_a": actress_a,
            "actress_b": actress_b,
            "name_a": r["name_a"] or f"Unidentified #{actress_a}",
            "name_b": r["name_b"] or f"Unidentified #{actress_b}",
            "named_a": bool(r["named_a"]),
            "named_b": bool(r["named_b"]),
            "videos_a": int(r["videos_a"] or 0),
            "videos_b": int(r["videos_b"] or 0),
            "score": float(r["score"]),
            "reason": r["reason"],
            "reason_label": humanize_borderline_reason(str(r["reason"] or "")),
            "uncertainty": review_uncertainty(float(r["score"]), str(r["reason"] or "")),
            **evidence,
            "revision": revision,
            "created_at": r["created_at"],
        })
    if suggestion_id is None:
        from .review_ops import cluster_review_pairs
        items = cluster_review_pairs(items)
        start = (max(page, 1) - 1) * REVIEW_PAGE_SIZE
        items = items[start:start + REVIEW_PAGE_SIZE]
    return items


def _crop_pose_rows(conn: Any, actress_id: int, crops: list[str]) -> list[dict[str, Any]]:
    rows = []
    for crop in crops:
        pose = conn.execute(
            """
            SELECT pose_yaw, pose_pitch FROM face_observations
            WHERE actress_id = ? AND crop_asset_rel = ?
            ORDER BY det_score DESC, id LIMIT 1
            """,
            (actress_id, crop),
        ).fetchone()
        rows.append({
            "crop": crop,
            "yaw": float(pose["pose_yaw"] or 0.0) if pose else 0.0,
            "pitch": float(pose["pose_pitch"] or 0.0) if pose else 0.0,
        })
    return rows


def library_pipeline_status(conn: Any) -> dict[str, Any]:
    """Counts and the next useful library step for onboarding and re-runs."""
    sources = int(conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0] or 0)
    videos = int(conn.execute(
        "SELECT COUNT(*) FROM videos WHERE probe_status = 'ok' AND is_missing = 0"
    ).fetchone()[0] or 0)
    unscanned = int(conn.execute(
        """
        SELECT COUNT(*) FROM videos
        WHERE probe_status = 'ok' AND is_missing = 0
          AND (face_scanned_sig IS NULL OR face_scanned_sig = '')
        """
    ).fetchone()[0] or 0)
    unanalyzed = int(conn.execute(
        """
        SELECT COUNT(*) FROM videos
        WHERE probe_status = 'ok' AND is_missing = 0
          AND (analyzed_model_id IS NULL OR analyzed_model_id = '')
        """
    ).fetchone()[0] or 0)
    actresses = int(conn.execute("SELECT COUNT(*) FROM actresses").fetchone()[0] or 0)
    unnamed = int(conn.execute("SELECT COUNT(*) FROM actresses WHERE COALESCE(is_named, 0) = 0").fetchone()[0] or 0)
    pending = count_borderline_suggestions(conn)
    labels = 0
    if _table_exists(conn, "grouping_calibration_labels"):
        labels = int(conn.execute(
            "SELECT COUNT(*) FROM grouping_calibration_labels WHERE label IN ('same', 'different')"
        ).fetchone()[0] or 0)
    review_labels = 0
    if _table_exists(conn, "borderline_suggestions"):
        review_labels = int(conn.execute(
            "SELECT COUNT(*) FROM borderline_suggestions WHERE status IN ('same', 'different')"
        ).fetchone()[0] or 0)
    anchors = 0
    if _table_exists(conn, "actress_anchor_faces"):
        anchors = int(conn.execute("SELECT COUNT(*) FROM actress_anchor_faces").fetchone()[0] or 0)

    if sources == 0:
        next_step = "add_folder"
    elif videos == 0:
        next_step = "folder_scan"
    elif unscanned > 0:
        next_step = "face_scan"
    elif pending > 0:
        next_step = "review_matches"
    elif unnamed > 0 or (labels + review_labels) < 6:
        next_step = "help_grouping"
    else:
        next_step = "ready"

    return {
        "sources": sources,
        "videos": videos,
        "unscanned_faces": unscanned,
        "unanalyzed": unanalyzed,
        "actress_groups": actresses,
        "unnamed_groups": unnamed,
        "pending_reviews": pending,
        "teach_labels": labels,
        "review_decisions": review_labels,
        "pinned_anchors": anchors,
        "next_step": next_step,
    }


def _review_evidence(conn: Any, a: int, b: int, reason: str, crop_a: Optional[str], crop_b: Optional[str]) -> str:
    """Freeze the two representative video IDs before ownership changes."""
    def _rep_video_id(aid: int, crop: Optional[str]) -> Optional[int]:
        r = conn.execute(
            """
            SELECT fo.video_id
            FROM face_observations fo
            JOIN videos v ON v.id = fo.video_id
            WHERE fo.actress_id = ? AND fo.eligible_cross_video = 1
              AND v.primary_actress_id = ?
            ORDER BY CASE WHEN fo.crop_asset_rel = ? THEN 0 ELSE 1 END, fo.det_score DESC, fo.id LIMIT 1
            """,
            (aid, aid, crop),
        ).fetchone()
        # A co-star's video would train the primary person instead of the reviewed face.
        return int(r[0]) if r else None

    va, vb = _rep_video_id(a, crop_a), _rep_video_id(b, crop_b)
    reason = reason.split("|vids=", 1)[0]
    return f"{reason}|vids={va},{vb}" if va and vb and va != vb else reason


def resolve_borderline_suggestion(
    conn: Any,
    suggestion_id: int,
    action: str,
    *,
    filter_male_costars: bool = True,
    expected_pair: Optional[tuple[int, int]] = None,
    expected_revision: Optional[str] = None,
    winner_id: Optional[int] = None,
    from_skipped: bool = False,
) -> dict[str, Any]:
    """Require an explicit skipped-queue decision so a stale pending client cannot reopen a skip."""
    valid = ("same_person", "different", "restore" if from_skipped else "skip")
    if action not in valid:
        raise ValueError("Action unavailable for this review queue")
    if from_skipped and expected_pair is None:
        raise ValueError("Reload skipped matches before deciding.")
    row = conn.execute("SELECT * FROM borderline_suggestions WHERE id = ?", (suggestion_id,)).fetchone()
    if not row:
        raise KeyError("Suggested merge not found")
    status = "skipped" if from_skipped else "pending"
    if str(row["status"]) != status:
        raise ValueError("Suggested merge is already resolved or has moved to another queue")
    a = int(row["actress_a"])
    b = int(row["actress_b"])
    if expected_pair is not None and expected_pair != (a, b):
        raise ValueError("The cards changed during review. Reload before deciding.")
    if winner_id is not None and (action != "same_person" or winner_id not in (a, b)):
        raise ValueError("Choose a card from this pair to keep.")
    if expected_revision is not None:
        current = list_borderline_suggestions(conn, skipped=from_skipped, suggestion_id=suggestion_id)
        if not current or current[0]["revision"] != expected_revision:
            raise ValueError("The match changed. Check the refreshed pair before deciding.")
    elif not conn.execute("SELECT 1 " + _REVIEWABLE_PAIRS + " AND s.id = ?", (status, suggestion_id)).fetchone():
        raise ValueError("This pair is no longer available for review.")
    now = time.time()

    result: dict[str, Any] = {"id": suggestion_id, "action": action, "actress_a": a, "actress_b": b}
    if action == "restore":
        conn.execute("UPDATE borderline_suggestions SET status = 'pending', created_at = ?, resolved_at = NULL WHERE id = ?", (now, suggestion_id))
        result["status"] = "pending"
        return result
    if action == "skip":
        conn.execute(
            "UPDATE borderline_suggestions SET status = 'skipped', resolved_at = ? WHERE id = ?",
            (now, suggestion_id),
        )
        result["status"] = "skipped"
        return result
    if action == "different":
        conn.execute(
            "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', 0, ?)",
            (*_canon_pair(a, b), now),
        )
        base_reason = _review_evidence(conn, a, b, row["reason"], row["crop_a"], row["crop_b"])
        conn.execute(
            "UPDATE borderline_suggestions SET status = 'different', reason = ?, resolved_at = ? WHERE id = ?",
            (base_reason, now, suggestion_id),
        )
        try:
            from .review_ops import pair_prototype_similarity
            evidence = pair_prototype_similarity(conn, a, b)
            conn.execute(
                "UPDATE borderline_suggestions SET decision_score = ?, decision_evidence = ? WHERE id = ?",
                (float(row["score"] or 0.0), float(evidence or 0.0), suggestion_id),
            )
        except Exception:
            pass
        result["status"] = "different"
        return result

    # Same person: prefer the named or lower id as the surviving record, using the existing safe merge.
    ra = conn.execute("SELECT id, is_named, name FROM actresses WHERE id = ?", (a,)).fetchone()
    rb = conn.execute("SELECT id, is_named, name FROM actresses WHERE id = ?", (b,)).fetchone()
    if not ra or not rb:
        raise KeyError("Actress not found for merge")
    if winner_id is None and ra["is_named"] and rb["is_named"] and (ra["name"] or "") != (rb["name"] or ""):
        raise ValueError("Choose which name to keep before merging two named cards.")
    if winner_id is not None:
        if not (ra["is_named"] and rb["is_named"]):
            raise ValueError("The name choice requires two named cards.")
        winner, absorbed = (a, b) if winner_id == a else (b, a)
    elif ra["is_named"] and not rb["is_named"]:
        winner, absorbed = a, b
    elif rb["is_named"] and not ra["is_named"]:
        winner, absorbed = b, a
    else:
        winner, absorbed = (a, b) if a < b else (b, a)
    affected_video_ids = {
        int(vr[0]) for vr in conn.execute(
            "SELECT id FROM videos WHERE primary_actress_id IN (?, ?) "
            "UNION SELECT DISTINCT video_id FROM face_observations WHERE actress_id IN (?, ?)",
            (winner, absorbed, winner, absorbed),
        ).fetchall()
        if vr[0] is not None
    }
    merged = merge_actress_records(conn, winner, absorbed, is_manual=True)
    if not merged.get("merged"):
        raise ValueError("The cards could not be merged. Reload before deciding.")
    if affected_video_ids:
        _recompute_primary_actresses(
            conn,
            filter_male_costars=filter_male_costars,
            video_ids=affected_video_ids,
            actress_ids={winner, absorbed},
        )
    result["status"] = "same"
    result["merge"] = merged
    return result


def list_anchor_faces(conn: Any, actress_id: int) -> list[dict[str, Any]]:
    if not _table_exists(conn, "actress_anchor_faces"):
        return []
    rows = conn.execute(
        """
        SELECT id, actress_id, observation_id, crop_asset_rel, pose_hint, created_at
        FROM actress_anchor_faces
        WHERE actress_id = ?
        ORDER BY id ASC
        """,
        (actress_id,),
    ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "actress_id": int(r["actress_id"]),
            "observation_id": int(r["observation_id"]) if r["observation_id"] is not None else None,
            "crop_asset_rel": r["crop_asset_rel"],
            "pose_hint": r["pose_hint"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def pin_anchor_face(
    conn: Any,
    actress_id: int,
    *,
    observation_id: Optional[int] = None,
    crop_asset_rel: Optional[str] = None,
) -> dict[str, Any]:
    if not conn.execute("SELECT 1 FROM actresses WHERE id = ?", (actress_id,)).fetchone():
        raise KeyError("Actress not found")
    obs = None
    if observation_id is not None:
        obs = conn.execute(
            "SELECT id, actress_id, crop_asset_rel, pose_yaw FROM face_observations WHERE id = ?",
            (observation_id,),
        ).fetchone()
    elif crop_asset_rel:
        obs = conn.execute(
            """
            SELECT id, actress_id, crop_asset_rel, pose_yaw
            FROM face_observations
            WHERE actress_id = ? AND crop_asset_rel = ?
            ORDER BY id DESC LIMIT 1
            """,
            (actress_id, crop_asset_rel),
        ).fetchone()
    if not obs or int(obs["actress_id"] or 0) != actress_id:
        raise KeyError("Face crop not found on this actress")
    existing = conn.execute(
        "SELECT * FROM actress_anchor_faces WHERE actress_id = ? AND observation_id = ?",
        (actress_id, int(obs["id"])),
    ).fetchone()
    if existing:
        return {
            "id": int(existing["id"]),
            "actress_id": actress_id,
            "observation_id": int(obs["id"]),
            "crop_asset_rel": existing["crop_asset_rel"],
            "pose_hint": existing["pose_hint"],
            "pinned_count": int(conn.execute("SELECT COUNT(*) FROM actress_anchor_faces WHERE actress_id = ?", (actress_id,)).fetchone()[0]),
        }
    count = int(conn.execute("SELECT COUNT(*) FROM actress_anchor_faces WHERE actress_id = ?", (actress_id,)).fetchone()[0])
    if count >= MAX_PINNED_ANCHORS:
        raise ValueError(f"An actress can pin at most {MAX_PINNED_ANCHORS} anchor faces")
    yaw = float(obs["pose_yaw"] or 0.0)
    pose_hint = "profile" if abs(yaw) >= 0.35 else "frontal"
    conn.execute(
        """
        INSERT OR IGNORE INTO actress_anchor_faces
            (actress_id, observation_id, crop_asset_rel, pose_hint, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (actress_id, int(obs["id"]), obs["crop_asset_rel"], pose_hint, time.time()),
    )
    row = conn.execute(
        "SELECT * FROM actress_anchor_faces WHERE actress_id = ? AND observation_id = ?",
        (actress_id, int(obs["id"])),
    ).fetchone()
    return {
        "id": int(row["id"]),
        "actress_id": actress_id,
        "observation_id": int(obs["id"]),
        "crop_asset_rel": row["crop_asset_rel"],
        "pose_hint": row["pose_hint"],
        "pinned_count": int(conn.execute("SELECT COUNT(*) FROM actress_anchor_faces WHERE actress_id = ?", (actress_id,)).fetchone()[0]),
    }


def unpin_anchor_face(conn: Any, actress_id: int, anchor_id: int) -> dict[str, Any]:
    row = conn.execute(
        "SELECT id FROM actress_anchor_faces WHERE id = ? AND actress_id = ?",
        (anchor_id, actress_id),
    ).fetchone()
    if not row:
        raise KeyError("Pinned anchor not found")
    conn.execute("DELETE FROM actress_anchor_faces WHERE id = ?", (anchor_id,))
    return {"id": anchor_id, "actress_id": actress_id, "unpinned": True}


def _is_distinct_frame(fk: Optional[str]) -> bool:
    # An old sliding sheet window can span multiple shots, unlike a tile or a video frame.
    return bool(fk) and (":sheet:legacy_win_" not in fk or ":f" in fk.split(":sheet:legacy_win_", 1)[1])


def _record_same_frame_pairs(conn: Any, vid: int, observations: Any, now: float) -> set[tuple[int, int]]:
    by_frame: dict[str, set[int]] = defaultdict(set)
    for o in observations:
        if o["actress_id"] is not None and _is_distinct_frame(o["frame_key"]):
            by_frame[o["frame_key"]].add(int(o["actress_id"]))
    pairs = {pair for ids in by_frame.values() for pair in combinations(sorted(ids), 2)}
    if pairs:
        conn.executemany(
            "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) "
            "VALUES (?, ?, 'same_frame', ?, ?)",
            [(a, b, vid, now) for a, b in sorted(pairs)],
        )
    return pairs


def _prune_replaced_frame_pairs(conn: Any, vid: int) -> None:
    """A partial rescan can replace sheet tracks but cannot reconstruct capped core frames."""
    conn.execute(
        """
        WITH retained AS (
            SELECT DISTINCT actress_id FROM face_observations
            WHERE video_id = ? AND actress_id IS NOT NULL AND source_kind != 'reference'
        )
        DELETE FROM actress_exclusions WHERE reason = 'same_frame' AND video_id = ?
          AND (actress_a NOT IN (SELECT actress_id FROM retained)
               OR actress_b NOT IN (SELECT actress_id FROM retained))
        """, (vid, vid),
    )


def _transfer_frame_exclusions(conn: Any, vid: int, old: Optional[int], new: Optional[int], now: float) -> None:
    """Move evidence for this video only, including frames lost to the scan's per-track cap."""
    if old is not None and old != new:
        args = (vid, old, old)
        where = "reason = 'same_frame' AND video_id = ? AND (actress_a = ? OR actress_b = ?)"
        rows = conn.execute(f"SELECT actress_a, actress_b FROM actress_exclusions WHERE {where}", args).fetchall()
        conn.execute(f"DELETE FROM actress_exclusions WHERE {where}", args)
        if new is not None:
            for a, b in rows:
                other = b if a == old else a
                if other != new:
                    conn.execute(
                        "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) "
                        "VALUES (?, ?, 'same_frame', ?, ?)",
                        (*_canon_pair(new, other), vid, now),
                    )
    _record_same_frame_pairs(conn, vid, conn.execute(
        "SELECT frame_key, actress_id FROM face_observations WHERE video_id = ?", (vid,)
    ), now)


def _encode_crop_jpg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode face crop JPEG")
    return buf.tobytes()


# ---- Pure Algorithmic 0.15.3 Scalable Grouping Core (usable directly on 15,000+ fixtures!) ----

@dataclass
class GroupProfile:
    group_id: int
    embeddings: np.ndarray              # shape (K, D), float32, L2-normalized, deduplicated distinct views
    qualities: np.ndarray               # shape (K,), float32 quality/sharpness weights
    sources: tuple[str, ...] = ()       # e.g. ('thumbnail', 'frame', 'sheet_tile', ...)
    is_named: bool = False
    canonical_name: Optional[str] = None
    best_crop_ref: Optional[str] = None
    aux_embeddings: Optional[np.ndarray] = None  # shape (K, D_aux), float32 L2-normalized aligned 1:1 with embeddings
    aux_model_id: Optional[str] = None           # 'adaface-ir101' | 'arcface-w600k' | 'arcface-r100' | 'clip-vit-b32' | None
    video_entries: tuple[tuple[str, str], ...] = ()  # deduplicated (norm_parent_dir, filename)
    aliases: tuple[str, ...] = ()                    # normalized aliases for named actresses
    w600k_embeddings: Optional[np.ndarray] = None    # shape (K, 512), aligned 1:1 with embeddings or w600k_qualities
    adaface_embeddings: Optional[np.ndarray] = None  # shape (K, 512), aligned 1:1 with embeddings or adaface_qualities
    female_prob: Optional[float] = None              # age-free presentation role prior in [0, 1]
    crop_refs: tuple[str, ...] = ()                  # aligned 1:1 crop asset refs for 2x2 VLM montages
    w600k_qualities: Optional[np.ndarray] = None     # optional shape (Kw,) quality weights for partial w600k_embeddings
    adaface_qualities: Optional[np.ndarray] = None   # optional shape (Ka,) quality weights for partial adaface_embeddings
    _anchor_cache: np.ndarray = field(init=False, repr=False, compare=False)
    _aux_anchor_cache: Optional[np.ndarray] = field(init=False, repr=False, compare=False)
    _w600k_anchor_cache: Optional[np.ndarray] = field(init=False, repr=False, compare=False)
    _adaface_anchor_cache: Optional[np.ndarray] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._anchor_cache = self._weighted_anchor(self.embeddings)
        self._aux_anchor_cache = (
            self._weighted_anchor(self.aux_embeddings)
            if (self.aux_embeddings is not None and len(self.aux_embeddings) > 0)
            else None
        )
        self._w600k_anchor_cache = (
            self._weighted_anchor(self.w600k_embeddings, self.w600k_qualities)
            if (self.w600k_embeddings is not None and len(self.w600k_embeddings) > 0)
            else None
        )
        self._adaface_anchor_cache = (
            self._weighted_anchor(self.adaface_embeddings, self.adaface_qualities)
            if (self.adaface_embeddings is not None and len(self.adaface_embeddings) > 0)
            else None
        )

    def _weighted_anchor(self, mat: np.ndarray, quals: Optional[np.ndarray] = None) -> np.ndarray:
        if len(mat) == 1:
            return mat[0]
        # Alpha-QE quality weighting sharpens centroids toward sharp, unoccluded views
        src_q = quals if (quals is not None and len(quals) == len(mat)) else self.qualities
        if len(src_q) != len(mat):
            return _l2_normalize(np.mean(mat, axis=0))
        qw = np.power(np.maximum(0.05, src_q.astype(np.float32)), 1.15)
        w = qw / (float(np.sum(qw)) + 1e-8)
        centroid = np.sum(mat * w[:, None], axis=0)
        return _l2_normalize(centroid)

    @property
    def anchor(self) -> np.ndarray:
        return self._anchor_cache

    @property
    def aux_anchor(self) -> Optional[np.ndarray]:
        return self._aux_anchor_cache

    @property
    def w600k_anchor(self) -> Optional[np.ndarray]:
        return self._w600k_anchor_cache

    @property
    def adaface_anchor(self) -> Optional[np.ndarray]:
        return self._adaface_anchor_cache


_GENERIC_FILENAME_TOKENS: frozenset[str] = frozenset({
    "1080p", "720p", "480p", "360p", "2160p", "4k", "8k", "60fps", "30fps",
    "hd", "fhd", "uhd", "sd", "x264", "x265", "h264", "h265", "hevc", "av1", "aac",
    "mp4", "mkv", "avi", "mov", "wmv", "webm", "m4v", "mpeg", "ts", "mts",
    "web", "webdl", "webrip", "bluray", "bdrip", "hdrip", "rip",
    "uncensored", "censored", "sub", "engsub", "chsub", "raw", "full", "final",
    "v1", "v2", "vid", "video", "videos", "img", "image", "movie", "clip", "clips",
    "file", "rec", "record", "recording", "cam", "webcam", "dsc", "stream",
    "download", "downloads", "untitled", "new", "copy", "sample", "preview", "trailer",
    "bonus", "extra", "part", "pt", "cd", "disc", "disk", "scene", "sc", "ep",
    "episode", "vol", "set", "take", "ch", "chapter", "seg", "segment", "studio",
    "pack", "collection", "compilation", "best", "top", "hot", "sexy", "babe",
    "girl", "solo", "pov", "amateur", "homemade", "leaked", "onlyfans", "fansly",
    "manyvids", "pornhub", "xvideos", "xhamster", "brazzers", "bangbros",
    "realitykings", "naughtyamerica", "vixen", "blacked", "tushy", "deeper",
    "slayed", "mofos", "evilangel", "digitalplayground", "metart", "hegre",
    "jav", "fc2", "ppv", "carib", "1pondo", "heyzo", "tokyo", "vr",
    "anal", "bj", "cumshot", "creampie", "teen", "milf", "lingerie", "cosplay", "roleplay",
})

_NON_RELEASE_CODE_PREFIXES: frozenset[str] = frozenset({
    "vid", "img", "mov", "dsc", "rec", "cam", "part", "pt", "ep", "vol", "cd",
    "disc", "disk", "scene", "sc", "hd", "fhd", "uhd", "mp4", "mkv", "avi",
    "x264", "x265", "h264", "h265", "av1", "web", "rip", "clip", "set", "ch",
    "seg", "take", "sub", "raw", "top", "hot", "vr", "fps",
})

_GENERIC_FOLDER_TOKENS: frozenset[str] = _GENERIC_FILENAME_TOKENS | frozenset({
    "media", "library", "archive", "backup", "backups", "incoming", "inbox",
    "unsorted", "sorted", "misc", "other", "others", "temp", "tmp", "old",
    "favorites", "favorite", "favs", "fav", "liked", "watched", "unwatched", "towatch",
    "actresses", "actress", "performers", "performer", "models", "model",
    "stars", "star", "creators", "creator", "women", "collections", "packs",
    "sets", "series", "scenes", "episodes", "seasons", "season", "parts",
    "discs", "volume", "year", "years", "newfolder", "tosort",
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "adult", "nsfw", "xxx", "porn", "western", "asian", "japanese", "korean",
    "chinese", "european", "american", "latina", "ebony", "blonde", "brunette", "redhead",
    "pro", "professional", "bedroom", "kitchen", "bathroom", "shower", "beach",
    "pool", "poolside", "hotel", "car", "office", "gym", "outdoor", "outdoors",
    "indoor", "indoors", "public", "private", "home", "house", "room",
    "backstage", "bts", "casting", "audition", "interview", "massage", "yoga",
    "workout", "fitness", "dance", "dancing", "strip", "striptease", "tryon",
    "haul", "vlog", "diary", "vacation", "holiday", "christmas", "halloween",
    "valentine", "summer", "winter", "spring", "autumn", "morning", "night",
    "evening", "weekend", "party", "club", "bar", "date", "dinner", "couple",
    "couples", "threesome", "group", "orgy", "lesbian", "girlfriend", "wife",
    "mom", "stepmom", "sister", "stepsister", "teacher", "nurse", "maid",
    "student", "college", "school", "uniform", "bikini", "swimsuit", "dress",
    "heels", "stockings", "pantyhose", "feet", "foot", "latex", "leather",
    "bdsm", "fetish", "bondage", "domination", "submissive", "joi", "pmv",
    "hmv", "amv", "sfm", "hentai", "anime", "cgi", "deepfake", "shorts",
    "reels", "stories", "live", "livestream", "chaturbate", "stripchat",
    "bongacams", "cam4", "myfreecams", "mfc", "camsoda", "livejasmin",
    "skyprivate", "loyalfans", "justforfans", "fancentro", "clips4sale", "c4s",
    "iwantclips", "iwc", "modelhub", "xart", "joymii", "wowgirls", "nubile",
    "nubiles", "teamskeet", "mylf", "twistys", "babes", "wicked", "vivid",
    "penthouse", "playboy", "hustler", "score", "kink", "fetishnetwork",
    "spizoo", "julesjordan", "fakehub", "adulttime", "puretaboo", "girlsway",
    "badoink", "czechvr", "wankzvr", "sexlikereal", "slr", "moodyz", "ideapocket",
    "prestige", "kawaii", "madonna", "sod", "faleno", "attackers", "ebody",
    "premium", "rookie", "wanz", "fitch", "oppai", "ssis", "sone", "ipx", "ipzz",
    "abw", "abp", "midv", "mide", "pred", "sdde", "meyd", "cawd", "ebwh", "pppe",
    "snis", "ssni", "fc2ppv", "caribbeancom", "pacopacomama", "10musume",
    "muramura", "tokyohot",
})

_VIDEO_EXTS_FOR_STEM: frozenset[str] = frozenset({
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mpeg", ".mpg", ".ts", ".mts", ".wmv", ".flv",
})

# Allow part suffixes such as FC2-PPV-1234567_7; '_' is a word char so a trailing \b would miss them.
_FC2_RE = re.compile(r"(?i)(?:^|[^a-z0-9])fc2[-_\s]?ppv[-_\s]?(\d{5,8})(?!\d)")
_STUDIO_CODE_RE = re.compile(r"(?i)(?:^|[^a-z0-9])(?:([a-z]{2,6})-(\d{3,5})|([a-z]{2,6})_?(\d{3,5}))(?=$|[^0-9])")
_BRACKET_PART_RE = re.compile(r"(?i)[\(\[]\s*(?:(?:part|pt|cd|disc|disk|scene|sc|ep|vol)\s*[-_.]?\s*)?(?:\d{1,3}|[a-f])\s*[\)\]]")
_DATE_TOKEN_RE = re.compile(r"\b(?:19|20)\d{2}[-_.]?\d{2}[-_.]?\d{2}\b")
_TRAILING_NAMED_PART_RE = re.compile(
    r"(?i)(?:[-_.\s#]+(?:part|pt|cd|disc|disk|scene|sc|ep|episode|clip|vid|video|vol|set|take|ch|chapter|seg|segment)[-_.\s#]*(?:\d{1,3}|[a-f]))$"
)
_TRAILING_BARE_INDEX_RE = re.compile(r"(?i)(?:[-_.\s#]+(?:\d{1,3}|[a-f])|(?<=[a-z])\d{1,2})$")
_LEADING_INDEX_RE = re.compile(r"^\s*(?:s\d{1,2}e\d{1,3}|(?:\d{1,3}|[a-f])(?:\s*[-_.)\]]+))\s*", re.IGNORECASE)
_EPISODE_TAG_RE = re.compile(r"(?i)\bs\d{1,2}e\d{1,3}\b")
_LEADING_BRACKET_RE = re.compile(r"^\s*(?:\[([^\]]{2,48})\]|\(([^)]{2,48})\))\s*")
_SEG_SPLIT_RE = re.compile(r"(?:\s+[-–—|]\s+|_-_)")
_YEAR_OR_YM_RE = re.compile(r"^(?:19|20)\d{2}(?:[-_.\s]?\d{1,2}(?:[-_.\s]?\d{1,2})?)?$")


def _split_camel_case(text: str) -> str:
    """Split CamelCase ASCII boundaries before lowercasing (e.g. EvaElfieBeach01 -> Eva Elfie Beach01)."""
    if not any("A" <= ch <= "Z" for ch in text):
        return text
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    return s


def _normalize_performer_slot(raw_seg: str, *, max_tokens: int = 3) -> str:
    """Normalize a structured filename segment or folder name into a canonical performer candidate slot."""
    if not raw_seg:
        return ""
    s = unicodedata.normalize("NFKC", raw_seg).strip()
    if not s or _YEAR_OR_YM_RE.match(s):
        return ""
    s_lower = s.lower()
    if _FC2_RE.search(s_lower):
        return ""
    s_nodate = _DATE_TOKEN_RE.sub(" ", s_lower)
    for m in _STUDIO_CODE_RE.finditer(s_nodate):
        pref = (m.group(1) if m.group(1) is not None else m.group(3)).lower()
        if pref not in _NON_RELEASE_CODE_PREFIXES and pref not in _GENERIC_FILENAME_TOKENS:
            return ""
    s = _split_camel_case(s).lower()
    s = _BRACKET_PART_RE.sub(" ", s)
    s = _DATE_TOKEN_RE.sub(" ", s)
    s = _EPISODE_TAG_RE.sub(" ", s)
    s = _TRAILING_NAMED_PART_RE.sub("", s)
    s = _TRAILING_BARE_INDEX_RE.sub("", s)
    toks = [
        t for t in re.split(r"[\W_]+", s)
        if len(t) >= 2 and not t.isdigit() and t not in _GENERIC_FOLDER_TOKENS
    ]
    if not (1 <= len(toks) <= max_tokens):
        return ""
    joined = "".join(toks)
    if not _has_distinctive_text(joined):
        return ""
    return " ".join(toks)


def _has_distinctive_text(text: str) -> bool:
    """Return True if text has >= 5 ASCII letters or >= 2 non-ASCII letters (CJK/Kana/Hangul/Cyrillic)."""
    ascii_letters = 0
    non_ascii_letters = 0
    for ch in text:
        if ch.isalpha():
            if ch.isascii():
                ascii_letters += 1
            else:
                non_ascii_letters += 1
    return ascii_letters >= 5 or non_ascii_letters >= 2


def extract_filename_sequence_signature(
    norm_dir: str,
    filename: str,
    source_roots: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Extract normalized release code, sequence stem, structured pattern slots, folder ancestors, and name-search text."""
    clean_name = unicodedata.normalize("NFKC", filename or "").strip()
    p = Path(clean_name)
    stem = p.stem if p.suffix.lower() in _VIDEO_EXTS_FOR_STEM else clean_name
    stem_lower = stem.lower()
    stem_camel_lower = _split_camel_case(stem).lower()

    # 1. Detect studio / release catalog IDs on pre-CamelCase lowercase stem
    release_id: Optional[str] = None
    rel_span: Optional[tuple[int, int]] = None
    m_fc2 = _FC2_RE.search(stem_lower)
    if m_fc2:
        release_id = f"fc2-ppv-{m_fc2.group(1)}"
        rel_span = m_fc2.span()
    else:
        stem_nodate = _DATE_TOKEN_RE.sub(" ", stem_lower)
        for m in _STUDIO_CODE_RE.finditer(stem_nodate):
            if m.group(1) is not None:
                prefix = m.group(1).lower()
                num = m.group(2)
                span_cand = (m.start(1), m.end(2))
            else:
                prefix = m.group(3).lower()
                num = m.group(4)
                span_cand = (m.start(3), m.end(4))
            if prefix in _NON_RELEASE_CODE_PREFIXES or prefix in _GENERIC_FILENAME_TOKENS:
                continue
            release_id = f"{prefix}-{num.lstrip('0') or '0'}"
            rel_span = span_cand
            break

    is_bare_release = False
    if release_id is not None and rel_span is not None:
        rem = (stem_lower[: rel_span[0]] + " " + stem_lower[rel_span[1] :]).strip()
        rem = _BRACKET_PART_RE.sub(" ", rem)
        rem = _TRAILING_NAMED_PART_RE.sub("", rem)
        rem = _TRAILING_BARE_INDEX_RE.sub("", rem)
        rem_tokens = [
            t for t in re.split(r"[\W_]+", rem)
            if t and t not in _GENERIC_FILENAME_TOKENS and not t.isdigit() and not (len(t) == 1 and t in "abcdef")
        ]
        if not rem_tokens:
            is_bare_release = True

    # 2. Build stripped sequence stem for filename-sequence comparison (with CamelCase + leading-index stripping!)
    work = _LEADING_INDEX_RE.sub("", stem_camel_lower)
    work = _BRACKET_PART_RE.sub(" ", work)
    work = _DATE_TOKEN_RE.sub(" ", work)
    work = _EPISODE_TAG_RE.sub(" ", work)
    for _ in range(3):
        nxt = _TRAILING_NAMED_PART_RE.sub("", work).strip()
        if nxt == work:
            nxt = _TRAILING_BARE_INDEX_RE.sub("", work).strip()
        if nxt == work:
            break
        work = nxt

    raw_tokens = [t for t in re.split(r"[\W_]+", work) if t]
    distinctive_tokens = tuple(
        t for t in raw_tokens
        if len(t) >= 2 and not t.isdigit() and t not in _GENERIC_FILENAME_TOKENS
    )
    joined_distinctive = "".join(distinctive_tokens)
    if (not is_bare_release) and _has_distinctive_text(joined_distinctive):
        seq_core_stem = " ".join(distinctive_tokens)
        if len(distinctive_tokens) >= 2:
            prefix_key = " ".join(distinctive_tokens[:2])
        elif distinctive_tokens and (len(distinctive_tokens[0]) >= 6 or not distinctive_tokens[0].isascii()):
            prefix_key = distinctive_tokens[0]
        else:
            prefix_key = ""
    else:
        seq_core_stem = ""
        prefix_key = ""

    # 3. Extract structured filename pattern slots:
    #    - [Performer] Title / (Performer) Title
    #    - Performer - Title / Studio - Performer - Title / 01 - Performer - Part
    slot_candidates: list[str] = []
    m_br = _LEADING_BRACKET_RE.match(stem)
    if m_br:
        br_inner = (m_br.group(1) or m_br.group(2) or "").strip()
        slot_br = _normalize_performer_slot(br_inner, max_tokens=3)
        if slot_br:
            slot_candidates.append(slot_br)

    stem_no_br = _LEADING_BRACKET_RE.sub("", stem).strip()
    stem_no_lead = _LEADING_INDEX_RE.sub("", stem_no_br).strip()
    segs = [seg.strip() for seg in _SEG_SPLIT_RE.split(stem_no_lead) if seg.strip()]
    if len(segs) >= 2:
        # Inspect early delimiter segments (skipping generic/studio/date prefixes like "Brazzers - Jane Doe - ...")
        for s_idx in range(min(3, len(segs) - 1 if len(segs) == 2 else 3)):
            seg_slot = _normalize_performer_slot(segs[s_idx], max_tokens=3)
            if seg_slot and seg_slot not in slot_candidates:
                slot_candidates.append(seg_slot)
                if s_idx == 0:
                    # Also check segs[1] when segs[0] could be an unknown studio name and segs[1] is the performer
                    continue
                break

    pattern_slots = tuple(slot_candidates[:3])

    # 4. Extract relative folder ancestors below source_roots (never treating source root or generic folders as performers!)
    folder_ancestors_list: list[tuple[str, str]] = []
    folder_labels_list: list[str] = []
    raw_ancestor_names: list[str] = []

    if norm_dir:
        norm_dir_clean = os.path.normcase(os.path.normpath(norm_dir))
        norm_roots: list[str] = [os.path.normcase(os.path.normpath(r)) for r in (source_roots or ()) if r]
        matched_root: Optional[str] = None
        for r in norm_roots:
            if norm_dir_clean == r or norm_dir_clean.startswith(r + os.sep) or norm_dir_clean.startswith(r + "/"):
                if matched_root is None or len(r) > len(matched_root):
                    matched_root = r

        anc_paths: list[Path] = []
        cur_p = Path(norm_dir_clean)
        if matched_root is not None:
            root_p = Path(matched_root)
            while cur_p != root_p and len(anc_paths) < 6:
                if not cur_p.name or cur_p == cur_p.parent:
                    break
                anc_paths.append(cur_p)
                cur_p = cur_p.parent
        else:
            # No source_roots supplied: inspect immediate parent + grandparent only, stopping at drive/root
            for _ in range(2):
                if not cur_p.name or cur_p == cur_p.parent:
                    break
                anc_paths.append(cur_p)
                cur_p = cur_p.parent

        for ap in anc_paths:
            fname = ap.name
            raw_ancestor_names.append(_split_camel_case(fname))
            lbl = _normalize_performer_slot(fname, max_tokens=4)
            if lbl:
                norm_ap = os.path.normcase(os.path.normpath(str(ap)))
                folder_ancestors_list.append((norm_ap, lbl))
                if lbl not in folder_labels_list:
                    folder_labels_list.append(lbl)

    folder_ancestors = tuple(folder_ancestors_list)
    folder_labels = tuple(folder_labels_list)

    # 5. Full normalized text (filename + all relative ancestor folder names) for named actress & cross-folder matching
    anc_text = " ".join(raw_ancestor_names) if raw_ancestor_names else (Path(norm_dir).name if norm_dir else "")
    combined_raw = unicodedata.normalize("NFKC", f"{stem_camel_lower} {anc_text}").lower()
    norm_tokens = [t for t in re.split(r"[\W_]+", combined_raw) if t]
    normalized_full = " ".join(norm_tokens)

    return {
        "norm_dir": norm_dir,
        "release_id": release_id,
        "is_bare_release": is_bare_release,
        "seq_core_stem": seq_core_stem,
        "distinctive_tokens": distinctive_tokens,
        "prefix_key": prefix_key,
        "pattern_slots": pattern_slots,
        "folder_ancestors": folder_ancestors,
        "folder_labels": folder_labels,
        "normalized_full": normalized_full,
        "norm_tokens": tuple(norm_tokens),
    }


def _name_matches_text(name: str, norm_haystack: str) -> bool:
    """Return True if a distinctive actress name or alias appears on word boundaries in normalized text."""
    if not name or not norm_haystack:
        return False
    clean = _split_camel_case(unicodedata.normalize("NFKC", name).strip()).lower()
    toks = [t for t in re.split(r"[\W_]+", clean) if t]
    if not toks:
        return False
    if len(toks) == 1 and toks[0] in _GENERIC_FOLDER_TOKENS:
        return False
    compact = "".join(toks)
    if not _has_distinctive_text(compact):
        return False
    spaced_name = " ".join(toks)
    if f" {spaced_name} " in f" {norm_haystack} ":
        return True
    # Match concatenated names (e.g., "janedoe" inside "janedoe_clip2") when length is distinctive
    if len(compact) >= 6 or not compact.isascii():
        for ht in norm_haystack.split():
            if ht == compact:
                return True
            if not compact.isascii() and compact in ht:
                return True
    return False


def _compute_coherent_buckets(
    groups: list[GroupProfile],
    is_forbidden_fn: Callable[[GroupProfile, GroupProfile], bool],
    source_roots: Optional[set[str]] = None,
    sig_cache: Optional[dict[tuple[str, str], dict[str, Any]]] = None,
) -> dict[str, set[str]]:
    """Empirically validate which folder ancestors and filename pattern slots are performer-homogeneous."""
    coherent_folders: set[str] = set()
    rejected_folders: set[str] = set()
    coherent_slots: set[str] = set()
    rejected_slots: set[str] = set()

    if not any(g.video_entries for g in groups):
        return {
            "coherent_folders": coherent_folders,
            "rejected_folders": rejected_folders,
            "coherent_slots": coherent_slots,
            "rejected_slots": rejected_slots,
        }

    cache = sig_cache if sig_cache is not None else {}
    folder_buckets: dict[str, list[int]] = defaultdict(list)
    slot_buckets: dict[str, list[int]] = defaultdict(list)

    for idx, g in enumerate(groups):
        if not g.video_entries:
            continue
        seen_f: set[str] = set()
        seen_s: set[str] = set()
        for norm_dir, fn in g.video_entries[:16]:
            ek = (norm_dir, fn)
            sig = cache.get(ek)
            if sig is None:
                sig = extract_filename_sequence_signature(norm_dir, fn, source_roots=source_roots)
                cache[ek] = sig
            for anc_path, _lbl in sig["folder_ancestors"]:
                if anc_path not in seen_f:
                    seen_f.add(anc_path)
                    folder_buckets[anc_path].append(idx)
            for slot in sig["pattern_slots"]:
                if slot not in seen_s:
                    seen_s.add(slot)
                    slot_buckets[slot].append(idx)

    def _is_bucket_coherent(idxs: list[int]) -> bool:
        k = len(idxs)
        if k < 2:
            return False
        # Subsample giant studio folders evenly instead of discarding them outright.
        if k > 128:
            step = k / 128.0
            idxs = [idxs[int(i * step)] for i in range(128)]
            k = len(idxs)

        def _fused_pair_anchor_sim(ga: GroupProfile, gb: GroupProfile) -> float:
            sf_s = float(np.dot(ga.anchor, gb.anchor))
            wa, wb = ga.w600k_anchor, gb.w600k_anchor
            aa, ab = ga.adaface_anchor, gb.adaface_anchor
            if wa is not None and wb is not None and aa is not None and ab is not None:
                return min(sf_s, float(np.dot(wa, wb)) + 0.04, float(np.dot(aa, ab)) + 0.05)
            if wa is not None and wb is not None:
                return min(sf_s, float(np.dot(wa, wb)) + 0.04)
            if aa is not None and ab is not None:
                return min(sf_s, float(np.dot(aa, ab)) + 0.05)
            return sf_s

        if k == 2:
            ga, gb = groups[idxs[0]], groups[idxs[1]]
            if is_forbidden_fn(ga, gb):
                return False
            return _fused_pair_anchor_sim(ga, gb) >= BUCKET_TWO_VIDEO_COHERENCE
        A = np.stack([groups[i].anchor for i in idxs], axis=0).astype(np.float32)
        M = A @ A.T
        w_ancs = [groups[i].w600k_anchor for i in idxs]
        w_pos = [pos for pos, vec in enumerate(w_ancs) if vec is not None]
        if len(w_pos) >= 2:
            MW = np.stack([w_ancs[pos] for pos in w_pos], axis=0).astype(np.float32)  # type: ignore[misc]
            MW = (MW @ MW.T) + 0.04
            idx_w = np.array(w_pos, dtype=np.int32)
            M[np.ix_(idx_w, idx_w)] = np.minimum(M[np.ix_(idx_w, idx_w)], MW)
        a_ancs = [groups[i].adaface_anchor for i in idxs]
        a_pos = [pos for pos, vec in enumerate(a_ancs) if vec is not None]
        if len(a_pos) >= 2:
            MA = np.stack([a_ancs[pos] for pos in a_pos], axis=0).astype(np.float32)  # type: ignore[misc]
            MA = (MA @ MA.T) + 0.05
            idx_a = np.array(a_pos, dtype=np.int32)
            M[np.ix_(idx_a, idx_a)] = np.minimum(M[np.ix_(idx_a, idx_a)], MA)
        np.fill_diagonal(M, -2.0)
        excl_pairs = 0
        for a_i in range(k):
            ga = groups[idxs[a_i]]
            for b_i in range(a_i + 1, k):
                if is_forbidden_fn(ga, groups[idxs[b_i]]):
                    excl_pairs += 1
                    M[a_i, b_i] = -2.0
                    M[b_i, a_i] = -2.0
        total_pairs = k * (k - 1) // 2
        if total_pairs > 0 and (excl_pairs / float(total_pairs)) >= 0.25:
            return False
        # Require the largest connected component over coherent edges to cover >= BUCKET_COHESION_MIN_RATIO
        # so a 2-actress studio folder (two disconnected homogeneous pairs A1-A2 and B1-B2) is rejected!
        parent_c = list(range(k))

        def _find_c(x: int) -> int:
            while parent_c[x] != x:
                parent_c[x] = parent_c[parent_c[x]]
                x = parent_c[x]
            return x

        for a_i in range(k):
            row_m = M[a_i]
            for b_i in range(a_i + 1, k):
                if row_m[b_i] >= BUCKET_COHESION_EDGE_COS:
                    ra, rb = _find_c(a_i), _find_c(b_i)
                    if ra != rb:
                        parent_c[rb] = ra
        comp_sizes: dict[int, int] = defaultdict(int)
        for i_c in range(k):
            comp_sizes[_find_c(i_c)] += 1
        largest_comp = max(comp_sizes.values()) if comp_sizes else 0
        nontrivial = sorted((sz for sz in comp_sizes.values() if sz >= 2), reverse=True)
        if len(nontrivial) >= 2 and nontrivial[1] >= 2 and (nontrivial[1] / float(k)) >= 0.25:
            return False
        if len(nontrivial) >= 2 and (largest_comp / float(k)) < BUCKET_COHESION_MIN_RATIO:
            return False
        return (largest_comp / float(k)) >= BUCKET_COHESION_MIN_RATIO

    for anc_path, idxs in folder_buckets.items():
        if len(idxs) >= 2:
            if _is_bucket_coherent(idxs):
                coherent_folders.add(anc_path)
            else:
                rejected_folders.add(anc_path)

    for slot, idxs in slot_buckets.items():
        if len(idxs) >= 2:
            if _is_bucket_coherent(idxs):
                coherent_slots.add(slot)
            else:
                rejected_slots.add(slot)

    return {
        "coherent_folders": coherent_folders,
        "rejected_folders": rejected_folders,
        "coherent_slots": coherent_slots,
        "rejected_slots": rejected_slots,
    }


def compute_filename_pair_clue(
    g1: GroupProfile,
    g2: GroupProfile,
    sig_cache: Optional[dict[tuple[str, str], dict[str, Any]]] = None,
    *,
    source_roots: Optional[set[str]] = None,
    coherent_folders: Optional[set[str]] = None,
    rejected_folders: Optional[set[str]] = None,
    coherent_slots: Optional[set[str]] = None,
    rejected_slots: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Compute corroborated same-folder sequence, folder-structure, pattern-slot, cross-folder label & named-actress clues."""
    if not g1.video_entries and not g2.video_entries:
        return {
            "seq_score": 0.0,
            "folder_score": 0.0,
            "pattern_score": 0.0,
            "pattern_same_dir": False,
            "cross_folder_label": False,
            "name_match": False,
            "kind": None,
        }

    cache = sig_cache if sig_cache is not None else {}

    def _get_sig(entry: tuple[str, str]) -> dict[str, Any]:
        s = cache.get(entry)
        if s is None:
            s = extract_filename_sequence_signature(entry[0], entry[1], source_roots=source_roots)
            cache[entry] = s
        return s

    seq_score = 0.0
    folder_score = 0.0
    pattern_score = 0.0
    pattern_same_dir = False
    cross_folder_label = False
    name_match = False
    kind: Optional[str] = None

    # A shared video describes both co-stars. It is never independent evidence of identity.
    shared = set(g1.video_entries).intersection(g2.video_entries)
    sigs1 = [_get_sig(e) for e in g1.video_entries[:16] if e not in shared]
    sigs2 = [_get_sig(e) for e in g2.video_entries[:16] if e not in shared]

    # 1. Same-folder filename sequence & release multi-part comparison
    if sigs1 and sigs2:
        by_dir1: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s1 in sigs1:
            d1 = s1["norm_dir"]
            if d1:
                by_dir1[d1].append(s1)

        pairs_checked = 0
        for s2 in sigs2:
            d2 = s2["norm_dir"]
            if not d2 or d2 not in by_dir1:
                continue
            for s1 in by_dir1[d2]:
                pairs_checked += 1
                if pairs_checked > 64:
                    break
                r1, r2 = s1["release_id"], s2["release_id"]
                if r1 and r2:
                    if r1 == r2:
                        seq_score = 1.0
                        kind = "exact_multipart"
                        break
                    else:
                        # Explicitly never match distinct studio catalog numbers (e.g. SSIS-456 vs SSIS-457)
                        continue

                c1, c2 = s1["seq_core_stem"], s2["seq_core_stem"]
                if c1 and c2:
                    if c1 == c2:
                        if 1.0 > seq_score:
                            seq_score = 1.0
                            kind = kind or "exact_sequence"
                    else:
                        t1 = s1["distinctive_tokens"]
                        t2 = s2["distinctive_tokens"]
                        if _has_distinctive_text("".join(t1)) and _has_distinctive_text("".join(t2)):
                            ok_len = (
                                (not "".join(t1).isascii() and not "".join(t2).isascii())
                                or (sum(ch.isalpha() for ch in "".join(t1)) >= 6 and sum(ch.isalpha() for ch in "".join(t2)) >= 6)
                            )
                            if ok_len:
                                ratio = SequenceMatcher(None, c1, c2).ratio()
                                set1, set2 = set(t1), set(t2)
                                jacc = len(set1 & set2) / float(max(1, len(set1 | set2)))
                                pref_len = 0
                                for tk1, tk2 in zip(t1, t2):
                                    if tk1 == tk2:
                                        pref_len += 1
                                    else:
                                        break
                                if (pref_len >= 2 and ratio >= 0.78) or (ratio >= 0.86 and jacc >= 0.60):
                                    cand_sc = min(0.94, max(0.86, ratio))
                                    if cand_sc > seq_score:
                                        seq_score = cand_sc
                                        kind = kind or "similar_stem"
            if seq_score >= 1.0 or pairs_checked > 64:
                break

        # 2. Shared distinctive performer folder ancestor (including nested subfolders like Performer/2024-05/a.mp4)
        anc1 = {ap for s in sigs1 for ap, _lbl in s["folder_ancestors"]}
        anc2 = {ap for s in sigs2 for ap, _lbl in s["folder_ancestors"]}
        shared_anc = anc1 & anc2
        valid_anc: set[str] = set()
        for ap in shared_anc:
            if rejected_folders and ap in rejected_folders:
                continue
            if coherent_folders is not None and ap not in coherent_folders:
                continue
            valid_anc.add(ap)
        if valid_anc:
            folder_score = 0.92
            kind = kind or "performer_folder"

        # 3. Structured filename pattern slot match ([Performer] ..., Studio - Performer - Title, etc.)
        slots1 = {sl for s in sigs1 for sl in s["pattern_slots"]}
        slots2 = {sl for s in sigs2 for sl in s["pattern_slots"]}
        shared_slots = slots1 & slots2
        valid_slots: set[str] = set()
        for sl in shared_slots:
            if rejected_slots and sl in rejected_slots:
                continue
            if coherent_slots is not None and sl not in coherent_slots:
                continue
            valid_slots.add(sl)
        if valid_slots:
            dirs1 = {s["norm_dir"] for s in sigs1 if s["norm_dir"]}
            dirs2 = {s["norm_dir"] for s in sigs2 if s["norm_dir"]}
            same_dir_or_anc = bool(valid_anc) or bool(dirs1 & dirs2 and not (rejected_folders and (dirs1 & dirs2) & rejected_folders))
            pattern_same_dir = same_dir_or_anc
            pattern_score = 0.90 if same_dir_or_anc else 0.86
            kind = kind or ("pattern_slot_same_dir" if same_dir_or_anc else "pattern_slot_cross_dir")

        # 4. Cross-folder performer folder-label <-> filename/folder match
        # Block single-video unknown studio single-token folder labels from matching unrelated videos across folders.
        def _label_allowed(ap: str, lbl: str) -> bool:
            if rejected_folders and ap in rejected_folders:
                return False
            if rejected_slots and lbl in rejected_slots:
                return False
            if coherent_folders is not None and ap in coherent_folders:
                return True
            return len(lbl.split()) >= 2

        labels1 = {
            lbl
            for s in sigs1
            for ap, lbl in s["folder_ancestors"]
            if _label_allowed(ap, lbl)
        }
        labels2 = {
            lbl
            for s in sigs2
            for ap, lbl in s["folder_ancestors"]
            if _label_allowed(ap, lbl)
        }
        if labels1 and any(_name_matches_text(lbl, s2["normalized_full"]) for lbl in labels1 for s2 in sigs2):
            cross_folder_label = True
            kind = kind or "cross_folder_label"
        elif labels2 and any(_name_matches_text(lbl, s1["normalized_full"]) for lbl in labels2 for s1 in sigs1):
            cross_folder_label = True
            kind = kind or "cross_folder_label"

    # 5. Named actress / alias filename or parent-folder corroboration
    if g1.is_named != g2.is_named:
        named_g, unnamed_sigs = (g1, sigs2) if g1.is_named else (g2, sigs1)
        names_to_check: list[str] = []
        if named_g.canonical_name:
            names_to_check.append(named_g.canonical_name)
        if named_g.aliases:
            names_to_check.extend(named_g.aliases)
        if names_to_check and unnamed_sigs:
            for sig in unnamed_sigs:
                hay = sig["normalized_full"]
                if any(_name_matches_text(nm, hay) for nm in names_to_check):
                    name_match = True
                    kind = kind or "named_filename"
                    break

    return {
        "seq_score": float(seq_score),
        "folder_score": float(folder_score),
        "pattern_score": float(pattern_score),
        "pattern_same_dir": pattern_same_dir,
        "cross_folder_label": cross_folder_label,
        "name_match": name_match,
        "kind": kind,
    }


def deduplicate_distinct_views_ensemble(
    embs: np.ndarray,
    qualities: np.ndarray,
    sources: list[str],
    aux_embs: Optional[np.ndarray] = None,
    w600k_embs: Optional[np.ndarray] = None,
    adaface_embs: Optional[np.ndarray] = None,
    crop_refs: Optional[list[str]] = None,
    *,
    max_views: int = MAX_EXEMPLARS_PER_GROUP,
    dedup_cos: float = DEDUP_SHOT_COSINE,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[str, ...],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    tuple[str, ...],
]:
    """Keep sharp, genuinely distinct views while carrying all aligned ensemble embeddings & crop refs."""
    if len(embs) == 0:
        empty_aux = np.zeros((0, aux_embs.shape[1]), dtype=np.float32) if aux_embs is not None else None
        empty_w = np.zeros((0, 512), dtype=np.float32) if w600k_embs is not None else None
        empty_a = np.zeros((0, 512), dtype=np.float32) if adaface_embs is not None else None
        return np.zeros((0, 128), dtype=np.float32), np.zeros((0,), dtype=np.float32), (), empty_aux, empty_w, empty_a, ()

    use_aux = aux_embs is not None and len(aux_embs) == len(embs)
    use_w = w600k_embs is not None and len(w600k_embs) == len(embs)
    use_a = adaface_embs is not None and len(adaface_embs) == len(embs)
    use_crops = crop_refs is not None and len(crop_refs) == len(embs)
    order = np.argsort(-qualities)
    kept_embs: list[np.ndarray] = []
    kept_q: list[float] = []
    kept_src: list[str] = []
    kept_aux: list[np.ndarray] = []
    kept_w: list[np.ndarray] = []
    kept_a: list[np.ndarray] = []
    kept_crops: list[str] = []

    for idx in order:
        i = int(idx)
        v = _l2_normalize(embs[i])
        if kept_embs:
            sims = np.dot(np.stack(kept_embs, axis=0), v)
            if float(np.max(sims)) >= dedup_cos:
                continue  # Duplicate copy of the exact same shot -> counts as one view!
        kept_embs.append(v)
        kept_q.append(float(qualities[i]))
        kept_src.append(sources[i] if i < len(sources) else "frame")
        if use_aux and aux_embs is not None:
            kept_aux.append(_l2_normalize(aux_embs[i]))
        if use_w and w600k_embs is not None:
            kept_w.append(_l2_normalize(w600k_embs[i]))
        if use_a and adaface_embs is not None:
            kept_a.append(_l2_normalize(adaface_embs[i]))
        if use_crops and crop_refs is not None and crop_refs[i]:
            kept_crops.append(crop_refs[i])
        elif crop_refs is not None:
            kept_crops.append("")
        if len(kept_embs) >= max_views:
            break

    out_aux = np.stack(kept_aux, axis=0).astype(np.float32) if (use_aux and kept_aux) else None
    out_w = np.stack(kept_w, axis=0).astype(np.float32) if (use_w and kept_w) else None
    out_a = np.stack(kept_a, axis=0).astype(np.float32) if (use_a and kept_a) else None
    out_crops = tuple(kept_crops) if (use_crops and kept_crops) else ()
    return (
        np.stack(kept_embs, axis=0).astype(np.float32),
        np.array(kept_q, dtype=np.float32),
        tuple(kept_src),
        out_aux,
        out_w,
        out_a,
        out_crops,
    )


def deduplicate_distinct_views_dual(
    embs: np.ndarray,
    qualities: np.ndarray,
    sources: list[str],
    aux_embs: Optional[np.ndarray] = None,
    *,
    max_views: int = MAX_EXEMPLARS_PER_GROUP,
    dedup_cos: float = DEDUP_SHOT_COSINE,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], Optional[np.ndarray]]:
    """Keep sharp, genuinely distinct views while carrying aligned secondary embeddings."""
    e, q, s, aux, _w, _a, _c = deduplicate_distinct_views_ensemble(
        embs, qualities, sources, aux_embs=aux_embs, max_views=max_views, dedup_cos=dedup_cos
    )
    return e, q, s, aux


def deduplicate_distinct_views(
    embs: np.ndarray,
    qualities: np.ndarray,
    sources: list[str],
    *,
    max_views: int = MAX_EXEMPLARS_PER_GROUP,
    dedup_cos: float = DEDUP_SHOT_COSINE,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Keep sharp, genuinely distinct views; repeated copies of one shot count as ONE view."""
    e, q, s, _ = deduplicate_distinct_views_dual(
        embs, qualities, sources, None, max_views=max_views, dedup_cos=dedup_cos
    )
    return e, q, s


def _pairwise_view_evidence(g1: GroupProfile, g2: GroupProfile) -> dict[str, Any]:
    """Compute exact cosine similarity metrics across all distinct views of two groups (SFace + Secondary AI)."""
    def _stats(left: np.ndarray, right: np.ndarray, a: np.ndarray, b: np.ndarray,
               second_thr: float, *, sface: bool = False) -> dict[str, float]:
        nonlocal strong_sheet_or_thumb, bonus, second_any
        anc = float(np.dot(a, b))
        k1, k2 = len(left), len(right)
        sec = 0.0
        median_sim = 0.0
        if k1 == k2 == 1:
            mx = sym = float(np.dot(left[0], right[0]))
            median_sim = mx
            if sface and g1.sources and g2.sources and (g1.sources[0] in hi_tags or g2.sources[0] in hi_tags):
                strong_sheet_or_thumb = mx
        else:
            sims = left @ right.T
            mx = float(sims.max())
            median_sim = float(np.median(sims))
            sym = 0.5 * (float(sims.max(axis=1).mean()) + float(sims.max(axis=0).mean()))
            if sface and g1.sources and g2.sources:
                rows = [i for i, src in enumerate(g1.sources) if src in hi_tags]
                cols = [j for j, src in enumerate(g2.sources) if src in hi_tags]
                if rows or cols:
                    sub = sims[rows] if rows else sims
                    strong_sheet_or_thumb = float((sub[:, cols] if cols else sub).max())
            if sface or min(k1, k2) == 1:
                sec = float(np.partition(sims.ravel(), -2)[-2])
                if sface:
                    second_any = sec
            if min(k1, k2) >= 2:
                # This temporary matrix is private. Remove both winning views in place.
                row, col = divmod(int(sims.argmax()), k2)
                sims[row, :] = -np.inf
                sims[:, col] = -np.inf
                sec = float(sims.max())
        if sface and strong_sheet_or_thumb >= 0.55:
            bonus = SHEET_THUMB_BOOST_BONUS
        if sec >= second_thr:
            comp = 0.42 * mx + 0.34 * sec + 0.24 * max(anc, sym) + bonus
        else:
            comp = 0.50 * mx + 0.35 * anc + 0.15 * sym + bonus * 0.5
        if k1 >= 2 and k2 >= 2:
            # Multi-view consensus: second-best disjoint view, backed by the pairwise median.
            consensus = min(float(mx), max(float(sec), float(median_sim)))
        else:
            consensus = float(mx)
            if sface and strong_sheet_or_thumb >= mx - 1e-9 and anc + 0.04 < mx:
                # A single sheet/thumbnail hit cannot outrank a weak centroid.
                consensus = float(anc)
        return {
            "anchor_sim": anc,
            "max_sim": mx,
            "second_disjoint": sec,
            "sym_mean": sym,
            "median_sim": median_sim,
            "consensus_sim": consensus,
            "composite": comp,
        }

    hi_tags = ("thumbnail", "sheet_tile", "reference", "anchor")
    strong_sheet_or_thumb = bonus = second_any = 0.0
    sf = _stats(g1.embeddings, g2.embeddings, g1.anchor, g2.anchor, MULTI_POSE_MIN_SECOND, sface=True)
    anchor_sim, max_sim = sf["anchor_sim"], sf["max_sim"]
    second_disjoint, sym_mean = sf["second_disjoint"], sf["sym_mean"]
    composite = sface_composite = sf["composite"]
    aux_mode: Optional[str] = None
    aux_anchor_sim = aux_max_sim = aux_second_disjoint = 0.0
    if (g1.aux_model_id and g1.aux_model_id == g2.aux_model_id
            and g1.aux_anchor is not None and g2.aux_anchor is not None):
        aux_mode = g1.aux_model_id
        aux = _stats(g1.aux_embeddings, g2.aux_embeddings, g1.aux_anchor, g2.aux_anchor, 0.44)
        aux_anchor_sim, aux_max_sim, aux_second_disjoint = aux["anchor_sim"], aux["max_sim"], aux["second_disjoint"]
        if aux_mode == "arcface-r100":
            composite = 0.50 * sface_composite + 0.50 * aux["composite"]
        elif aux_mode == "clip-vit-b32" and aux_max_sim < 0.72 and aux_anchor_sim < 0.68:
            composite = sface_composite - 0.08

    w_stats = ada_stats = None
    if g1.w600k_anchor is not None and g2.w600k_anchor is not None:
        w_stats = _stats(g1.w600k_embeddings, g2.w600k_embeddings, g1.w600k_anchor, g2.w600k_anchor, 0.36)
    if g1.adaface_anchor is not None and g2.adaface_anchor is not None:
        ada_stats = _stats(g1.adaface_embeddings, g2.adaface_embeddings, g1.adaface_anchor, g2.adaface_anchor, 0.34)

    if ada_stats is not None and w_stats is not None:
        # Calibrate 512-D AdaFace (+0.05) and W600K (+0.04) onto SFace composite scale for accurate ranking/lead
        ada_c = min(1.0, ada_stats["composite"] + 0.05)
        w_c = min(1.0, w_stats["composite"] + 0.04)
        composite = 0.45 * ada_c + 0.35 * w_c + 0.20 * sface_composite
    elif ada_stats is not None:
        ada_c = min(1.0, ada_stats["composite"] + 0.05)
        composite = 0.65 * ada_c + 0.35 * sface_composite
    elif w_stats is not None:
        w_c = min(1.0, w_stats["composite"] + 0.04)
        composite = 0.62 * w_c + 0.38 * sface_composite
    return {
        "anchor_sim": anchor_sim,
        "max_sim": max_sim,
        "second_disjoint": second_disjoint,
        "second_any": second_any,
        "sym_mean": sym_mean,
        "sheet_thumb_sim": strong_sheet_or_thumb,
        "composite": composite,
        "sface_composite": sface_composite,
        "aux_mode": aux_mode,
        "aux_anchor_sim": aux_anchor_sim,
        "aux_max_sim": aux_max_sim,
        "aux_second_disjoint": aux_second_disjoint,
        "w600k_anchor_sim": w_stats["anchor_sim"] if w_stats else None,
        "w600k_max_sim": w_stats["max_sim"] if w_stats else None,
        "w600k_second_disjoint": w_stats["second_disjoint"] if w_stats else None,
        "w600k_sym_mean": w_stats["sym_mean"] if w_stats else None,
        "adaface_anchor_sim": ada_stats["anchor_sim"] if ada_stats else None,
        "adaface_max_sim": ada_stats["max_sim"] if ada_stats else None,
        "adaface_second_disjoint": ada_stats["second_disjoint"] if ada_stats else None,
        "adaface_sym_mean": ada_stats["sym_mean"] if ada_stats else None,
        "consensus_sim": float(sf.get("consensus_sim", max_sim)),
        "median_sim": float(sf.get("median_sim", max_sim)),
    }


# 512-D primary-backbone merge floors. SFace remains the fallback when no 512-D pack is ready.
# W600K / AdaFace cosine is typically lower than SFace for the same pair, so these floors sit
# below the SFace gates while still requiring unboosted agreement.
BACKBONE_512_STRONG = 0.54
BACKBONE_512_MULTI = 0.46
BACKBONE_512_FOLDER = 0.48
BACKBONE_512_CANDIDATE = 0.36
BACKBONE_512_VERY_STRONG = 0.60
SFACE_SANITY_MIN = 0.42


def _visual_merge_sim(ev: dict[str, Any], both_multi: bool) -> float:
    """Consensus visual score used for merge gates; falls back to max_sim for legacy evidence."""
    if both_multi:
        return float(ev.get("consensus_sim", ev.get("second_disjoint") or ev["max_sim"]))
    return float(ev.get("consensus_sim", ev["max_sim"]))


def _primary_backbone_sim(ev: dict[str, Any], both_multi: bool, prefer_512d: bool = True) -> tuple[float, str]:
    """Return (score, backbone). Prefer AdaFace, then W600K, then SFace."""
    sface = _visual_merge_sim(ev, both_multi)
    if prefer_512d and ev.get("adaface_max_sim") is not None and ev.get("adaface_anchor_sim") is not None:
        ada = float(ev["adaface_max_sim"] if not both_multi else max(float(ev.get("adaface_second_disjoint") or 0.0), float(ev["adaface_anchor_sim"])))
        if sface < SFACE_SANITY_MIN and ada < BACKBONE_512_VERY_STRONG:
            return sface, "sface"
        return ada, "adaface"
    if prefer_512d and ev.get("w600k_max_sim") is not None and ev.get("w600k_anchor_sim") is not None:
        w = float(ev["w600k_max_sim"] if not both_multi else max(float(ev.get("w600k_second_disjoint") or 0.0), float(ev["w600k_anchor_sim"])))
        if sface < SFACE_SANITY_MIN and w < BACKBONE_512_VERY_STRONG:
            return sface, "sface"
        return w, "w600k"
    return sface, "sface"


def _model_conflict(ev: dict[str, Any]) -> bool:
    """Use the same contradiction rules for a proposed merge and a competing identity."""
    sf = ev["max_sim"]
    ada_anc, ada_max = ev["adaface_anchor_sim"], ev["adaface_max_sim"]
    w_anc, w_max = ev["w600k_anchor_sim"], ev["w600k_max_sim"]
    # Unanimous strong contradiction from BOTH 512-D models overrides even a high SFace score!
    if ada_anc is not None and w_anc is not None and ada_anc < 0.28 and w_anc < 0.28:
        return True
    return (
        (sf < 0.72 and ada_anc is not None
         and ada_anc < 0.32 and ada_max < 0.38)
        or (sf < 0.72 and w_anc is not None
            and w_anc < 0.34 and w_max < 0.40)
        or (sf < 0.68 and ev["aux_mode"] == "arcface-r100"
            and ev["aux_anchor_sim"] < 0.36 and ev["aux_max_sim"] < 0.42)
        or (sf < 0.65 and ev["aux_mode"] == "clip-vit-b32"
            and ev["aux_anchor_sim"] < 0.68 and ev["aux_max_sim"] < 0.72)
    )


def _ensemble_match(ev: dict[str, Any], both_multi: bool) -> bool:
    aa, am = ev["adaface_anchor_sim"], ev["adaface_max_sim"]
    wa, wm = ev["w600k_anchor_sim"], ev["w600k_max_sim"]
    vis = _visual_merge_sim(ev, both_multi)
    if aa is not None and wa is not None:
        ada_second = float(ev.get("adaface_second_disjoint") or 0.0)
        w_second = float(ev.get("w600k_second_disjoint") or 0.0)
        both_strong = am >= 0.50 and wm >= 0.50 and aa >= 0.44 and wa >= 0.44
        both_multi_ok = (
            both_multi
            and ada_second >= 0.42
            and w_second >= 0.42
            and aa >= 0.42
            and wa >= 0.42
        )
        return bool((both_strong or both_multi_ok) and vis >= 0.46)
    if aa is not None:
        return (am >= 0.56 and aa >= 0.48 and vis >= 0.46) or (am >= 0.62 and aa >= 0.54)
    if wa is not None:
        return (
            (wm >= 0.54 and wa >= 0.46 and vis >= 0.46)
            or (wm >= 0.60 and wa >= 0.52)
            or (both_multi and ev["w600k_second_disjoint"] >= 0.44 and wa >= 0.44 and ev["anchor_sim"] >= 0.42)
        )
    return False


def _retrieve_candidates_0153(
    groups: list[GroupProfile],
    *,
    block_size: int = 512,
    anchor_topk: int = 24,
    alt_pose_topk: int = 12,
    cand_floor: float = CANDIDATE_FLOOR_COS,
    source_roots: Optional[set[str]] = None,
    coherent_folders: Optional[set[str]] = None,
    rejected_folders: Optional[set[str]] = None,
    coherent_slots: Optional[set[str]] = None,
    rejected_slots: Optional[set[str]] = None,
    sig_cache: Optional[dict[tuple[str, str], dict[str, Any]]] = None,
    enable_folder_assisted_grouping: bool = True,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> dict[int, dict[int, float]]:
    """0.15.3 two-stage scalable retrieval for 15,000+ groups in bounded memory:

    1. Blocked exact anchor comparisons: exact dot-product blocks `A[i:i+B] @ A.T`
       (at most `B * N * 4` bytes = ~30 MB peak for N=15,000!).
    2. Indexed nearest-neighbor retrieval for alternate poses: multi-probe IVF index over
       all non-anchor alternate-pose exemplars so cross-pose matches are recovered even when
       primary anchors have different head angles.
    """
    n = len(groups)
    if n < 2:
        return {}

    candidates: dict[int, dict[int, float]] = defaultdict(dict)

    def _record_block(sims: np.ndarray, left_ids: np.ndarray, right_ids: np.ndarray,
                      floor: float, limit: int) -> None:
        # Filter the whole block before allocating/sorting indices. Most rows in
        # an IVF cell have no qualifying neighbor, especially on the 512-D models.
        hits = sims >= floor
        hits &= left_ids[:, None] != right_ids[None, :]
        for li in np.flatnonzero(hits.any(axis=1)):
            u = int(left_ids[li])
            row = sims[li]
            cols = np.flatnonzero(hits[li])
            if len(cols) > limit:
                cols = cols[np.argpartition(-row[cols], limit - 1)[:limit]]
            for col in cols:
                v = int(right_ids[col])
                val = float(row[col])
                if val > candidates[u].get(v, -1.0):
                    candidates[u][v] = val
                    candidates[v][u] = val

    def _exact(mat: np.ndarray, owners: np.ndarray, floor: float, limit: int) -> None:
        for start in range(0, len(mat), block_size):
            if cancel_check and cancel_check():
                return
            end = min(len(mat), start + block_size)
            _record_block(mat[start:end] @ mat.T, owners[start:end], owners, floor, limit)

    def _retrieve_exemplar_matrix(E: np.ndarray, owners: np.ndarray, floor_sim: float) -> None:
        m = len(E)
        if m <= 2500:
            _exact(E, owners, floor_sim, alt_pose_topk + 4)
        else:
            rng = np.random.default_rng(42)
            nlist = min(512, max(32, int(math.sqrt(m) * 1.5)))
            nprobe = min(24, max(8, nlist // 12))

            cent_idx = rng.choice(m, size=nlist, replace=False)
            centroids = E[cent_idx].copy()
            assign = np.empty(m, dtype=np.int32)
            for _ in range(5):
                if cancel_check and cancel_check():
                    return
                for s in range(0, m, 2048):
                    e = min(m, s + 2048)
                    assign[s:e] = np.argmax(E[s:e] @ centroids.T, axis=1)
                new_c = np.zeros_like(centroids)
                counts = np.bincount(assign, minlength=nlist)
                np.add.at(new_c, assign, E)
                nonzero = counts > 0
                norms = np.linalg.norm(new_c[nonzero], axis=1, keepdims=True) + 1e-8
                centroids[nonzero] = new_c[nonzero] / norms

            # Final assignment & contiguous reorder by cluster ID for cache-friendly BLAS-3 slicing
            for s in range(0, m, 2048):
                e = min(m, s + 2048)
                assign[s:e] = np.argmax(E[s:e] @ centroids.T, axis=1)
            order = np.argsort(assign, kind="stable")
            cell_E = np.ascontiguousarray(E[order], dtype=np.float32)
            owners_sorted = owners[order]
            sorted_assign = assign[order]
            cell_bounds = np.searchsorted(sorted_assign, np.arange(nlist + 1))

            # Assign query batches to probe lists and group queries by probed cell for BLAS-3 GEMM
            probe_batches: list[np.ndarray] = []
            for s in range(0, m, 512):
                e = min(m, s + 512)
                q_sims = E[s:e] @ centroids.T
                pl = np.argpartition(-q_sims, nprobe - 1, axis=1)[:, :nprobe]
                probe_batches.append(pl)
            all_probes = np.concatenate(probe_batches, axis=0)  # (m, nprobe)

            q_by_cell: list[list[int]] = [[] for _ in range(nlist)]
            for q_idx in range(m):
                for cid in all_probes[q_idx]:
                    q_by_cell[int(cid)].append(q_idx)

            topk_keep = alt_pose_topk * 2
            # Track per-query top candidates without repeated fancy-indexing of E
            for cid in range(nlist):
                if cancel_check and cancel_check():
                    return
                c0 = int(cell_bounds[cid])
                c1 = int(cell_bounds[cid + 1])
                if c1 <= c0:
                    continue
                q_list = q_by_cell[cid]
                if not q_list:
                    continue
                C_mat = cell_E[c0:c1]          # contiguous (nc, D)
                c_owners = owners_sorted[c0:c1]
                for qs in range(0, len(q_list), 256):
                    q_chunk = np.array(q_list[qs : qs + 256], dtype=np.int32)
                    Q_mat = E[q_chunk]
                    dot_mat = Q_mat @ C_mat.T  # BLAS-3 GEMM (nq, nc)
                    _record_block(dot_mat, owners[q_chunk], c_owners, floor_sim, topk_keep)

    # All backbones use the same owner-aware shortlist. Single-view groups
    # must remain searchable against another group's alternate poses.
    has_512 = any(g.adaface_anchor is not None or g.w600k_anchor is not None for g in groups)
    retrieval_floors = (
        (("adaface_", BACKBONE_512_CANDIDATE), ("w600k_", BACKBONE_512_CANDIDATE), ("", cand_floor),
         ("aux_", max(0.38, cand_floor + 0.02)))
        if has_512 else
        (("", cand_floor), ("adaface_", 0.30), ("w600k_", 0.32),
         ("aux_", max(0.38, cand_floor + 0.02)))
    )
    for model, floor in retrieval_floors:
        if cancel_check and cancel_check():
            return {}
        idxs = [i for i, g in enumerate(groups)
                if (model != "aux_" or g.aux_model_id == "arcface-r100")
                and getattr(g, model + "anchor") is not None]
        if len(idxs) < 2:
            continue
        owners = np.asarray(idxs, dtype=np.int32)
        anchors = np.stack([getattr(groups[i], model + "anchor") for i in idxs]).astype(np.float32, copy=False)
        _exact(anchors, owners, floor, anchor_topk + 1)
        if cancel_check and cancel_check():
            return {}
        views = [getattr(groups[i], model + "embeddings") for i in idxs]
        counts = [len(v) for v in views]
        if sum(counts) > len(idxs):
            _retrieve_exemplar_matrix(np.concatenate(views).astype(np.float32, copy=False),
                                      np.repeat(owners, counts), floor)
    if cancel_check and cancel_check():
        return {}

    if any(g.video_entries for g in groups):
        sig_cache_ret: dict[tuple[str, str], dict[str, Any]] = sig_cache if sig_cache is not None else {}
        seq_buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
        folder_buckets: dict[str, list[int]] = defaultdict(list)
        slot_buckets: dict[str, list[int]] = defaultdict(list)
        token_to_unnamed: dict[str, list[int]] = defaultdict(list)
        token_to_any: dict[str, list[int]] = defaultdict(list)
        group_folder_labels: dict[int, list[str]] = {}

        for idx, g in enumerate(groups):
            if not g.video_entries:
                continue
            seen_keys_g: set[tuple[str, str]] = set()
            seen_anc_g: set[str] = set()
            seen_slot_g: set[str] = set()
            seen_tok_u: set[str] = set()
            seen_tok_a: set[str] = set()
            lbls_g: list[str] = []
            for norm_dir, fn in g.video_entries[:16]:
                ek = (norm_dir, fn)
                sig = sig_cache_ret.get(ek)
                if sig is None:
                    sig = extract_filename_sequence_signature(norm_dir, fn, source_roots=source_roots)
                    sig_cache_ret[ek] = sig
                if norm_dir:
                    if sig["release_id"]:
                        k_rel = (norm_dir, f"rel:{sig['release_id']}")
                        if k_rel not in seen_keys_g:
                            seen_keys_g.add(k_rel)
                            seq_buckets[k_rel].append(idx)
                    if sig["seq_core_stem"]:
                        k_core = (norm_dir, f"core:{sig['seq_core_stem']}")
                        if k_core not in seen_keys_g:
                            seen_keys_g.add(k_core)
                            seq_buckets[k_core].append(idx)
                    if sig["prefix_key"]:
                        k_pref = (norm_dir, f"pref:{sig['prefix_key']}")
                        if k_pref not in seen_keys_g:
                            seen_keys_g.add(k_pref)
                            seq_buckets[k_pref].append(idx)

                for anc_path, lbl in sig["folder_ancestors"]:
                    if anc_path not in seen_anc_g:
                        seen_anc_g.add(anc_path)
                        if (not rejected_folders or anc_path not in rejected_folders) and (
                            coherent_folders is None or anc_path in coherent_folders
                        ):
                            folder_buckets[anc_path].append(idx)
                    if (
                        (not rejected_folders or anc_path not in rejected_folders)
                        and (not rejected_slots or lbl not in rejected_slots)
                        and lbl not in lbls_g
                    ):
                        lbls_g.append(lbl)

                for slot in sig["pattern_slots"]:
                    if slot not in seen_slot_g:
                        seen_slot_g.add(slot)
                        if (not rejected_slots or slot not in rejected_slots) and (
                            coherent_slots is None or slot in coherent_slots
                        ):
                            slot_buckets[slot].append(idx)

                for tk in sig["norm_tokens"]:
                    if len(tk) >= 2 and tk not in _GENERIC_FOLDER_TOKENS:
                        if not g.is_named and tk not in seen_tok_u:
                            seen_tok_u.add(tk)
                            token_to_unnamed[tk].append(idx)
                        if tk not in seen_tok_a:
                            seen_tok_a.add(tk)
                            token_to_any[tk].append(idx)
            if lbls_g:
                group_folder_labels[idx] = lbls_g

        def _inject_bucket_pairs(idxs: list[int]) -> None:
            if not (2 <= len(idxs) <= 64):
                return
            for a_pos in range(len(idxs)):
                u = idxs[a_pos]
                for b_pos in range(a_pos + 1, len(idxs)):
                    v = idxs[b_pos]
                    if u == v:
                        continue
                    if 0.35 > candidates[u].get(v, -1.0):
                        candidates[u][v] = 0.35
                    if 0.35 > candidates[v].get(u, -1.0):
                        candidates[v][u] = 0.35

        for idxs in seq_buckets.values():
            _inject_bucket_pairs(idxs)
        if enable_folder_assisted_grouping:
            for idxs in folder_buckets.values():
                _inject_bucket_pairs(idxs)
            for idxs in slot_buckets.values():
                _inject_bucket_pairs(idxs)

        for idx, lbls_g in group_folder_labels.items():
            matched_cross: set[int] = set()
            for lbl in lbls_g:
                toks = [t for t in lbl.split() if len(t) >= 2 and t not in _GENERIC_FOLDER_TOKENS]
                postings = [token_to_any.get(tk, []) for tk in toks if tk in token_to_any]
                if postings:
                    rarest = min(postings, key=len)
                    if len(rarest) <= 128:
                        matched_cross.update(rarest)
            for v in matched_cross:
                if v == idx:
                    continue
                if 0.35 > candidates[idx].get(v, -1.0):
                    candidates[idx][v] = 0.35
                if 0.35 > candidates[v].get(idx, -1.0):
                    candidates[v][idx] = 0.35

        for idx, g in enumerate(groups):
            if not g.is_named:
                continue
            names = [n for n in ([g.canonical_name] + list(g.aliases)) if n]
            matched_unnamed: set[int] = set()
            for nm in names:
                toks = [t for t in re.split(r"[\W_]+", unicodedata.normalize("NFKC", nm).lower()) if len(t) >= 2 and t not in _GENERIC_FOLDER_TOKENS]
                if not toks:
                    continue
                # Pick rarest distinctive token to intersect candidates in sublinear time
                postings = [token_to_unnamed.get(tk, []) for tk in toks if tk in token_to_unnamed]
                if postings:
                    rarest = min(postings, key=len)
                    if len(rarest) <= 128:
                        matched_unnamed.update(rarest)
            for v in matched_unnamed:
                if v == idx:
                    continue
                if 0.35 > candidates[idx].get(v, -1.0):
                    candidates[idx][v] = 0.35
                if 0.35 > candidates[v].get(idx, -1.0):
                    candidates[v][idx] = 0.35

    return candidates


def cluster_face_groups_0153(
    groups: list[GroupProfile],
    *,
    exclusions: Optional[set[tuple[int, int]]] = None,
    vision_pair_reviewer: Optional[Callable[[GroupProfile, GroupProfile, float], dict[str, Any]]] = None,
    vision_batch_reviewer: Optional[Callable[[list[tuple[GroupProfile, GroupProfile, float]]], list[dict[str, Any]]]] = None,
    max_passes: int = 12,
    strong_single_cos: float = STRONG_SINGLE_MERGE_COS,
    multi_pose_best: float = MULTI_POSE_MIN_BEST,
    multi_pose_second: float = MULTI_POSE_MIN_SECOND,
    rival_margin: float = RIVAL_LEAD_MARGIN,
    chain_floor: float = CHAIN_FLOOR_COS,
    chain_mean: float = CHAIN_MEAN_COS,
    cand_floor: float = CANDIDATE_FLOOR_COS,
    source_roots: Optional[set[str]] = None,
    enable_asnorm: bool = True,
    enable_graph_community: bool = True,
    max_vision_pairs: int = 40,
    enable_folder_assisted_grouping: bool = True,
    prefer_512d_backbone: bool = True,
    folder_coherent_max_min: Optional[float] = None,
    seq_exact_max_min: Optional[float] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Run iterative multi-pass 0.15.3 / 0.29.0 grouping with multi-backbone 512-D fusion,
    AS-Norm cohort calibration, constrained graph community cohesion, rival margin, and anti-chaining.
    """
    eff_folder_max_min = float(FOLDER_COHERENT_MAX_MIN if folder_coherent_max_min is None else folder_coherent_max_min)
    eff_seq_exact_max_min = float(SEQ_EXACT_MAX_MIN if seq_exact_max_min is None else seq_exact_max_min)
    excl_adj: dict[int, set[int]] = defaultdict(set)
    if exclusions:
        for a, b in exclusions:
            ia, ib = int(a), int(b)
            excl_adj[ia].add(ib)
            excl_adj[ib].add(ia)

    active: list[GroupProfile] = list(groups)
    # Track original member IDs, union of excluded IDs, and per-member anchors for O(1) constraint & anti-chaining checks
    member_orig_ids: dict[int, list[int]] = {g.group_id: [g.group_id] for g in groups}
    member_orig_sets: dict[int, set[int]] = {g.group_id: {g.group_id} for g in groups}
    excl_union: dict[int, set[int]] = {
        g.group_id: (set(excl_adj[g.group_id]) if g.group_id in excl_adj else set())
        for g in groups
    }
    orig_anchors: dict[int, np.ndarray] = {g.group_id: g.anchor for g in groups}
    orig_aux_anchors: dict[int, Optional[np.ndarray]] = {
        g.group_id: (g.aux_anchor if g.aux_model_id == "arcface-r100" else None)
        for g in groups
    }
    orig_w600k_anchors: dict[int, Optional[np.ndarray]] = {
        g.group_id: g.w600k_anchor for g in groups
    }
    orig_ada_anchors: dict[int, Optional[np.ndarray]] = {
        g.group_id: g.adaface_anchor for g in groups
    }

    all_merges: list[tuple[int, int, float]] = []
    total_vision_calls = 0
    vision_pairs_used = 0
    vision_pair_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], dict[str, Any]] = {}
    filename_assisted_ids: list[int] = []
    folder_assisted_ids: list[int] = []
    edge_rules: dict[tuple[int, int], dict[str, Any]] = {}
    vision_vetoes: list[dict[str, Any]] = []
    merge_provenance: list[dict[str, Any]] = []
    asnorm_rescued = 0
    asnorm_suppressed = 0
    passes_run = 0
    borderline_pairs: dict[tuple[int, int], dict[str, Any]] = {}

    def _note_borderline(u: int, v: int, score: float, reason: str) -> None:
        if pass_num != 1:
            return
        ga, gb = active[u], active[v]
        if _is_forbidden_pair(ga, gb):
            return
        key = _canon_pair(int(ga.group_id), int(gb.group_id))
        prev = borderline_pairs.get(key)
        if prev is not None and float(prev["score"]) >= float(score):
            return
        crop_a = ga.best_crop_ref if key[0] == int(ga.group_id) else gb.best_crop_ref
        crop_b = gb.best_crop_ref if key[1] == int(gb.group_id) else ga.best_crop_ref
        borderline_pairs[key] = {
            "actress_a": key[0],
            "actress_b": key[1],
            "score": float(score),
            "reason": reason,
            "crop_a": crop_a,
            "crop_b": crop_b,
        }
    sig_cache: dict[tuple[str, str], dict[str, Any]] = {}
    has_vlm = (vision_batch_reviewer is not None) or (vision_pair_reviewer is not None)

    def _is_forbidden_pair(g1: GroupProfile, g2: GroupProfile) -> bool:
        # A role estimate can be wrong on an individual crop. Block borderline
        # matches, while allowing the same strong SFace override as the 512-D veto.
        if (_roles_contradict(g1.female_prob, g2.female_prob)
                and float(np.dot(g1.anchor, g2.anchor)) < 0.72):
            return True
        # Distinct named canonical identities MUST NEVER be automatically merged!
        if g1.is_named and g2.is_named:
            n1 = (g1.canonical_name or "").strip().lower()
            n2 = (g2.canonical_name or "").strip().lower()
            if n1 and n2 and n1 != n2:
                return True
        # O(1) average set-disjoint check for same-frame & manual separation exclusions
        eu1 = excl_union.get(g1.group_id)
        if not eu1:
            return False
        m2 = member_orig_sets.get(g2.group_id)
        if not m2:
            return False
        return not eu1.isdisjoint(m2)

    for pass_num in range(1, max_passes + 1):
        if cancel_check and cancel_check():
            break
        passes_run = pass_num
        edge_rules.clear()
        if len(active) < 2:
            break

        buckets = _compute_coherent_buckets(
            active,
            _is_forbidden_pair,
            source_roots=source_roots,
            sig_cache=sig_cache,
        )
        coherent_folders = buckets["coherent_folders"]
        rejected_folders = buckets["rejected_folders"]
        coherent_slots = buckets["coherent_slots"]
        rejected_slots = buckets["rejected_slots"]

        cand_map = _retrieve_candidates_0153(
            active,
            cand_floor=cand_floor,
            source_roots=source_roots,
            coherent_folders=coherent_folders if enable_folder_assisted_grouping else set(),
            rejected_folders=rejected_folders if enable_folder_assisted_grouping else set(rejected_folders) | set(coherent_folders),
            coherent_slots=coherent_slots if enable_folder_assisted_grouping else set(),
            rejected_slots=rejected_slots if enable_folder_assisted_grouping else set(rejected_slots) | set(coherent_slots),
            sig_cache=sig_cache,
            enable_folder_assisted_grouping=enable_folder_assisted_grouping,
            cancel_check=cancel_check,
        )
        if not cand_map:
            break

        # Exact cosine rescoring of all retrieved candidate pairs
        pair_scores: dict[tuple[int, int], dict[str, Any]] = {}
        neighbors_scored: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
        compatible: dict[tuple[int, int], bool] = {}
        for u, nbrs in cand_map.items():
            if cancel_check and cancel_check():
                break
            for v in nbrs:
                if u >= v or _is_forbidden_pair(active[u], active[v]):
                    continue
                ev = _pairwise_view_evidence(active[u], active[v])
                # Vetoed faces still compete in the ranking. Retain only their
                # scores and veto, without keeping full per-model evidence.
                neighbors_scored[u].append((v, ev["composite"], ev["anchor_sim"]))
                neighbors_scored[v].append((u, ev["composite"], ev["anchor_sim"]))
                if _model_conflict(ev):
                    compatible[(u, v)] = False
                else:
                    pair_scores[(u, v)] = ev
        del cand_map
        if not pair_scores or (cancel_check and cancel_check()):
            break
        for u, neighbors in neighbors_scored.items():
            neighbors.sort(key=lambda item: item[1], reverse=True)
            del neighbors[8:]

        # 0.30.1 Per-Backbone Fused Multi-Backbone AS-Norm Cohort Calibration
        # Computes AS-Norm independently on each backbone subset with >= 20 groups so one missing 512-D obs
        # never downgrades calibration for the entire catalogue. Uses scale-adaptive cohort size k_coh.
        asnorm_tables: dict[str, dict[int, tuple[float, float]]] = {}
        if enable_asnorm and len(active) >= 20:
            def _build_asnorm_table(sub_idxs: list[int], anc_rows: list[np.ndarray], imp_ceil: float) -> dict[int, tuple[float, float]]:
                ns = len(sub_idxs)
                if ns < 20:
                    return {}
                anc_mat_as = np.stack(anc_rows, axis=0).astype(np.float32)
                if ns > 256:
                    # Diverse medoid-like cohort selection (farthest-point greedy over deterministic 512-row seed cap)
                    # prevents a single prolific actress cluster from dominating impostor statistics.
                    seed_step = ns / float(min(ns, 512))
                    seed_pool = np.array([int(i * seed_step) for i in range(min(ns, 512))], dtype=np.int32)
                    P_mat = anc_mat_as[seed_pool]
                    chosen_local = [0]
                    cohort_sims = P_mat @ P_mat.T
                    max_sim_to_sel = cohort_sims[0].copy()
                    max_sim_to_sel[0] = 2.0
                    for _ in range(255):
                        nxt_l = int(np.argmin(max_sim_to_sel))
                        chosen_local.append(nxt_l)
                        sims_n = cohort_sims[nxt_l]
                        np.maximum(max_sim_to_sel, sims_n, out=max_sim_to_sel)
                        max_sim_to_sel[nxt_l] = 2.0
                    cohort_mat = P_mat[np.array(chosen_local, dtype=np.int32)]
                else:
                    cohort_mat = anc_mat_as
                k_coh = max(8, min(40, int(round(len(cohort_mat) * 0.25))))
                tbl: dict[int, tuple[float, float]] = {}
                for start_as in range(0, ns, 512):
                    end_as = min(ns, start_as + 512)
                    csims = anc_mat_as[start_as:end_as] @ cohort_mat.T
                    csims[csims >= imp_ceil] = -np.inf
                    csims.partition(-k_coh, axis=1)
                    top = csims[:, -k_coh:]
                    valid = np.isfinite(top)
                    keep = valid.sum(axis=1) >= 8
                    if np.any(keep):
                        selected, masks = top[keep], valid[keep]
                        means = selected.mean(axis=1, where=masks)
                        stds = selected.std(axis=1, where=masks)
                        for li, mu, sd in zip(np.flatnonzero(keep), means, stds):
                            tbl[sub_idxs[start_as + int(li)]] = (float(mu), max(0.050, float(sd)))
                return tbl

            both_idxs = [i for i, g in enumerate(active) if g.adaface_anchor is not None and g.w600k_anchor is not None]
            if len(both_idxs) >= 20:
                asnorm_tables["ada_w600k_sf"] = _build_asnorm_table(
                    both_idxs,
                    [
                        np.concatenate([
                            math.sqrt(0.45) * active[i].adaface_anchor,  # type: ignore[operator]
                            math.sqrt(0.35) * active[i].w600k_anchor,  # type: ignore[operator]
                            math.sqrt(0.20) * active[i].anchor,
                        ])
                        for i in both_idxs
                    ],
                    0.52,
                )
            w_idxs = [i for i, g in enumerate(active) if g.w600k_anchor is not None]
            if len(w_idxs) >= 20:
                asnorm_tables["w600k_sf"] = _build_asnorm_table(
                    w_idxs,
                    [
                        np.concatenate([
                            math.sqrt(0.62) * active[i].w600k_anchor,  # type: ignore[operator]
                            math.sqrt(0.38) * active[i].anchor,
                        ])
                        for i in w_idxs
                    ],
                    0.54,
                )
            a_idxs = [i for i, g in enumerate(active) if g.adaface_anchor is not None]
            if len(a_idxs) >= 20:
                asnorm_tables["ada_sf"] = _build_asnorm_table(
                    a_idxs,
                    [
                        np.concatenate([
                            math.sqrt(0.65) * active[i].adaface_anchor,  # type: ignore[operator]
                            math.sqrt(0.35) * active[i].anchor,
                        ])
                        for i in a_idxs
                    ],
                    0.54,
                )
            sf_idxs = list(range(len(active)))
            asnorm_tables["sf"] = _build_asnorm_table(sf_idxs, [g.anchor for g in active], 0.60)

        # Evaluate each candidate pair with rival comparison (including comparing close rivals directly!)
        supported_edges: list[tuple[float, int, int, bool, bool]] = []
        vlm_queue: list[tuple[float, int, int, dict[str, float], tuple[tuple[int, ...], tuple[int, ...]], bool, bool, bool, bool, Optional[float]]] = []
        extra_pair_scores: dict[tuple[int, int], dict[str, Any]] = {}
        pair_clues: dict[tuple[int, int], dict[str, Any]] = {}

        def _clue(u: int, v: int) -> dict[str, Any]:
            key = _canon_pair(u, v)
            if key not in pair_clues:
                pair_clues[key] = compute_filename_pair_clue(
                    active[key[0]], active[key[1]], sig_cache, source_roots=source_roots,
                    coherent_folders=coherent_folders, rejected_folders=rejected_folders,
                    coherent_slots=coherent_slots, rejected_slots=rejected_slots,
                )
            return pair_clues[key]

        def _compatible_rival(a: int, b: int) -> bool:
            ga, gb = active[a], active[b]
            if _is_forbidden_pair(ga, gb):
                return False
            pair = (a, b)
            ev = pair_scores.get(pair) or extra_pair_scores.get(pair)
            if ev is None:
                ev = _pairwise_view_evidence(ga, gb)
                extra_pair_scores[pair] = ev
            if _model_conflict(ev):
                return False
            anc, mx = ev["anchor_sim"], ev["max_sim"]
            if ((anc >= 0.50 and mx >= 0.52 and ev["sym_mean"] >= 0.45)
                    or (anc >= 0.46 and mx >= 0.56)
                    or _ensemble_match(ev, len(ga.embeddings) >= 2 and len(gb.embeddings) >= 2)
                    or (ev["aux_mode"] == "arcface-r100" and ev["aux_anchor_sim"] >= 0.52
                        and ev["aux_max_sim"] >= 0.56 and anc >= 0.44)):
                return True
            if not ga.video_entries or not gb.video_entries:
                return False
            vis = _visual_merge_sim(ev, len(ga.embeddings) >= 2 and len(gb.embeddings) >= 2)
            mx = min(float(mx), vis) if vis else mx
            if mx < eff_seq_exact_max_min or anc < SEQ_EXACT_ANCHOR_MIN:
                return False
            clue = _clue(a, b)
            folder_ok = enable_folder_assisted_grouping and (
                clue["folder_score"] >= 0.90 or clue["pattern_score"] >= 0.85
            )
            return (clue["seq_score"] >= 0.85
                    or (folder_ok and mx >= eff_folder_max_min and anc >= FOLDER_COHERENT_ANCHOR_MIN))

        def _best_rival_score(node: int, partner: int) -> tuple[float, float]:
            for rival, score, anchor_score in neighbors_scored[node]:
                if rival == partner:
                    continue
                key = _canon_pair(partner, rival)
                if key not in compatible:
                    compatible[key] = _compatible_rival(*key)
                if not compatible[key]:
                    return max(0.0, score), max(0.0, anchor_score)
            return 0.0, 0.0

        for pair_idx, ((u, v), ev) in enumerate(pair_scores.items()):
            if pair_idx % 256 == 0 and cancel_check and cancel_check():
                break
            gu, gv = active[u], active[v]
            clue = _clue(u, v)
            rival_u, rival_anc_u = _best_rival_score(u, v)
            rival_v, rival_anc_v = _best_rival_score(v, u)
            worst_rival = max(rival_u, rival_v)
            lead = ev["composite"] - worst_rival
            anchor_lead = float(ev["anchor_sim"]) - max(rival_anc_u, rival_anc_v)
            is_mnn = bool(
                neighbors_scored.get(u)
                and neighbors_scored.get(v)
                and neighbors_scored[u][0][0] == v
                and neighbors_scored[v][0][0] == u
            )

            # Precision-first decision rules:
            # 1) Strong unambiguous SFace agreement
            # 2) Multi-pose agreement across distinct views + centroid anchor + symmetric mean floor
            # 3) Centroid-cohesive mutual nearest neighbor (MNN) & high-centroid gallery singleton
            # 4) Dual-model ArcFace R100 agreement (CLIP never grants merges; CLIP & ArcFace veto contradictions)
            # 5) Corroborated same-folder filename sequence & named-actress/alias filename matches
            # 6) Optional Vision Review on borderline cases when enabled
            both_multi = (
                (len(gu.embeddings) >= 2 and len(gv.embeddings) >= 2)
                or (
                    gu.w600k_embeddings is not None
                    and gv.w600k_embeddings is not None
                    and len(gu.w600k_embeddings) >= 2
                    and len(gv.w600k_embeddings) >= 2
                )
                or (
                    gu.adaface_embeddings is not None
                    and gv.adaface_embeddings is not None
                    and len(gu.adaface_embeddings) >= 2
                    and len(gv.adaface_embeddings) >= 2
                )
            )
            aux_mode = ev.get("aux_mode")
            aux_anchor_sim = float(ev.get("aux_anchor_sim", 0.0))
            aux_max_sim = float(ev.get("aux_max_sim", 0.0))

            w_anc, w_max = ev["w600k_anchor_sim"], ev["w600k_max_sim"]
            ada_anc, ada_max = ev["adaface_anchor_sim"], ev["adaface_max_sim"]
            is_ensemble_512d = _ensemble_match(ev, both_multi)
            z_asnorm: Optional[float] = None
            if asnorm_tables:
                t_both = asnorm_tables.get("ada_w600k_sf")
                t_w = asnorm_tables.get("w600k_sf")
                t_a = asnorm_tables.get("ada_sf")
                t_sf = asnorm_tables.get("sf")
                if t_both and u in t_both and v in t_both and ada_anc is not None and w_anc is not None:
                    mu_u, sd_u = t_both[u]
                    mu_v, sd_v = t_both[v]
                    s_ref = 0.45 * float(ada_anc) + 0.35 * float(w_anc) + 0.20 * float(ev["anchor_sim"])
                    z_asnorm = 0.5 * (((s_ref - mu_u) / sd_u) + ((s_ref - mu_v) / sd_v))
                elif t_a and u in t_a and v in t_a and ada_anc is not None:
                    mu_u, sd_u = t_a[u]
                    mu_v, sd_v = t_a[v]
                    s_ref = 0.65 * float(ada_anc) + 0.35 * float(ev["anchor_sim"])
                    z_asnorm = 0.5 * (((s_ref - mu_u) / sd_u) + ((s_ref - mu_v) / sd_v))
                elif t_w and u in t_w and v in t_w and w_anc is not None:
                    mu_u, sd_u = t_w[u]
                    mu_v, sd_v = t_w[v]
                    s_ref = 0.62 * float(w_anc) + 0.38 * float(ev["anchor_sim"])
                    z_asnorm = 0.5 * (((s_ref - mu_u) / sd_u) + ((s_ref - mu_v) / sd_v))
                elif t_sf and u in t_sf and v in t_sf:
                    mu_u, sd_u = t_sf[u]
                    mu_v, sd_v = t_sf[v]
                    s_ref = float(ev["anchor_sim"])
                    z_asnorm = 0.5 * (((s_ref - mu_u) / sd_u) + ((s_ref - mu_v) / sd_v))

            vis, backbone = _primary_backbone_sim(ev, both_multi, prefer_512d=prefer_512d_backbone)
            sface_anchor_ok = ev["anchor_sim"] >= (strong_single_cos - 0.06)
            if backbone in ("adaface", "w600k"):
                is_strong = (
                    vis >= BACKBONE_512_STRONG
                    and (sface_anchor_ok or vis >= BACKBONE_512_VERY_STRONG)
                    and float(ev["max_sim"]) >= SFACE_SANITY_MIN
                    and (not both_multi or vis >= BACKBONE_512_MULTI)
                )
            else:
                is_strong = (
                    vis >= strong_single_cos
                    and sface_anchor_ok
                    and (not both_multi or ev["second_disjoint"] >= CONSENSUS_MULTI_VIEW_MIN)
                )
            is_multipose = (
                both_multi
                and vis >= multi_pose_best
                and ev["second_disjoint"] >= multi_pose_second
                and ev["anchor_sim"] >= max(0.50, multi_pose_second + 0.02)
                and ev["sym_mean"] >= 0.45
            )
            is_gallery_supported = (
                (not both_multi)
                and max(len(gu.embeddings), len(gv.embeddings)) >= 2
                and vis >= 0.59
                and ev["second_any"] >= 0.53
                and ev["anchor_sim"] >= 0.55
                and ev["sym_mean"] >= 0.50
            )
            is_gallery_centroid = (
                (not both_multi)
                and max(len(gu.embeddings), len(gv.embeddings)) >= 2
                and ev["anchor_sim"] >= GALLERY_CENTROID_ANCHOR_MIN
                and vis >= 0.57
                and ev["second_any"] >= 0.53
                and ev["sym_mean"] >= 0.52
            )
            # Sheet/thumbnail bridge: requires BOTH groups to have multiple distinct views + cohesive anchors
            is_sheet_supported = (
                both_multi
                and ev["sheet_thumb_sim"] >= (multi_pose_best + 0.02)
                and ev["second_disjoint"] >= multi_pose_second
                and vis >= multi_pose_best
                and ev["anchor_sim"] >= max(0.51, multi_pose_second + 0.03)
                and ev["sym_mean"] >= 0.46
            )
            is_centroid_mnn = (
                is_mnn
                and max(len(gu.embeddings), len(gv.embeddings)) >= 2
                and ev["anchor_sim"] >= CENTROID_MNN_ANCHOR_MIN
                and ev["sym_mean"] >= CENTROID_MNN_SYM_MIN
                and ev["second_any"] >= 0.50
                and ((not both_multi) or ev["second_disjoint"] >= CENTROID_MNN_SECOND_MIN)
                and vis >= CENTROID_MNN_MAX_MIN
                and lead >= CENTROID_MNN_LEAD_MIN
                and anchor_lead >= CENTROID_MNN_ANCHOR_LEAD_MIN
            )
            is_dual_arcface = (
                aux_mode == "arcface-r100"
                and (
                    (ev["max_sim"] >= 0.45 and aux_max_sim >= 0.50 and ev["anchor_sim"] >= 0.40 and aux_anchor_sim >= 0.44)
                    or (aux_max_sim >= 0.62 and aux_anchor_sim >= 0.55 and ev["max_sim"] >= 0.38)
                )
            )
            # Unboosted visual similarity for filename/folder corroboration (scale-aligned for 512-D!).
            fn_max_scores = [float(vis)]
            fn_anc_scores = [float(ev["anchor_sim"])]
            if w_max is not None and w_anc is not None:
                fn_max_scores.append(float(w_max) + 0.04)
                fn_anc_scores.append(float(w_anc) + 0.04)
            if ada_max is not None and ada_anc is not None:
                fn_max_scores.append(float(ada_max) + 0.05)
                fn_anc_scores.append(float(ada_anc) + 0.05)
            models_agree = len(fn_max_scores) == 1 or (min(fn_max_scores[1:]) >= 0.48 and min(fn_anc_scores[1:]) >= 0.44)
            eff_fn_max = min(fn_max_scores)
            eff_fn_anc = min(fn_anc_scores)
            eff_fn_sym = float(ev["sym_mean"])
            if backbone in ("adaface", "w600k"):
                eff_folder_max_min_local = min(eff_folder_max_min, BACKBONE_512_FOLDER + 0.04)
            else:
                eff_folder_max_min_local = eff_folder_max_min

            is_exact_seq_corroborated = (
                models_agree
                and clue["seq_score"] >= 0.95
                and eff_fn_max >= eff_seq_exact_max_min
                and eff_fn_anc >= SEQ_EXACT_ANCHOR_MIN
                and ((not both_multi) or eff_fn_sym >= 0.42)
                and worst_rival < FILENAME_RIVAL_CEILING
            )
            is_similar_seq_corroborated = (
                models_agree
                and 0.85 <= clue["seq_score"] < 0.95
                and eff_fn_max >= SEQ_SIMILAR_MAX_MIN
                and eff_fn_anc >= SEQ_SIMILAR_ANCHOR_MIN
                and ((not both_multi) or eff_fn_sym >= 0.44)
                and (worst_rival < 0.55 or lead >= 0.02)
            )
            is_name_corroborated = (
                models_agree
                and clue["name_match"]
                and eff_fn_max >= NAME_MATCH_MAX_MIN
                and eff_fn_anc >= NAME_MATCH_ANCHOR_MIN
                and worst_rival < FILENAME_RIVAL_CEILING
            )
            is_folder_corroborated = (
                enable_folder_assisted_grouping
                and models_agree
                and clue["folder_score"] >= 0.90
                and eff_fn_max >= eff_folder_max_min_local
                and eff_fn_anc >= FOLDER_COHERENT_ANCHOR_MIN
                and ((not both_multi) or eff_fn_sym >= 0.44)
                and worst_rival < FILENAME_RIVAL_CEILING
            )
            is_pattern_slot_corroborated = (
                enable_folder_assisted_grouping
                and models_agree
                and clue["pattern_score"] >= 0.85
                and worst_rival < FILENAME_RIVAL_CEILING
                and (
                    (
                        clue["pattern_same_dir"]
                        and eff_fn_max >= PATTERN_SLOT_SAME_DIR_MAX_MIN
                        and eff_fn_anc >= PATTERN_SLOT_SAME_DIR_ANCHOR_MIN
                        and ((not both_multi) or eff_fn_sym >= 0.44)
                    )
                    or (
                        (not clue["pattern_same_dir"])
                        and eff_fn_max >= PATTERN_SLOT_CROSS_DIR_MAX_MIN
                        and eff_fn_anc >= PATTERN_SLOT_CROSS_DIR_ANCHOR_MIN
                        and ((not both_multi) or eff_fn_sym >= 0.46)
                    )
                )
            )
            is_cross_folder_label_corroborated = (
                enable_folder_assisted_grouping
                and models_agree
                and clue["cross_folder_label"]
                and eff_fn_max >= CROSS_FOLDER_LABEL_MAX_MIN
                and eff_fn_anc >= CROSS_FOLDER_LABEL_ANCHOR_MIN
                and ((not both_multi) or eff_fn_sym >= 0.46)
                and worst_rival < FILENAME_RIVAL_CEILING
            )

            is_asnorm_mnn_rescue = (
                z_asnorm is not None
                and is_mnn
                and (
                    (
                        z_asnorm >= 4.00
                        and ev["anchor_sim"] >= 0.50
                        and vis >= 0.54
                        and lead >= 0.05
                        and worst_rival < 0.52
                        and (w_anc is None or float(w_anc) >= 0.44)
                        and (ada_anc is None or float(ada_anc) >= 0.42)
                    )
                    or (
                        w_anc is not None
                        and w_max is not None
                        and z_asnorm >= 3.80
                        and float(w_max) >= 0.50
                        and float(w_anc) >= 0.44
                        and vis >= 0.46
                        and lead >= 0.05
                        and worst_rival < 0.46
                    )
                    or (
                        ada_anc is not None
                        and ada_max is not None
                        and z_asnorm >= 3.80
                        and float(ada_max) >= 0.50
                        and float(ada_anc) >= 0.44
                        and vis >= 0.46
                        and lead >= 0.05
                        and worst_rival < 0.46
                    )
                )
            )

            accepted = False
            via_filename = False
            via_folder = False
            via_vlm = False
            held_by_asnorm = False
            merge_rule = "visual"
            if is_strong and lead >= (rival_margin * 0.5):
                accepted = True
                merge_rule = "strong_visual"
            elif is_ensemble_512d and lead >= (rival_margin * 0.6):
                accepted = True
                merge_rule = "ensemble"
            elif (is_multipose or is_sheet_supported) and lead >= rival_margin:
                accepted = True
                merge_rule = "multipose" if is_multipose else "sheet_supported"
            elif is_gallery_supported and lead >= (rival_margin + 0.01):
                accepted = True
                merge_rule = "gallery"
            elif is_gallery_centroid and lead >= rival_margin:
                accepted = True
                merge_rule = "gallery_centroid"
            elif is_centroid_mnn:
                accepted = True
                merge_rule = "centroid_mnn"
            elif is_dual_arcface and lead >= (rival_margin * 0.75):
                accepted = True
                merge_rule = "dual_arcface"
            elif is_asnorm_mnn_rescue:
                accepted = True
                merge_rule = "asnorm"
            elif (
                is_exact_seq_corroborated
                or is_similar_seq_corroborated
                or is_name_corroborated
                or is_folder_corroborated
                or is_pattern_slot_corroborated
                or is_cross_folder_label_corroborated
            ):
                accepted = True
                via_filename = True
                via_folder = bool(is_folder_corroborated or is_cross_folder_label_corroborated)
                if via_folder:
                    merge_rule = "folder_assisted"
                elif is_name_corroborated:
                    merge_rule = "filename_assisted"
                else:
                    merge_rule = "filename_assisted"
            elif (
                has_vlm
                and lead >= 0.04
                and not (z_asnorm is not None and z_asnorm < 1.25 and ev["max_sim"] < 0.50)
                and (
                    (BORDERLINE_VISION_LOW <= ev["max_sim"] <= BORDERLINE_VISION_HIGH)
                    or (
                        ev["max_sim"] >= 0.30
                        and (
                            (w_max is not None and 0.36 <= float(w_max) <= 0.47)
                            or (ada_max is not None and 0.38 <= float(ada_max) <= 0.49)
                        )
                    )
                )
            ):
                orig_k_u = tuple(sorted(member_orig_ids[gu.group_id]))
                orig_k_v = tuple(sorted(member_orig_ids[gv.group_id]))
                v_cache_key = (orig_k_u, orig_k_v) if orig_k_u < orig_k_v else (orig_k_v, orig_k_u)
                vres = vision_pair_cache.get(v_cache_key)
                if vres is not None:
                    if vres.get("verdict") == "match" and float(vres.get("confidence", 0.0)) >= 0.72:
                        accepted = True
                        via_vlm = True
                        merge_rule = "vision_review"
                elif vision_pairs_used < max_vision_pairs:
                    vlm_queue.append((
                        ev["composite"],
                        u,
                        v,
                        ev,
                        v_cache_key,
                        is_strong,
                        is_ensemble_512d,
                        is_dual_arcface,
                        via_filename,
                        z_asnorm,
                    ))

            # AS-Norm hub-suppression guard: exempt strong, 512-D ensemble, dual ArcFace, filename, and VLM-confirmed matches
            if (
                accepted
                and not via_filename
                and not via_vlm
                and not is_strong
                and not is_ensemble_512d
                and not is_dual_arcface
                and z_asnorm is not None
                and z_asnorm < 1.65
                and ev["max_sim"] < 0.60
            ):
                accepted = False
                asnorm_suppressed += 1
                held_by_asnorm = True

            # SFace-only visual merges cannot use the weaker corroboration floors.
            # Filename/folder, cached VLM matches, and dual-model recoveries stay available.
            if (
                accepted
                and backbone == "sface"
                and not via_filename
                and not via_folder
                and not via_vlm
                and not is_dual_arcface
                and not is_ensemble_512d
                and float(ev["max_sim"]) < float(strong_single_cos)
                and float(vis) < float(strong_single_cos)
            ):
                accepted = False

            if accepted and merge_rule == "asnorm":
                asnorm_rescued += 1

            if accepted:
                edge_score = ev["composite"] + (0.04 if via_filename else 0.0)
                supported_edges.append((edge_score, u, v, via_filename, via_folder))
                edge_rules[_canon_pair(u, v)] = {
                    "rule": merge_rule,
                    "score": float(ev["composite"]),
                    "max_sim": float(ev["max_sim"]),
                    "anchor_sim": float(ev["anchor_sim"]),
                    "consensus_sim": float(vis),
                    "via_filename": via_filename,
                    "via_folder": via_folder,
                }
            else:
                hold = _borderline_hold_reason(
                    ev,
                    lead=lead,
                    suppressed=held_by_asnorm,
                    both_multi=both_multi,
                    strong_single_cos=float(strong_single_cos),
                )
                if hold:
                    _note_borderline(u, v, float(ev["composite"]), hold)

        # Breadth-first VLM batch evaluation: sorts by descending composite so highest-value pairs are reviewed
        # and each GGUF model loads AT MOST ONCE per clustering pass.
        if cancel_check and cancel_check():
            break
        if vlm_queue and has_vlm and vision_pairs_used < max_vision_pairs:
            vlm_queue.sort(key=lambda item: item[0], reverse=True)
            budget = max(0, max_vision_pairs - vision_pairs_used)
            selected_vlm = vlm_queue[:budget]
            vision_pairs_used += len(selected_vlm)
            if vision_batch_reviewer is not None:
                batch_inp = [(active[it[1]], active[it[2]], float(it[3]["max_sim"])) for it in selected_vlm]
                batch_res = vision_batch_reviewer(batch_inp)
            else:
                batch_res = [
                    vision_pair_reviewer(active[it[1]], active[it[2]], float(it[3]["max_sim"]))  # type: ignore[misc]
                    for it in selected_vlm
                ]
            for it, vres in zip(selected_vlm, batch_res):
                _comp, u, v, ev_it, v_cache_key, _is_str, _is_e512, _is_da, _vf, _z = it
                v_calls = int(vres.get("vision_calls", 1))
                total_vision_calls += v_calls
                if v_calls > 0:
                    vision_pair_cache[v_cache_key] = vres
                if vres.get("verdict") == "match" and float(vres.get("confidence", 0.0)) >= 0.72:
                    supported_edges.append((ev_it["composite"], u, v, False, False))
                    edge_rules[_canon_pair(u, v)] = {
                        "rule": "vision_review",
                        "score": float(ev_it["composite"]),
                        "max_sim": float(ev_it["max_sim"]),
                        "anchor_sim": float(ev_it["anchor_sim"]),
                        "consensus_sim": float(ev_it.get("consensus_sim", ev_it["max_sim"])),
                        "via_filename": False,
                        "via_folder": False,
                    }
                elif vres.get("verdict") == "no_match" and float(vres.get("confidence", 0.0)) >= 0.72:
                    gu_id, gv_id = int(active[u].group_id), int(active[v].group_id)
                    excl_union[gu_id].update(member_orig_sets[gv_id])
                    excl_union[gv_id].update(member_orig_sets[gu_id])
                    vision_vetoes.append({
                        "actress_a": gu_id,
                        "actress_b": gv_id,
                        "confidence": float(vres.get("confidence", 0.0)),
                        "reason": "vision_veto",
                    })

        # Vision Review veto of borderline accepted geometric/folder merges.
        if has_vlm and supported_edges:
            veto_pairs: set[tuple[int, int]] = set()
            veto_queue: list[tuple[int, float, int, int, dict[str, Any]]] = []
            for score, u, v, via_filename, via_folder in supported_edges:
                meta = edge_rules.get(_canon_pair(u, v), {})
                consensus = float(meta.get("consensus_sim", score))
                rule_name = str(meta.get("rule") or "")
                confident_512 = rule_name in ("ensemble", "strong_visual") and consensus >= BACKBONE_512_STRONG
                borderline = (consensus < 0.60 and not confident_512) or bool(via_filename) or bool(via_folder)
                if not borderline:
                    continue
                orig_k_u = tuple(sorted(member_orig_ids[active[u].group_id]))
                orig_k_v = tuple(sorted(member_orig_ids[active[v].group_id]))
                v_cache_key = (orig_k_u, orig_k_v) if orig_k_u < orig_k_v else (orig_k_v, orig_k_u)
                cached = vision_pair_cache.get(v_cache_key)
                if cached is not None:
                    if cached.get("verdict") == "no_match" and float(cached.get("confidence", 0.0)) >= 0.72:
                        veto_pairs.add(_canon_pair(u, v))
                        gu_id, gv_id = int(active[u].group_id), int(active[v].group_id)
                        excl_union[gu_id].update(member_orig_sets[gv_id])
                        excl_union[gv_id].update(member_orig_sets[gu_id])
                        vision_vetoes.append({
                            "actress_a": gu_id,
                            "actress_b": gv_id,
                            "confidence": float(cached.get("confidence", 0.0)),
                            "reason": "vision_veto",
                        })
                    continue
                if vision_pairs_used < max_vision_pairs:
                    priority = 0 if (via_folder or via_filename) else 1
                    veto_queue.append((priority, -float(score), u, v, {"key": v_cache_key, "score": score}))
            veto_queue.sort()
            budget = max(0, max_vision_pairs - vision_pairs_used)
            selected = veto_queue[:budget]
            if selected:
                vision_pairs_used += len(selected)
                if vision_batch_reviewer is not None:
                    batch_inp = [(active[it[2]], active[it[3]], float(it[4]["score"])) for it in selected]
                    batch_res = vision_batch_reviewer(batch_inp)
                else:
                    batch_res = [
                        vision_pair_reviewer(active[it[2]], active[it[3]], float(it[4]["score"]))  # type: ignore[misc]
                        for it in selected
                    ]
                for it, vres in zip(selected, batch_res):
                    _prio, _neg, u, v, meta = it
                    v_calls = int(vres.get("vision_calls", 1))
                    total_vision_calls += v_calls
                    if v_calls > 0:
                        vision_pair_cache[meta["key"]] = vres
                    if vres.get("verdict") == "no_match" and float(vres.get("confidence", 0.0)) >= 0.72:
                        veto_pairs.add(_canon_pair(u, v))
                        gu_id, gv_id = int(active[u].group_id), int(active[v].group_id)
                        excl_union[gu_id].update(member_orig_sets[gv_id])
                        excl_union[gv_id].update(member_orig_sets[gu_id])
                        vision_vetoes.append({
                            "actress_a": gu_id,
                            "actress_b": gv_id,
                            "confidence": float(vres.get("confidence", 0.0)),
                            "reason": "vision_veto",
                        })
            if veto_pairs:
                supported_edges = [
                    edge for edge in supported_edges
                    if _canon_pair(edge[1], edge[2]) not in veto_pairs
                ]

        if not supported_edges or (cancel_check and cancel_check()):
            break

        # Pass-1 pairs that later fail anti-chaining are recorded after the merge loop.

        # Constrained Graph Community Detection helper: track supported edge adjacency so
        # weakly bridged barbell sub-communities (>=3 members each) cannot merge via 1 bridge edge!
        supported_adj: dict[int, set[int]] = defaultdict(set)
        for _sc, su, sv, _vf, _vfold in supported_edges:
            supported_adj[su].add(sv)
            supported_adj[sv].add(su)

        # Sort strongest supported matches first and merge with ANTI-CHAINING + graph cohesion checks!
        supported_edges.sort(key=lambda x: x[0], reverse=True)
        cluster_of = list(range(len(active)))
        cluster_members: dict[int, list[int]] = {i: [i] for i in range(len(active))}
        pass_merges: list[tuple[int, int, float]] = []
        pass_merge_score: dict[int, float] = {}

        for score, u, v, via_filename, via_folder in supported_edges:
            cu, cv = cluster_of[u], cluster_of[v]
            if cu == cv:
                continue
            m_u = cluster_members[cu]
            m_v = cluster_members[cv]

            # 0. Constrained Graph Community barbell-cut guard:
            #    When merging two multi-member communities (each >= 2 nodes), require meaningful
            #    cross-community supported edge density (>= 0.40) so two dense communities linked
            #    by one accidental bridge stay cleanly separated.
            if enable_graph_community and (len(m_u) + len(m_v) >= 3):
                cross_possible = len(m_u) * len(m_v)
                cross_edges = sum(1 for a_idx in m_u for b_idx in m_v if b_idx in supported_adj.get(a_idx, ()))
                density = cross_edges / float(max(1, cross_possible))
                min_density = 0.40 if (len(m_u) >= 2 and len(m_v) >= 2) else GRAPH_SINGLETON_DENSITY_MIN
                if density < min_density and score < (strong_single_cos + 0.02):
                    continue

            # 1. Re-verify hard constraints across EVERY pair between the two clusters
            blocked = False
            for a_idx in m_u:
                for b_idx in m_v:
                    if _is_forbidden_pair(active[a_idx], active[b_idx]):
                        blocked = True
                        break
                if blocked:
                    break
            if blocked:
                continue

            # 2. Multi-pass constituent-anchor anti-chaining verification whenever combined cluster >= 3 original groups!
            #    Runs across ALL passes (including pass 2+ binary merges of already-merged clusters) so
            #    one noisy exemplar view cannot snowball distinct performers together.
            orig_u = [oid for idx in m_u for oid in member_orig_ids[active[idx].group_id]]
            orig_v = [oid for idx in m_v for oid in member_orig_ids[active[idx].group_id]]
            if len(orig_u) + len(orig_v) >= 3:
                def _sample_ids(ids: list[int], cap: int = 24) -> list[int]:
                    if len(ids) <= cap:
                        return ids
                    step = len(ids) / float(cap)
                    return [ids[int(i * step)] for i in range(cap)]

                su_ids = _sample_ids(orig_u)
                sv_ids = _sample_ids(orig_v)
                Au = np.stack([orig_anchors[x] for x in su_ids], axis=0)
                Av = np.stack([orig_anchors[x] for x in sv_ids], axis=0)
                M = Au @ Av.T
                cu_a = _l2_normalize(np.mean(Au, axis=0))
                cv_a = _l2_normalize(np.mean(Av, axis=0))
                orig_cent_sim = float(np.dot(cu_a, cv_a))
                orig_min = float(np.min(M))
                orig_p10 = float(np.quantile(M, 0.10))
                orig_mean = float(np.mean(M))

                ov_ada_u = [x for x in su_ids if orig_ada_anchors.get(x) is not None]
                ov_ada_v = [x for x in sv_ids if orig_ada_anchors.get(x) is not None]
                all_orig_ada = (len(ov_ada_u) == len(su_ids) and len(ov_ada_v) == len(sv_ids))
                has_ov_ada = (all_orig_ada or (len(ov_ada_u) >= 2 and len(ov_ada_v) >= 2))
                ada_min_c = 0.0
                ada_p10_c = 0.0
                ada_mean_c = 0.0
                ada_cent_c = 0.0
                if has_ov_ada:
                    DA_u = np.stack([orig_ada_anchors[x] for x in ov_ada_u], axis=0)  # type: ignore[misc]
                    DA_v = np.stack([orig_ada_anchors[x] for x in ov_ada_v], axis=0)  # type: ignore[misc]
                    MD = DA_u @ DA_v.T
                    ada_min_c = float(np.min(MD))
                    ada_p10_c = float(np.quantile(MD, 0.10))
                    ada_mean_c = float(np.mean(MD))
                    ada_cent_c = float(np.dot(_l2_normalize(np.mean(DA_u, axis=0)), _l2_normalize(np.mean(DA_v, axis=0))))
                    if (ada_min_c < 0.28 or (ada_p10_c < 0.34 and ada_mean_c < 0.42)) and orig_min < 0.68:
                        continue

                ov_w_u = [x for x in su_ids if orig_w600k_anchors.get(x) is not None]
                ov_w_v = [x for x in sv_ids if orig_w600k_anchors.get(x) is not None]
                all_orig_w600k = (len(ov_w_u) == len(su_ids) and len(ov_w_v) == len(sv_ids))
                has_ov_w600k = (all_orig_w600k or (len(ov_w_u) >= 2 and len(ov_w_v) >= 2))
                w600k_min_c = 0.0
                w600k_p10_c = 0.0
                w600k_mean_c = 0.0
                w600k_cent_c = 0.0
                if has_ov_w600k:
                    DW_u = np.stack([orig_w600k_anchors[x] for x in ov_w_u], axis=0)  # type: ignore[misc]
                    DW_v = np.stack([orig_w600k_anchors[x] for x in ov_w_v], axis=0)  # type: ignore[misc]
                    MW = DW_u @ DW_v.T
                    w600k_min_c = float(np.min(MW))
                    w600k_p10_c = float(np.quantile(MW, 0.10))
                    w600k_mean_c = float(np.mean(MW))
                    w600k_cent_c = float(np.dot(_l2_normalize(np.mean(DW_u, axis=0)), _l2_normalize(np.mean(DW_v, axis=0))))
                    if (w600k_min_c < 0.16 or (w600k_p10_c < 0.24 and w600k_mean_c < 0.38)) and orig_min < 0.68:
                        continue

                all_orig_arc = (
                    all(orig_aux_anchors.get(x) is not None for x in su_ids)
                    and all(orig_aux_anchors.get(x) is not None for x in sv_ids)
                )
                arc_min = 0.0
                arc_mean = 0.0
                if all_orig_arc:
                    MA = (
                        np.stack([orig_aux_anchors[x] for x in su_ids], axis=0)  # type: ignore[misc]
                        @ np.stack([orig_aux_anchors[x] for x in sv_ids], axis=0).T  # type: ignore[misc]
                    )
                    arc_min = float(np.min(MA))
                    arc_mean = float(np.mean(MA))
                    if arc_min < 0.26 and orig_min < 0.62:
                        continue

                sface_cohesive = (
                    orig_cent_sim >= max(CHAIN_CLUSTER_ANCHOR_MIN, chain_mean - 0.02)
                    and orig_min >= CHAIN_ORIG_ANCHOR_HARD_MIN
                    and orig_p10 >= min(CHAIN_ORIG_ANCHOR_P10, chain_floor)
                    and orig_mean >= min(CHAIN_ORIG_ANCHOR_MEAN, chain_mean)
                )
                arc_cohesive = (
                    all_orig_arc
                    and arc_min >= 0.36
                    and arc_mean >= 0.46
                    and orig_min >= 0.32
                    and orig_cent_sim >= 0.42
                )
                ensemble_512d_cohesive = (
                    (all_orig_ada and ada_min_c >= 0.30 and ada_mean_c >= 0.42 and ada_cent_c >= 0.44)
                    or (all_orig_w600k and w600k_min_c >= 0.32 and w600k_mean_c >= 0.44 and w600k_cent_c >= 0.46)
                )
                eff_orig_cent = orig_cent_sim
                eff_orig_min = orig_min
                eff_orig_mean = orig_mean
                if all_orig_w600k:
                    eff_orig_cent = max(eff_orig_cent, w600k_cent_c + 0.04)
                    eff_orig_min = max(eff_orig_min, w600k_min_c + 0.04)
                    eff_orig_mean = max(eff_orig_mean, w600k_mean_c + 0.04)
                if all_orig_ada:
                    eff_orig_cent = max(eff_orig_cent, ada_cent_c + 0.05)
                    eff_orig_min = max(eff_orig_min, ada_min_c + 0.05)
                    eff_orig_mean = max(eff_orig_mean, ada_mean_c + 0.05)
                filename_cohesive = (
                    via_filename
                    and eff_orig_cent >= 0.40
                    and eff_orig_min >= 0.30
                    and eff_orig_mean >= 0.38
                )
                if not (sface_cohesive or arc_cohesive or ensemble_512d_cohesive or filename_cohesive):
                    continue

            if len(m_u) + len(m_v) >= 3:
                cross_max_sims: list[float] = []
                cross_anchor_sims: list[float] = []
                cross_aux_max: list[float] = []
                cross_w600k_max: list[float] = []
                cross_ada_max: list[float] = []
                all_arcface = True
                all_w600k = True
                all_ada = True
                # Cap Step 2b cross-pair check to at most 24 evenly sampled pairs for giant clusters
                # Sample the Cartesian product by index without materializing it.
                total_cross = len(m_u) * len(m_v)
                for k in range(min(total_cross, 24)):
                    pos = k if total_cross <= 24 else k * total_cross // 24
                    a_idx, b_idx = m_u[pos // len(m_v)], m_v[pos % len(m_v)]
                    key = _canon_pair(a_idx, b_idx)
                    ev_ab = pair_scores.get(key) or extra_pair_scores.get(key)
                    if ev_ab is None:
                        ev_ab = _pairwise_view_evidence(active[a_idx], active[b_idx])
                        extra_pair_scores[key] = ev_ab
                    cross_max_sims.append(ev_ab["max_sim"])
                    cross_anchor_sims.append(ev_ab["anchor_sim"])
                    if ev_ab.get("aux_mode") == "arcface-r100":
                        cross_aux_max.append(float(ev_ab.get("aux_max_sim", 0.0)))
                    else:
                        all_arcface = False
                    if ev_ab.get("w600k_max_sim") is not None:
                        cross_w600k_max.append(float(ev_ab["w600k_max_sim"]))
                    else:
                        all_w600k = False
                    if ev_ab.get("adaface_max_sim") is not None:
                        cross_ada_max.append(float(ev_ab["adaface_max_sim"]))
                    else:
                        all_ada = False
                min_cross = min(cross_max_sims)
                mean_cross = sum(cross_max_sims) / float(len(cross_max_sims))
                min_anchor_cross = min(cross_anchor_sims)
                if min_cross < chain_floor or mean_cross < chain_mean or min_anchor_cross < (chain_floor - 0.04):
                    arc_ok = (all_arcface and cross_aux_max and min(cross_aux_max) >= 0.46 and min_cross >= 0.38)
                    ens_ok = (
                        (
                            min_cross >= 0.15
                            and (
                                (all_ada and cross_ada_max and min(cross_ada_max) >= 0.40)
                                or (all_w600k and cross_w600k_max and min(cross_w600k_max) >= 0.42)
                            )
                        )
                        or (all_w600k and cross_w600k_max and min(cross_w600k_max) >= 0.52)
                        or (all_ada and cross_ada_max and min(cross_ada_max) >= 0.50)
                    )
                    eff_min_cross = min_cross
                    eff_mean_cross = mean_cross
                    eff_min_anc_cross = min_anchor_cross
                    if all_w600k and cross_w600k_max:
                        eff_min_cross = max(eff_min_cross, min(cross_w600k_max) + 0.04)
                        eff_mean_cross = max(eff_mean_cross, (sum(cross_w600k_max) / float(len(cross_w600k_max))) + 0.04)
                        eff_min_anc_cross = max(eff_min_anc_cross, min(cross_w600k_max) + 0.02)
                    if all_ada and cross_ada_max:
                        eff_min_cross = max(eff_min_cross, min(cross_ada_max) + 0.05)
                        eff_mean_cross = max(eff_mean_cross, (sum(cross_ada_max) / float(len(cross_ada_max))) + 0.05)
                        eff_min_anc_cross = max(eff_min_anc_cross, min(cross_ada_max) + 0.03)
                    fn_ok = (via_filename and eff_min_cross >= 0.38 and eff_mean_cross >= 0.42 and eff_min_anc_cross >= 0.34)
                    if not (arc_ok or ens_ok or fn_ok):
                        continue
                else:
                    if all_ada and cross_ada_max and min(cross_ada_max) < 0.32 and min_cross < 0.68:
                        continue
                    if all_w600k and cross_w600k_max and min(cross_w600k_max) < 0.34 and min_cross < 0.68:
                        continue
                    if all_arcface and cross_aux_max and min(cross_aux_max) < 0.28 and min_cross < 0.64:
                        continue

            # Choose canonical winner: prefer named group, then lower stable ID
            rep_u, rep_v = active[cu], active[cv]
            if rep_v.is_named and not rep_u.is_named:
                cu, cv = cv, cu
                m_u, m_v = m_v, m_u
            elif rep_u.is_named == rep_v.is_named and rep_v.group_id < rep_u.group_id:
                cu, cv = cv, cu
                m_u, m_v = m_v, m_u

            for idx in m_v:
                cluster_of[idx] = cu
            m_u.extend(m_v)
            del cluster_members[cv]
            sc_f = round(float(score), 4)
            pass_merges.append((active[cu].group_id, active[cv].group_id, sc_f))
            pass_merge_score[active[cv].group_id] = sc_f
            meta = edge_rules.get(_canon_pair(u, v), {})
            merge_provenance.append({
                "winner_id": int(active[cu].group_id),
                "absorbed_id": int(active[cv].group_id),
                "rule": str(meta.get("rule") or ("folder_assisted" if via_folder else ("filename_assisted" if via_filename else "visual"))),
                "score": float(meta.get("score", sc_f)),
                "max_sim": float(meta.get("max_sim", sc_f)),
                "anchor_sim": float(meta.get("anchor_sim", 0.0)),
                "consensus_sim": float(meta.get("consensus_sim", sc_f)),
            })
            if via_filename:
                filename_assisted_ids.append(active[cv].group_id)
            if via_folder:
                folder_assisted_ids.append(active[cv].group_id)

        if pass_num == 1:
            for score, u, v, _vf, _vfold in supported_edges:
                if cluster_of[u] != cluster_of[v]:
                    _note_borderline(u, v, float(score), "held_back_conservatively")

        if not pass_merges:
            break

        # Rebuild active group profiles after this pass (deduplicating diverse views)
        next_active: list[GroupProfile] = []
        for rep_idx, mem_indices in sorted(cluster_members.items()):
            # Pick winner inside cluster: named first, then lowest stable group_id
            mem_groups = [active[i] for i in mem_indices]
            mem_groups.sort(key=lambda g: (0 if g.is_named else 1, g.group_id))
            winner = mem_groups[0]

            if len(mem_groups) == 1:
                next_active.append(winner)
                continue

            all_e = np.concatenate([g.embeddings for g in mem_groups], axis=0)
            all_q = np.concatenate([g.qualities for g in mem_groups], axis=0)
            all_s: list[str] = []
            all_crops: list[str] = []
            aux_models = {g.aux_model_id for g in mem_groups if g.aux_model_id and g.aux_embeddings is not None}
            shared_aux_model: Optional[str] = (
                next(iter(aux_models))
                if len(aux_models) == 1 and all(g.aux_model_id == next(iter(aux_models)) and g.aux_embeddings is not None and len(g.aux_embeddings) == len(g.embeddings) for g in mem_groups)
                else None
            )
            all_aux = (
                np.concatenate([g.aux_embeddings for g in mem_groups if g.aux_embeddings is not None], axis=0)
                if shared_aux_model
                else None
            )
            w_parts = [g.w600k_embeddings for g in mem_groups if g.w600k_embeddings is not None and len(g.w600k_embeddings) > 0]
            wq_parts = [
                (g.w600k_qualities if (g.w600k_qualities is not None and len(g.w600k_qualities) == len(g.w600k_embeddings))
                 else (g.qualities if len(g.qualities) == len(g.w600k_embeddings) else np.ones((len(g.w600k_embeddings),), dtype=np.float32)))
                for g in mem_groups if g.w600k_embeddings is not None and len(g.w600k_embeddings) > 0
            ]
            all_w600k = np.concatenate(w_parts, axis=0) if w_parts else None
            all_wq = np.concatenate(wq_parts, axis=0).astype(np.float32) if wq_parts else None

            a_parts = [g.adaface_embeddings for g in mem_groups if g.adaface_embeddings is not None and len(g.adaface_embeddings) > 0]
            aq_parts = [
                (g.adaface_qualities if (g.adaface_qualities is not None and len(g.adaface_qualities) == len(g.adaface_embeddings))
                 else (g.qualities if len(g.qualities) == len(g.adaface_embeddings) else np.ones((len(g.adaface_embeddings),), dtype=np.float32)))
                for g in mem_groups if g.adaface_embeddings is not None and len(g.adaface_embeddings) > 0
            ]
            all_ada = np.concatenate(a_parts, axis=0) if a_parts else None
            all_aq = np.concatenate(aq_parts, axis=0).astype(np.float32) if aq_parts else None

            # Explicit alignment checks: NEVER treat partial 512-D embeddings as aligned just because total counts match
            w_aligned = (
                all_w600k is not None
                and all(
                    g.w600k_embeddings is not None and len(g.w600k_embeddings) == len(g.embeddings)
                    for g in mem_groups
                )
            )
            a_aligned = (
                all_ada is not None
                and all(
                    g.adaface_embeddings is not None and len(g.adaface_embeddings) == len(g.embeddings)
                    for g in mem_groups
                )
            )
            has_all_crops = all(len(g.crop_refs) == len(g.embeddings) for g in mem_groups)
            w_eu = excl_union.get(winner.group_id)
            if w_eu is None:
                w_eu = set()
                excl_union[winner.group_id] = w_eu
            w_set = member_orig_sets[winner.group_id]
            for g in mem_groups:
                all_s.extend(g.sources if g.sources else ["frame"] * len(g.embeddings))
                if has_all_crops:
                    all_crops.extend(g.crop_refs)
                if g.group_id != winner.group_id:
                    popped_ids = member_orig_ids.pop(g.group_id, [g.group_id])
                    member_orig_ids[winner.group_id].extend(popped_ids)
                    popped_set = member_orig_sets.pop(g.group_id, set(popped_ids))
                    w_set.update(popped_set)
                    popped_eu = excl_union.pop(g.group_id, None)
                    if popped_eu:
                        w_eu.update(popped_eu)
                    all_merges.append((winner.group_id, g.group_id, pass_merge_score.get(g.group_id, 0.5)))

            # Trim outlier views far from the merged group's quality-weighted anchor so
            # stray misdetections cannot stay as bridge exemplars in later passes.
            if len(all_e) >= 3:
                qw = all_q / (float(np.sum(all_q)) + 1e-8)
                cent0 = _l2_normalize(np.sum(all_e * qw[:, None], axis=0))
                keep_mask = (all_e @ cent0) >= OUTLIER_VIEW_ANCHOR_MIN
                if np.any(keep_mask) and not np.all(keep_mask):
                    all_e = all_e[keep_mask]
                    all_q = all_q[keep_mask]
                    all_s = [s for s, k in zip(all_s, keep_mask) if k]
                    if all_aux is not None:
                        all_aux = all_aux[keep_mask]
                    if w_aligned and all_w600k is not None:
                        all_w600k = all_w600k[keep_mask]
                        all_wq = all_wq[keep_mask] if all_wq is not None else None
                    if a_aligned and all_ada is not None:
                        all_ada = all_ada[keep_mask]
                        all_aq = all_aq[keep_mask] if all_aq is not None else None
                    if has_all_crops:
                        all_crops = [c for c, k in zip(all_crops, keep_mask) if k]

            dedup_e, dedup_q, dedup_s, dedup_aux, dedup_w, dedup_a, dedup_crops = deduplicate_distinct_views_ensemble(
                all_e,
                all_q,
                all_s,
                aux_embs=all_aux,
                w600k_embs=all_w600k if w_aligned else None,
                adaface_embs=all_ada if a_aligned else None,
                crop_refs=all_crops if has_all_crops else None,
            )
            dedup_wq: Optional[np.ndarray] = None
            if w_aligned and dedup_w is not None:
                dedup_wq = dedup_q
            elif (not w_aligned) and all_w600k is not None and all_wq is not None and len(all_w600k) > 0:
                dedup_w, dedup_wq, _ = deduplicate_distinct_views(all_w600k, all_wq, ["frame"] * len(all_w600k))

            dedup_aq: Optional[np.ndarray] = None
            if a_aligned and dedup_a is not None:
                dedup_aq = dedup_q
            elif (not a_aligned) and all_ada is not None and all_aq is not None and len(all_ada) > 0:
                dedup_a, dedup_aq, _ = deduplicate_distinct_views(all_ada, all_aq, ["frame"] * len(all_ada))

            fprobs = [g.female_prob for g in mem_groups if g.female_prob is not None]
            merged_fprob = round(float(np.mean(fprobs)), 4) if fprobs else winner.female_prob
            merged_entries: list[tuple[str, str]] = []
            seen_entries: set[tuple[str, str]] = set()
            for g in mem_groups:
                for ent in g.video_entries:
                    if ent not in seen_entries:
                        seen_entries.add(ent)
                        merged_entries.append(ent)
                    if len(merged_entries) >= 64:
                        break
                if len(merged_entries) >= 64:
                    break
            next_active.append(
                GroupProfile(
                    group_id=winner.group_id,
                    embeddings=dedup_e,
                    qualities=dedup_q,
                    sources=dedup_s,
                    is_named=winner.is_named,
                    canonical_name=winner.canonical_name,
                    best_crop_ref=winner.best_crop_ref,
                    aux_embeddings=dedup_aux,
                    aux_model_id=shared_aux_model if dedup_aux is not None else None,
                    video_entries=tuple(merged_entries),
                    aliases=winner.aliases,
                    w600k_embeddings=dedup_w,
                    adaface_embeddings=dedup_a,
                    female_prob=merged_fprob,
                    crop_refs=dedup_crops,
                    w600k_qualities=dedup_wq,
                    adaface_qualities=dedup_aq,
                )
            )
        active = next_active

    final_clusters = {g.group_id: sorted(set(member_orig_ids[g.group_id])) for g in active}
    return {
        "merges": all_merges,
        "final_clusters": final_clusters,
        "passes": passes_run,
        "groups_examined": len(groups),
        "groups_merged": len(all_merges),
        "filename_assisted_merges": len(filename_assisted_ids),
        "folder_assisted_merges": len(folder_assisted_ids),
        "filename_assisted_ids": filename_assisted_ids,
        "folder_assisted_ids": folder_assisted_ids,
        "asnorm_rescued": asnorm_rescued,
        "asnorm_suppressed": asnorm_suppressed,
        "vision_calls": total_vision_calls,
        # Apply the review budget only after remapping, vetoes and previous decisions.
        "borderline_pairs": list(borderline_pairs.values()),
        "vision_vetoes": vision_vetoes,
        "merge_provenance": merge_provenance,
    }


# ---- Full Database-Backed 0.15.3 Face Scanner & Grouping Service ----

def _batch_filter_unreferenced_crops(conn: Any, rels: set[str]) -> list[str]:
    """Return crop asset rels that are no longer referenced anywhere in the DB (batched IN queries)."""
    if not rels:
        return []
    rel_list = sorted(rels)
    referenced: set[str] = set()
    chunk_size = 400
    for start in range(0, len(rel_list), chunk_size):
        chunk = rel_list[start:start + chunk_size]
        ph = ",".join("?" for _ in chunk)
        for r in conn.execute(
            f"SELECT DISTINCT crop_asset_rel FROM face_observations WHERE crop_asset_rel IN ({ph})",
            chunk,
        ).fetchall():
            if r[0]:
                referenced.add(str(r[0]))
        for r in conn.execute(
            f"SELECT cover_asset_rel, reference_asset_rel FROM actresses WHERE cover_asset_rel IN ({ph}) OR reference_asset_rel IN ({ph})",
            chunk + chunk,
        ).fetchall():
            if r[0] in chunk:
                referenced.add(str(r[0]))
            if r[1] in chunk:
                referenced.add(str(r[1]))
        # Non-face_crops paths (e.g. thumbnails) must also be checked against video/candidate tables
        non_crop = [x for x in chunk if not x.replace("\\", "/").startswith("media/face_crops/") and not x.replace("\\", "/").startswith("face_crops/")]
        if non_crop:
            nph = ",".join("?" for _ in non_crop)
            for r in conn.execute(
                f"SELECT DISTINCT thumbnail_rel FROM videos WHERE thumbnail_rel IN ({nph})",
                non_crop,
            ).fetchall():
                if r[0]:
                    referenced.add(str(r[0]))
            for r in conn.execute(
                f"SELECT DISTINCT asset_rel FROM thumbnail_candidates WHERE asset_rel IN ({nph})",
                non_crop,
            ).fetchall():
                if r[0]:
                    referenced.add(str(r[0]))
    return [rel for rel in rel_list if rel not in referenced]


def _load_bgr_from_profile_or_abs(
    config_store: ConfigStore,
    profile: str,
    preview_key: Optional[bytes],
    path_str: str,
    aad_hint: str = "",
) -> Optional[np.ndarray]:
    try:
        p = Path(path_str)
        full = resolve_encrypted_asset_path(p if p.is_absolute() else (config_store.profile_dir(profile) / p))
        if not full.is_file():
            return None
        if is_encrypted_asset_name(full.name):
            raw = read_profile_asset(full, profile="superuser", preview_key=preview_key, aad_label=aad_hint)
        else:
            raw = full.read_bytes()
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - inter
    return float(inter / (union + 1e-8))


_METRIC_512_MODELS = ("adaface-ir101", "arcface-w600k", "arcface-r100")


def _is_metric_512_model(mid: Optional[str]) -> bool:
    return bool(mid in _METRIC_512_MODELS)


def _metric_512_veto_floor(mid: Optional[str]) -> float:
    if mid == "adaface-ir101":
        return 0.32
    if mid == "arcface-w600k":
        return 0.34
    return 0.36


def _fuse_metric_512_sim(sf_sim: float, aux_sim: float, mid: str) -> float:
    if mid == "adaface-ir101":
        if aux_sim < 0.32 and sf_sim < 0.72:
            return min(sf_sim, 0.20)
        return min(1.0, 0.65 * (aux_sim + 0.05) + 0.35 * sf_sim)
    if mid == "arcface-w600k":
        if aux_sim < 0.34 and sf_sim < 0.72:
            return min(sf_sim, 0.20)
        return min(1.0, 0.62 * (aux_sim + 0.04) + 0.38 * sf_sim)
    if aux_sim < 0.28 and sf_sim < 0.68:
        return min(sf_sim, 0.22)
    return 0.50 * sf_sim + 0.50 * aux_sim


def _obs_dual_sim(o1: dict[str, Any], o2: dict[str, Any]) -> float:
    """Pairwise observation similarity fusing SFace + AdaFace IR-101 + ArcFace W600K + legacy ArcFace/CLIP."""
    s = float(np.dot(o1["embedding"], o2["embedding"]))
    w1, w2 = o1.get("w600k"), o2.get("w600k")
    a1_ada, a2_ada = o1.get("adaface"), o2.get("adaface")
    if a1_ada is not None and a2_ada is not None and w1 is not None and w2 is not None:
        sa = float(np.dot(a1_ada, a2_ada))
        sw = float(np.dot(w1, w2))
        if (sa < 0.32 and s < 0.72) or (sw < 0.34 and s < 0.72):
            return min(s, 0.20)
        return min(1.0, 0.45 * (sa + 0.05) + 0.35 * (sw + 0.04) + 0.20 * s)
    if a1_ada is not None and a2_ada is not None:
        return _fuse_metric_512_sim(s, float(np.dot(a1_ada, a2_ada)), "adaface-ir101")
    if w1 is not None and w2 is not None:
        return _fuse_metric_512_sim(s, float(np.dot(w1, w2)), "arcface-w600k")

    m1, m2 = o1.get("aux_model_id"), o2.get("aux_model_id")
    a1, a2 = o1.get("aux_embedding"), o2.get("aux_embedding")
    if m1 and m1 == m2 and a1 is not None and a2 is not None:
        a = float(np.dot(a1, a2))
        if _is_metric_512_model(m1):
            return _fuse_metric_512_sim(s, a, str(m1))
        elif m1 == "clip-vit-b32":
            # CLIP never boosts face merges; use strictly to penalize clear visual mismatches.
            if a < 0.72 and s < 0.64:
                return s - 0.08
    return s


def _roles_contradict(fp_a: Optional[float], fp_b: Optional[float]) -> bool:
    if fp_a is None or fp_b is None:
        return False
    return (fp_a >= 0.72 and fp_b <= 0.28) or (fp_a <= 0.28 and fp_b >= 0.72)


def _mean_role_prob(members: list[dict[str, Any]]) -> Optional[float]:
    vals = [float(m["female_prob"]) for m in members if m.get("female_prob") is not None]
    return float(np.mean(vals)) if vals else None


def _unpack_centroid_pack(
    centroid_pack: tuple[Any, ...],
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    """Accept both legacy 3-tuple (s, aux, mid) and 5-tuple (s, w600k, adaface, aux, mid) centroids."""
    if len(centroid_pack) == 5:
        return centroid_pack  # type: ignore[return-value]
    cs, caux, cmid = centroid_pack
    cw = caux if cmid == "arcface-w600k" else None
    ca = caux if cmid == "adaface-ir101" else None
    return cs, cw, ca, caux, cmid


def _centroid_dual_sim(
    obs: dict[str, Any],
    centroid_pack: tuple[Any, ...],
) -> float:
    """Compute fused SFace + W600K + AdaFace (+ legacy aux) similarity between one obs and a centroid."""
    cs, cw, ca, caux, cmid = _unpack_centroid_pack(centroid_pack)
    s = float(np.dot(obs["embedding"], cs))
    ow, oa = obs.get("w600k"), obs.get("adaface")
    if oa is not None and ca is not None and ow is not None and cw is not None:
        sa = float(np.dot(oa, ca))
        sw = float(np.dot(ow, cw))
        if (sa < 0.32 and s < 0.72) or (sw < 0.34 and s < 0.72):
            return min(s, 0.20)
        return min(1.0, 0.45 * (sa + 0.05) + 0.35 * (sw + 0.04) + 0.20 * s)
    if oa is not None and ca is not None:
        return _fuse_metric_512_sim(s, float(np.dot(oa, ca)), "adaface-ir101")
    if ow is not None and cw is not None:
        return _fuse_metric_512_sim(s, float(np.dot(ow, cw)), "arcface-w600k")
    omid, oaux = obs.get("aux_model_id"), obs.get("aux_embedding")
    if omid and omid == cmid and oaux is not None and caux is not None:
        a = float(np.dot(oaux, caux))
        if _is_metric_512_model(omid):
            return _fuse_metric_512_sim(s, a, str(omid))
        if omid == "clip-vit-b32":
            return s - 0.06 if (a < 0.72 and s < 0.64) else s
    return s


def _centroid_pair_sim(
    ci_raw: tuple[Any, ...],
    cj_raw: tuple[Any, ...],
) -> tuple[float, bool]:
    """Compute fused similarity between two centroids and whether 512-D arcface agreement is strong."""
    ci = _unpack_centroid_pack(ci_raw)
    cj = _unpack_centroid_pack(cj_raw)
    s = float(np.dot(ci[0], cj[0]))
    if ci[2] is not None and cj[2] is not None and ci[1] is not None and cj[1] is not None:
        sa = float(np.dot(ci[2], cj[2]))
        sw = float(np.dot(ci[1], cj[1]))
        if (sa < 0.32 and s < 0.72) or (sw < 0.34 and s < 0.72):
            return min(s, 0.20), False
        fused = min(1.0, 0.45 * (sa + 0.05) + 0.35 * (sw + 0.04) + 0.20 * s)
        return fused, (fused >= 0.46)
    if ci[2] is not None and cj[2] is not None:
        fused = _fuse_metric_512_sim(s, float(np.dot(ci[2], cj[2])), "adaface-ir101")
        return fused, (fused >= 0.46)
    if ci[1] is not None and cj[1] is not None:
        fused = _fuse_metric_512_sim(s, float(np.dot(ci[1], cj[1])), "arcface-w600k")
        return fused, (fused >= 0.46)
    if ci[4] and ci[4] == cj[4] and ci[3] is not None and cj[3] is not None:
        ca = float(np.dot(ci[3], cj[3]))
        if _is_metric_512_model(ci[4]):
            fused = _fuse_metric_512_sim(s, ca, str(ci[4]))
            return fused, (fused >= 0.46)
        if ci[4] == "clip-vit-b32" and ca < 0.72 and s < 0.64:
            return s - 0.08, False
    return s, False


def _pool_dual_sim(
    obs: dict[str, Any],
    members: list[dict[str, Any]],
    centroid_pack: tuple[Any, ...],
) -> float:
    """Score one observation against a track's unified dual-model pool and full 512-D centroid."""
    if _roles_contradict(obs.get("female_prob"), _mean_role_prob(members)):
        return -1.0
    member_best = max(_obs_dual_sim(obs, m) for m in members)
    cent_score = _centroid_dual_sim(obs, centroid_pack)
    # Require centroid coherence (>= 0.42) so single-link chaining inside one video cannot merge two actresses!
    if cent_score < 0.42:
        return min(member_best, cent_score)
    return max(member_best, cent_score)


def _obs_centroid_weight(obs: dict[str, Any]) -> float:
    occ = obs.get("occlusion_score")
    occ_w = max(0.25, min(1.0, float(occ) / 0.85)) if occ is not None else 1.0
    det = max(0.25, min(1.0, float(obs.get("det_score") or 0.7)))
    yaw = abs(float(obs.get("pose_yaw") or 0.0))
    pose_w = max(0.45, 1.0 - min(0.55, yaw * 0.6))
    return det * occ_w * pose_w


def _weighted_mean_l2(vecs: list[np.ndarray], weights: list[float]) -> np.ndarray:
    mat = np.stack(vecs, axis=0).astype(np.float32)
    w = np.asarray(weights, dtype=np.float32).reshape(-1, 1)
    ws = float(np.sum(w))
    if ws <= 1e-8:
        return _l2_normalize(np.mean(mat, axis=0))
    return _l2_normalize(np.sum(mat * w, axis=0) / ws)


def _recompute_centroid(
    members: list[dict[str, Any]],
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    all_w = [_obs_centroid_weight(m) for m in members]
    s_cent = _weighted_mean_l2([m["embedding"] for m in members], all_w)
    w_pairs = [(m["w600k"], w) for m, w in zip(members, all_w) if m.get("w600k") is not None]
    w_cent = _weighted_mean_l2([p[0] for p in w_pairs], [p[1] for p in w_pairs]) if w_pairs else None
    a_pairs = [(m["adaface"], w) for m, w in zip(members, all_w) if m.get("adaface") is not None]
    a_cent = _weighted_mean_l2([p[0] for p in a_pairs], [p[1] for p in a_pairs]) if a_pairs else None
    mids = {m.get("aux_model_id") for m in members if m.get("aux_model_id") and m.get("aux_embedding") is not None}
    if len(mids) == 1:
        mid = next(iter(mids))
        aux_pairs = [(m["aux_embedding"], w) for m, w in zip(members, all_w) if m.get("aux_model_id") == mid and m.get("aux_embedding") is not None]
        if aux_pairs:
            aux_cent = _weighted_mean_l2([p[0] for p in aux_pairs], [p[1] for p in aux_pairs])
            return s_cent, w_cent, a_cent, aux_cent, str(mid)
    return s_cent, w_cent, a_cent, None, None



def _assign_within_video_groups(
    observations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Cluster core face observations + anchor screenshot sheet tiles into ONE unified per-video representation!

    1. Orders core observations (thumbnail/frames/stills) by quality so frontal faces seed clean local tracks.
    2. Consolidates fragmented non-co-appearing core tracks using dual-model similarity (`SFace + ArcFace/CLIP`).
    3. Anchors full-resolution screenshot sheet tiles against consolidated core tracks with strict lead margin.
    4. Pass 2 unified bridge consolidation: re-evaluates remaining core tracks + sheet tiles once core tracks
       are enriched by anchored sheet views so total (video scan + screenshot sheet) data forms cohesive performer profiles,
       while unrelated sheet co-stars stay separated with `eligible_cross_video = False`.
    """
    core_obs = sorted(
        [o for o in observations if o["source_kind"] != "sheet_tile"],
        key=lambda o: (
            (1.25 if o["source_kind"] == "thumbnail" else 1.0)
            * float(o.get("det_score", 0.5))
            * math.log1p(max(0.0, float(o.get("sharpness", 0.0))) + 1.0)
        ),
        reverse=True,
    )
    sheet_obs = sorted(
        [o for o in observations if o["source_kind"] == "sheet_tile"],
        key=lambda o: (
            float(o.get("det_score", 0.5))
            * math.log1p(max(0.0, float(o.get("sharpness", 0.0))) + 1.0)
        ),
        reverse=True,
    )

    local_groups: list[list[dict[str, Any]]] = []
    core_centroids: list[tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[str]]] = []
    same_frame_pairs: set[tuple[int, int]] = set()

    def _same_frame_conflict(fk: str, members: list[dict[str, Any]]) -> bool:
        if not _is_distinct_frame(fk):
            return False
        return any(m["frame_key"] == fk for m in members)

    def _different_owners(a: dict[str, Any], b: dict[str, Any]) -> bool:
        # On a sheet-only rescan, core observations already have owners.
        # A local group maps to exactly one owner when sheet rows are saved.
        return (a.get("_existing_aid") is not None and b.get("_existing_aid") is not None
                and a["_existing_aid"] != b["_existing_aid"])

    def _frames_conflict(group_a: list[dict[str, Any]], group_b: list[dict[str, Any]]) -> bool:
        if _different_owners(group_a[0], group_b[0]):
            return True
        frames_a = {m["frame_key"] for m in group_a if _is_distinct_frame(m.get("frame_key"))}
        if not frames_a:
            return False
        return any(m.get("frame_key") in frames_a for m in group_b)

    def _consolidate_track_list(
        groups_list: list[list[dict[str, Any]]],
        cents_list: list[tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[str]]],
        limit_count: Optional[int] = None,
        min_score: float = WITHIN_VIDEO_CONSOLIDATE_MIN,
        min_cent: float = WITHIN_VIDEO_CONSOLIDATE_CENT,
    ) -> None:
        while True:
            upper = len(groups_list) if limit_count is None else min(limit_count, len(groups_list))
            if upper < 2:
                break
            best_pair: Optional[tuple[float, int, int]] = None
            role_means = [_mean_role_prob(groups_list[k]) for k in range(upper)]
            for i in range(upper):
                for j in range(i + 1, upper):
                    if _frames_conflict(groups_list[i], groups_list[j]):
                        continue  # Never merge tracks that appeared in the same frame!
                    if _roles_contradict(role_means[i], role_means[j]):
                        continue
                    score = max(
                        _obs_dual_sim(mi, mj)
                        for mi in groups_list[i]
                        for mj in groups_list[j]
                    )
                    cent_s, arc_cent_ok = _centroid_pair_sim(cents_list[i], cents_list[j])
                    if not (arc_cent_ok or cent_s >= min_cent):
                        continue
                    combined = max(score, cent_s)
                    if combined >= min_score and (best_pair is None or combined > best_pair[0]):
                        best_pair = (combined, i, j)
            if best_pair is None:
                break
            _, wi, ab = best_pair
            groups_list[wi].extend(groups_list[ab])
            groups_list.pop(ab)
            cents_list[wi] = _recompute_centroid(groups_list[wi])
            cents_list.pop(ab)
            if limit_count is not None:
                limit_count -= 1

    # Track frame co-appearances inside core observations;
    # Pre-link observations sharing the same temporal micro-burst `tracklet_id` (across disjoint frames!)
    tracklet_to_group: dict[str, int] = {}
    for obs in core_obs:
        tid = obs.get("tracklet_id")
        if tid and tid in tracklet_to_group:
            tgi = tracklet_to_group[tid]
            if (not _different_owners(obs, local_groups[tgi][0])
                    and not _same_frame_conflict(obs["frame_key"], local_groups[tgi])
                    and not _roles_contradict(obs.get("female_prob"), _mean_role_prob(local_groups[tgi]))
                    and _centroid_dual_sim(obs, core_centroids[tgi]) >= TRACKLET_ATTACH_MIN_COS):
                obs["local_group"] = tgi
                local_groups[tgi].append(obs)
                core_centroids[tgi] = _recompute_centroid(local_groups[tgi])
                continue
        best_g = -1
        best_sim = -1.0
        for gi, members in enumerate(local_groups):
            # Never assign two faces from the exact same frame to the same local group!
            if _different_owners(obs, members[0]) or _same_frame_conflict(obs["frame_key"], members):
                continue
            s = _pool_dual_sim(obs, members, core_centroids[gi])
            if s > best_sim:
                best_sim = s
                best_g = gi
        if best_g >= 0 and best_sim >= WITHIN_VIDEO_MATCH_COS:
            obs["local_group"] = best_g
            local_groups[best_g].append(obs)
            core_centroids[best_g] = _recompute_centroid(local_groups[best_g])
            if tid:
                tracklet_to_group.setdefault(tid, best_g)
        else:
            new_gi = len(local_groups)
            obs["local_group"] = new_gi
            local_groups.append([obs])
            core_centroids.append(_recompute_centroid([obs]))
            if tid:
                tracklet_to_group.setdefault(tid, new_gi)

    # Iterative within-video core track consolidation (merges fragmented poses of one performer)
    _consolidate_track_list(local_groups, core_centroids, min_score=WITHIN_VIDEO_CONSOLIDATE_MIN, min_cent=WITHIN_VIDEO_CONSOLIDATE_CENT)

    # Re-index consolidated core groups contiguously
    for gi, members in enumerate(local_groups):
        for m in members:
            m["local_group"] = gi

    local_centroids = list(core_centroids)
    num_core = len(local_groups)
    unanchored_sheet_indices: list[int] = []
    deferred_sheet: list[dict[str, Any]] = []

    # Anchor sheet tile observations within their own video BEFORE allowing cross-video promotion!
    for sobs in sheet_obs:
        if num_core == 0:
            # Video has ONLY sheet evidence (e.g. offline video with cached sheet):
            # cluster sheet faces conservatively among themselves
            best_g = -1
            best_sim = -1.0
            for gi, members in enumerate(local_groups):
                if (_same_frame_conflict(sobs["frame_key"], members)
                        or _roles_contradict(sobs.get("female_prob"), _mean_role_prob(members))):
                    continue
                s = max(_obs_dual_sim(sobs, m) for m in members)
                if s > best_sim:
                    best_sim = s
                    best_g = gi
            if best_g >= 0 and best_sim >= 0.50:
                sobs["local_group"] = best_g
                sobs["within_video_margin"] = 0.25
                sobs["eligible_cross_video"] = True
                local_groups[best_g].append(sobs)
                local_centroids[best_g] = _recompute_centroid(local_groups[best_g])
            else:
                new_gi = len(local_groups)
                sobs["local_group"] = new_gi
                sobs["within_video_margin"] = 0.20
                sobs["eligible_cross_video"] = True
                local_groups.append([sobs])
                local_centroids.append(_recompute_centroid([sobs]))
            continue

        # Score against consolidated core in-video tracks (never let unanchored tracks block anchoring)
        scores: list[tuple[float, float, int]] = []
        for gi in range(num_core):
            members = local_groups[gi]
            if _same_frame_conflict(sobs["frame_key"], members):
                continue
            if _roles_contradict(sobs.get("female_prob"), _mean_role_prob(members)):
                continue
            member_max = max(_obs_dual_sim(sobs, m) for m in members)
            cent_sim = _centroid_dual_sim(sobs, local_centroids[gi])
            scores.append((max(0.65 * member_max + 0.35 * cent_sim, cent_sim), cent_sim, gi))
        scores.sort(key=lambda x: x[0], reverse=True)

        if scores and scores[0][0] >= SHEET_ANCHOR_MIN_COS and scores[0][1] >= 0.43:
            best_score, _best_cent, best_gi = scores[0]
            second_score = scores[1][0] if len(scores) >= 2 else 0.0
            lead = best_score - second_score
            eligible = (lead >= SHEET_ANCHOR_LEAD_MARGIN) or (len(scores) == 1 and best_score >= 0.48)
            if eligible:
                sobs["local_group"] = best_gi
                sobs["within_video_margin"] = round(lead, 4)
                sobs["eligible_cross_video"] = True
                local_groups[best_gi].append(sobs)
                local_centroids[best_gi] = _recompute_centroid(local_groups[best_gi])
            else:
                sobs["local_group"] = best_gi
                sobs["within_video_margin"] = round(lead, 4)
                sobs["eligible_cross_video"] = False
                deferred_sheet.append(sobs)
        else:
            deferred_sheet.append(sobs)

    # Pass 2 Unified Video + Sheet Bridge Consolidation:
    # With anchored sheet tiles now fused into core tracks, bridge any remaining same-performer tracks
    # across non-overlapping frames, then resolve deferred sheet tiles against unified pools!
    if num_core >= 2:
        _consolidate_track_list(local_groups, local_centroids, limit_count=num_core, min_score=WITHIN_VIDEO_CONSOLIDATE_MIN, min_cent=WITHIN_VIDEO_CONSOLIDATE_CENT)
        num_core = len(local_groups)
        for gi, members in enumerate(local_groups):
            for m in members:
                m["local_group"] = gi

    for sobs in deferred_sheet:
        if num_core > 0:
            scores2: list[tuple[float, float, int]] = []
            for gi in range(num_core):
                members = local_groups[gi]
                if _same_frame_conflict(sobs["frame_key"], members):
                    continue
                if _roles_contradict(sobs.get("female_prob"), _mean_role_prob(members)):
                    continue
                member_max = max(_obs_dual_sim(sobs, m) for m in members)
                cent_sim = _centroid_dual_sim(sobs, local_centroids[gi])
                scores2.append((max(0.65 * member_max + 0.35 * cent_sim, cent_sim), cent_sim, gi))
            scores2.sort(key=lambda x: x[0], reverse=True)
            if scores2 and scores2[0][0] >= SHEET_ANCHOR_MIN_COS and scores2[0][1] >= 0.43:
                best_score, _best_cent2, best_gi = scores2[0]
                second_score = scores2[1][0] if len(scores2) >= 2 else 0.0
                lead = best_score - second_score
                if (lead >= SHEET_ANCHOR_LEAD_MARGIN) or (len(scores2) == 1 and best_score >= 0.48):
                    sobs["local_group"] = best_gi
                    sobs["within_video_margin"] = round(lead, 4)
                    sobs["eligible_cross_video"] = True
                    local_groups[best_gi].append(sobs)
                    local_centroids[best_gi] = _recompute_centroid(local_groups[best_gi])
                    continue

        # Unrelated person on screenshot sheet: cluster among unanchored sheet tracks, eligible_cross_video=False
        best_ug = -1
        best_usim = -1.0
        for gi in unanchored_sheet_indices:
            members = local_groups[gi]
            if _same_frame_conflict(sobs["frame_key"], members):
                continue
            if _roles_contradict(sobs.get("female_prob"), _mean_role_prob(members)):
                continue
            member_s = max(_obs_dual_sim(sobs, m) for m in members)
            cent_s = _centroid_dual_sim(sobs, local_centroids[gi])
            if cent_s < 0.42:
                continue
            s = max(member_s, cent_s)
            if s > best_usim:
                best_usim = s
                best_ug = gi
        if best_ug >= 0 and best_usim >= 0.48:
            sobs["local_group"] = best_ug
            sobs["within_video_margin"] = 0.0
            sobs["eligible_cross_video"] = False
            local_groups[best_ug].append(sobs)
            local_centroids[best_ug] = _recompute_centroid(local_groups[best_ug])
        else:
            new_gi = len(local_groups)
            sobs["local_group"] = new_gi
            sobs["within_video_margin"] = 0.0
            sobs["eligible_cross_video"] = False
            local_groups.append([sobs])
            local_centroids.append(_recompute_centroid([sobs]))
            unanchored_sheet_indices.append(new_gi)

    # Record same-frame exclusions across local groups that appear together in any frame/tile
    # (Skip unsuffixed legacy sliding windows which can span multiple distinct contact-sheet panels!)
    by_frame: dict[str, set[int]] = defaultdict(set)
    for obs in observations:
        fk = obs["frame_key"]
        if not _is_distinct_frame(fk):
            continue
        by_frame[fk].add(int(obs["local_group"]))
    for lg_set in by_frame.values():
        if len(lg_set) >= 2:
            lst = sorted(lg_set)
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    same_frame_pairs.add((lst[i], lst[j]))

    return observations, sorted(same_frame_pairs)


def _rebuild_all_prototypes(db: ProfileDatabase, config_store: Optional[ConfigStore] = None) -> None:
    from .prototypes import build_prototypes, persist_actress_prototypes
    use_adapter = bool(getattr(getattr(config_store, "config", None), "ai", None) and getattr(config_store.config.ai, "enable_grouping_adapter", True)) if config_store is not None else False
    adapter: dict[str, Any] = {"active": False}
    # Phase 1: Read observations, pinned anchors, and reference embeddings outside write tx.
    with db.read() as conn:
        if not _table_exists(conn, "actress_prototypes"):
            return
        if use_adapter:
            try:
                from .grouping_adapter import apply_adapter_for_vec, load_adapter
                adapter = load_adapter(conn)
            except Exception:
                adapter = {"active": False}
        aids = [int(r[0]) for r in conn.execute("SELECT id FROM actresses").fetchall()]
        obs_by_aid: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in conn.execute(
            """
            SELECT id, actress_id, embedding, emb_w600k, emb_adaface, crop_asset_rel,
                   det_score, sharpness, pose_yaw, pose_pitch, bbox_json,
                   occlusion_score, detector_kind, eligible_cross_video
            FROM face_observations
            WHERE actress_id IS NOT NULL
            """
        ).fetchall():
            obs_by_aid[int(r["actress_id"])].append(dict(r))
        pinned_by_aid: dict[int, set[int]] = defaultdict(set)
        if _table_exists(conn, "actress_anchor_faces"):
            for r in conn.execute("SELECT actress_id, observation_id FROM actress_anchor_faces WHERE observation_id IS NOT NULL"):
                pinned_by_aid[int(r[0])].add(int(r[1]))
        refs_by_aid: dict[int, dict[str, Any]] = {}
        for r in conn.execute(
            """
            SELECT id, reference_embedding, ref_emb_w600k, ref_emb_adaface, reference_asset_rel
            FROM actresses
            WHERE reference_embedding IS NOT NULL OR ref_emb_w600k IS NOT NULL OR ref_emb_adaface IS NOT NULL
            """
        ).fetchall():
            refs_by_aid[int(r["id"])] = dict(r)

    # Phase 2: Compute prototypes in Python without holding a DB write lock.
    computed: dict[int, Optional[tuple[np.ndarray, list[str]]]] = {}
    for aid in aids:
        pinned = pinned_by_aid.get(aid, set())
        ref = refs_by_aid.get(aid)
        # Retain user-pinned anchor faces even when eligible_cross_video = 0 or below quality gate.
        clean_rows = [
            r for r in obs_by_aid.get(aid, [])
            if int(r["id"]) in pinned or (int(r.get("eligible_cross_video") or 0) == 1 and _is_clean_saved_obs(r))
        ]
        if not clean_rows and not ref:
            computed[aid] = None
            continue
        n_ada = sum(1 for r in clean_rows if r.get("emb_adaface")) + (1 if (ref and ref.get("ref_emb_adaface")) else 0)
        n_w600k = sum(1 for r in clean_rows if r.get("emb_w600k")) + (1 if (ref and ref.get("ref_emb_w600k")) else 0)
        n_sf = sum(1 for r in clean_rows if r.get("embedding")) + (1 if (ref and ref.get("reference_embedding")) else 0)
        if n_ada >= 2 and n_ada >= n_w600k:
            chosen_space = "adaface"
        elif n_w600k >= 2:
            chosen_space = "w600k"
        elif n_sf >= 2:
            chosen_space = "sface"
        elif n_ada > 0:
            chosen_space = "adaface"
        elif n_w600k > 0:
            chosen_space = "w600k"
        else:
            chosen_space = "sface"
        col_name = {"adaface": "emb_adaface", "w600k": "emb_w600k", "sface": "embedding"}[chosen_space]
        ref_col = {"adaface": "ref_emb_adaface", "w600k": "ref_emb_w600k", "sface": "reference_embedding"}[chosen_space]
        mats: list[np.ndarray] = []
        crops: list[str] = []
        pin_mask: list[bool] = []
        if ref and ref.get(ref_col):
            rvec = _bytes_to_emb(ref[ref_col])
            if adapter.get("active"):
                try:
                    rvec = apply_adapter_for_vec(rvec, adapter, space=chosen_space)
                except TypeError:
                    rvec = apply_adapter_for_vec(rvec, adapter)
            mats.append(rvec)
            crops.append(ref.get("reference_asset_rel") or "")
            pin_mask.append(True)
        for r in clean_rows:
            blob = r.get(col_name)
            if not blob:
                continue
            vec = _bytes_to_emb(blob)
            if adapter.get("active"):
                try:
                    vec = apply_adapter_for_vec(vec, adapter, space=chosen_space)
                except TypeError:
                    vec = apply_adapter_for_vec(vec, adapter)
            mats.append(vec)
            crops.append(r.get("crop_asset_rel") or "")
            pin_mask.append(int(r["id"]) in pinned)
        if not mats:
            computed[aid] = None
            continue
        dim = mats[0].shape[0]
        kept = [(m, c, p) for m, c, p in zip(mats, crops, pin_mask) if m.shape[0] == dim]
        if not kept:
            computed[aid] = None
            continue
        proto, chosen_idx = build_prototypes(
            np.stack([k[0] for k in kept], axis=0),
            pinned_mask=np.array([k[2] for k in kept], dtype=bool),
            return_indices=True,
        )
        computed[aid] = (proto, [kept[i][1] for i in chosen_idx])

    # Phase 3: Persist in bounded short write transactions.
    items = list(computed.items())
    for start in range(0, len(items), 150):
        batch = items[start : start + 150]
        with db.tx() as conn:
            for aid, payload in batch:
                if payload is None:
                    conn.execute("DELETE FROM actress_prototypes WHERE actress_id = ?", (aid,))
                else:
                    proto, crop_list = payload
                    persist_actress_prototypes(conn, aid, proto, crop_list)


def _apply_body_cue_within_video_links(
    observations: list[dict[str, Any]],
    same_frame_pairs: Optional[Any] = None,
) -> list[dict[str, Any]]:
    """Relink weak same-scene tracks using body/outfit/hair cues. Never crosses videos.

    Checks frame overlap across merged components (not just initial unmerged pairs)
    and remaps `same_frame_pairs` in place through the new group indices when supplied.
    """
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        groups[int(obs.get("local_group") or 0)].append(obs)
    ids = sorted(groups)
    parent = {gid: gid for gid in ids}
    comp_frames: dict[int, set[Any]] = {
        gid: {m.get("frame_key") for m in groups[gid] if m.get("frame_key") is not None}
        for gid in ids
    }

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _different_comp_owners(ga_members: list[dict[str, Any]], gb_members: list[dict[str, Any]]) -> bool:
        oa_ids = {m.get("_existing_aid") for m in ga_members if m.get("_existing_aid") is not None}
        ob_ids = {m.get("_existing_aid") for m in gb_members if m.get("_existing_aid") is not None}
        return bool(oa_ids and ob_ids and oa_ids.isdisjoint(ob_ids))

    comp_members: dict[int, list[dict[str, Any]]] = {gid: list(groups[gid]) for gid in ids}
    linked = False
    for i, ga in enumerate(ids):
        for gb in ids[i + 1 :]:
            ra, rb = find(ga), find(gb)
            if ra == rb:
                continue
            if comp_frames[ra] & comp_frames[rb]:
                continue
            if _different_comp_owners(comp_members[ra], comp_members[rb]):
                continue
            if _roles_contradict(_mean_role_prob(comp_members[ra]), _mean_role_prob(comp_members[rb])):
                continue
            c_ra = _recompute_centroid(comp_members[ra])
            c_rb = _recompute_centroid(comp_members[rb])
            c_sim, _ = _centroid_pair_sim(c_ra, c_rb)
            if c_sim < 0.25:
                continue
            hit = False
            for oa in comp_members[ra]:
                for ob in comp_members[rb]:
                    if body_cue_can_link(oa, ob):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                parent[rb] = ra
                comp_frames[ra] |= comp_frames[rb]
                comp_members[ra].extend(comp_members[rb])
                linked = True
                for member in comp_members[ra]:
                    member["body_cue_link"] = True
    if not linked:
        return observations
    remap = {gid: find(gid) for gid in ids}
    compact = {old: i for i, old in enumerate(sorted(set(remap.values())))}
    old_to_new = {gid: compact[remap[gid]] for gid in ids}
    for obs in observations:
        obs["local_group"] = old_to_new[int(obs.get("local_group") or 0)]
    if same_frame_pairs is not None:
        updated_sf: set[tuple[int, int]] = set()
        for a, b in same_frame_pairs:
            na = old_to_new.get(int(a), int(a))
            nb = old_to_new.get(int(b), int(b))
            if na != nb:
                updated_sf.add(_canon_pair(na, nb))
        if isinstance(same_frame_pairs, list):
            same_frame_pairs[:] = sorted(updated_sf)
        else:
            same_frame_pairs.clear()
            same_frame_pairs.update(updated_sf)
    return observations


FACE_DETECTOR_SCAN_REV = "det1103"


def _pins_before_rescan(conn: Any, video_id: int) -> list[Any]:
    # Deleting an observation cascades to its pin. Snapshot the few pinned
    # detections so exact replacements can inherit the original user decision.
    return conn.execute("""
        SELECT p.id, p.actress_id, p.pose_hint, p.created_at, f.source_kind,
               f.source_ref, f.embedding
        FROM face_observations f JOIN actress_anchor_faces p
          ON p.observation_id = f.id AND p.actress_id = f.actress_id
        WHERE f.video_id = ? AND f.source_kind != 'reference'
    """, (video_id,)).fetchall()


def _restore_rescanned_pins(conn: Any, video_id: int, pins: list[Any]) -> None:
    for pin in pins:
        # A different face at the same timestamp must never inherit a pin.
        conn.execute("""
            INSERT OR IGNORE INTO actress_anchor_faces
                (id, actress_id, observation_id, crop_asset_rel, pose_hint, created_at)
            SELECT ?, f.actress_id, f.id, f.crop_asset_rel, ?, ?
            FROM face_observations f
            WHERE f.video_id = ? AND f.actress_id = ? AND f.source_kind = ?
              AND f.source_ref IS ? AND f.embedding = ? AND f.eligible_cross_video = 1
              AND f.crop_asset_rel IS NOT NULL AND f.crop_asset_rel != ''
            ORDER BY f.id LIMIT 1
        """, (pin["id"], pin["pose_hint"], pin["created_at"], video_id, pin["actress_id"],
              pin["source_kind"], pin["source_ref"], pin["embedding"]))


def scan_video_faces(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    face_engine: FaceEngine,
    profile: str,
    preview_key: Optional[bytes],
    video_row: dict[str, Any],
    force: bool = False,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Extract aligned face observations from thumbnail, video frames, stills, and full-res sheet tiles."""
    video_id = int(video_row["id"])
    video_path = Path(video_row["path"])
    video_online = video_path.is_file()
    duration = float(video_row.get("duration") or 120.0)
    ai_cfg = config_store.config.ai
    allow_rotated = bool(getattr(ai_cfg, "enable_rotated_face_detection", True))
    use_tracklets = bool(getattr(ai_cfg, "enable_temporal_tracklets", True))
    filter_male_costars = bool(getattr(ai_cfg, "filter_male_costars", True))

    det_mode = "yunet"
    if hasattr(face_engine, "active_detector_mode") and callable(getattr(face_engine, "active_detector_mode")):
        try:
            det_mode = str(face_engine.active_detector_mode() or "yunet").lower()
        except Exception:
            det_mode = "yunet"
    elif hasattr(face_engine, "detector_kind"):
        det_mode = str(getattr(face_engine, "detector_kind") or "yunet").lower()
    elif callable(getattr(face_engine, "has_scrfd", None)):
        try:
            det_mode = "scrfd" if face_engine.has_scrfd() else "yunet"
        except Exception:
            det_mode = "yunet"
    elif getattr(face_engine, "_scrfd_path", None):
        det_mode = "scrfd"

    raw_thumb_bn = Path(str(video_row.get("thumbnail_rel") or "")).name
    # Ignore auto-generated face-scan thumbnails (`v{id}_fs*`) so refresh_thumbnails_from_face_scan
    # does not immediately invalidate face_scanned_sig on the next scan!
    thumb_bn = "" if raw_thumb_bn.startswith(f"v{video_id}_fs") else raw_thumb_bn
    still_raw = str(video_row.get("still_path") or "")
    still_bn = Path(still_raw).name
    still_sig_extra = ""
    if still_raw:
        try:
            sp_ext = Path(still_raw)
            if sp_ext.is_absolute() and sp_ext.is_file():
                sst = sp_ext.stat()
                still_sig_extra = f":{sst.st_size}:{sst.st_mtime_ns}"
        except Exception:
            still_sig_extra = ""
    media_sig_part = f":t={thumb_bn}:s={still_bn}{still_sig_extra}" if (thumb_bn or still_bn) else ""
    cfg_sig_part = f":m={det_mode}:r={int(allow_rotated)}:tr={int(use_tracklets)}"
    base_sig = f"{video_row['size_bytes']}:{video_row['mtime_ns']}:{video_row['quick_hash']}{media_sig_part}{cfg_sig_part}"
    online_sig = f"{base_sig}:{FACE_DETECTOR_SCAN_REV}"
    offline_sig = f"{base_sig}:offline:{FACE_DETECTOR_SCAN_REV}"
    prev_scanned_sig = str(video_row.get("face_scanned_sig") or "")
    # Never downgrade an offline video whose signature already matches its online scan!
    if (not video_online) and prev_scanned_sig == online_sig:
        video_sig = online_sig
    else:
        video_sig = online_sig if video_online else offline_sig
    review_flag = "vision" if ai_cfg.use_vision_for_faces else "sface"

    # Check whether sheet changed (fast size:mtime_ns check before reading multi-MB JPEG bytes!)
    sheet_path_field = video_row.get("sheet_path")
    current_sheet_sig: Optional[str] = None
    sheet_needs_scan = False
    cached_sheet_bytes: Optional[bytes] = None
    if sheet_path_field:
        full_sp = resolve_sheet_path(config_store, profile, sheet_path_field)
        if full_sp.is_file():
            st = full_sp.stat()
            stat_prefix = f"{st.st_size}:{st.st_mtime_ns}:"
            with db.read() as conn:
                cached = conn.execute("SELECT sheet_sig, status FROM sheet_scan_cache WHERE video_id = ?", (video_id,)).fetchone()
            if (
                not force
                and cached is not None
                and cached["status"] != "unreadable"
                and str(cached["sheet_sig"] or "").startswith(stat_prefix)
            ):
                current_sheet_sig = str(cached["sheet_sig"])
                sheet_needs_scan = False
            else:
                try:
                    if is_encrypted_asset_name(full_sp.name):
                        raw_hdr = load_sheet_bytes_safe(config_store, profile, preview_key, video_id, sheet_path_field)
                    else:
                        raw_hdr = full_sp.read_bytes()
                    cached_sheet_bytes = raw_hdr
                    current_sheet_sig = f"{st.st_size}:{st.st_mtime_ns}:{hashlib.sha256(raw_hdr).hexdigest()[:24]}"
                    if force or cached is None or cached["sheet_sig"] != current_sheet_sig or cached["status"] == "unreadable":
                        sheet_needs_scan = True
                except Exception:
                    cached_sheet_bytes = None
                    current_sheet_sig = f"{st.st_size}:{st.st_mtime_ns}:err"
                    sheet_needs_scan = True

    # Decouple review_flag from frame re-decode (VLM review runs in auto_group_saved_faces, not frame extraction!)
    video_unchanged = (not force and (prev_scanned_sig == video_sig or ((not video_online) and prev_scanned_sig == online_sig)))
    if video_unchanged and not sheet_needs_scan:
        return {"video_id": video_id, "skipped": True, "face_detections": 0}
    sheet_only = bool((not force) and video_unchanged and sheet_needs_scan)

    if cancel_check and cancel_check():
        return {"video_id": video_id, "skipped": True, "cancelled": True, "face_detections": 0}

    observations: list[dict[str, Any]] = []
    crop_dir = config_store.profile_media_dir(profile, "face_crops")
    tracklet_seq = 0
    alignment_failures: set[str] = set()

    use_batched_ensemble = (
        hasattr(face_engine, "embed_ensemble_batch")
        and hasattr(face_engine, "_ensemble_enabled")
        and "align_and_embed_ensemble" not in getattr(face_engine, "__dict__", {})
    )

    def _collect_from_bgr(
        bgr: np.ndarray,
        source_kind: str,
        source_ref: str,
        frame_key: str,
        prev_burst_obs: Optional[list[dict[str, Any]]] = None,
        use_rotated: Optional[bool] = None,
        per_face_frame_key_suffix: bool = False,
        max_faces: int = 4,
    ) -> list[dict[str, Any]]:
        nonlocal tracklet_seq
        rot_flag = allow_rotated if use_rotated is None else bool(use_rotated)
        detect_thresh = 0.66 if source_kind == "thumbnail" else 0.76
        try:
            faces = face_engine.detect_faces(bgr, score_threshold=detect_thresh, allow_rotated=rot_flag)
        except TypeError:
            faces = face_engine.detect_faces(bgr, score_threshold=detect_thresh)
        if source_kind == "thumbnail" and faces:
            hi_faces = [
                f for f in faces
                if float(getattr(f, "score", 0.0)) >= (
                    0.56 if str(getattr(f, "detector_kind", "yunet")).lower().startswith("scrfd") else 0.76
                )
            ]
            if hi_faces:
                faces = hi_faces
        min_face_px = 32.0 if source_kind == "thumbnail" else 38.0
        added: list[dict[str, Any]] = []
        used_prev_indices: set[int] = set()
        for face in faces[:max_faces]:
            if min(face.w, face.h) < min_face_px:
                continue
            if face.sharpness < 6.0 and not (source_kind == "thumbnail" and len(faces) == 1):
                continue
            if abs(face.yaw_est) > 0.85 or abs(face.pitch_est) > 0.75:
                continue
            xseg_ctx: Optional[np.ndarray] = None
            role_ctx: Optional[np.ndarray] = None
            try:
                if use_batched_ensemble:
                    aligned, emb = face_engine.align_and_embed(bgr, face)
                    aux_emb, aux_mid = None, None
                    w600k_emb, ada_emb, fiqa_q, occ_score, female_prob = None, None, None, None, None
                    det_kind = getattr(face, "detector_kind", "yunet")
                    if face_engine._ensemble_enabled():
                        try:
                            if face_engine._ensure_occluder() is not None:
                                xseg_ctx = _warp_xseg_context_crop(bgr, face.landmarks)
                        except Exception:
                            xseg_ctx = None
                        try:
                            if face_engine._ensure_role() is not None:
                                role_ctx = _crop_role_context(bgr, face)
                        except Exception:
                            role_ctx = None
                elif hasattr(face_engine, "align_and_embed_ensemble"):
                    ens = face_engine.align_and_embed_ensemble(bgr, face)
                    aligned = ens["aligned_bgr"]
                    emb = ens["sface"]
                    aux_emb = ens.get("aux_embedding")
                    aux_mid = ens.get("aux_model_id")
                    w600k_emb = ens.get("w600k")
                    ada_emb = ens.get("adaface")
                    fiqa_q = ens.get("fiqa_quality")
                    occ_score = ens.get("occlusion_score")
                    female_prob = ens.get("female_prob")
                    det_kind = ens.get("detector_kind", getattr(face, "detector_kind", "yunet"))
                elif hasattr(face_engine, "align_and_embed_dual"):
                    aligned, emb, aux_emb, aux_mid = face_engine.align_and_embed_dual(bgr, face)
                    w600k_emb, ada_emb, fiqa_q, occ_score, female_prob, det_kind = None, None, None, None, None, "yunet"
                else:
                    aligned, emb = face_engine.align_and_embed(bgr, face)
                    aux_emb, aux_mid = None, None
                    w600k_emb, ada_emb, fiqa_q, occ_score, female_prob, det_kind = None, None, None, None, None, "yunet"
            except Exception:
                alignment_failures.add(source_kind)
                continue

            bbox = [face.x, face.y, face.w, face.h]
            appearance = None
            if bool(getattr(ai_cfg, "enable_body_cues", True)):
                try:
                    appearance = appearance_descriptor(bgr, bbox)
                except Exception:
                    appearance = None
            tracklet_id: Optional[str] = None
            best_pidx: Optional[int] = None
            if prev_burst_obs is not None:
                best_iou = 0.0
                for pidx, po in enumerate(prev_burst_obs):
                    if pidx in used_prev_indices:
                        continue
                    iou = _bbox_iou(bbox, po["bbox"])
                    if iou >= 0.35 and iou > best_iou:
                        # Guard against sudden face cut/occlusion swapping IDs inside burst
                        sf_ok = float(np.dot(emb, po["embedding"])) >= 0.25
                        w_ok = True
                        if w600k_emb is not None and po.get("w600k") is not None:
                            w_ok = float(np.dot(w600k_emb, po["w600k"])) >= 0.22
                        if sf_ok and w_ok:
                            best_iou = iou
                            best_pidx = pidx
                if best_pidx is not None:
                    used_prev_indices.add(best_pidx)
                    tracklet_id = prev_burst_obs[best_pidx].get("tracklet_id")
                else:
                    tracklet_seq += 1
                    tracklet_id = f"v{video_id}:trk{tracklet_seq}"

            eff_fk = f"{frame_key}:f{len(added)}" if per_face_frame_key_suffix else frame_key
            rec = {
                "source_kind": source_kind,
                "source_ref": source_ref,
                "frame_key": eff_fk,
                "aligned_bgr": aligned,
                "bbox": bbox,
                "det_score": face.score,
                "sharpness": face.sharpness,
                "pose_yaw": face.yaw_est,
                "pose_pitch": face.pitch_est,
                "embedding": emb,
                "aux_embedding": aux_emb,
                "aux_model_id": aux_mid,
                "w600k": w600k_emb,
                "adaface": ada_emb,
                "fiqa_quality": fiqa_q,
                "occlusion_score": occ_score,
                "female_prob": female_prob,
                "detector_kind": det_kind,
                "tracklet_id": tracklet_id,
                "sheet_sig": current_sheet_sig if source_kind == "sheet_tile" else None,
                "appearance": appearance,
                "video_id": video_id,
            }
            if use_batched_ensemble:
                rec["_xseg_ctx"] = xseg_ctx
                rec["_role_ctx"] = role_ctx
                rec["_prev_tracklet_obs"] = (
                    prev_burst_obs[best_pidx] if (prev_burst_obs is not None and best_pidx is not None) else None
                )
            observations.append(rec)
            added.append(rec)
        return added

    # 1. Selected catalogue thumbnail (works even if original video drive is offline!)
    if (not sheet_only) and video_row.get("thumbnail_rel"):
        t_path = Path(video_row["thumbnail_rel"])
        orig_name = strip_encrypted_suffix(t_path.name)
        thumb_bgr = _load_bgr_from_profile_or_abs(
            config_store, profile, preview_key, video_row["thumbnail_rel"],
            aad_hint=f"thumb:{video_id}:{orig_name}",
        )
        if thumb_bgr is not None:
            _collect_from_bgr(thumb_bgr, "thumbnail", "thumbnail", f"v{video_id}:thumb")

    # 2. Diverse video frames with optional 3-frame temporal micro-burst tracklets
    if (not sheet_only) and video_online:
        margin = min(duration * 0.06, 90.0)
        usable_start = max(0.5, margin)
        usable_end = max(usable_start + 1.0, duration - margin)
        usable_span = usable_end - usable_start
        norm_fracs = [0.08, 0.24, 0.42, 0.60, 0.78, 0.92]
        burst_offsets = (0.0, 0.35, 0.70) if use_tracklets else (0.0,)
        attempted_ts: set[float] = set()
        decoded_frames = 0

        def _usable_frame(frame: Optional[np.ndarray]) -> bool:
            nonlocal decoded_frames
            if frame is None or not frame.size:
                return False
            decoded_frames += 1
            return not frame_is_dark_or_blurry(frame)

        cap = cv2.VideoCapture(str(video_path))
        cap_fps = 0.0
        if cap.isOpened():
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if 1.0 <= raw_fps <= 120.0:
                cap_fps = raw_fps
        try:
            for idx, nfrac in enumerate(norm_fracs):
                if cancel_check and cancel_check():
                    return {"video_id": video_id, "skipped": True, "cancelled": True, "face_detections": 0}
                base_ts = round(usable_start + usable_span * nfrac, 2)
                prev_obs: Optional[list[dict[str, Any]]] = [] if use_tracklets else None
                last_ts = base_ts
                cap_synced = False
                for b_idx, dt in enumerate(burst_offsets):
                    ts = round(min(max(0.5, duration - 0.5), base_ts + dt), 2)
                    frame = None
                    if cap.isOpened():
                        if b_idx > 0 and cap_synced and cap_fps > 0.0 and ts > last_ts:
                            # Sequential grab() advances micro-bursts without redundant keyframe re-seeks
                            grab_steps = max(1, min(90, int(round((ts - last_ts) * cap_fps))))
                            grabbed_ok = True
                            for _ in range(grab_steps):
                                if not cap.grab():
                                    grabbed_ok = False
                                    break
                            if grabbed_ok:
                                ok, f = cap.retrieve()
                                if ok and f is not None and f.size > 0:
                                    frame = f
                            else:
                                cap_synced = False
                        if frame is None:
                            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                            ok, f = cap.read()
                            if ok and f is not None and f.size > 0:
                                frame = f
                                cap_synced = True
                            else:
                                cap_synced = False
                    if frame is None:
                        if bool(getattr(ai_cfg, "enable_hwaccel_frames", True)):
                            frame, _hw = extract_frame_hwaccel(video_path, ts)
                        else:
                            frame = _extract_frame_ffmpeg(video_path, ts)
                        cap_synced = False
                    last_ts = ts
                    attempted_ts.add(ts)
                    if _usable_frame(frame):
                        fk = f"v{video_id}:f{idx}" if b_idx == 0 else f"v{video_id}:f{idx}_b{b_idx}"
                        cur_added = _collect_from_bgr(frame, "frame", f"{ts:.1f}s", fk, prev_burst_obs=prev_obs)
                        if use_tracklets:
                            if not cur_added and b_idx == 0:
                                break  # Skip burst follow-ups if anchor frame has no usable face
                            if cur_added:
                                prev_obs = cur_added
            def _ffmpeg_fallback(ts_val: float) -> Optional[np.ndarray]:
                if bool(getattr(ai_cfg, "enable_hwaccel_frames", True)):
                    f_hw, _hw_m = extract_frame_hwaccel(video_path, ts_val)
                    return f_hw
                return _extract_frame_ffmpeg(video_path, ts_val)

            # Face-first denser sampling around clear, sharp, frontal coarse hits.
            quality_times: list[float] = []
            already_ts: set[float] = set(attempted_ts)
            distinct_quality_ts: set[str] = set()
            for obs in observations:
                if obs.get("source_kind") != "frame":
                    continue
                ref = str(obs.get("source_ref") or "")
                if not ref.endswith("s"):
                    continue
                try:
                    ts_val = round(float(ref[:-1]), 2)
                except ValueError:
                    continue
                already_ts.add(ts_val)
                if observation_is_clear_frontal(obs):
                    if ts_val not in quality_times:
                        quality_times.append(ts_val)
                    fk_base = str(obs.get("frame_key") or "").split("_b")[0]
                    if fk_base:
                        distinct_quality_ts.add(fk_base)
            scene_on = bool(getattr(ai_cfg, "enable_scene_aware_sampling", True))
            costar_on = bool(getattr(ai_cfg, "enable_costar_dense_sampling", True))
            # Gate scene-cut extra decodes on distinct non-burst coarse timestamps (not burst follow-ups).
            if scene_on and len(distinct_quality_ts) < 4:
                def _read_gray(ts: float) -> Optional[np.ndarray]:
                    frame_g = None
                    if cap.isOpened():
                        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                        ok_g, f_g = cap.read()
                        if ok_g and f_g is not None and f_g.size > 0:
                            frame_g = f_g
                    if frame_g is None:
                        frame_g = _ffmpeg_fallback(ts)
                    if frame_g is None:
                        return None
                    gray_g = cv2.cvtColor(frame_g, cv2.COLOR_BGR2GRAY) if frame_g.ndim == 3 else frame_g
                    return cv2.resize(gray_g, (160, 90), interpolation=cv2.INTER_AREA)

                for sidx, ts in enumerate(plan_scene_sample_times(duration, already_ts, read_gray=_read_gray, cancel_check=cancel_check)):
                    if cancel_check and cancel_check():
                        return {"video_id": video_id, "skipped": True, "cancelled": True, "face_detections": 0}
                    frame = None
                    if cap.isOpened():
                        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                        ok, f = cap.read()
                        if ok and f is not None and f.size > 0:
                            frame = f
                    if frame is None:
                        frame = _ffmpeg_fallback(ts)
                    if not _usable_frame(frame):
                        continue
                    already_ts.add(round(float(ts), 2))
                    _collect_from_bgr(frame, "frame", f"{ts:.1f}s", f"v{video_id}:sc{sidx}")
            if costar_on:
                by_ts_faces: dict[float, int] = defaultdict(int)
                for obs in observations:
                    if obs.get("source_kind") != "frame":
                        continue
                    ref = str(obs.get("source_ref") or "")
                    if not ref.endswith("s"):
                        continue
                    try:
                        by_ts_faces[round(float(ref[:-1]), 2)] += 1
                    except ValueError:
                        continue
                costar_times = [ts for ts, n in by_ts_faces.items() if n >= 2]
                for cidx, ts in enumerate(plan_costar_sample_times(duration, costar_times, already_ts)):
                    if cancel_check and cancel_check():
                        return {"video_id": video_id, "skipped": True, "cancelled": True, "face_detections": 0}
                    frame = None
                    if cap.isOpened():
                        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                        ok, f = cap.read()
                        if ok and f is not None and f.size > 0:
                            frame = f
                    if frame is None:
                        frame = _ffmpeg_fallback(ts)
                    if not _usable_frame(frame):
                        continue
                    already_ts.add(round(float(ts), 2))
                    _collect_from_bgr(frame, "frame", f"{ts:.1f}s", f"v{video_id}:cs{cidx}")
            for eidx, ts in enumerate(plan_face_first_sample_times(duration, quality_times, already_ts)):
                if cancel_check and cancel_check():
                    return {"video_id": video_id, "skipped": True, "cancelled": True, "face_detections": 0}
                frame = None
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                    ok, f = cap.read()
                    if ok and f is not None and f.size > 0:
                        frame = f
                if frame is None:
                    frame = _ffmpeg_fallback(ts)
                if not _usable_frame(frame):
                    continue
                _collect_from_bgr(frame, "frame", f"{ts:.1f}s", f"v{video_id}:ff{eidx}")

            # Adaptive denser sampling when initial thumbnail + 6 distinct timestamps yield < 4 quality faces
            def _distinct_core_ts() -> int:
                return len({o["frame_key"].split("_b")[0] for o in observations if o["source_kind"] != "sheet_tile"})

            if _distinct_core_ts() < 4:
                extra_fracs = [0.02, 0.16, 0.33, 0.51, 0.69, 0.85]
                for eidx, efrac in enumerate(extra_fracs):
                    if cancel_check and cancel_check():
                        return {"video_id": video_id, "skipped": True, "cancelled": True, "face_detections": 0}
                    if _distinct_core_ts() >= 6:
                        break
                    ts = round(usable_start + usable_span * efrac, 2)
                    frame = None
                    if cap.isOpened():
                        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                        ok, f = cap.read()
                        if ok and f is not None and f.size > 0:
                            frame = f
                    if frame is None:
                        frame = _ffmpeg_fallback(ts)
                    if _usable_frame(frame):
                        _collect_from_bgr(frame, "frame", f"{ts:.1f}s", f"v{video_id}:fx{eidx}")
        finally:
            cap.release()
        if cancel_check and cancel_check():
            return {"video_id": video_id, "skipped": True, "cancelled": True, "face_detections": 0}
        if not decoded_frames:
            raise OSError("No video frames could be decoded. Saved faces were retained.")
        if "frame" in alignment_failures and not any(o["source_kind"] == "frame" for o in observations):
            raise RuntimeError("All video face embeddings failed. Saved faces were retained.")

    # 3. Accompanying still(s)
    if (not sheet_only) and video_row.get("still_path"):
        s_path = Path(video_row["still_path"])
        orig_name = strip_encrypted_suffix(s_path.name)
        still_bgr = _load_bgr_from_profile_or_abs(
            config_store, profile, preview_key, video_row["still_path"],
            aad_hint=f"still:{video_id}:{orig_name}",
        )
        if still_bgr is not None:
            _collect_from_bgr(still_bgr, "still", "still", f"v{video_id}:still")

    # 4. Individual FULL-RESOLUTION tiles of the screenshot sheet!
    sheet_scanned_now = bool(sheet_path_field and (sheet_only or video_online or sheet_needs_scan or force))
    sheet_faces_found = 0
    sheet_error: Optional[str] = None
    if sheet_scanned_now:
        before_cnt = len(observations)
        try:
            sheet_bytes = (
                cached_sheet_bytes
                if cached_sheet_bytes is not None
                else load_sheet_bytes_safe(config_store, profile, preview_key, video_id, sheet_path_field)
            )
            arr = np.frombuffer(sheet_bytes, dtype=np.uint8)
            sheet_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if sheet_bgr is None or sheet_bgr.size == 0:
                raise ValueError("Corrupt or unreadable screenshot sheet JPEG")
            meta = None
            # Prefer embedded JPEG comment (authoritative for actual bytes on disk) before DB metadata.
            try:
                from PIL import Image
                with Image.open(io.BytesIO(sheet_bytes)) as im:
                    cmt = im.info.get("comment")
                    if cmt:
                        txt = cmt.decode("utf-8", errors="ignore") if isinstance(cmt, bytes) else str(cmt)
                        if txt.startswith("VHOTPOT_SHEET:"):
                            meta = json.loads(txt[len("VHOTPOT_SHEET:"):])
                        elif txt.startswith("FRAMEKEEP_SHEET:"):
                            meta = json.loads(txt[len("FRAMEKEEP_SHEET:"):])
            except Exception:
                meta = None
            if meta is None and video_row.get("sheet_meta_json"):
                try:
                    meta = json.loads(video_row["sheet_meta_json"])
                except Exception:
                    meta = None

            # Skip 4x rotated ONNX fallback on empty background tiles when core scan already found rich faces
            sheet_allow_rot = allow_rotated and (len(observations) < 4)
            legacy_added_indices: list[int] = []
            for tile_ref, tile_bgr in iter_sheet_fullres_tiles(sheet_bgr, meta):
                if cancel_check and cancel_check():
                    return {"video_id": video_id, "skipped": True, "cancelled": True, "face_detections": 0}
                is_legacy_win = tile_ref.startswith("legacy_win_")
                pre_len = len(observations)
                _collect_from_bgr(
                    tile_bgr,
                    "sheet_tile",
                    tile_ref,
                    f"v{video_id}:sheet:{tile_ref}",
                    use_rotated=sheet_allow_rot,
                    per_face_frame_key_suffix=is_legacy_win,
                    max_faces=16 if is_legacy_win else 4,
                )
                if is_legacy_win and len(observations) > pre_len:
                    legacy_added_indices.extend(range(pre_len, len(observations)))

            # Global NMS across overlapping legacy sliding windows using full-sheet coordinates!
            def _legacy_global_bbox(obs_item: dict[str, Any]) -> list[float]:
                bb = [float(v) for v in obs_item["bbox"][:4]]
                parts = str(obs_item.get("source_ref") or "").split("_")
                # Format: legacy_win_{idx}_{x0}_{y0}
                if len(parts) >= 5 and parts[0] == "legacy" and parts[1] == "win":
                    try:
                        bb[0] += float(parts[3])
                        bb[1] += float(parts[4])
                    except ValueError:
                        pass
                return bb

            if len(legacy_added_indices) >= 2:
                kept_legacy: list[dict[str, Any]] = []
                kept_global_bboxes: list[list[float]] = []
                legacy_sorted = sorted(
                    (observations[i] for i in legacy_added_indices),
                    key=lambda o: float(o.get("det_score", 0.0)),
                    reverse=True,
                )
                for cand in legacy_sorted:
                    g_bb = _legacy_global_bbox(cand)
                    dup = False
                    for prev_l, prev_gbb in zip(kept_legacy, kept_global_bboxes):
                        if prev_l["source_ref"] == cand["source_ref"]:
                            continue
                        if _bbox_iou(g_bb, prev_gbb) >= 0.40 and float(np.dot(cand["embedding"], prev_l["embedding"])) >= 0.55:
                            dup = True
                            break
                    if not dup:
                        kept_legacy.append(cand)
                        kept_global_bboxes.append(g_bb)
                if len(kept_legacy) < len(legacy_added_indices):
                    legacy_idx_set = set(legacy_added_indices)
                    observations = [o for i, o in enumerate(observations) if i not in legacy_idx_set] + kept_legacy

            sheet_faces_found = len(observations) - before_cnt
            if not sheet_faces_found and "sheet_tile" in alignment_failures:
                raise RuntimeError("All sheet face embeddings failed")
        except Exception as exc:
            # Do not append partial tiles alongside the previous complete scan.
            del observations[before_cnt:]
            # Retry unreadable sheets on next scan WITHOUT aborting the rest of the catalogue!
            sheet_error = str(exc)

    # Single per-video batched ensemble inference (after step 4 + legacy sheet NMS dedup!)
    if use_batched_ensemble and observations:
        if face_engine._ensemble_enabled():
            n_obs = len(observations)
            ens_results = face_engine.embed_ensemble_batch(
                [o["aligned_bgr"] for o in observations],
                det_scores=[float(o["det_score"]) for o in observations],
                sharpnesses=[float(o["sharpness"]) for o in observations],
                need_w600k=[True] * n_obs,
                need_adaface=[True] * n_obs,
                need_occlusion=[True] * n_obs,
                need_role=[True] * n_obs,
                existing_occlusions=[None] * n_obs,
                xseg_contexts_bgr=[o.get("_xseg_ctx") for o in observations],
                role_contexts_bgr=[o.get("_role_ctx") for o in observations],
            )
            if len(ens_results) != n_obs:
                raise RuntimeError("Incomplete face embedding batch. Saved faces were retained.")
            for o, ens in zip(observations, ens_results):
                o["w600k"] = ens.get("w600k")
                o["adaface"] = ens.get("adaface")
                o["aux_embedding"] = ens.get("aux_embedding")
                o["aux_model_id"] = ens.get("aux_model_id")
                o["occlusion_score"] = ens.get("occlusion_score")
                o["fiqa_quality"] = ens.get("fiqa_quality")
                o["female_prob"] = ens.get("female_prob")
        # Post-batch burst tracklet w600k + adaface cut-guard
        for o in observations:
            prev_o = o.pop("_prev_tracklet_obs", None)
            o.pop("_xseg_ctx", None)
            o.pop("_role_ctx", None)
            if prev_o is not None:
                w_cut = (
                    o.get("w600k") is not None
                    and prev_o.get("w600k") is not None
                    and float(np.dot(o["w600k"], prev_o["w600k"])) < 0.22
                )
                a_cut = (
                    o.get("adaface") is not None
                    and prev_o.get("adaface") is not None
                    and float(np.dot(o["adaface"], prev_o["adaface"])) < 0.20
                )
                if w_cut or a_cut:
                    tracklet_seq += 1
                    o["tracklet_id"] = f"v{video_id}:trk{tracklet_seq}"
                elif prev_o.get("tracklet_id") is not None:
                    o["tracklet_id"] = prev_o["tracklet_id"]

    # Sheet-only fast path: anchor ONLY new sheet observations against existing core DB tracks (0 VideoCapture opens!)
    if sheet_only:
        existing_core_rows: list[dict[str, Any]] = []
        with db.read() as conn:
            existing_core_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT actress_id, embedding, aux_embedding, aux_model_id,
                           emb_w600k, emb_adaface, female_prob, occlusion_score,
                           tracklet_id, within_video_margin, eligible_cross_video,
                           frame_key, source_kind, det_score, sharpness, appearance_blob
                    FROM face_observations
                    WHERE video_id = ? AND source_kind NOT IN ('sheet_tile', 'reference') AND actress_id IS NOT NULL
                    """,
                    (video_id,),
                ).fetchall()
            ]
        core_synthetic: list[dict[str, Any]] = []
        core_lg_to_aid: dict[int, int] = {}
        for cr in existing_core_rows:
            if not cr.get("embedding"):
                continue
            core_synthetic.append({
                "source_kind": str(cr["source_kind"]),
                "frame_key": str(cr["frame_key"] or f"v{video_id}:core"),
                "embedding": _bytes_to_emb(cr["embedding"]),
                "aux_embedding": _bytes_to_emb(cr["aux_embedding"]) if cr.get("aux_embedding") else None,
                "aux_model_id": cr.get("aux_model_id"),
                "w600k": _bytes_to_emb(cr["emb_w600k"]) if cr.get("emb_w600k") else None,
                "adaface": _bytes_to_emb(cr["emb_adaface"]) if cr.get("emb_adaface") else None,
                "female_prob": float(cr["female_prob"]) if cr.get("female_prob") is not None else None,
                "occlusion_score": float(cr["occlusion_score"]) if cr.get("occlusion_score") is not None else None,
                "tracklet_id": cr.get("tracklet_id"),
                "within_video_margin": float(cr["within_video_margin"]) if cr.get("within_video_margin") is not None else 1.0,
                "eligible_cross_video": bool(cr["eligible_cross_video"]) if cr.get("eligible_cross_video") is not None else True,
                "det_score": float(cr.get("det_score") or 0.8),
                "sharpness": float(cr.get("sharpness") or 20.0),
                "appearance": appearance_from_bytes(cr.get("appearance_blob")),
                "_existing_aid": int(cr["actress_id"]),
                "_existing": True,
            })
        combined = core_synthetic + observations
        combined_assigned, sheet_sf_pairs = _assign_within_video_groups(combined)
        if bool(getattr(ai_cfg, "enable_body_cues", True)):
            combined_assigned = _apply_body_cue_within_video_links(combined_assigned, sheet_sf_pairs)
        for o in combined_assigned:
            if o.get("_existing") and o.get("_existing_aid") is not None:
                core_lg_to_aid.setdefault(int(o["local_group"]), int(o["_existing_aid"]))

        sheet_all = [o for o in combined_assigned if not o.get("_existing")]
        # Apply 4-group cap + stray 1-tile noise filter to sheet-only groups (matching full scan)
        sheet_by_lg: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for o in sheet_all:
            sheet_by_lg[int(o["local_group"])].append(o)
        existing_aid_count = len(set(core_lg_to_aid.values()))
        new_lg_candidates = sorted(
            [lg for lg in sheet_by_lg if lg not in core_lg_to_aid],
            key=lambda lg: sum(float(x.get("det_score", 0.5)) for x in sheet_by_lg[lg]),
            reverse=True,
        )
        kept_sheet_lgs: set[int] = {lg for lg in sheet_by_lg if lg in core_lg_to_aid}
        for lg in new_lg_candidates:
            if existing_aid_count + (len(kept_sheet_lgs) - sum(1 for k in kept_sheet_lgs if k in core_lg_to_aid)) >= 4:
                break
            lg_obs = sheet_by_lg[lg]
            distinct_frames = len({x["frame_key"] for x in lg_obs})
            if distinct_frames >= 2 or len(core_lg_to_aid) == 0:
                kept_sheet_lgs.add(lg)
        sheet_assigned = _dedup_and_cap_obs([o for o in sheet_all if int(o["local_group"]) in kept_sheet_lgs], max_per_group=16)

        now = time.time()
        scan_id = time.time_ns()
        new_lg_covers: dict[int, tuple[str, Optional[float]]] = {}
        staged_sheet_crops: list[tuple[dict[str, Any], str]] = []
        staged_written_rels: list[str] = []
        best_jpg_by_lg: dict[int, tuple[int, bytes]] = {}
        for lg in sorted(kept_sheet_lgs):
            if lg not in core_lg_to_aid:
                lg_obs = [o for o in sheet_assigned if int(o["local_group"]) == lg]
                if not lg_obs:
                    continue
                best_obs = max(lg_obs, key=lambda o: face_quality_score(o))
                jpg = _encode_crop_jpg(best_obs["aligned_bgr"])
                best_jpg_by_lg[lg] = (id(best_obs), jpg)
                fname = f"crop_v{video_id}_sg{lg}_{scan_id}.jpg"
                written = write_profile_asset(
                    crop_dir / fname, jpg, profile=profile, preview_key=preview_key, aad_label=f"crop:{fname}", fsync=False,
                )
                rel_w = written.relative_to(config_store.profile_dir(profile)).as_posix()
                staged_written_rels.append(rel_w)
                fvals = [float(o["female_prob"]) for o in lg_obs if o.get("female_prob") is not None]
                fp_mean = round(float(np.mean(fvals)), 4) if fvals else None
                new_lg_covers[lg] = (rel_w, fp_mean)

        for idx, o in enumerate(sheet_assigned):
            if cancel_check and cancel_check():
                for rw in staged_written_rels:
                    _safe_unlink_profile_asset(config_store, profile, rw)
                return {"video_id": video_id, "skipped": True, "cancelled": True, "face_detections": 0}
            lg = int(o["local_group"])
            if lg in best_jpg_by_lg and best_jpg_by_lg[lg][0] == id(o):
                jpg = best_jpg_by_lg[lg][1]
            else:
                jpg = _encode_crop_jpg(o["aligned_bgr"])
            fname = f"obs_v{video_id}_s{idx}_{scan_id}.jpg"
            written = write_profile_asset(
                crop_dir / fname, jpg, profile=profile, preview_key=preview_key, aad_label=f"crop:{fname}", fsync=False,
            )
            rel_w = written.relative_to(config_store.profile_dir(profile)).as_posix()
            staged_written_rels.append(rel_w)
            staged_sheet_crops.append((o, rel_w))

        old_sheet_crop_rels: list[str] = []
        created_groups = 0
        safe_prune_crops: list[str] = []
        with db.tx() as conn:
            old_pins = _pins_before_rescan(conn, video_id) if sheet_error is None else []
            prev_sheet_aids: set[int] = set()
            if sheet_error is None:
                for r in conn.execute(
                    "SELECT crop_asset_rel, actress_id FROM face_observations WHERE video_id = ? AND source_kind = 'sheet_tile'",
                    (video_id,),
                ).fetchall():
                    if r[0]:
                        old_sheet_crop_rels.append(str(r[0]))
                    if r[1] is not None:
                        prev_sheet_aids.add(int(r[1]))
                conn.execute("DELETE FROM face_observations WHERE video_id = ? AND source_kind = 'sheet_tile'", (video_id,))
                _prune_replaced_frame_pairs(conn, video_id)
            if current_sheet_sig:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO sheet_scan_cache (video_id, sheet_path, sheet_sig, status, face_count, error, scanned_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (video_id, sheet_path_field, current_sheet_sig, "unreadable" if sheet_error else "ok", sheet_faces_found, sheet_error, now),
                )
            lg_to_aid = dict(core_lg_to_aid)
            for lg, (cover_rel, fp_mean) in new_lg_covers.items():
                cur = conn.execute(
                    """
                    INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, female_prob, created_at, updated_at)
                    VALUES (NULL, 0, 0, ?, 'scan', 0, ?, ?, ?)
                    """,
                    (cover_rel, fp_mean, now, now),
                )
                lg_to_aid[lg] = int(cur.lastrowid)
                created_groups += 1
            for o, crop_rel in staged_sheet_crops:
                aid = lg_to_aid.get(int(o["local_group"]))
                conn.execute(
                    """
                    INSERT INTO face_observations (
                        video_id, actress_id, source_kind, source_ref, sheet_sig, frame_key,
                        crop_asset_rel, bbox_json, det_score, sharpness, pose_yaw, pose_pitch,
                        embedding, aux_embedding, aux_model_id,
                        emb_w600k, emb_adaface, fiqa_quality, occlusion_score, female_prob, detector_kind, tracklet_id,
                        within_video_margin, eligible_cross_video, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        video_id, aid, o["source_kind"], o["source_ref"], o["sheet_sig"], o["frame_key"],
                        crop_rel, json.dumps(o["bbox"]), float(o["det_score"]), float(o["sharpness"]),
                        float(o["pose_yaw"]), float(o["pose_pitch"]),
                        _emb_to_bytes(o["embedding"]),
                        _emb_to_bytes(o["aux_embedding"]) if o.get("aux_embedding") is not None else None,
                        o.get("aux_model_id"),
                        _emb_to_bytes(o["w600k"]) if o.get("w600k") is not None else None,
                        _emb_to_bytes(o["adaface"]) if o.get("adaface") is not None else None,
                        float(o["fiqa_quality"]) if o.get("fiqa_quality") is not None else None,
                        float(o["occlusion_score"]) if o.get("occlusion_score") is not None else None,
                        float(o["female_prob"]) if o.get("female_prob") is not None else None,
                        o.get("detector_kind"), o.get("tracklet_id"),
                        float(o.get("within_video_margin", 1.0)), int(o.get("eligible_cross_video", True)), now,
                    ),
                )
                if o.get("appearance") is not None:
                    try:
                        conn.execute(
                            "UPDATE face_observations SET appearance_blob = ? WHERE video_id = ? AND frame_key = ? AND crop_asset_rel = ?",
                            (appearance_to_bytes(o.get("appearance")), video_id, o.get("frame_key"), crop_rel),
                        )
                    except Exception:
                        pass
            _restore_rescanned_pins(conn, video_id, old_pins)
            for lg_a, lg_b in sheet_sf_pairs:
                a_id = lg_to_aid.get(lg_a)
                b_id = lg_to_aid.get(lg_b)
                if a_id and b_id and a_id != b_id:
                    p_a, p_b = _canon_pair(a_id, b_id)
                    conn.execute(
                        "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'same_frame', ?, ?)",
                        (p_a, p_b, video_id, now),
                    )
            _recompute_primary_actresses(
                conn,
                filter_male_costars=filter_male_costars,
                video_ids={video_id},
                actress_ids=set(lg_to_aid.values()) | prev_sheet_aids or None,
            )
            # Clean up unnamed orphaned actress records left by previous sheet-only scans
            for old_aid in prev_sheet_aids - set(lg_to_aid.values()):
                row_old = conn.execute(
                    "SELECT is_named, is_favorite, reference_embedding, cover_asset_rel FROM actresses WHERE id = ? AND cover_locked = 0",
                    (old_aid,),
                ).fetchone()
                if not row_old or row_old["is_named"] or row_old["is_favorite"] or row_old["reference_embedding"]:
                    continue
                if conn.execute("SELECT 1 FROM videos WHERE primary_actress_id = ? LIMIT 1", (old_aid,)).fetchone():
                    continue
                if conn.execute("SELECT 1 FROM face_observations WHERE actress_id = ? LIMIT 1", (old_aid,)).fetchone():
                    continue
                if row_old["cover_asset_rel"]:
                    old_sheet_crop_rels.append(str(row_old["cover_asset_rel"]))
                conn.execute("DELETE FROM video_actress_appearances WHERE actress_id = ?", (old_aid,))
                conn.execute("DELETE FROM actress_exclusions WHERE actress_a = ? OR actress_b = ?", (old_aid, old_aid))
                conn.execute("DELETE FROM actresses WHERE id = ?", (old_aid,))
                cleanup_orphaned_borderline_suggestions(conn)

            new_sheet_set = set(staged_written_rels)
            safe_prune_crops = _batch_filter_unreferenced_crops(conn, set(old_sheet_crop_rels) - new_sheet_set)
        for rel_old in safe_prune_crops:
            _safe_unlink_profile_asset(config_store, profile, rel_old)
        try:
            refresh_thumbnails_from_face_scan(
                db=db,
                config_store=config_store,
                face_engine=face_engine,
                profile=profile,
                preview_key=preview_key,
                video_row=video_row,
            )
        except Exception:
            pass
        return {
            "video_id": video_id,
            "skipped": False,
            "sheet_only": True,
            "face_detections": sheet_faces_found,
            "sheet_faces": sheet_faces_found,
            "sheet_error": sheet_error,
            "created_groups": created_groups,
        }

    # On offline non-sheet_only rescans, load existing DB 'frame' observations as synthetic core anchors
    # so refreshed thumbnail/still/sheet rows anchor against prior video frames instead of splitting.
    offline_core_rows: list[dict[str, Any]] = []
    if not video_online:
        with db.read() as conn:
            offline_core_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT actress_id, embedding, aux_embedding, aux_model_id,
                           emb_w600k, emb_adaface, female_prob, occlusion_score,
                           tracklet_id, within_video_margin, eligible_cross_video,
                           frame_key, source_kind, det_score, sharpness, appearance_blob
                    FROM face_observations
                    WHERE video_id = ? AND source_kind = 'frame' AND actress_id IS NOT NULL
                    """,
                    (video_id,),
                ).fetchall()
            ]
    offline_core_synthetic: list[dict[str, Any]] = []
    for cr in offline_core_rows:
        if not cr.get("embedding"):
            continue
        offline_core_synthetic.append({
            "source_kind": "frame",
            "frame_key": str(cr["frame_key"] or f"v{video_id}:core"),
            "embedding": _bytes_to_emb(cr["embedding"]),
            "aux_embedding": _bytes_to_emb(cr["aux_embedding"]) if cr.get("aux_embedding") else None,
            "aux_model_id": cr.get("aux_model_id"),
            "w600k": _bytes_to_emb(cr["emb_w600k"]) if cr.get("emb_w600k") else None,
            "adaface": _bytes_to_emb(cr["emb_adaface"]) if cr.get("emb_adaface") else None,
            "female_prob": float(cr["female_prob"]) if cr.get("female_prob") is not None else None,
            "occlusion_score": float(cr["occlusion_score"]) if cr.get("occlusion_score") is not None else None,
            "tracklet_id": cr.get("tracklet_id"),
            "within_video_margin": float(cr["within_video_margin"]) if cr.get("within_video_margin") is not None else 1.0,
            "eligible_cross_video": bool(cr["eligible_cross_video"]) if cr.get("eligible_cross_video") is not None else True,
            "det_score": float(cr.get("det_score") or 0.8),
            "sharpness": float(cr.get("sharpness") or 20.0),
            "appearance": appearance_from_bytes(cr.get("appearance_blob")),
            "_existing_aid": int(cr["actress_id"]),
            "_existing": True,
        })

    # Deduplicate & within-video anchor observations
    all_for_assign = offline_core_synthetic + observations
    all_for_assign, local_same_frame = _assign_within_video_groups(all_for_assign)
    if bool(getattr(ai_cfg, "enable_body_cues", True)):
        all_for_assign = _apply_body_cue_within_video_links(all_for_assign, local_same_frame)
    offline_lg_to_aid: dict[int, int] = {}
    for o in all_for_assign:
        if o.get("_existing") and o.get("_existing_aid") is not None:
            offline_lg_to_aid.setdefault(int(o["local_group"]), int(o["_existing_aid"]))
    observations = [o for o in all_for_assign if not o.get("_existing")]

    # Pre-compute group ranking & write all JPEG face crops OUTSIDE db.tx() so UI browsing stays snappy!
    now = time.time()
    scan_id = time.time_ns()
    lg_counts: dict[int, float] = defaultdict(float)
    lg_fprobs: dict[int, list[float]] = defaultdict(list)
    local_members: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for o in observations:
        lg_id = int(o["local_group"])
        local_members[lg_id].append(o)
        occ = o.get("occlusion_score")
        occ_w = max(0.35, min(1.0, float(occ) / 0.85)) if occ is not None else 1.0
        burst_w = 0.35 if "_b" in str(o.get("frame_key") or "") else 1.0
        weight = (1.5 if o["source_kind"] == "thumbnail" else 1.0) * max(0.3, o["det_score"]) * occ_w * burst_w
        lg_counts[lg_id] += weight
        if o.get("female_prob") is not None:
            lg_fprobs[lg_id].append(float(o["female_prob"]))

    lg_role_mean: dict[int, Optional[float]] = {
        lg_id: (round(float(np.mean(vals)), 4) if vals else None)
        for lg_id, vals in lg_fprobs.items()
    }
    has_female_candidate = any((fp is not None and fp >= 0.55) for fp in lg_role_mean.values())
    lg_primary_score: dict[int, float] = {}
    for lg_id, raw_w in lg_counts.items():
        fp = lg_role_mean.get(lg_id)
        if filter_male_costars and has_female_candidate and fp is not None and fp <= 0.28:
            lg_primary_score[lg_id] = raw_w * 0.25
        else:
            lg_primary_score[lg_id] = raw_w

    sorted_lgs = sorted(lg_counts.keys(), key=lambda g: lg_primary_score[g], reverse=True)

    # Cap persisted groups per video to at most 4 and drop stray 1-tile unanchored sheet noise
    persisted_lgs: list[int] = []
    for rank, lg in enumerate(sorted_lgs):
        if len(persisted_lgs) == 4:
            break
        lg_obs = local_members[lg]
        if rank == 0:
            persisted_lgs.append(lg)
        else:
            distinct_frames = len({o["frame_key"] for o in lg_obs})
            has_strong_core = any(
                o["source_kind"] != "sheet_tile" and o["det_score"] >= _det_min_for_kind(o, 0.80, 0.60)
                for o in lg_obs
            )
            if distinct_frames >= 2 or has_strong_core:
                persisted_lgs.append(lg)

    # Load previous named/favorited/locked group centroids BEFORE writing/deleting so re-scans preserve identity!
    prev_preserved_centroids: dict[int, tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[str]]] = {}
    with db.read() as conn:
        v_fresh_pre = conn.execute(
            "SELECT primary_actress_id, primary_actress_locked FROM videos WHERE id = ?",
            (video_id,),
        ).fetchone()
        pre_locked_aid = int(v_fresh_pre["primary_actress_id"]) if (v_fresh_pre and v_fresh_pre["primary_actress_id"] and v_fresh_pre["primary_actress_locked"]) else None
        prev_rows = conn.execute(
            """
            SELECT fo.actress_id, fo.embedding, fo.emb_w600k, fo.emb_adaface, fo.aux_embedding, fo.aux_model_id
            FROM face_observations fo
            JOIN actresses a ON a.id = fo.actress_id
            WHERE fo.video_id = ? AND fo.actress_id IS NOT NULL
              AND (a.is_named = 1 OR a.is_favorite = 1 OR a.id = ? OR a.cover_locked = 1
                   OR a.reference_embedding IS NOT NULL
                   OR EXISTS (SELECT 1 FROM actress_exclusions e WHERE e.reason = 'manual_separation'
                              AND (e.actress_a = a.id OR e.actress_b = a.id)))
            """,
            (video_id, pre_locked_aid or -1),
        ).fetchall()
        by_prev_aid: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for pr in prev_rows:
            if not pr["embedding"]:
                continue
            by_prev_aid[int(pr["actress_id"])].append({
                "embedding": _bytes_to_emb(pr["embedding"]),
                "w600k": _bytes_to_emb(pr["emb_w600k"]) if pr["emb_w600k"] else None,
                "adaface": _bytes_to_emb(pr["emb_adaface"]) if pr["emb_adaface"] else None,
                "aux_embedding": _bytes_to_emb(pr["aux_embedding"]) if pr["aux_embedding"] else None,
                "aux_model_id": pr["aux_model_id"],
            })
        for p_aid, p_members in by_prev_aid.items():
            prev_preserved_centroids[p_aid] = _recompute_centroid(p_members)

    def _match_lgs_to_preserved_aids(
        locked_target: Optional[int],
    ) -> dict[int, int]:
        """Match newly extracted groups to identities with prior user input by embedding."""
        matched: dict[int, int] = {}
        used_aids: set[int] = set()
        candidates: list[tuple[float, int, int]] = []
        for lg in persisted_lgs:
            if not prev_preserved_centroids:
                break
            c_lg = _recompute_centroid(local_members[lg])
            for p_aid, c_prev in prev_preserved_centroids.items():
                sim, _ = _centroid_pair_sim(c_lg, c_prev)
                if sim >= 0.48:
                    candidates.append((sim + (0.04 if p_aid == locked_target else 0.0), lg, p_aid))
        candidates.sort(key=lambda x: x[0], reverse=True)
        for _score, lg, p_aid in candidates:
            if lg in matched or p_aid in used_aids:
                continue
            matched[lg] = p_aid
            used_aids.add(p_aid)
        # Only fall back to assigning rank 0 -> locked_target if no embedding matched locked_target and rank 0 is unmatched
        if locked_target is not None and locked_target not in used_aids and persisted_lgs:
            if persisted_lgs[0] not in matched and locked_target not in prev_preserved_centroids:
                matched[persisted_lgs[0]] = locked_target
        return matched

    # Scan-time SFace >= 0.96 dedup and cap at 16 views/group (keeps thumbnail/still observations)
    persisted_obs = _dedup_and_cap_obs(
        [o for o in observations if int(o["local_group"]) in persisted_lgs],
        max_per_group=16,
    )

    pre_cover_rels: dict[int, str] = {}
    pre_obs_rels: list[str] = []
    staged_written_rels: list[str] = []
    best_jpg_by_lg: dict[int, tuple[int, bytes]] = {}
    for lg in persisted_lgs:
        lg_obs = [o for o in persisted_obs if int(o["local_group"]) == lg]
        if not lg_obs:
            continue
        best_obs = max(lg_obs, key=lambda o: face_quality_score(o))
        jpg = _encode_crop_jpg(best_obs["aligned_bgr"])
        best_jpg_by_lg[lg] = (id(best_obs), jpg)
        fname = f"crop_v{video_id}_g{lg}_{scan_id}.jpg"
        written = write_profile_asset(
            crop_dir / fname,
            jpg,
            profile=profile,
            preview_key=preview_key,
            aad_label=f"crop:{fname}",
            fsync=False,
        )
        rel_w = written.relative_to(config_store.profile_dir(profile)).as_posix()
        pre_cover_rels[lg] = rel_w
        staged_written_rels.append(rel_w)

    for idx, o in enumerate(persisted_obs):
        if cancel_check and cancel_check():
            for rw in staged_written_rels:
                _safe_unlink_profile_asset(config_store, profile, rw)
            return {"video_id": video_id, "skipped": True, "cancelled": True, "face_detections": 0}
        lg = int(o["local_group"])
        if lg in best_jpg_by_lg and best_jpg_by_lg[lg][0] == id(o):
            jpg = best_jpg_by_lg[lg][1]
        else:
            jpg = _encode_crop_jpg(o["aligned_bgr"])
        fname = f"obs_v{video_id}_{idx}_{scan_id}.jpg"
        written = write_profile_asset(
            crop_dir / fname,
            jpg,
            profile=profile,
            preview_key=preview_key,
            aad_label=f"crop:{fname}",
            fsync=False,
        )
        rel_w = written.relative_to(config_store.profile_dir(profile)).as_posix()
        pre_obs_rels.append(rel_w)
        staged_written_rels.append(rel_w)

    # Persist into DB cleanly in a short transaction (preserving locked manual assignments, existing names,
    # and saved 'frame' observations when the original video drive is offline!)
    created_groups = 0
    old_crop_rels_to_prune: list[str] = []
    unused_pre_covers: list[str] = []
    with db.tx() as conn:
        # Re-read locked assignment fresh inside db.tx() so concurrent manual lock is never clobbered
        v_fresh = conn.execute(
            "SELECT primary_actress_id, primary_actress_locked FROM videos WHERE id = ?",
            (video_id,),
        ).fetchone()
        locked_aid = int(v_fresh["primary_actress_id"]) if (v_fresh and v_fresh["primary_actress_id"] and v_fresh["primary_actress_locked"]) else None
        preserved_map = _match_lgs_to_preserved_aids(locked_aid)

        prev_actress_ids = {
            int(r[0])
            for r in conn.execute(
                "SELECT DISTINCT actress_id FROM face_observations WHERE video_id = ? AND actress_id IS NOT NULL AND source_kind != 'reference'",
                (video_id,),
            ).fetchall()
        }
        # Only replace evidence from sources we successfully rescanned.
        # A missing attachment on an online video is a deliberate removal.
        retained = ["reference"]
        if not video_online:
            retained.append("frame")
        if sheet_error is not None or (not video_online and not sheet_scanned_now):
            retained.append("sheet_tile")
        placeholders = ",".join("?" for _ in retained)
        replaced = f"video_id = ? AND source_kind NOT IN ({placeholders})"
        args = (video_id, *retained)
        old_crop_rels = [
            str(r[0]) for r in conn.execute(
                f"SELECT crop_asset_rel FROM face_observations WHERE {replaced} AND crop_asset_rel IS NOT NULL", args
            )
        ]
        old_pins = _pins_before_rescan(conn, video_id)
        conn.execute(f"DELETE FROM face_observations WHERE {replaced}", args)
        _prune_replaced_frame_pairs(conn, video_id)

        if sheet_scanned_now and current_sheet_sig:
            conn.execute(
                """
                INSERT OR REPLACE INTO sheet_scan_cache (video_id, sheet_path, sheet_sig, status, face_count, error, scanned_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    sheet_path_field,
                    current_sheet_sig,
                    "unreadable" if sheet_error else "ok",
                    sheet_faces_found,
                    sheet_error,
                    now,
                ),
            )

        local_to_actress: dict[int, int] = {}
        for lg in persisted_lgs:
            if lg in offline_lg_to_aid:
                local_to_actress[lg] = offline_lg_to_aid[lg]
                if lg in pre_cover_rels:
                    unused_pre_covers.append(pre_cover_rels[lg])
            elif lg in preserved_map:
                local_to_actress[lg] = preserved_map[lg]
                if lg in pre_cover_rels:
                    unused_pre_covers.append(pre_cover_rels[lg])
            else:
                cover_rel = pre_cover_rels.get(lg)
                if not cover_rel:
                    continue
                cur = conn.execute(
                    """
                    INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, female_prob, created_at, updated_at)
                    VALUES (NULL, 0, 0, ?, 'scan', 0, ?, ?, ?)
                    """,
                    (cover_rel, lg_role_mean.get(lg), now, now),
                )
                local_to_actress[lg] = int(cur.lastrowid)
                created_groups += 1

        for o, crop_rel in zip(persisted_obs, pre_obs_rels):
            aid = local_to_actress.get(int(o["local_group"]))
            if aid is None:
                continue
            conn.execute(
                """
                INSERT INTO face_observations (
                    video_id, actress_id, source_kind, source_ref, sheet_sig, frame_key,
                    crop_asset_rel, bbox_json, det_score, sharpness, pose_yaw, pose_pitch,
                    embedding, aux_embedding, aux_model_id,
                    emb_w600k, emb_adaface, fiqa_quality, occlusion_score, female_prob, detector_kind, tracklet_id,
                    within_video_margin, eligible_cross_video, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    aid,
                    o["source_kind"],
                    o["source_ref"],
                    o["sheet_sig"],
                    o["frame_key"],
                    crop_rel,
                    json.dumps(o["bbox"]),
                    float(o["det_score"]),
                    float(o["sharpness"]),
                    float(o["pose_yaw"]),
                    float(o["pose_pitch"]),
                    _emb_to_bytes(o["embedding"]),
                    _emb_to_bytes(o["aux_embedding"]) if o.get("aux_embedding") is not None else None,
                    o.get("aux_model_id"),
                    _emb_to_bytes(o["w600k"]) if o.get("w600k") is not None else None,
                    _emb_to_bytes(o["adaface"]) if o.get("adaface") is not None else None,
                    float(o["fiqa_quality"]) if o.get("fiqa_quality") is not None else None,
                    float(o["occlusion_score"]) if o.get("occlusion_score") is not None else None,
                    float(o["female_prob"]) if o.get("female_prob") is not None else None,
                    o.get("detector_kind"),
                    o.get("tracklet_id"),
                    float(o.get("within_video_margin", 1.0)),
                    int(o.get("eligible_cross_video", True)),
                    now,
                ),
            )
            if o.get("appearance") is not None:
                try:
                    conn.execute(
                        "UPDATE face_observations SET appearance_blob = ? WHERE video_id = ? AND frame_key = ? AND crop_asset_rel = ?",
                        (appearance_to_bytes(o.get("appearance")), video_id, o.get("frame_key"), crop_rel),
                    )
                except Exception:
                    pass

        _restore_rescanned_pins(conn, video_id, old_pins)
        # Record same-frame exclusions between persisted groups
        for lg_a, lg_b in local_same_frame:
            a_id = local_to_actress.get(lg_a)
            b_id = local_to_actress.get(lg_b)
            if a_id and b_id and a_id != b_id:
                p_a, p_b = _canon_pair(a_id, b_id)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at)
                    VALUES (?, ?, 'same_frame', ?, ?)
                    """,
                    (p_a, p_b, video_id, now),
                )

        conn.execute(
            """
            UPDATE videos
            SET face_scanned_sig = ?, face_scanned_review_mode = ?, updated_at = ?
            WHERE id = ?
            """,
            (video_sig, review_flag, now, video_id),
        )
        _recompute_primary_actresses(
            conn,
            filter_male_costars=filter_male_costars,
            video_ids={video_id},
            actress_ids=set(local_to_actress.values()) | prev_actress_ids or None,
        )

        # Clean up previous auto-generated unnamed actress records left orphaned by this rescan
        orphans = prev_actress_ids - set(local_to_actress.values())
        for old_aid in orphans:
            row_old = conn.execute(
                "SELECT is_named, is_favorite, reference_embedding, cover_asset_rel FROM actresses WHERE id = ? AND cover_locked = 0",
                (old_aid,),
            ).fetchone()
            if not row_old or row_old["is_named"] or row_old["is_favorite"] or row_old["reference_embedding"]:
                continue
            has_vid = conn.execute("SELECT 1 FROM videos WHERE primary_actress_id = ? LIMIT 1", (old_aid,)).fetchone()
            has_obs = conn.execute("SELECT 1 FROM face_observations WHERE actress_id = ? LIMIT 1", (old_aid,)).fetchone()
            if not has_vid and not has_obs:
                if row_old["cover_asset_rel"]:
                    old_crop_rels.append(str(row_old["cover_asset_rel"]))
                conn.execute("DELETE FROM video_actress_appearances WHERE actress_id = ?", (old_aid,))
                conn.execute("DELETE FROM actress_exclusions WHERE actress_a = ? OR actress_b = ?", (old_aid, old_aid))
                conn.execute("DELETE FROM actresses WHERE id = ?", (old_aid,))
                cleanup_orphaned_borderline_suggestions(conn)

        # Prune superseded crop files and unused pre-encoded cover files in batched IN queries
        new_crop_set = (set(pre_cover_rels.values()) - set(unused_pre_covers)) | set(pre_obs_rels)
        candidates_to_prune = (set(old_crop_rels) | set(unused_pre_covers)) - new_crop_set
        old_crop_rels_to_prune = _batch_filter_unreferenced_crops(conn, candidates_to_prune)

    for rel_old in old_crop_rels_to_prune:
        _safe_unlink_profile_asset(config_store, profile, rel_old)

    try:
        refresh_thumbnails_from_face_scan(
            db=db,
            config_store=config_store,
            face_engine=face_engine,
            profile=profile,
            preview_key=preview_key,
            video_row=video_row,
        )
    except Exception:
        pass

    return {
        "video_id": video_id,
        "skipped": False,
        "face_detections": len(observations),
        "sheet_faces": sheet_faces_found,
        "sheet_error": sheet_error,
        "created_groups": created_groups,
    }


def _dedup_and_cap_obs(obs_list: list[dict[str, Any]], max_per_group: int = 16) -> list[dict[str, Any]]:
    """Deduplicate near-identical shots (SFace >= 0.96) and cap views per local group, preserving thumb/still."""
    if len(obs_list) <= max_per_group:
        # Still group-check for exact duplicates
        pass
    by_lg: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for o in obs_list:
        by_lg[int(o["local_group"])].append(o)
    kept_all: list[dict[str, Any]] = []
    for lg in sorted(by_lg.keys()):
        group = by_lg[lg]
        # Rank so thumbnails/stills and highest quality (FIQA/occlusion/pose/sharpness) faces win dedup & cap
        group_sorted = sorted(
            group,
            key=lambda o: (
                2 if o["source_kind"] == "thumbnail" else (1 if o["source_kind"] == "still" else 0),
                face_quality_score(o),
            ),
            reverse=True,
        )
        kept: list[dict[str, Any]] = []
        for cand in group_sorted:
            is_anchor = cand["source_kind"] in ("thumbnail", "still")
            if not is_anchor:
                emb_c = cand["embedding"]
                if any(float(np.dot(emb_c, prev["embedding"])) >= DEDUP_SHOT_COSINE for prev in kept):
                    continue
            if len(kept) < max_per_group or is_anchor:
                kept.append(cand)
        kept_all.extend(kept)
    return kept_all


def _recompute_primary_actresses(
    conn: Any,
    *,
    filter_male_costars: bool = True,
    video_ids: Optional[set[int]] = None,
    actress_ids: Optional[set[int]] = None,
) -> int:
    """Recompute exclusive primary actress per unlocked video; supports scoped bulk updates."""
    now = time.time()

    # 1. Refresh actresses.female_prob FIRST with a single grouped query (no 3x correlated subqueries!)
    if actress_ids is not None:
        aid_list = sorted(int(a) for a in actress_ids if a is not None)
        if aid_list:
            for start in range(0, len(aid_list), 400):
                chunk = aid_list[start:start + 400]
                ph = ",".join("?" for _ in chunk)
                avg_rows = conn.execute(
                    f"""
                    SELECT actress_id, AVG(female_prob) AS avg_fp
                    FROM face_observations
                    WHERE actress_id IN ({ph}) AND female_prob IS NOT NULL
                    GROUP BY actress_id
                    """,
                    chunk,
                ).fetchall()
                cur_rows = conn.execute(
                    f"SELECT id, female_prob FROM actresses WHERE id IN ({ph})",
                    chunk,
                ).fetchall()
                cur_fp_map = {int(r["id"]): r["female_prob"] for r in cur_rows}
                updates = []
                for ar in avg_rows:
                    aid_k = int(ar["actress_id"])
                    new_fp = float(ar["avg_fp"])
                    old_fp = cur_fp_map.get(aid_k)
                    if old_fp is None or abs(float(old_fp) - new_fp) > 1e-6:
                        updates.append((new_fp, aid_k))
                if updates:
                    conn.executemany("UPDATE actresses SET female_prob = ? WHERE id = ?", updates)
    else:
        avg_rows = conn.execute(
            """
            SELECT fo.actress_id, AVG(fo.female_prob) AS avg_fp, a.female_prob AS old_fp
            FROM face_observations fo
            JOIN actresses a ON a.id = fo.actress_id
            WHERE fo.female_prob IS NOT NULL
            GROUP BY fo.actress_id
            """
        ).fetchall()
        updates = [
            (float(r["avg_fp"]), int(r["actress_id"]))
            for r in avg_rows
            if r["old_fp"] is None or abs(float(r["old_fp"]) - float(r["avg_fp"])) > 1e-6
        ]
        if updates:
            conn.executemany("UPDATE actresses SET female_prob = ? WHERE id = ?", updates)

    # 2. Fetch target videos
    if video_ids is not None:
        vid_list = sorted(int(v) for v in video_ids if v is not None and int(v) > 0)
        if not vid_list:
            return 0
        rows = []
        for start in range(0, len(vid_list), 400):
            chunk = vid_list[start:start + 400]
            ph = ",".join("?" for _ in chunk)
            rows.extend(
                conn.execute(
                    f"""
                    SELECT v.id, v.primary_actress_id, v.primary_actress_locked
                    FROM videos v
                    WHERE v.id IN ({ph}) AND v.probe_status = 'ok' AND v.is_missing = 0
                    """,
                    chunk,
                ).fetchall()
            )
    else:
        rows = conn.execute(
            """
            SELECT v.id, v.primary_actress_id, v.primary_actress_locked
            FROM videos v
            WHERE v.probe_status = 'ok' AND v.is_missing = 0
            """
        ).fetchall()

    if not rows:
        return 0

    # 3. Single bulk GROUP BY aggregation across target videos (fixes LIKE '%_b%' -> INSTR('_b') > 0!)
    by_video: dict[int, list[Any]] = defaultdict(list)
    if video_ids is not None:
        target_vids = [int(r["id"]) for r in rows]
        for start in range(0, len(target_vids), 400):
            chunk = target_vids[start:start + 400]
            ph = ",".join("?" for _ in chunk)
            for orow in conn.execute(
                f"""
                SELECT fo.video_id, fo.actress_id, COUNT(*) AS cnt,
                       SUM(
                           CASE WHEN fo.source_kind = 'thumbnail' THEN 1.5 ELSE 1.0 END
                           * CASE WHEN INSTR(fo.frame_key, '_b') > 0 THEN 0.35 ELSE 1.0 END
                           * fo.det_score
                           * CASE WHEN fo.occlusion_score IS NOT NULL AND fo.occlusion_score < 0.85
                                  THEN MAX(0.35, fo.occlusion_score / 0.85) ELSE 1.0 END
                       ) AS weight,
                       AVG(COALESCE(fo.female_prob, a.female_prob)) AS avg_fprob,
                       MAX(COALESCE(fo.eligible_cross_video, 1)) AS has_eligible,
                       MAX(CASE WHEN fo.detector_kind LIKE 'scrfd%' THEN 1 ELSE 0 END) AS has_scrfd
                FROM face_observations fo
                LEFT JOIN actresses a ON a.id = fo.actress_id
                WHERE fo.video_id IN ({ph}) AND fo.actress_id IS NOT NULL
                GROUP BY fo.video_id, fo.actress_id
                """,
                chunk,
            ).fetchall():
                by_video[int(orow["video_id"])].append(orow)
    else:
        for orow in conn.execute(
            """
            SELECT fo.video_id, fo.actress_id, COUNT(*) AS cnt,
                   SUM(
                       CASE WHEN fo.source_kind = 'thumbnail' THEN 1.5 ELSE 1.0 END
                       * CASE WHEN INSTR(fo.frame_key, '_b') > 0 THEN 0.35 ELSE 1.0 END
                       * fo.det_score
                       * CASE WHEN fo.occlusion_score IS NOT NULL AND fo.occlusion_score < 0.85
                              THEN MAX(0.35, fo.occlusion_score / 0.85) ELSE 1.0 END
                   ) AS weight,
                   AVG(COALESCE(fo.female_prob, a.female_prob)) AS avg_fprob,
                   MAX(COALESCE(fo.eligible_cross_video, 1)) AS has_eligible,
                   MAX(CASE WHEN fo.detector_kind LIKE 'scrfd%' THEN 1 ELSE 0 END) AS has_scrfd
            FROM face_observations fo
            LEFT JOIN actresses a ON a.id = fo.actress_id
            WHERE fo.actress_id IS NOT NULL
            GROUP BY fo.video_id, fo.actress_id
            """
        ).fetchall():
            by_video[int(orow["video_id"])].append(orow)

    # A second pass over an unchanged library should leave appearances untouched.
    # Scope the comparison exactly like the election, including locked empty rows.
    current: dict[tuple[int, int], tuple[int, float, int]] = {}
    query = ("SELECT video_id, actress_id, is_primary, confidence, observation_count "
             "FROM video_actress_appearances")
    if video_ids is None:
        for vid, aid, primary, weight, count in conn.execute(
            query + " JOIN videos v ON v.id = video_id WHERE v.probe_status = 'ok' AND v.is_missing = 0"
        ):
            current[vid, aid] = (primary, weight, count)
    else:
        for start in range(0, len(target_vids), 400):
            chunk = target_vids[start:start + 400]
            ph = ",".join("?" for _ in chunk)
            for vid, aid, primary, weight, count in conn.execute(query + f" WHERE video_id IN ({ph})", chunk):
                current[vid, aid] = (primary, weight, count)

    ins_apps: list[tuple[int, int, int, float, int]] = []
    upd_vids: list[tuple[Optional[int], float, int]] = []

    def _keep_appearance(vid: int, aid: int, primary: int, weight: float, count: int) -> None:
        if current.pop((vid, aid), None) != (primary, weight, count):
            ins_apps.append((vid, aid, primary, weight, count))

    for vr in rows:
        vid = int(vr["id"])
        obs_rows = by_video.get(vid, [])
        has_any_eligible = any(int(r["has_eligible"] or 0) > 0 for r in obs_rows)
        candidates: list[tuple[int, float, int, int]] = []
        locked = bool(vr["primary_actress_locked"])
        current_primary = int(vr["primary_actress_id"]) if vr["primary_actress_id"] is not None else None
        for r in obs_rows:
            if has_any_eligible and not r["has_eligible"]:
                continue
            weight = float(r["weight"] or 0.0)
            fp = r["avg_fprob"]
            floor = 0.50 if r["has_scrfd"] or (fp is not None and fp >= 0.55) else 0.65
            if weight < floor:
                continue
            # Evaluate the detector-specific floor before ranking. A higher
            # scoring but under-threshold track must not hide a valid one.
            tier = 1 if fp is not None and fp >= 0.55 else (-1 if fp is not None and fp <= 0.28 else 0)
            candidates.append((tier, weight, int(r["cnt"]), -int(r["actress_id"])))

        chosen = current_primary if locked else None
        if candidates and not locked:
            prefer_female = filter_male_costars and any(tier == 1 for tier, *_ in candidates)
            best = max(candidates, key=lambda x: (not prefer_female or x[0] >= 0, x[1], x[2], x[3]))
            chosen = -best[3]

        seen_primary = False
        for r in obs_rows:
            aid = int(r["actress_id"])
            primary = int(aid == chosen)
            seen_primary |= bool(primary)
            _keep_appearance(vid, aid, primary, round(float(r["weight"] or 0.0), 3), int(r["cnt"]))
        if locked and current_primary is not None and not seen_primary:
            _keep_appearance(vid, current_primary, 1, 1.0, 0)
        if not locked and chosen != current_primary:
            upd_vids.append((chosen, now, vid))

    if current:
        conn.executemany("DELETE FROM video_actress_appearances WHERE video_id = ? AND actress_id = ?", list(current))
    if ins_apps:
        conn.executemany(
            """
            INSERT OR REPLACE INTO video_actress_appearances (video_id, actress_id, is_primary, confidence, observation_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            ins_apps,
        )
    if upd_vids:
        conn.executemany(
            "UPDATE videos SET primary_actress_id = ?, updated_at = ? WHERE id = ?",
            upd_vids,
        )

    return len(rows)


def merge_actress_records(
    conn: Any,
    winner_id: int,
    absorbed_id: int,
    *,
    is_manual: bool = False,
) -> dict[str, Any]:
    """Merge `absorbed_id` into `winner_id` while preserving aliases, favorites, manual covers, and exclusions."""
    if winner_id == absorbed_id:
        return {"winner_id": winner_id, "absorbed_id": absorbed_id, "merged": False}

    w_row = conn.execute("SELECT * FROM actresses WHERE id = ?", (winner_id,)).fetchone()
    a_row = conn.execute("SELECT * FROM actresses WHERE id = ?", (absorbed_id,)).fetchone()
    if not w_row or not a_row:
        raise KeyError("Actress not found for merge")
    if not is_manual:
        # A user can separate or rename records while the graph or vision review is running.
        if (w_row["is_named"] and a_row["is_named"]
                and (w_row["name"] or "").strip().casefold() != (a_row["name"] or "").strip().casefold()):
            return {"winner_id": winner_id, "absorbed_id": absorbed_id, "merged": False}
        if conn.execute(
            "SELECT 1 FROM actress_exclusions WHERE actress_a = ? AND actress_b = ? LIMIT 1",
            _canon_pair(winner_id, absorbed_id),
        ).fetchone():
            return {"winner_id": winner_id, "absorbed_id": absorbed_id, "merged": False}

    now = time.time()
    # Preserve favorite if either was favorited; preserve name/alias cleanly
    merged_fav = int(bool(w_row["is_favorite"]) or bool(a_row["is_favorite"]))
    merged_name = w_row["name"] or a_row["name"]
    merged_named = int(bool(merged_name))
    # Preserve locked manual cover from either record (prefer winner when both locked or neither locked)
    if a_row["cover_locked"] and not w_row["cover_locked"] and a_row["cover_asset_rel"]:
        merged_cover = a_row["cover_asset_rel"]
        merged_cover_src = a_row["cover_source"]
        merged_cover_locked = 1
    else:
        merged_cover = w_row["cover_asset_rel"] if (w_row["cover_locked"] or w_row["cover_asset_rel"]) else a_row["cover_asset_rel"]
        merged_cover_src = w_row["cover_source"] if (w_row["cover_locked"] or w_row["cover_asset_rel"]) else a_row["cover_source"]
        merged_cover_locked = int(bool(w_row["cover_locked"]) or (not w_row["cover_asset_rel"] and bool(a_row["cover_locked"])))

    # If both had different names during an explicit MANUAL merge, preserve absorbed name as an alias!
    if is_manual and w_row["name"] and a_row["name"] and w_row["name"].lower() != a_row["name"].lower():
        conn.execute(
            "INSERT OR IGNORE INTO actress_aliases (actress_id, alias) VALUES (?, ?)",
            (winner_id, a_row["name"]),
        )

    # Transfer aliases
    for al in conn.execute("SELECT alias FROM actress_aliases WHERE actress_id = ?", (absorbed_id,)).fetchall():
        conn.execute(
            "INSERT OR IGNORE INTO actress_aliases (actress_id, alias) VALUES (?, ?)",
            (winner_id, al["alias"]),
        )

    # Both manual entry points teach the same label, including corrections of an earlier separation.
    # Record it before moving observations and before remapping the rest of the review queue.
    if is_manual and _table_exists(conn, "borderline_suggestions"):
        a, b = _canon_pair(winner_id, absorbed_id)
        prior = conn.execute(
            "SELECT reason, status, crop_a, crop_b FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
            (a, b),
        ).fetchone()
        review = prior if prior and prior["status"] in ("pending", "skipped") else None
        evidence = _review_evidence(
            conn, a, b, review["reason"] if review else "manual_merge",
            review["crop_a"] if review else None, review["crop_b"] if review else None,
        )
        conn.execute(
            """
            INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at, resolved_at)
            VALUES (?, ?, 0, ?, 'same', ?, ?)
            ON CONFLICT(actress_a, actress_b) DO UPDATE SET
                reason = excluded.reason, status = 'same', resolved_at = excluded.resolved_at
            """,
            (a, b, evidence, now, now),
        )

    # Transfer observations, videos, and appearances
    # When manually merging two actresses, lock all constituent videos so auto-grouping preserves the decision.
    if is_manual:
        conn.execute(
            "UPDATE videos SET primary_actress_locked = 1, updated_at = ? WHERE primary_actress_id IN (?, ?)",
            (now, winner_id, absorbed_id),
        )
    conn.execute("UPDATE face_observations SET actress_id = ? WHERE actress_id = ?", (winner_id, absorbed_id))
    conn.execute("UPDATE videos SET primary_actress_id = ?, updated_at = ? WHERE primary_actress_id = ?", (winner_id, now, absorbed_id))

    # Transfer exclusions from absorbed_id -> winner_id (avoiding self-exclusion; if manual merge, clear separation between the pair)
    if is_manual:
        p_a, p_b = _canon_pair(winner_id, absorbed_id)
        conn.execute(
            "DELETE FROM actress_exclusions WHERE actress_a = ? AND actress_b = ? AND reason = 'manual_separation'",
            (p_a, p_b),
        )
    excl_rows = conn.execute(
        "SELECT actress_a, actress_b, reason, video_id, created_at FROM actress_exclusions WHERE actress_a = ? OR actress_b = ?",
        (absorbed_id, absorbed_id),
    ).fetchall()
    for er in excl_rows:
        other = int(er["actress_b"]) if int(er["actress_a"]) == absorbed_id else int(er["actress_a"])
        if other == winner_id:
            continue
        p_a, p_b = _canon_pair(winner_id, other)
        conn.execute(
            "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, ?, ?, ?)",
            (p_a, p_b, er["reason"], er["video_id"], er["created_at"]),
        )

    merged_ref_asset = w_row["reference_asset_rel"] or a_row["reference_asset_rel"]
    merged_ref_emb = w_row["reference_embedding"] or a_row["reference_embedding"]
    merged_aux_ref_emb = (
        w_row["aux_reference_embedding"]
        if (w_row["reference_embedding"] and w_row["aux_reference_embedding"])
        else (a_row["aux_reference_embedding"] if not w_row["reference_embedding"] else None)
    )
    merged_aux_ref_mid = (
        w_row["aux_reference_model_id"]
        if (w_row["reference_embedding"] and w_row["aux_reference_embedding"])
        else (a_row["aux_reference_model_id"] if not w_row["reference_embedding"] else None)
    )
    merged_ref_w600k = (
        w_row["ref_emb_w600k"]
        if (w_row["reference_embedding"] and w_row["ref_emb_w600k"])
        else (a_row["ref_emb_w600k"] if not w_row["reference_embedding"] else None)
    )
    merged_ref_ada = (
        w_row["ref_emb_adaface"]
        if (w_row["reference_embedding"] and w_row["ref_emb_adaface"])
        else (a_row["ref_emb_adaface"] if not w_row["reference_embedding"] else None)
    )
    fp_vals = [float(r["female_prob"]) for r in (w_row, a_row) if r["female_prob"] is not None]
    merged_fprob = round(float(sum(fp_vals) / len(fp_vals)), 4) if fp_vals else None

    conn.execute(
        """
        UPDATE actresses
        SET name = ?, is_named = ?, is_favorite = ?, cover_asset_rel = ?, cover_source = ?, cover_locked = ?,
            reference_asset_rel = ?, reference_embedding = ?, aux_reference_embedding = ?, aux_reference_model_id = ?,
            ref_emb_w600k = ?, ref_emb_adaface = ?, female_prob = ?, updated_at = ?
        WHERE id = ?
        """,
        (
            merged_name, merged_named, merged_fav, merged_cover, merged_cover_src, merged_cover_locked,
            merged_ref_asset, merged_ref_emb, merged_aux_ref_emb, merged_aux_ref_mid,
            merged_ref_w600k, merged_ref_ada, merged_fprob, now, winner_id,
        ),
    )
    if _table_exists(conn, "actress_anchor_faces"):
        conn.execute(
            "UPDATE OR IGNORE actress_anchor_faces SET actress_id = ? WHERE actress_id = ?",
            (winner_id, absorbed_id),
        )
        conn.execute("DELETE FROM actress_anchor_faces WHERE actress_id = ?", (absorbed_id,))
        extra = conn.execute(
            "SELECT id FROM actress_anchor_faces WHERE actress_id = ? ORDER BY id ASC",
            (winner_id,),
        ).fetchall()
        if len(extra) > MAX_PINNED_ANCHORS:
            for row in extra[MAX_PINNED_ANCHORS:]:
                conn.execute("DELETE FROM actress_anchor_faces WHERE id = ?", (int(row["id"]),))
    if _table_exists(conn, "actress_prototypes"):
        conn.execute("DELETE FROM actress_prototypes WHERE actress_id IN (?, ?)", (winner_id, absorbed_id))
    if _table_exists(conn, "borderline_suggestions"):
        # Keep a closed Same/Different/Skip row for the merged pair, and point every
        # other pending suggestion at the surviving winner.
        remap_borderline_after_merges(conn, [(winner_id, absorbed_id, 0.0)], {absorbed_id})
    conn.execute("DELETE FROM actresses WHERE id = ?", (absorbed_id,))
    cleanup_orphaned_borderline_suggestions(conn)
    try:
        from .review_ops import refresh_pending_scores_for_actress
        refresh_pending_scores_for_actress(conn, winner_id)
    except Exception:
        pass
    return {"winner_id": winner_id, "absorbed_id": absorbed_id, "merged": True}


def _prune_noise_and_orphan_actresses(conn: Any) -> int:
    """Remove unnamed, unfavorited, 0-video zombie groups (orphans or 1-tile unanchored sheet noise)."""
    rows = conn.execute(
        """
        SELECT a.id
        FROM actresses a
        WHERE a.is_named = 0
          AND a.is_favorite = 0
          AND a.cover_locked = 0
          AND a.reference_embedding IS NULL
          AND NOT EXISTS (SELECT 1 FROM videos v WHERE v.primary_actress_id = a.id)
          AND (
              NOT EXISTS (SELECT 1 FROM face_observations fo WHERE fo.actress_id = a.id)
              OR (
                  NOT EXISTS (SELECT 1 FROM face_observations fo WHERE fo.actress_id = a.id AND fo.eligible_cross_video = 1)
                  AND (SELECT COUNT(*) FROM face_observations fo WHERE fo.actress_id = a.id) <= 1
              )
          )
        """
    ).fetchall()
    pruned = 0
    for r in rows:
        aid = int(r[0])
        conn.execute("DELETE FROM face_observations WHERE actress_id = ?", (aid,))
        conn.execute("DELETE FROM video_actress_appearances WHERE actress_id = ?", (aid,))
        conn.execute("DELETE FROM actress_exclusions WHERE actress_a = ? OR actress_b = ?", (aid, aid))
        if _table_exists(conn, "actress_prototypes"):
            conn.execute("DELETE FROM actress_prototypes WHERE actress_id = ?", (aid,))
        conn.execute("DELETE FROM actresses WHERE id = ?", (aid,))
        cleanup_orphaned_borderline_suggestions(conn)
        pruned += 1
    return pruned


def _backfill_secondary_embeddings(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    face_engine: FaceEngine,
    profile: str,
    preview_key: Optional[bytes],
    progress_cb: Optional[Callable[[str, float, dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> tuple[Optional[str], int]:
    """Compute missing secondary AI face embeddings (`arcface-r100` or `clip-vit-b32`) from saved crops."""
    if not hasattr(face_engine, "active_secondary_model_info"):
        return None, 0
    aux_mid, _ = face_engine.active_secondary_model_info()
    if not aux_mid:
        return None, 0

    with db.read() as conn:
        pending_obs = conn.execute(
            """
            SELECT id, crop_asset_rel
            FROM face_observations
            WHERE actress_id IS NOT NULL
              AND crop_asset_rel IS NOT NULL
              AND (aux_embedding IS NULL OR aux_model_id IS NULL OR aux_model_id != ?)
            ORDER BY id
            """,
            (aux_mid,),
        ).fetchall()
        pending_refs = conn.execute(
            """
            SELECT id, reference_asset_rel
            FROM actresses
            WHERE reference_asset_rel IS NOT NULL
              AND (aux_reference_embedding IS NULL OR aux_reference_model_id IS NULL OR aux_reference_model_id != ?)
            ORDER BY id
            """,
            (aux_mid,),
        ).fetchall()

    total_todo = len(pending_obs) + len(pending_refs)
    if total_todo == 0:
        return aux_mid, 0

    updated = 0
    batch_size = 100
    for start in range(0, len(pending_obs), batch_size):
        if cancel_check and cancel_check():
            return aux_mid, updated
        chunk = pending_obs[start : start + batch_size]
        updates: list[tuple[bytes, str, int]] = []
        for r in chunk:
            rel = str(r["crop_asset_rel"])
            p = Path(rel)
            name = strip_encrypted_suffix(p.name)
            bgr = _load_bgr_from_profile_or_abs(config_store, profile, preview_key, rel, aad_hint=f"crop:{name}")
            if bgr is None:
                continue
            vec, mid = face_engine.embed_secondary(bgr)
            if vec is not None and mid == aux_mid:
                updates.append((_emb_to_bytes(vec), mid, int(r["id"])))
        if updates:
            with db.tx() as conn:
                conn.executemany(
                    "UPDATE face_observations SET aux_embedding = ?, aux_model_id = ? WHERE id = ?",
                    updates,
                )
            updated += len(updates)
        if progress_cb:
            frac = 0.02 + 0.18 * (min(total_todo, start + len(chunk)) / float(max(1, total_todo)))
            progress_cb(f"Computing secondary AI embeddings ({aux_mid})...", frac, {"aux_backfilled": updated})

    if pending_refs:
        ref_updates: list[tuple[bytes, str, int, str]] = []
        for r in pending_refs:
            if cancel_check and cancel_check():
                return aux_mid, updated
            rel = str(r["reference_asset_rel"])
            p = Path(rel)
            name = strip_encrypted_suffix(p.name)
            bgr = _load_bgr_from_profile_or_abs(config_store, profile, preview_key, rel, aad_hint=f"crop:{name}")
            if bgr is None:
                continue
            vec, mid = face_engine.embed_secondary(bgr)
            if vec is not None and mid == aux_mid:
                ref_updates.append((_emb_to_bytes(vec), mid, int(r["id"]), rel))
        if ref_updates:
            with db.tx() as conn:
                changed = conn.executemany(
                    "UPDATE actresses SET aux_reference_embedding = ?, aux_reference_model_id = ? "
                    "WHERE id = ? AND reference_asset_rel = ?",
                    ref_updates,
                )
                updated += changed.rowcount

    return aux_mid, updated


def _is_clean_saved_obs(o: dict[str, Any]) -> bool:
    """Return True when a saved face observation passes 0.30.1 SCRFD/YuNet detection, occlusion, sharpness, size & pose gates."""
    det_kind = str(o.get("detector_kind") or "yunet")
    min_det = 0.56 if det_kind.startswith("scrfd") else 0.76
    if float(o.get("det_score") or 0.0) < min_det:
        return False
    occ = o.get("occlusion_score")
    if occ is not None and float(occ) < 0.25:
        return False
    if float(o.get("sharpness") or 0.0) < 6.0:
        return False
    if abs(float(o.get("pose_yaw") or 0.0)) > 0.85 or abs(float(o.get("pose_pitch") or 0.0)) > 0.75:
        return False
    bbox_raw = o.get("bbox_json")
    if bbox_raw:
        try:
            bb = json.loads(bbox_raw) if isinstance(bbox_raw, str) else bbox_raw
            if isinstance(bb, list) and len(bb) >= 4 and min(float(bb[2]), float(bb[3])) < 36.0:
                return False
        except Exception:
            pass
    return True


def _stack_obs_key(ovs: list[dict[str, Any]], key: str) -> Optional[np.ndarray]:
    vecs = [o[key] for o in ovs if o.get(key) is not None]
    if not vecs:
        return None
    return np.stack(vecs, axis=0).astype(np.float32)


def _max_cross_sim(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return None
    return float(np.max(a @ b.T))


def _anchor_cross_sim(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return None
    return float(np.dot(_l2_normalize(np.mean(a, axis=0)), _l2_normalize(np.mean(b, axis=0))))


def _step_b_filename_corroborated(
    obs_a: list[dict[str, Any]],
    obs_b: list[dict[str, Any]],
    meta_a: tuple[str, str],
    meta_b: tuple[str, str],
    *,
    source_roots: Optional[set[str]] = None,
    sig_cache: Optional[dict[tuple[str, str], dict[str, Any]]] = None,
    enable_folder_assisted_grouping: bool = True,
    folder_coherent_max_min: Optional[float] = None,
    seq_exact_max_min: Optional[float] = None,
    adapter: Optional[dict[str, Any]] = None,
) -> bool:
    """Keep unnamed multi-video pairs that clustering would merge via filename/folder corroboration."""
    eff_folder_max_min = float(FOLDER_COHERENT_MAX_MIN if folder_coherent_max_min is None else folder_coherent_max_min)
    eff_seq_exact_max_min = float(SEQ_EXACT_MAX_MIN if seq_exact_max_min is None else seq_exact_max_min)
    clean_a = [o for o in obs_a if _is_clean_saved_obs(o)] or obs_a
    clean_b = [o for o in obs_b if _is_clean_saved_obs(o)] or obs_b
    _apply_ad = None
    if adapter and adapter.get("active"):
        try:
            from .grouping_adapter import apply_adapter_for_vec
            _apply_ad = apply_adapter_for_vec
        except Exception:
            _apply_ad = None

    def _adapt_stack(obs_pool: list[dict[str, Any]], key: str, space: str) -> Optional[np.ndarray]:
        mat = _stack_obs_key(obs_pool, key)
        if mat is None or _apply_ad is None or adapter is None:
            return mat
        rows = []
        for row in mat:
            try:
                rows.append(_apply_ad(row, adapter, space=space))
            except TypeError:
                rows.append(_apply_ad(row, adapter))
        return np.stack(rows, axis=0)

    sf_a = _adapt_stack(clean_a, "emb_vec", "sface")
    sf_b = _adapt_stack(clean_b, "emb_vec", "sface")
    if sf_a is None or sf_b is None:
        return False
    sf_max = float(np.max(sf_a @ sf_b.T))
    sf_anc = float(np.dot(_l2_normalize(np.mean(sf_a, axis=0)), _l2_normalize(np.mean(sf_b, axis=0))))

    w_a = _adapt_stack(clean_a, "w600k", "w600k")
    w_b = _adapt_stack(clean_b, "w600k", "w600k")
    ada_a = _adapt_stack(clean_a, "adaface", "adaface")
    ada_b = _adapt_stack(clean_b, "adaface", "adaface")
    w_max = _max_cross_sim(w_a, w_b)
    w_anc = _anchor_cross_sim(w_a, w_b)
    ada_max = _max_cross_sim(ada_a, ada_b)
    ada_anc = _anchor_cross_sim(ada_a, ada_b)

    if ada_max is not None and ada_anc is not None and ada_anc < 0.32 and sf_max < 0.72:
        return False
    if w_max is not None and w_anc is not None and w_anc < 0.34 and sf_max < 0.72:
        return False

    # Unboosted visual agreement: 512-D scores cannot lift a weak SFace pair over the floor.
    vis_scores = [sf_max]
    anc_scores = [sf_anc]
    if w_max is not None and w_anc is not None:
        vis_scores.append(float(w_max))
        anc_scores.append(float(w_anc))
    if ada_max is not None and ada_anc is not None:
        vis_scores.append(float(ada_max))
        anc_scores.append(float(ada_anc))
    if len(vis_scores) >= 2 and (min(vis_scores[1:]) < 0.46 or min(anc_scores[1:]) < 0.42):
        return False
    eff_max = min(vis_scores) if len(vis_scores) > 1 else sf_max
    eff_anc = min(anc_scores) if len(anc_scores) > 1 else sf_anc

    g1 = GroupProfile(
        group_id=1,
        embeddings=sf_a,
        qualities=np.ones(len(sf_a), dtype=np.float32),
        video_entries=(meta_a,),
        w600k_embeddings=w_a,
        adaface_embeddings=ada_a,
    )
    g2 = GroupProfile(
        group_id=2,
        embeddings=sf_b,
        qualities=np.ones(len(sf_b), dtype=np.float32),
        video_entries=(meta_b,),
        w600k_embeddings=w_b,
        adaface_embeddings=ada_b,
    )
    clue = compute_filename_pair_clue(g1, g2, sig_cache, source_roots=source_roots)
    if clue["seq_score"] >= 0.95 and eff_max >= eff_seq_exact_max_min and eff_anc >= SEQ_EXACT_ANCHOR_MIN:
        return True
    if 0.85 <= float(clue["seq_score"]) < 0.95 and eff_max >= SEQ_SIMILAR_MAX_MIN and eff_anc >= SEQ_SIMILAR_ANCHOR_MIN:
        return True
    if enable_folder_assisted_grouping and clue["folder_score"] >= 0.90 and eff_max >= eff_folder_max_min and eff_anc >= FOLDER_COHERENT_ANCHOR_MIN:
        return True
    if enable_folder_assisted_grouping and float(clue["pattern_score"]) >= 0.85:
        if clue["pattern_same_dir"] and eff_max >= PATTERN_SLOT_SAME_DIR_MAX_MIN and eff_anc >= PATTERN_SLOT_SAME_DIR_ANCHOR_MIN:
            return True
        if (not clue["pattern_same_dir"]) and eff_max >= PATTERN_SLOT_CROSS_DIR_MAX_MIN and eff_anc >= PATTERN_SLOT_CROSS_DIR_ANCHOR_MIN:
            return True
    if enable_folder_assisted_grouping and clue["cross_folder_label"] and eff_max >= CROSS_FOLDER_LABEL_MAX_MIN and eff_anc >= CROSS_FOLDER_LABEL_ANCHOR_MIN:
        return True
    return False


def _unnamed_group_outliers(
    by_video: dict[int, list[dict[str, Any]]],
    video_meta: dict[int, tuple[str, str]],
    locked_videos: set[int],
    cover_video: Optional[int],
    source_roots: set[str],
    obs_quality: Callable[[dict[str, Any]], float],
    cancel_check: Optional[Callable[[], bool]],
    *,
    enable_folder_assisted_grouping: bool = True,
    folder_coherent_max_min: Optional[float] = None,
    seq_exact_max_min: Optional[float] = None,
    adapter: Optional[dict[str, Any]] = None,
) -> tuple[int, list[int]]:
    """Test against the retained video first. Only an absent or isolated cover
    requires a search for the best-supported video in the group.
    """
    eff_seq_exact_max_min = float(SEQ_EXACT_MAX_MIN if seq_exact_max_min is None else seq_exact_max_min)
    use_ad = bool(adapter and adapter.get("active"))
    _apply_ad = None
    if use_ad:
        try:
            from .grouping_adapter import apply_adapter_for_vec
            _apply_ad = apply_adapter_for_vec
        except Exception:
            use_ad = False

    vids = sorted(by_video)
    n = len(vids)
    matrices: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, model in (("emb_vec", "sface"), ("adaface", "adaface"), ("w600k", "w600k"),
                       ("aux_vec", "arcface-r100"), ("aux_vec", "clip-vit-b32")):
        anchors: list[tuple[int, np.ndarray]] = []
        for i, vid in enumerate(vids):
            obs_pool = [o for o in by_video[vid] if _is_clean_saved_obs(o)] or by_video[vid]
            vecs = [o[key] for o in obs_pool if o.get(key) is not None
                    and (key != "aux_vec" or o.get("aux_model_id") == model)]
            if vecs:
                if use_ad and _apply_ad is not None and model in ("sface", "adaface", "w600k"):
                    try:
                        vecs = [_apply_ad(v, adapter, space=model) for v in vecs]
                    except TypeError:
                        vecs = [_apply_ad(v, adapter) for v in vecs]
                anchor = vecs[0] if len(vecs) == 1 else _l2_normalize(np.mean(vecs, axis=0))
                anchors.append((i, anchor))
        if len(anchors) >= 2:
            mat = np.zeros((n, len(anchors[0][1])), dtype=np.float32)
            present = np.zeros(n, dtype=bool)
            for i, anchor in anchors:
                mat[i], present[i] = anchor, True
            matrices[model] = (mat, present)

    sig_cache: dict[tuple[str, str], dict[str, Any]] = {}
    sf = matrices["sface"][0]

    def _compatible(indices: np.ndarray) -> np.ndarray:
        if cancel_check and cancel_check():
            raise _GroupingCancelled
        sims = sf[indices] @ sf.T
        ok = sims >= 0.55
        veto = np.zeros_like(ok)
        agreed = np.zeros_like(ok)
        possible_filename = sims >= min(eff_seq_exact_max_min, SEQ_EXACT_ANCHOR_MIN) - 1e-6
        for model, floor, ceiling in (("adaface", 0.32, 0.72), ("w600k", 0.34, 0.72),
                                      ("arcface-r100", 0.36, 0.68), ("clip-vit-b32", 0.72, 0.65)):
            if model not in matrices:
                continue
            mat, present = matrices[model]
            shared = present[indices, None] & present[None, :]
            cross = mat[indices] @ mat.T
            veto |= shared & (cross < floor) & (sims < ceiling)
            if model != "clip-vit-b32":
                # Aligned with clustering floors so strong 512-D matches don't split-merge churn.
                ok |= shared & (((cross >= 0.50) & (sims >= 0.42)) | (cross >= 0.60))
            if model in ("adaface", "w600k"):
                support = shared & (cross >= 0.48)
                ok |= agreed & support & (sims >= 0.44)
                agreed |= support
                possible_filename |= shared & (cross >= min(eff_seq_exact_max_min, SEQ_EXACT_ANCHOR_MIN) - 1e-6)
        ok &= ~veto
        ok[np.arange(len(indices)), indices] = True
        for row, col in zip(*np.nonzero(possible_filename & ~ok & ~veto)):
            a, b = _canon_pair(vids[indices[row]], vids[col])
            ok[row, col] = _step_b_filename_corroborated(
                by_video[a], by_video[b], video_meta[a], video_meta[b],
                source_roots=source_roots, sig_cache=sig_cache,
                enable_folder_assisted_grouping=enable_folder_assisted_grouping,
                folder_coherent_max_min=folder_coherent_max_min,
                seq_exact_max_min=seq_exact_max_min,
                adapter=adapter,
            )
        return ok

    # Multiple manually assigned videos may depict quite different poses.
    # A direct match to any one of them is sufficient. Never chain via an outlier.
    block = 128
    if locked_videos:
        locked = np.array([i for i, vid in enumerate(vids) if vid in locked_videos])
        keep = np.zeros(n, dtype=bool)
        for start in range(0, len(locked), block):
            keep |= _compatible(locked[start:start + block]).any(axis=0)
            if keep.all():
                break
        pivot = int(locked[0])
    else:
        pivot = vids.index(cover_video) if cover_video is not None else 0
        keep = _compatible(np.array([pivot]))[0]
        # Search for the true majority identity whenever the cover sits in a minority (< 50%).
        if not keep.all() and (cover_video is None or int(keep.sum()) * 2 < n):
            # Avoid allocating several N x N matrices. Retain just the winning
            # compatibility row and its degree and break ties by total quality.
            best = (int(keep.sum()), sum(obs_quality(o) for o in by_video[vids[pivot]])) if cover_video else (0, 0.0)
            for start in range(0, n, block):
                rows = _compatible(np.arange(start, min(n, start + block)))
                degrees = rows.sum(axis=1)
                top = int(degrees.max())
                if top < best[0] or (top == 1 and cover_video is not None):
                    continue
                for offset in np.flatnonzero(degrees == top):
                    idx = start + int(offset)
                    rank = (top, sum(obs_quality(o) for o in by_video[vids[idx]]))
                    if rank > best:
                        best, pivot, keep = rank, idx, rows[offset].copy()
                if top == n:
                    break
    return vids[pivot], [vid for i, vid in enumerate(vids) if not keep[i]]


class _GroupingCancelled(Exception):
    """Unwind an incomplete saved-face audit so its database transaction rolls back."""


def _audit_and_separate_misgrouped_videos(
    conn: Any,
    cancel_check: Optional[Callable[[], bool]] = None,
    *,
    enable_folder_assisted_grouping: bool = True,
    folder_coherent_max_min: Optional[float] = None,
    seq_exact_max_min: Optional[float] = None,
    adapter: Optional[dict[str, Any]] = None,
) -> dict[str, int]:
    """0.24.0 Self-healing audit: separate misgrouped unlocked videos & co-stars BEFORE re-clustering.

    Handles:
    A) Within-video cross-costar decontamination on unlocked videos where old relaxed tracking merged
       distinct faces from separate frames under one actress_id.
    B) Unnamed, unfavorited, non-reference multi-video groups: ejects visual outliers, while keeping
       filename/folder-corroborated pairs that clustering is allowed to merge.
    C) Named, favorited, or reference-faced actresses: checks unlocked videos against a fixed ground-truth
       anchor (reference face -> locked videos -> cover seed) and ejects mismatched videos into separate
       unnamed groups so they can re-group with their real actress (while preserving manual locks).
    D) Rebuilds `same_frame` exclusions for touched videos (preserving `manual_separation`).
    """
    now = time.time()
    touched_videos: set[int] = set()
    groups_split = 0
    videos_rechecked = 0
    named_ejected = 0
    source_roots: set[str] = {
        os.path.normcase(os.path.normpath(str(r["path"])))
        for r in conn.execute("SELECT path FROM sources").fetchall()
        if r["path"]
    }

    def _obs_q(o: dict[str, Any]) -> float:
        src_w = 1.15 if o.get("source_kind") in ("thumbnail", "sheet_tile") else 1.0
        fq = o.get("fiqa_quality")
        if fq is not None and float(fq) > 0.0:
            return float(fq) * src_w
        return max(0.05, float(o.get("det_score") or 0.5)) * (1.0 + math.log1p(max(0.0, float(o.get("sharpness") or 0.0)))) * src_w

    def _avg_fprob(obs_items: list[dict[str, Any]]) -> Optional[float]:
        vals = [float(o["female_prob"]) for o in obs_items if o.get("female_prob") is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    def _clone_manual_separations(from_aid: int, to_aid: int) -> None:
        mrows = conn.execute(
            "SELECT actress_a, actress_b, reason, video_id, created_at FROM actress_exclusions WHERE reason IN ('manual_separation', 'vision_veto') AND (actress_a = ? OR actress_b = ?)",
            (from_aid, from_aid),
        ).fetchall()
        for mr in mrows:
            other = int(mr["actress_b"]) if int(mr["actress_a"]) == from_aid else int(mr["actress_a"])
            if other == to_aid:
                continue
            pa, pb = _canon_pair(to_aid, other)
            conn.execute(
                "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (pa, pb, mr["reason"], mr["video_id"], mr["created_at"]),
            )

    def _move_video_obs_to_new_actress(
        vid: int,
        from_aid: int,
        obs_list: list[dict[str, Any]],
        *,
        clone_manual_seps: bool = True,
    ) -> int:
        clean_o = [o for o in obs_list if _is_clean_saved_obs(o)]
        pick_pool = clean_o if clean_o else obs_list
        best_o = max(pick_pool, key=_obs_q)
        cur = conn.execute(
            """
            INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, female_prob, created_at, updated_at)
            VALUES (NULL, 0, 0, ?, 'scan', 0, ?, ?, ?)
            """,
            (best_o.get("crop_asset_rel"), _avg_fprob(obs_list), now, now),
        )
        new_aid = int(cur.lastrowid)
        if clone_manual_seps:
            _clone_manual_separations(from_aid, new_aid)
        conn.execute(
            "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'",
            (new_aid, vid, from_aid),
        )
        conn.execute(
            "UPDATE videos SET primary_actress_id = ?, updated_at = ? WHERE id = ? AND COALESCE(primary_actress_locked, 0) = 0 AND primary_actress_id = ?",
            (new_aid, now, vid, from_aid),
        )
        _transfer_frame_exclusions(conn, vid, from_aid, new_aid, now)
        return new_aid

    # --- Step A: Within-video cross-costar decontamination on unlocked videos ---
    all_obs_rows = conn.execute(
        """
        SELECT fo.id, fo.video_id, fo.actress_id, fo.source_kind, fo.frame_key,
               fo.embedding, fo.aux_embedding, fo.aux_model_id,
               fo.emb_w600k, fo.emb_adaface, fo.fiqa_quality, fo.occlusion_score,
               fo.female_prob, fo.detector_kind,
               fo.det_score, fo.sharpness,
               fo.pose_yaw, fo.pose_pitch, fo.bbox_json, fo.crop_asset_rel, fo.eligible_cross_video
        FROM face_observations fo
        JOIN videos v ON v.id = fo.video_id
        WHERE fo.actress_id IS NOT NULL
          AND fo.eligible_cross_video = 1
          AND fo.source_kind != 'reference'
          AND (COALESCE(v.primary_actress_locked, 0) = 0 OR fo.actress_id IS NOT v.primary_actress_id)
        ORDER BY fo.video_id, fo.actress_id, fo.id
        """
    ).fetchall()

    def _decode_observation(r: Any) -> dict[str, Any]:
        d = dict(r)
        d["emb_vec"] = _bytes_to_emb(d["embedding"])
        d["embedding"] = d["emb_vec"]
        d["aux_vec"] = _bytes_to_emb(d["aux_embedding"]) if d.get("aux_embedding") else None
        d["aux_embedding"] = d["aux_vec"]
        d["w600k"] = _bytes_to_emb(d["emb_w600k"]) if d.get("emb_w600k") else None
        d["adaface"] = _bytes_to_emb(d["emb_adaface"]) if d.get("emb_adaface") else None
        return d

    def _pair_512_veto(o: dict[str, Any], cluster: list[dict[str, Any]], sf_max: float) -> bool:
        if o.get("adaface") is not None:
            dom_ada = [dm["adaface"] for dm in cluster if dm.get("adaface") is not None]
            if dom_ada and max(float(np.dot(o["adaface"], av)) for av in dom_ada) < 0.32 and sf_max < 0.72:
                return True
        if o.get("w600k") is not None:
            dom_w = [dm["w600k"] for dm in cluster if dm.get("w600k") is not None]
            if dom_w and max(float(np.dot(o["w600k"], wv)) for wv in dom_w) < 0.34 and sf_max < 0.72:
                return True
        mid = o.get("aux_model_id")
        if _is_metric_512_model(mid) and o.get("aux_vec") is not None:
            dom_arcs = [dm["aux_vec"] for dm in cluster if dm.get("aux_model_id") == mid and dm.get("aux_vec") is not None]
            if dom_arcs and max(float(np.dot(o["aux_vec"], av)) for av in dom_arcs) < _metric_512_veto_floor(mid) and sf_max < 0.68:
                return True
        return False

    def _pair_512_match(o: dict[str, Any], cluster: list[dict[str, Any]]) -> bool:
        if o.get("adaface") is not None:
            dom_ada = [dm["adaface"] for dm in cluster if dm.get("adaface") is not None]
            if dom_ada and max(float(np.dot(o["adaface"], av)) for av in dom_ada) >= 0.50:
                return True
        if o.get("w600k") is not None:
            dom_w = [dm["w600k"] for dm in cluster if dm.get("w600k") is not None]
            if dom_w and max(float(np.dot(o["w600k"], wv)) for wv in dom_w) >= 0.48:
                return True
        return False

    def _model_veto(mid: str, anc: float, mx: float, mx_s: float) -> bool:
        if mid == "clip-vit-b32":
            return mx < 0.72 and anc < 0.68 and mx_s < 0.65
        if _is_metric_512_model(mid):
            floor = _metric_512_veto_floor(mid)
            limit = 0.72 if mid in ("adaface-ir101", "arcface-w600k") else 0.68
            return anc < floor and mx < floor + 0.08 and mx_s < limit
        return False

    # A sharper co-star should not take the identity of an uploaded reference.
    references = {
        int(r["id"]): {
            "embedding": _bytes_to_emb(r["reference_embedding"]),
            "w600k": _bytes_to_emb(r["ref_emb_w600k"]) if r["ref_emb_w600k"] else None,
            "adaface": _bytes_to_emb(r["ref_emb_adaface"]) if r["ref_emb_adaface"] else None,
            "aux_embedding": _bytes_to_emb(r["aux_reference_embedding"]) if r["aux_reference_embedding"] else None,
            "aux_model_id": r["aux_reference_model_id"],
        }
        for r in conn.execute(
            "SELECT id, reference_embedding, ref_emb_w600k, ref_emb_adaface, aux_reference_embedding, "
            "aux_reference_model_id FROM actresses WHERE reference_embedding IS NOT NULL"
        ) if r["reference_embedding"]
    }
    # The query is sorted by video and owner. Decode only multi-view tracks
    # and release their arrays before processing the next one.
    for (vid, aid), track_rows in groupby(all_obs_rows, key=lambda r: (int(r["video_id"]), int(r["actress_id"]))):
        if cancel_check and cancel_check():
            raise _GroupingCancelled
        raw_track = list(track_rows)
        if len(raw_track) < 2:
            continue
        va_obs = [_decode_observation(r) for r in raw_track]
        clean_va = [o for o in va_obs if _is_clean_saved_obs(o)]
        seed_pool = clean_va if clean_va else va_obs
        seed_obs = max(seed_pool, key=_obs_q)
        if aid in references:
            reference = references[aid]
            score, _, candidate = max(
                ((_obs_dual_sim(o, reference), _obs_q(o), o) for o in seed_pool),
                key=lambda item: item[:2],
            )
            if score >= 0.48:
                seed_obs = candidate
        dom_cluster = [seed_obs]
        for o in sorted(va_obs, key=_obs_q, reverse=True):
            if o["id"] == seed_obs["id"]:
                continue
            fk_o = o.get("frame_key")
            # Same-frame co-star in a real frame (not unsuffixed legacy window) cannot be same person as dom_cluster
            if _is_distinct_frame(fk_o) and any(dm.get("frame_key") == fk_o for dm in dom_cluster):
                continue
            sim_dom = max(float(np.dot(o["emb_vec"], dm["emb_vec"])) for dm in dom_cluster)
            arc_veto = _pair_512_veto(o, dom_cluster, sim_dom)
            if (sim_dom >= STEP_A_KEEP_COS or _pair_512_match(o, dom_cluster)) and not arc_veto:
                dom_cluster.append(o)
        dom_ids = {o["id"] for o in dom_cluster}
        dom_frames = {o.get("frame_key") for o in dom_cluster if _is_distinct_frame(o.get("frame_key"))}

        incoherent = [
            o for o in va_obs
            if o["id"] not in dom_ids
        ]
        # Separate same-frame co-stars vs genuine incoherent tracks (same-frame co-stars also get split out!)
        if not incoherent:
            continue

        same_frame_costars = [o for o in incoherent if o.get("frame_key") in dom_frames]
        other_incoherent = [o for o in incoherent if o.get("frame_key") not in dom_frames]
        to_eject: list[dict[str, Any]] = []
        if same_frame_costars:
            to_eject.extend(same_frame_costars)
        if other_incoherent:
            max_sim_inc = max(
                max(float(np.dot(o["emb_vec"], dm["emb_vec"])) for dm in dom_cluster)
                for o in other_incoherent
            )
            has_arc_veto = any(_pair_512_veto(o, dom_cluster, max_sim_inc) for o in other_incoherent)
            if len(other_incoherent) >= 2 or max_sim_inc < 0.20 or has_arc_veto:
                to_eject.extend(other_incoherent)
        if not to_eject:
            continue

        # A single frame may contain several co-stars. Don't collapse them into one
        # new identity and rely on a later auto-group to separate them again.
        tracks: list[list[dict[str, Any]]] = []
        for o in sorted(to_eject, key=_obs_q, reverse=True):
            fk = o.get("frame_key")
            best_track = None
            best_sim = -1.0
            for track in tracks:
                if _is_distinct_frame(fk) and any(m.get("frame_key") == fk for m in track):
                    continue
                if _roles_contradict(o.get("female_prob"), _mean_role_prob(track)):
                    continue
                sim = max(float(np.dot(o["emb_vec"], m["emb_vec"])) for m in track)
                if sim > best_sim and (sim >= STEP_A_KEEP_COS or _pair_512_match(o, track)) and not _pair_512_veto(o, track, sim):
                    best_track, best_sim = track, sim
            if best_track is None:
                tracks.append([o])
            else:
                best_track.append(o)
        for track in tracks:
            cur = conn.execute(
                """
                INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, female_prob, created_at, updated_at)
                VALUES (NULL, 0, 0, ?, 'scan', 0, ?, ?, ?)
                """,
                (track[0].get("crop_asset_rel"), _avg_fprob(track), now, now),
            )
            conn.executemany("UPDATE face_observations SET actress_id = ? WHERE id = ?",
                             [(int(cur.lastrowid), int(o["id"])) for o in track])
            groups_split += 1
        touched_videos.add(vid)

    # B/C use the updated owners, so drop the previous observation buffers now.
    del all_obs_rows, references
    actress_rows = conn.execute("SELECT * FROM actresses ORDER BY id").fetchall()
    bulk_obs_rows = conn.execute(
        """
        SELECT fo.id, fo.video_id, fo.actress_id, fo.embedding, fo.aux_embedding, fo.aux_model_id,
               fo.emb_w600k, fo.emb_adaface, fo.fiqa_quality, fo.occlusion_score,
               fo.female_prob, fo.detector_kind,
               fo.det_score, fo.sharpness, fo.pose_yaw, fo.pose_pitch, fo.bbox_json,
               fo.source_kind, fo.crop_asset_rel,
               v.thumbnail_rel, v.path AS video_path, v.filename AS video_filename,
               CASE WHEN v.primary_actress_locked = 1 AND fo.actress_id = v.primary_actress_id
                    THEN 1 ELSE 0 END AS is_locked
        FROM face_observations fo
        JOIN videos v ON v.id = fo.video_id
        WHERE fo.actress_id IS NOT NULL AND fo.eligible_cross_video = 1 AND fo.source_kind != 'reference'
        ORDER BY fo.actress_id, fo.video_id, fo.id
        """
    ).fetchall()
    bulk_obs_by_aid: dict[int, list[Any]] = defaultdict(list)
    for br in bulk_obs_rows:
        bulk_obs_by_aid[int(br["actress_id"])].append(br)
    del bulk_obs_rows
    bulk_aliases_by_aid: dict[int, list[str]] = defaultdict(list)
    for alr in conn.execute("SELECT actress_id, alias FROM actress_aliases").fetchall():
        if alr["alias"]:
            bulk_aliases_by_aid[int(alr["actress_id"])].append(str(alr["alias"]))

    for ar in actress_rows:
        if cancel_check and cancel_check():
            raise _GroupingCancelled
        aid = int(ar["id"])
        is_protected_identity = bool(ar["is_named"] or ar["is_favorite"] or ar["reference_embedding"] or ar["cover_locked"])

        rows = bulk_obs_by_aid.pop(aid, [])
        if not rows or (rows[0]["video_id"] == rows[-1]["video_id"] and not ar["reference_embedding"]):
            continue

        named_terms: list[str] = []
        if ar["is_named"]:
            if ar["name"]:
                named_terms.append(str(ar["name"]))
            named_terms.extend(bulk_aliases_by_aid.get(aid, ()))

        by_video: dict[int, list[dict[str, Any]]] = defaultdict(list)
        video_meta: dict[int, tuple[str, str]] = {}
        locked_videos: set[int] = set()
        for r in rows:
            vid = int(r["video_id"])
            if int(r["is_locked"] or 0) == 1:
                locked_videos.add(vid)
            if vid not in video_meta:
                vp = str(r["video_path"] or "")
                vfn = str(r["video_filename"] or Path(vp).name)
                video_meta[vid] = (os.path.normcase(str(Path(vp).parent)) if vp else "", vfn)
            by_video[vid].append(_decode_observation(r))

        unlocked_vids = sorted(v for v in by_video.keys() if v not in locked_videos)
        if not unlocked_vids:
            continue

        cover_rel = ar["cover_asset_rel"]

        def _find_cover_video(vids_map: dict[int, list[dict[str, Any]]]) -> Optional[int]:
            if not cover_rel:
                return None
            for v_id, ovs in vids_map.items():
                if any(o.get("crop_asset_rel") == cover_rel or o.get("thumbnail_rel") == cover_rel for o in ovs):
                    return v_id
            m_cv = re.search(r"crop_v(\d+)_", str(cover_rel))
            if m_cv:
                cand_vid = int(m_cv.group(1))
                if cand_vid in vids_map:
                    return cand_vid
            return None

        # Step B compares each video directly with a retained identity.
        if not is_protected_identity:
            kept_vid, to_separate = _unnamed_group_outliers(
                by_video, video_meta, locked_videos, _find_cover_video(by_video),
                source_roots, _obs_q, cancel_check,
                enable_folder_assisted_grouping=enable_folder_assisted_grouping,
                folder_coherent_max_min=folder_coherent_max_min,
                seq_exact_max_min=seq_exact_max_min,
                adapter=adapter,
            )
            if not to_separate:
                continue

            if kept_vid is not None and not ar["cover_locked"]:
                k_obs = by_video[kept_vid]
                k_clean = [o for o in k_obs if _is_clean_saved_obs(o)] or k_obs
                best_k = max(k_clean, key=_obs_q)
                if best_k.get("crop_asset_rel"):
                    conn.execute(
                        "UPDATE actresses SET cover_asset_rel = ?, updated_at = ? WHERE id = ?",
                        (best_k["crop_asset_rel"], now, aid),
                    )

            for sep_vid in to_separate:
                _move_video_obs_to_new_actress(sep_vid, aid, by_video[sep_vid], clone_manual_seps=True)
                groups_split += 1
                videos_rechecked += 1
            if kept_vid is not None:
                videos_rechecked += 1
            continue

        # --- Step C: Named, favorited, portrait-locked or reference-faced actresses ---
        # Build a FIXED ground-truth anchor (reference face -> locked videos -> cover seed) and eject
        # any unlocked outlier videos into fresh unnamed groups for clean re-grouping.
        # Keep each backbone independent. A missing crop on one video must not
        # disable a valid match or a contradiction for every other video.
        _apply_ad_c = None
        if adapter and adapter.get("active"):
            try:
                from .grouping_adapter import apply_adapter_for_vec
                _apply_ad_c = apply_adapter_for_vec
            except Exception:
                _apply_ad_c = None
        _mid_to_space = {"sface": "sface", "adaface-ir101": "adaface", "arcface-w600k": "w600k"}

        vid_models: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        for vid, obs_v in by_video.items():
            used_v = [o for o in obs_v if _is_clean_saved_obs(o)] or obs_v
            models: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for mid, key in (("sface", "emb_vec"), ("adaface-ir101", "adaface"),
                             ("arcface-w600k", "w600k"), ("arcface-r100", "aux_vec"),
                             ("clip-vit-b32", "aux_vec")):
                subset = [o for o in used_v if o.get(key) is not None
                          and (key != "aux_vec" or o.get("aux_model_id") == mid)]
                if subset:
                    sp_c = _mid_to_space.get(mid)
                    vecs_c = []
                    for o in subset:
                        v_c = o[key]
                        if _apply_ad_c is not None and adapter is not None and sp_c:
                            try:
                                v_c = _apply_ad_c(v_c, adapter, space=sp_c)
                            except TypeError:
                                v_c = _apply_ad_c(v_c, adapter)
                        vecs_c.append(v_c)
                    mat = np.stack(vecs_c)
                    q = np.array([_obs_q(o) for o in subset], dtype=np.float32)
                    models[mid] = (_l2_normalize(q @ mat), mat)
            vid_models[vid] = models

        seed_vid: Optional[int] = None
        gt_vids_set = set(locked_videos)
        if not locked_videos and not ar["reference_embedding"]:
            seed_vid = _find_cover_video(by_video)
            if seed_vid is None or (len(by_video) >= 3 and not ar["cover_locked"] and ar["cover_source"] == "scan"):
                # An automatic portrait can be an atypical pose. Choose a central
                # view from its visual neighborhood, without moving the portrait.
                vids = sorted(by_video)
                anchors = np.stack([vid_models[v]["sface"][0] for v in vids])
                center = _l2_normalize(anchors.mean(axis=0))
                proximity = anchors @ center
                if seed_vid is not None:
                    cover_idx = vids.index(seed_vid)
                    near = anchors @ anchors[cover_idx] >= CHAIN_FLOOR_COS
                    near[cover_idx] = True
                    proximity[~near] = -np.inf
                # Bound the search even for a performer with thousands of videos.
                pool = np.argsort(-proximity, kind="stable")[:64]
                pool = pool[np.isfinite(proximity[pool])]
                if not len(pool):
                    # An invalid cached vector cannot justify splitting this identity.
                    continue
                scores = anchors[pool] @ anchors.T
                # Count direct support at the same floor used below for a
                # single-view candidate against the chosen seed.
                degrees = np.count_nonzero(scores >= 0.56, axis=1)
                best = max(range(len(pool)), key=lambda i: (
                    degrees[i], proximity[pool[i]], sum(_obs_q(o) for o in by_video[vids[pool[i]]])
                ))
                proposal = vids[pool[best]]
                if seed_vid is None:
                    seed_vid = proposal
                elif proposal != seed_vid and degrees[best] > len(vids) // 2:
                    # A majority in SFace alone must not relocate the identity
                    # to a co-star rejected by a shared auxiliary model.
                    a, b = vid_models[seed_vid], vid_models[proposal]
                    sf_max = float(np.max(a["sface"][1] @ b["sface"][1].T))
                    if not any(
                        _model_veto(mid, float(np.dot(a[mid][0], b[mid][0])),
                                    float(np.max(a[mid][1] @ b[mid][1].T)), sf_max)
                        for mid in a.keys() & b.keys() if mid != "sface"
                    ):
                        seed_vid = proposal
            gt_vids_set.add(seed_vid)

        seeds: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
        if ar["reference_embedding"]:
            for mid, key in (("sface", "reference_embedding"), ("adaface-ir101", "ref_emb_adaface"),
                             ("arcface-w600k", "ref_emb_w600k"), (ar["aux_reference_model_id"], "aux_reference_embedding")):
                if mid and ar[key] and mid not in seeds:
                    vec = _bytes_to_emb(ar[key])
                    sp_c = _mid_to_space.get(mid)
                    if _apply_ad_c is not None and adapter is not None and sp_c:
                        try:
                            vec = _apply_ad_c(vec, adapter, space=sp_c)
                        except TypeError:
                            vec = _apply_ad_c(vec, adapter)
                    seeds[mid].append((vec, vec[None, :]))
        for vid in sorted(gt_vids_set):
            for mid, model in vid_models[vid].items():
                seeds[mid].append(model)
        gt_models = {
            mid: (_l2_normalize(np.mean([anchor for anchor, _ in parts], axis=0)),
                  np.concatenate([mat for _, mat in parts], axis=0))
            for mid, parts in seeds.items()
        }
        gt_ancestors: set[str] = set()
        gt_folder_labels: set[str] = set()
        gt_slots: set[str] = set()
        gt_norm_texts: list[str] = []
        for gv_id in gt_vids_set:
            if gv_id in video_meta:
                gdir, gfn = video_meta[gv_id]
                gsig = extract_filename_sequence_signature(gdir, gfn, source_roots=source_roots)
                for ap, lbl in gsig["folder_ancestors"]:
                    gt_ancestors.add(ap)
                    gt_folder_labels.add(lbl)
                gt_slots.update(gsig["pattern_slots"])
                if gsig["normalized_full"]:
                    gt_norm_texts.append(gsig["normalized_full"])

        trusted = sorted(gt_vids_set)
        pending: list[tuple[int, bool]] = []
        for vid in unlocked_vids:
            if seed_vid is not None and vid == seed_vid:
                continue
            similarities_by_model = {
                mid: (float(np.dot(anchor, gt_models[mid][0])), float(np.max(mat @ gt_models[mid][1].T)))
                for mid, (anchor, mat) in vid_models[vid].items() if mid in gt_models
            }
            anc_s, mx_s = similarities_by_model["sface"]
            eff_c_anc, eff_c_mx = anc_s, mx_s
            model_veto = arc_match = False
            paired_support = 0
            for mid, (anc, mx) in similarities_by_model.items():
                if _model_veto(mid, anc, mx, mx_s):
                    model_veto = True
                    break
                if _is_metric_512_model(mid):
                    if (anc >= 0.42 and mx >= 0.48 and mx_s >= 0.38) or (anc >= 0.50 and mx >= 0.58):
                        arc_match = True
                    paired_support += int(mx >= 0.44 and anc >= 0.38)
            arc_match = arc_match or (paired_support == 2 and mx_s >= 0.38)
            if model_veto:
                pending.append((vid, False))
                continue
            if (anc_s >= 0.52 and mx_s >= 0.56) or (mx_s >= 0.62 and anc_s >= 0.46) or arc_match:
                trusted.append(vid)
                continue
            name_corroborated = False
            folder_pattern_corroborated = False
            if vid in video_meta:
                ndir_v, nfn_v = video_meta[vid]
                vsig = extract_filename_sequence_signature(ndir_v, nfn_v, source_roots=source_roots)
                if named_terms and eff_c_mx >= NAME_MATCH_MAX_MIN and eff_c_anc >= NAME_MATCH_ANCHOR_MIN:
                    if any(_name_matches_text(nm, vsig["normalized_full"]) for nm in named_terms):
                        name_corroborated = True
                eff_fmax_c = float(FOLDER_COHERENT_MAX_MIN if folder_coherent_max_min is None else folder_coherent_max_min)
                if enable_folder_assisted_grouping and eff_c_mx >= eff_fmax_c and eff_c_anc >= FOLDER_COHERENT_ANCHOR_MIN:
                    v_ancs = {ap for ap, _lbl in vsig["folder_ancestors"]}
                    v_lbls = set(vsig["folder_labels"])
                    v_slots = set(vsig["pattern_slots"])
                    if (
                        (gt_ancestors and (v_ancs & gt_ancestors))
                        or (gt_slots and (v_slots & gt_slots))
                        or (gt_folder_labels and any(_name_matches_text(lbl, vsig["normalized_full"]) for lbl in gt_folder_labels))
                        or (v_lbls and any(_name_matches_text(lbl, gt_txt) for lbl in v_lbls for gt_txt in gt_norm_texts))
                    ):
                        folder_pattern_corroborated = True

            if not (name_corroborated or folder_pattern_corroborated):
                pending.append((vid, anc_s >= CHAIN_ORIG_ANCHOR_P10 and mx_s >= CHAIN_FLOOR_COS))

        # Only direct visual matches can support a borderline pose. Use one
        # distinct anchor per video. Rescued videos never vote for one another.
        gallery: list[np.ndarray] = []
        if pending:
            for v in trusted:
                anchor = vid_models[v]["sface"][0]
                if all(float(np.dot(anchor, vec)) < DEDUP_SHOT_COSINE for vec in gallery):
                    gallery.append(anchor)
                    if len(gallery) == MAX_EXEMPLARS_PER_GROUP:
                        break
        gallery_mat = np.stack(gallery) if len(gallery) >= 3 else None
        gallery_center = _l2_normalize(gallery_mat.mean(axis=0)) if gallery_mat is not None else None
        for vid, can_check in pending:
            if can_check and gallery_mat is not None and gallery_center is not None:
                anchor = vid_models[vid]["sface"][0]
                sims = gallery_mat @ anchor
                if (float(np.dot(gallery_center, anchor)) >= CENTROID_MNN_ANCHOR_MIN
                        and float(sims.max()) >= CENTROID_MNN_MAX_MIN
                        and np.count_nonzero(sims >= CENTROID_MNN_SECOND_MIN) >= 2):
                    continue
            # Never transfer a protected identity's manual separation to an outlier.
            _move_video_obs_to_new_actress(vid, aid, by_video[vid], clone_manual_seps=False)
            groups_split += 1
            videos_rechecked += 1
            named_ejected += 1

    # Step A moved only some observations. Add newly visible conflicts without
    # erasing original scan evidence whose exemplars were deduplicated or capped.
    for vid in sorted(touched_videos):
        _record_same_frame_pairs(conn, vid, conn.execute(
            "SELECT frame_key, actress_id FROM face_observations WHERE video_id = ?", (vid,)
        ), now)

    return {
        "groups_split": groups_split,
        "videos_rechecked": videos_rechecked,
        "named_ejected": named_ejected,
    }


def _consolidate_per_video_saved_evidence(
    conn: Any,
    actress_by_id: dict[int, dict[str, Any]],
    exclusions: set[tuple[int, int]],
    cancel_check: Optional[Callable[[], bool]] = None,
) -> int:
    """Combine each video's face-scan observations + screenshot-sheet observations BEFORE cross-video comparison.

    1) Re-evaluates unanchored `sheet_tile` observations (`eligible_cross_video=0`) against that video's
       total core tracks using dual-model similarity; if a sheet face clearly belongs to a video track,
       promotes it into that video's actress bundle so sheet + scan become one unified per-video profile.
    2) Consolidates fragmented unnamed, non-excluded same-video actress tracks that match under
       dual-model evidence across disjoint frames before comparing video profiles across the catalogue.
    """
    multi_video = {int(r[0]) for r in conn.execute(
        "SELECT actress_id FROM face_observations WHERE actress_id IS NOT NULL "
        "GROUP BY actress_id HAVING MIN(video_id) != MAX(video_id)"
    )}
    locked = {int(r[0]): int(r[1]) for r in conn.execute(
        "SELECT id, primary_actress_id FROM videos WHERE primary_actress_locked = 1 AND primary_actress_id IS NOT NULL"
    )}
    rows = conn.execute(
        """
        SELECT id, video_id, actress_id, source_kind, frame_key, embedding, aux_embedding, aux_model_id,
               emb_w600k, emb_adaface, female_prob, eligible_cross_video
        FROM face_observations
        WHERE actress_id IS NOT NULL
        ORDER BY video_id, id
        """
    )
    now = time.time()
    promoted_sheets = 0
    within_merges: list[tuple[int, int]] = []
    # Read one video at a time. Only tracks that compete need decoded embeddings.
    for vid, batch in groupby(rows, key=lambda r: int(r["video_id"])):
        if cancel_check and cancel_check():
            raise _GroupingCancelled
        vobs = [dict(r) for r in batch]
        if len({o["actress_id"] for o in vobs}) > 1:
            exclusions.update(_record_same_frame_pairs(conn, vid, vobs, now))
        by_aid: dict[int, list[dict[str, Any]]] = defaultdict(list)
        unanchored: list[dict[str, Any]] = []
        for o in vobs:
            if int(o["eligible_cross_video"]) == 1:
                by_aid[int(o["actress_id"])].append(o)
            elif o["source_kind"] == "sheet_tile":
                unanchored.append(o)
        if not by_aid or (len(by_aid) == 1 and not unanchored):
            continue

        def _protected(aid: int) -> bool:
            ar = actress_by_id.get(aid)
            return bool(not ar or ar.get("is_named") or ar.get("is_favorite") or ar.get("reference_embedding")
                        or ar.get("cover_locked") or aid == locked.get(vid))

        candidates = sorted(aid for aid in by_aid if aid not in multi_video and not _protected(aid))
        if not unanchored and len(candidates) < 2:
            continue
        for o in vobs:
            o["embedding"] = _bytes_to_emb(o["embedding"])
            o["aux_embedding"] = _bytes_to_emb(o["aux_embedding"]) if o.get("aux_embedding") else None
            o["w600k"] = _bytes_to_emb(o["emb_w600k"]) if o.get("emb_w600k") else None
            o["adaface"] = _bytes_to_emb(o["emb_adaface"]) if o.get("emb_adaface") else None
        cents = {aid: _recompute_centroid(members) for aid, members in by_aid.items()}
        roles = {aid: _mean_role_prob(members) for aid, members in by_aid.items()}
        frames = {aid: {m["frame_key"] for m in members if _is_distinct_frame(m["frame_key"])}
                  for aid, members in by_aid.items()}
        for sobs in unanchored:
            old = int(sobs["actress_id"])
            fk = sobs["frame_key"]
            scores: list[tuple[float, float, int]] = []
            for aid, members in by_aid.items():
                if fk in frames[aid] or _roles_contradict(sobs["female_prob"], roles[aid]):
                    continue
                sim = max(_obs_dual_sim(sobs, m) for m in members)
                scores.append((sim, _centroid_dual_sim(sobs, cents[aid]), aid))
            scores.sort(key=lambda x: x[0], reverse=True)
            if not scores or scores[0][0] < 0.48 or scores[0][1] < 0.43:
                continue
            best_sim, _, best_aid = scores[0]
            # Don't silently promote the runner-up if the best match was manually excluded.
            if best_aid != old and (_protected(old) or _canon_pair(old, best_aid) in exclusions):
                continue
            lead = best_sim - (scores[1][0] if len(scores) >= 2 else 0.0)
            if lead < SHEET_ANCHOR_LEAD_MARGIN:
                continue
            conn.execute(
                "UPDATE face_observations SET actress_id = ?, eligible_cross_video = 1, within_video_margin = ? WHERE id = ?",
                (best_aid, round(lead, 4), int(sobs["id"])),
            )
            sobs["actress_id"] = best_aid
            sobs["eligible_cross_video"] = 1
            by_aid[best_aid].append(sobs)
            cents[best_aid] = _recompute_centroid(by_aid[best_aid])
            roles[best_aid] = _mean_role_prob(by_aid[best_aid])
            if _is_distinct_frame(fk):
                frames[best_aid].add(fk)
                exclusions.update(_record_same_frame_pairs(conn, vid, (o for o in vobs if o["frame_key"] == fk), now))
            promoted_sheets += 1
        # Each candidate belongs to this video alone. Resolve its strongest
        # matches first, requiring direct support across every pair of tracks.
        # A weak bridge must never combine two unrelated co-stars.
        links: dict[tuple[int, int], float] = {}
        for a_i, a_j in combinations(candidates, 2):
            if (a_i, a_j) in exclusions or not frames[a_i].isdisjoint(frames[a_j]):
                continue
            if _roles_contradict(roles[a_i], roles[a_j]):
                continue
            cent_sim, _ = _centroid_pair_sim(cents[a_i], cents[a_j])
            if cent_sim < WITHIN_VIDEO_CONSOLIDATE_CENT:
                continue
            best = max(_obs_dual_sim(mi, mj) for mi in by_aid[a_i] for mj in by_aid[a_j])
            if best >= WITHIN_VIDEO_CONSOLIDATE_MIN:
                links[a_i, a_j] = (best + cent_sim) * 0.5

        tracks = {aid: {aid} for aid in candidates}
        for a_i, a_j in sorted(links, key=links.__getitem__, reverse=True):
            left, right = tracks[a_i], tracks[a_j]
            if left is right or not all(_canon_pair(a, b) in links for a in left for b in right):
                continue
            winner, absorbed = sorted((min(left), min(right)))
            within_merges.append((winner, absorbed))
            left.update(right)
            for aid in right:
                tracks[aid] = left

    merged_within = 0
    for winner, absorbed in within_merges:
        if cancel_check and cancel_check():
            raise _GroupingCancelled
        # merge_actress_records rechecks exclusions, including propagated ones.
        if merge_actress_records(conn, winner, absorbed, is_manual=False)["merged"]:
            merged_within += 1

    return promoted_sheets + merged_within


def _backfill_ensemble_embeddings(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    face_engine: FaceEngine,
    profile: str,
    preview_key: Optional[bytes],
    progress_cb: Optional[Callable[[str, float, dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Compute missing 512-D ensemble embeddings (W600K / AdaFace), FIQA occlusion, and age-free role prior
    directly from saved face crops (100% offline-capable!).
    """
    if not bool(getattr(config_store.config.ai, "face_ensemble_enabled", True)):
        return {"aux_model_id": None, "aux_backfilled": 0, "w600k_backfilled": 0, "adaface_backfilled": 0}
    aux_mid, _ = face_engine.active_secondary_model_info() if hasattr(face_engine, "active_secondary_model_info") else (None, None)
    if not hasattr(face_engine, "embed_ensemble_from_crop"):
        a_id, cnt = _backfill_secondary_embeddings(
            db=db, config_store=config_store, face_engine=face_engine,
            profile=profile, preview_key=preview_key, progress_cb=progress_cb, cancel_check=cancel_check,
        )
        return {"aux_model_id": a_id, "aux_backfilled": cnt, "w600k_backfilled": 0, "adaface_backfilled": 0}

    stack = face_engine.active_face_stack_info()
    if not stack.get("ensemble_enabled", True):
        return {"aux_model_id": None, "aux_backfilled": 0, "w600k_backfilled": 0, "adaface_backfilled": 0}
    need_w = bool(stack.get("w600k_ready"))
    need_a = bool(stack.get("adaface_ready"))
    need_occ = bool(stack.get("occluder_ready"))
    need_role = bool(stack.get("role_filter_ready"))
    # Native 512-D embeddings live in dedicated columns. Their aux columns
    # are intentionally NULL, even on a fully processed observation.
    legacy_aux = aux_mid if aux_mid in ("arcface-r100", "clip-vit-b32") else None
    if not (need_w or need_a or need_occ or need_role):
        if not legacy_aux:
            return {"aux_model_id": aux_mid, "aux_backfilled": 0, "w600k_backfilled": 0, "adaface_backfilled": 0}
        a_id, cnt = _backfill_secondary_embeddings(
            db=db, config_store=config_store, face_engine=face_engine,
            profile=profile, preview_key=preview_key, progress_cb=progress_cb, cancel_check=cancel_check,
        )
        return {"aux_model_id": a_id, "aux_backfilled": cnt, "w600k_backfilled": 0, "adaface_backfilled": 0}

    conds: list[str] = []
    if need_w:
        conds.append("emb_w600k IS NULL")
    if need_a:
        conds.append("emb_adaface IS NULL")
    if need_occ:
        conds.append("occlusion_score IS NULL")
    if need_role:
        conds.append("female_prob IS NULL")
    if legacy_aux:
        conds.append("(aux_embedding IS NULL OR aux_model_id IS NULL OR aux_model_id != ?)")

    params: list[Any] = [legacy_aux] if legacy_aux else []
    with db.read() as conn:
        pending_obs = conn.execute(
            f"""
            SELECT id, crop_asset_rel, det_score, sharpness, occlusion_score,
                   CASE WHEN aux_embedding IS NOT NULL THEN aux_model_id END AS saved_aux,
                   emb_w600k IS NULL AS miss_w,
                   emb_adaface IS NULL AS miss_a,
                   occlusion_score IS NULL AS miss_occ,
                   female_prob IS NULL AS miss_role
            FROM face_observations
            WHERE actress_id IS NOT NULL
              AND crop_asset_rel IS NOT NULL
              AND ({' OR '.join(conds)})
            ORDER BY id
            """,
            params,
        ).fetchall()

        ref_conds: list[str] = []
        if need_w:
            ref_conds.append("ref_emb_w600k IS NULL")
        if need_a:
            ref_conds.append("ref_emb_adaface IS NULL")
        if need_role:
            ref_conds.append("female_prob IS NULL")
        if legacy_aux:
            ref_conds.append("(aux_reference_embedding IS NULL OR aux_reference_model_id IS NULL OR aux_reference_model_id != ?)")
        pending_refs = (
            conn.execute(
                f"""
                SELECT id, reference_asset_rel,
                       CASE WHEN aux_reference_embedding IS NOT NULL THEN aux_reference_model_id END AS saved_aux,
                       ref_emb_w600k IS NULL AS miss_w,
                       ref_emb_adaface IS NULL AS miss_a,
                       female_prob IS NULL AS miss_role
                FROM actresses
                WHERE reference_asset_rel IS NOT NULL AND ({' OR '.join(ref_conds)})
                ORDER BY id
                """,
                params,
            ).fetchall()
            if ref_conds
            else []
        )

    total_todo = len(pending_obs) + len(pending_refs)
    if total_todo == 0:
        return {"aux_model_id": aux_mid, "aux_backfilled": 0, "w600k_backfilled": 0, "adaface_backfilled": 0}

    updated = 0
    w_cnt = 0
    a_cnt = 0

    def _legacy_embedding(row: Any, bgr: np.ndarray, ens: dict[str, Any]) -> tuple[Optional[bytes], Optional[str]]:
        if not legacy_aux or row["saved_aux"] == legacy_aux:
            return None, None
        vec, mid = ens.get("aux_embedding"), ens.get("aux_model_id")
        # The batch API handles native models only. A legacy identity model may
        # still be active alongside the occlusion or role model.
        if (vec is None or mid != legacy_aux) and hasattr(face_engine, "embed_secondary"):
            vec, mid = face_engine.embed_secondary(bgr)
        if vec is None or mid != legacy_aux:
            return None, None
        return _emb_to_bytes(vec), mid

    batch_size = 64
    for start in range(0, len(pending_obs), batch_size):
        if cancel_check and cancel_check():
            break
        chunk = pending_obs[start : start + batch_size]
        updates: list[tuple[Any, ...]] = []
        loaded_rows: list[Any] = []
        loaded_bgrs: list[np.ndarray] = []
        for r in chunk:
            rel = str(r["crop_asset_rel"])
            p = Path(rel)
            name = strip_encrypted_suffix(p.name)
            bgr = _load_bgr_from_profile_or_abs(config_store, profile, preview_key, rel, aad_hint=f"crop:{name}")
            if bgr is None:
                continue
            loaded_rows.append(r)
            loaded_bgrs.append(bgr)

        ens_results: Optional[list[dict[str, Any]]] = None
        if loaded_bgrs and hasattr(face_engine, "embed_ensemble_batch"):
            try:
                ens_results = face_engine.embed_ensemble_batch(
                    loaded_bgrs,
                    det_scores=[float(r["det_score"] or 0.85) for r in loaded_rows],
                    sharpnesses=[float(r["sharpness"] or 40.0) for r in loaded_rows],
                    need_w600k=[need_w and bool(r["miss_w"]) for r in loaded_rows],
                    need_adaface=[need_a and bool(r["miss_a"]) for r in loaded_rows],
                    need_occlusion=[need_occ and bool(r["miss_occ"]) for r in loaded_rows],
                    need_role=[need_role and bool(r["miss_role"]) for r in loaded_rows],
                    existing_occlusions=[float(r["occlusion_score"]) if r["occlusion_score"] is not None else None for r in loaded_rows],
                )
            except (TypeError, AttributeError):
                ens_results = None

        if ens_results is None:
            ens_results = []
            for r, bgr in zip(loaded_rows, loaded_bgrs):
                existing_occ = float(r["occlusion_score"]) if r["occlusion_score"] is not None else None
                try:
                    ens = face_engine.embed_ensemble_from_crop(
                        bgr,
                        det_score=float(r["det_score"] or 0.85),
                        sharpness=float(r["sharpness"] or 40.0),
                        need_w600k=need_w and bool(r["miss_w"]),
                        need_adaface=need_a and bool(r["miss_a"]),
                        need_occlusion=need_occ and bool(r["miss_occ"]),
                        need_role=need_role and bool(r["miss_role"]),
                        existing_occlusion=existing_occ,
                    )
                except TypeError:
                    ens = face_engine.embed_ensemble_from_crop(
                        bgr,
                        det_score=float(r["det_score"] or 0.85),
                        sharpness=float(r["sharpness"] or 40.0),
                        need_w600k=need_w and bool(r["miss_w"]),
                        need_adaface=need_a and bool(r["miss_a"]),
                        need_occlusion=need_occ and bool(r["miss_occ"]),
                        need_role=need_role and bool(r["miss_role"]),
                    )
                ens_results.append(ens)

        for r, bgr, ens in zip(loaded_rows, loaded_bgrs, ens_results):
            w_blob = _emb_to_bytes(ens["w600k"]) if ens.get("w600k") is not None else None
            a_blob = _emb_to_bytes(ens["adaface"]) if ens.get("adaface") is not None else None
            aux_blob, mid = _legacy_embedding(r, bgr, ens)
            if all(v is None for v in (w_blob, a_blob, aux_blob, ens.get("occlusion_score"), ens.get("female_prob"))):
                continue
            if w_blob is not None:
                w_cnt += 1
            if a_blob is not None:
                a_cnt += 1
            updates.append(
                (
                    w_blob,
                    a_blob,
                    ens.get("fiqa_quality"),
                    ens.get("occlusion_score"),
                    ens.get("female_prob"),
                    aux_blob,
                    mid,
                    int(r["id"]),
                )
            )
        if updates:
            with db.tx() as conn:
                conn.executemany(
                    """
                    UPDATE face_observations
                    SET emb_w600k = COALESCE(?, emb_w600k),
                        emb_adaface = COALESCE(?, emb_adaface),
                        fiqa_quality = COALESCE(?, fiqa_quality),
                        occlusion_score = COALESCE(?, occlusion_score),
                        female_prob = COALESCE(?, female_prob),
                        aux_embedding = COALESCE(?, aux_embedding),
                        aux_model_id = COALESCE(?, aux_model_id)
                    WHERE id = ?
                    """,
                    updates,
                )
            updated += len(updates)
        if progress_cb:
            frac = 0.02 + 0.20 * (min(total_todo, start + len(chunk)) / float(max(1, total_todo)))
            progress_cb(
                f"Computing 512-D face ensemble ({aux_mid or 'ensemble'})...",
                frac,
                {"aux_backfilled": updated, "w600k_backfilled": w_cnt, "adaface_backfilled": a_cnt},
            )

    if pending_refs:
        ref_updates: list[tuple[Any, ...]] = []
        for r in pending_refs:
            if cancel_check and cancel_check():
                break
            rel = str(r["reference_asset_rel"])
            p = Path(rel)
            name = strip_encrypted_suffix(p.name)
            bgr = _load_bgr_from_profile_or_abs(config_store, profile, preview_key, rel, aad_hint=f"crop:{name}")
            if bgr is None:
                continue
            ens = face_engine.embed_ensemble_from_crop(
                bgr,
                need_w600k=need_w and bool(r["miss_w"]),
                need_adaface=need_a and bool(r["miss_a"]),
                need_occlusion=False,
                need_role=need_role and bool(r["miss_role"]),
            )
            w_blob = _emb_to_bytes(ens["w600k"]) if ens.get("w600k") is not None else None
            a_blob = _emb_to_bytes(ens["adaface"]) if ens.get("adaface") is not None else None
            aux_blob, mid = _legacy_embedding(r, bgr, ens)
            if any(v is not None for v in (w_blob, a_blob, aux_blob, ens.get("female_prob"))):
                ref_updates.append((w_blob, a_blob, aux_blob, mid, ens.get("female_prob"), int(r["id"]), rel))
        if ref_updates:
            with db.tx() as conn:
                changed = conn.executemany(
                    """
                    UPDATE actresses
                    SET ref_emb_w600k = COALESCE(?, ref_emb_w600k),
                        ref_emb_adaface = COALESCE(?, ref_emb_adaface),
                        aux_reference_embedding = COALESCE(?, aux_reference_embedding),
                        aux_reference_model_id = COALESCE(?, aux_reference_model_id),
                        female_prob = COALESCE(?, female_prob)
                    WHERE id = ? AND reference_asset_rel = ?
                    """,
                    ref_updates,
                )
                updated += changed.rowcount

    return {
        "aux_model_id": aux_mid,
        "aux_backfilled": updated,
        "w600k_backfilled": w_cnt,
        "adaface_backfilled": a_cnt,
    }


def auto_group_saved_faces(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    profile: str,
    preview_key: Optional[bytes],
    face_engine: Optional[FaceEngine] = None,
    vision_reviewer: Optional[Any] = None,
    progress_cb: Optional[Callable[[str, float, dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    save_index: bool = True,
) -> dict[str, Any]:
    """0.30.1 full visual ensemble + per-backbone AS-Norm + constrained graph clustering. Works 100% offline!"""
    ai_cfg = config_store.config.ai
    use_vision = bool(ai_cfg.use_vision_for_faces)
    review_mode = ai_cfg.review_mode
    enable_asnorm = bool(getattr(ai_cfg, "enable_asnorm_graph_clustering", True))
    enable_folder_assisted = bool(getattr(ai_cfg, "enable_folder_assisted_grouping", True))
    filter_male_costars = bool(getattr(ai_cfg, "filter_male_costars", True))

    active_aux_id: Optional[str] = None
    aux_backfilled = 0
    w600k_backfilled = 0
    adaface_backfilled = 0
    stack_info: Optional[dict[str, Any]] = None
    if face_engine is not None:
        if hasattr(face_engine, "active_face_stack_info"):
            stack_info = face_engine.active_face_stack_info()
        bf = _backfill_ensemble_embeddings(
            db=db,
            config_store=config_store,
            face_engine=face_engine,
            profile=profile,
            preview_key=preview_key,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        active_aux_id = bf["aux_model_id"]
        aux_backfilled = int(bf["aux_backfilled"])
        w600k_backfilled = int(bf["w600k_backfilled"])
        adaface_backfilled = int(bf["adaface_backfilled"])

    def _cancelled_summary() -> dict[str, Any]:
        return {
            "cancelled": True,
            "face_detections": 0,
            "groups_examined": 0,
            "groups_merged": 0,
            "groups_split": 0,
            "videos_rechecked": 0,
            "named_outliers_ejected": 0,
            "videos_reassigned": 0,
            "groups_pruned": 0,
            "videos_displayed": 0,
            "passes": 0,
            "vision_calls": 0,
            "used_vision_review": False,
            "secondary_face_model": active_aux_id,
            "aux_backfilled": aux_backfilled,
            "w600k_backfilled": w600k_backfilled,
            "adaface_backfilled": adaface_backfilled,
            "asnorm_rescued": 0,
            "asnorm_suppressed": 0,
            "asnorm_enabled": enable_asnorm,
            "face_ensemble_stack": stack_info,
        }

    from .grouping_calibration import active_thresholds
    th = active_thresholds(config_store, db=db)
    _adapter: dict[str, Any] = {"active": False}
    _adapter_retrained = False
    _apply_adapter_fn = None
    if bool(getattr(ai_cfg, "enable_grouping_adapter", True)):
        try:
            from .grouping_adapter import apply_adapter_for_vec, load_adapter, maybe_retrain_adapter
            _retrain_res = maybe_retrain_adapter(db)
            _adapter_retrained = bool(_retrain_res.get("retrained"))
            with db.read() as _aconn:
                _adapter = load_adapter(_aconn)
            _apply_adapter_fn = apply_adapter_for_vec
        except Exception:
            _adapter = {"active": False}

    if cancel_check and cancel_check():
        return _cancelled_summary()
    try:
        with db.tx() as conn:
            before_primary = {int(r[0]): r[1] for r in conn.execute("SELECT id, primary_actress_id FROM videos")}
            try:
                audit_res = _audit_and_separate_misgrouped_videos(
                    conn,
                    cancel_check,
                    enable_folder_assisted_grouping=enable_folder_assisted,
                    folder_coherent_max_min=float(th["folder_coherent_max_min"]),
                    seq_exact_max_min=float(th["seq_exact_max_min"]),
                    adapter=_adapter,
                )
            except TypeError:
                audit_res = _audit_and_separate_misgrouped_videos(conn, cancel_check)
            groups_split = int(audit_res["groups_split"])
            actress_map = {int(r["id"]): dict(r) for r in conn.execute(
                "SELECT id, is_named, is_favorite, cover_locked, reference_embedding FROM actresses"
            )}
            excl_init = {_canon_pair(int(r[0]), int(r[1])) for r in conn.execute(
                "SELECT actress_a, actress_b FROM actress_exclusions"
            )}
            _consolidate_per_video_saved_evidence(conn, actress_map, excl_init, cancel_check)
            within_merged = len(actress_map) - int(conn.execute("SELECT COUNT(*) FROM actresses").fetchone()[0])
            del actress_map, excl_init
            pruned_count = _prune_noise_and_orphan_actresses(conn)
            if cancel_check and cancel_check():
                raise _GroupingCancelled
    except _GroupingCancelled:
        return _cancelled_summary()

    with db.read() as conn:
        actress_rows = conn.execute("SELECT * FROM actresses ORDER BY id").fetchall()
        excl_rows = conn.execute("SELECT actress_a, actress_b FROM actress_exclusions").fetchall()
        obs_rows = conn.execute(
            """
            SELECT id, actress_id, embedding, aux_embedding, aux_model_id,
                   emb_w600k, emb_adaface, fiqa_quality, occlusion_score, female_prob, detector_kind,
                   det_score, sharpness, pose_yaw, pose_pitch, bbox_json, source_kind, crop_asset_rel
            FROM face_observations
            WHERE actress_id IS NOT NULL AND eligible_cross_video = 1
            """
        ).fetchall()
        pinned_obs_ids: set[int] = set()
        pinned_rows = []
        if _table_exists(conn, "actress_anchor_faces"):
            pinned_obs_ids = {
                int(r["observation_id"])
                for r in conn.execute(
                    "SELECT observation_id FROM actress_anchor_faces WHERE observation_id IS NOT NULL"
                ).fetchall()
            }
            if pinned_obs_ids:
                ph = ",".join("?" for _ in pinned_obs_ids)
                pinned_rows = conn.execute(
                    f"""
                    SELECT id, actress_id, embedding, aux_embedding, aux_model_id,
                           emb_w600k, emb_adaface, fiqa_quality, occlusion_score, female_prob, detector_kind,
                           det_score, sharpness, pose_yaw, pose_pitch, bbox_json, source_kind, crop_asset_rel
                    FROM face_observations
                    WHERE id IN ({ph}) AND actress_id IS NOT NULL
                    """,
                    tuple(sorted(pinned_obs_ids)),
                ).fetchall()
        total_face_detections = int(conn.execute("SELECT COUNT(*) FROM face_observations").fetchone()[0])
        video_entry_rows = conn.execute(
            """
            SELECT DISTINCT fo.actress_id, v.path, v.filename
            FROM face_observations fo
            JOIN videos v ON v.id = fo.video_id
            WHERE fo.actress_id IS NOT NULL AND fo.eligible_cross_video = 1
            """
        ).fetchall()
        alias_rows = conn.execute("SELECT actress_id, alias FROM actress_aliases ORDER BY id").fetchall()
        source_roots_db: set[str] = {
            os.path.normcase(os.path.normpath(str(r["path"])))
            for r in conn.execute("SELECT path FROM sources").fetchall()
            if r["path"]
        }

    exclusions: set[tuple[int, int]] = {_canon_pair(int(r["actress_a"]), int(r["actress_b"])) for r in excl_rows}
    obs_by_actress: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seen_obs_ids: set[int] = set()
    for r in obs_rows:
        rec = dict(r)
        obs_by_actress[int(r["actress_id"])].append(rec)
        seen_obs_ids.add(int(r["id"]))
    for r in pinned_rows:
        oid = int(r["id"])
        if oid in seen_obs_ids:
            continue
        obs_by_actress[int(r["actress_id"])].append(dict(r))
        seen_obs_ids.add(oid)
    del obs_rows

    entries_by_actress: dict[int, list[tuple[str, str]]] = defaultdict(list)
    seen_entries_aid: dict[int, set[tuple[str, str]]] = defaultdict(set)
    for r in video_entry_rows:
        aid_e = int(r["actress_id"])
        if len(entries_by_actress[aid_e]) >= 64:
            continue
        vp = str(r["path"] or "")
        fn = str(r["filename"] or Path(vp).name)
        nd = os.path.normcase(str(Path(vp).parent)) if vp else ""
        ent = (nd, fn)
        if ent not in seen_entries_aid[aid_e]:
            seen_entries_aid[aid_e].add(ent)
            entries_by_actress[aid_e].append(ent)

    aliases_by_actress: dict[int, list[str]] = defaultdict(list)
    for r in alias_rows:
        if r["alias"]:
            aliases_by_actress[int(r["actress_id"])].append(str(r["alias"]))

    groups: list[GroupProfile] = []
    for ar in actress_rows:
        aid = int(ar["id"])
        raw_obs_list = obs_by_actress.pop(aid, [])
        clean_obs_list = [o for o in raw_obs_list if _is_clean_saved_obs(o)]
        quality_gate = bool(getattr(ai_cfg, "enable_exemplar_quality_gate", True))
        exemplar_obs = [o for o in clean_obs_list if observation_is_exemplar_quality(o)] if quality_gate else list(clean_obs_list)
        # Exemplar-quality crops build the centroid. If none qualify, keep clean crops as secondary-only fallback
        # rather than dropping the identity; dirty crops never enter.
        obs_list = list(exemplar_obs) if exemplar_obs else list(clean_obs_list)
        present_ids = {int(o["id"]) for o in obs_list if o.get("id") is not None}
        for o in raw_obs_list:
            oid = int(o.get("id") or 0)
            if oid in pinned_obs_ids and oid not in present_ids:
                obs_list.append(o)
                present_ids.add(oid)
        if not obs_list and not ar["reference_embedding"]:
            continue
        embs_list: list[np.ndarray] = []
        aux_list: list[Optional[np.ndarray]] = []
        aux_mids: list[Optional[str]] = []
        w600k_list: list[Optional[np.ndarray]] = []
        ada_list: list[Optional[np.ndarray]] = []
        crops_list: list[str] = []
        fprobs_list: list[float] = []
        quals_list: list[float] = []
        srcs_list: list[str] = []
        best_crop = ar["cover_asset_rel"]

        if ar["reference_embedding"]:
            embs_list.append(_bytes_to_emb(ar["reference_embedding"]))
            aux_list.append(_bytes_to_emb(ar["aux_reference_embedding"]) if ar["aux_reference_embedding"] else None)
            aux_mids.append(ar["aux_reference_model_id"] if ar["aux_reference_embedding"] else None)
            w600k_list.append(_bytes_to_emb(ar["ref_emb_w600k"]) if ar["ref_emb_w600k"] else None)
            ada_list.append(_bytes_to_emb(ar["ref_emb_adaface"]) if ar["ref_emb_adaface"] else None)
            crops_list.append(str(ar["reference_asset_rel"] or best_crop or ""))
            quals_list.append(10.0)
            srcs_list.append("reference")

        for o in obs_list:
            embs_list.append(_bytes_to_emb(o["embedding"]))
            aux_blob = o.get("aux_embedding")
            aux_mid = o.get("aux_model_id")
            aux_list.append(_bytes_to_emb(aux_blob) if aux_blob else None)
            aux_mids.append(str(aux_mid) if (aux_blob and aux_mid) else None)
            w_blob = o.get("emb_w600k")
            a_blob = o.get("emb_adaface")
            w600k_list.append(_bytes_to_emb(w_blob) if w_blob else None)
            ada_list.append(_bytes_to_emb(a_blob) if a_blob else None)
            crops_list.append(str(o.get("crop_asset_rel") or ""))
            if o.get("female_prob") is not None:
                fprobs_list.append(float(o["female_prob"]))
            if o.get("fiqa_quality") is not None and float(o["fiqa_quality"]) > 0.0:
                q = float(o["fiqa_quality"])
            else:
                q = float(o["det_score"]) * (1.0 + math.log1p(max(0.0, float(o["sharpness"]))))
            if o["source_kind"] in ("thumbnail", "sheet_tile"):
                q *= 1.15
            if int(o.get("id") or 0) in pinned_obs_ids:
                q = PINNED_ANCHOR_QUALITY
            quals_list.append(q)
            srcs_list.append("anchor" if int(o.get("id") or 0) in pinned_obs_ids else str(o["source_kind"]))
            if not best_crop and o["crop_asset_rel"]:
                best_crop = o["crop_asset_rel"]

        if not embs_list:
            continue
        if _adapter.get("active") and _apply_adapter_fn is not None:
            try:
                embs_list = [_apply_adapter_fn(v, _adapter, space="sface") for v in embs_list]
                w600k_list = [_apply_adapter_fn(v, _adapter, space="w600k") if v is not None else v for v in w600k_list]
                ada_list = [_apply_adapter_fn(v, _adapter, space="adaface") if v is not None else v for v in ada_list]
            except TypeError:
                embs_list = [_apply_adapter_fn(v, _adapter) for v in embs_list]
                w600k_list = [_apply_adapter_fn(v, _adapter) if v is not None else v for v in w600k_list]
                ada_list = [_apply_adapter_fn(v, _adapter) if v is not None else v for v in ada_list]
            except Exception:
                pass

        # Only attach aux_embeddings when all exemplars in this unified video/actress pool share one secondary model
        distinct_mids = {m for m in aux_mids if m}
        shared_mid: Optional[str] = None
        aux_stack: Optional[np.ndarray] = None
        if len(distinct_mids) == 1:
            cand_mid = next(iter(distinct_mids))
            if (active_aux_id is None or cand_mid == active_aux_id) and all(v is not None and m == cand_mid for v, m in zip(aux_list, aux_mids)):
                shared_mid = cand_mid
                aux_stack = np.stack([v for v in aux_list if v is not None], axis=0)

        w_all_present = all(v is not None for v in w600k_list)
        w600k_stack = (
            np.stack([v for v in w600k_list if v is not None], axis=0)
            if w_all_present
            else None
        )
        a_all_present = all(v is not None for v in ada_list)
        ada_stack = (
            np.stack([v for v in ada_list if v is not None], axis=0)
            if a_all_present
            else None
        )
        g_fprob: Optional[float] = (
            round(float(np.mean(fprobs_list)), 4)
            if fprobs_list
            else (float(ar["female_prob"]) if ar["female_prob"] is not None else None)
        )

        dedup_e, dedup_q, dedup_s, dedup_aux, dedup_w, dedup_a, dedup_crops = deduplicate_distinct_views_ensemble(
            np.stack(embs_list, axis=0),
            np.array(quals_list, dtype=np.float32),
            srcs_list,
            aux_embs=aux_stack,
            w600k_embs=w600k_stack,
            adaface_embs=ada_stack,
            crop_refs=crops_list,
        )
        dedup_wq: Optional[np.ndarray] = dedup_q if dedup_w is not None else None
        if (not w_all_present) and any(v is not None for v in w600k_list):
            w_sub = [v for v in w600k_list if v is not None]
            wq_sub = [q for v, q in zip(w600k_list, quals_list) if v is not None]
            ws_sub = [s for v, s in zip(w600k_list, srcs_list) if v is not None]
            dedup_w, dedup_wq, _ = deduplicate_distinct_views(
                np.stack(w_sub, axis=0), np.array(wq_sub, dtype=np.float32), ws_sub
            )
        dedup_aq: Optional[np.ndarray] = dedup_q if dedup_a is not None else None
        if (not a_all_present) and any(v is not None for v in ada_list):
            a_sub = [v for v in ada_list if v is not None]
            aq_sub = [q for v, q in zip(ada_list, quals_list) if v is not None]
            as_sub = [s for v, s in zip(ada_list, srcs_list) if v is not None]
            dedup_a, dedup_aq, _ = deduplicate_distinct_views(
                np.stack(a_sub, axis=0), np.array(aq_sub, dtype=np.float32), as_sub
            )
        groups.append(
            GroupProfile(
                group_id=aid,
                embeddings=dedup_e,
                qualities=dedup_q,
                sources=dedup_s,
                is_named=bool(ar["is_named"]),
                canonical_name=ar["name"],
                best_crop_ref=best_crop,
                aux_embeddings=dedup_aux,
                aux_model_id=shared_mid if dedup_aux is not None else None,
                video_entries=tuple(entries_by_actress.get(aid, ())),
                aliases=tuple(aliases_by_actress.get(aid, ())),
                w600k_embeddings=dedup_w,
                adaface_embeddings=dedup_a,
                female_prob=g_fprob,
                crop_refs=dedup_crops,
                w600k_qualities=dedup_wq,
                adaface_qualities=dedup_aq,
            )
        )

    if progress_cb:
        progress_cb(f"Examining {len(groups)} unified video/actress face profiles...", 0.25, {"groups_examined": len(groups)})

    # Optional vision-model pair review callback (strictly honors use_vision_for_faces & readiness;
    # uses breadth-first batch review when supported so each GGUF model loads at most once per pass).
    vision_cb: Optional[Callable[[GroupProfile, GroupProfile, float], dict[str, Any]]] = None
    vision_batch_cb: Optional[Callable[[list[tuple[GroupProfile, GroupProfile, float]]], list[dict[str, Any]]]] = None
    vision_warning: Optional[str] = None
    vision_disabled = False
    if use_vision and vision_reviewer is not None:
        readiness = vision_reviewer.registry.check_active_readiness(
            model_id="multi-model-vision",
            review_mode=review_mode,
        )
        rt_ok = bool(getattr(vision_reviewer, "is_runtime_available", lambda: True)())
        if readiness["ready"] and rt_ok:
            cover_src_by_id = {int(ar["id"]): str(ar["cover_source"] or "") for ar in actress_rows}

            def _load_group_crops(g: GroupProfile, cap: int = 4) -> list[np.ndarray]:
                refs: list[str] = []
                if g.best_crop_ref and cover_src_by_id.get(g.group_id) != "thumbnail":
                    refs.append(g.best_crop_ref)
                for cr in g.crop_refs:
                    if cr and cr not in refs:
                        refs.append(cr)
                    if len(refs) >= cap:
                        break
                loaded: list[np.ndarray] = []
                for ref in refs:
                    p = Path(ref)
                    nm = strip_encrypted_suffix(p.name)
                    img = _load_bgr_from_profile_or_abs(config_store, profile, preview_key, ref, aad_hint=f"crop:{nm}")
                    if img is not None and img.size > 0:
                        loaded.append(img)
                return loaded

            def _review_pair(g1: GroupProfile, g2: GroupProfile, cos_sim: float) -> dict[str, Any]:
                nonlocal vision_disabled, vision_warning
                if vision_disabled:
                    return {"verdict": "uncertain", "confidence": 0.5, "vision_calls": 0}
                crops_a = _load_group_crops(g1, cap=4)
                crops_b = _load_group_crops(g2, cap=4)
                if not crops_a or not crops_b:
                    return {"verdict": "uncertain", "confidence": 0.5, "vision_calls": 0}
                try:
                    return vision_reviewer.review_face_pair(
                        crops_a[0],
                        crops_b[0],
                        sface_cosine=cos_sim,
                        review_mode=review_mode,
                        crops_a=crops_a,
                        crops_b=crops_b,
                    )
                except TypeError:
                    return vision_reviewer.review_face_pair(crops_a[0], crops_b[0], sface_cosine=cos_sim, review_mode=review_mode)
                except Exception as exc:
                    vision_disabled = True
                    vision_warning = str(exc)[:240]
                    return {"verdict": "uncertain", "confidence": 0.5, "vision_calls": 0}

            def _review_pairs_batch(batch_items: list[tuple[GroupProfile, GroupProfile, float]]) -> list[dict[str, Any]]:
                nonlocal vision_disabled, vision_warning
                if vision_disabled or not batch_items:
                    return [{"verdict": "uncertain", "confidence": 0.5, "vision_calls": 0} for _ in batch_items]
                batch_fn = getattr(vision_reviewer, "review_face_pairs_batch", None)
                if not callable(batch_fn):
                    return [_review_pair(g1, g2, cs) for g1, g2, cs in batch_items]
                out: list[dict[str, Any]] = [{"verdict": "uncertain", "confidence": 0.5, "vision_calls": 0} for _ in batch_items]
                payload: list[dict[str, Any]] = []
                payload_idxs: list[int] = []
                for idx_b, (g1, g2, cos_sim) in enumerate(batch_items):
                    crops_a = _load_group_crops(g1, cap=4)
                    crops_b = _load_group_crops(g2, cap=4)
                    if not crops_a or not crops_b:
                        continue
                    payload.append({
                        "crop_a_bgr": crops_a[0],
                        "crop_b_bgr": crops_b[0],
                        "sface_cosine": cos_sim,
                        "crops_a": crops_a,
                        "crops_b": crops_b,
                    })
                    payload_idxs.append(idx_b)
                if not payload:
                    return out
                try:
                    try:
                        bres = batch_fn(payload, review_mode=review_mode, cancel_check=cancel_check)
                    except TypeError:
                        bres = batch_fn(payload, review_mode=review_mode)
                    for idx_b, r_b in zip(payload_idxs, bres):
                        out[idx_b] = r_b
                    batch_warning = getattr(vision_reviewer, "last_batch_warning", None)
                    if batch_warning:
                        vision_warning = str(batch_warning)[:240]
                    if getattr(vision_reviewer, "last_batch_all_failed", False):
                        vision_disabled = True
                except Exception as exc:
                    vision_disabled = True
                    vision_warning = str(exc)[:240]
                return out

            vision_cb = _review_pair
            vision_batch_cb = _review_pairs_batch
        elif not rt_ok:
            vision_warning = "Ensemble geometric grouping used (llama-server runtime unavailable)."
        else:
            reasons = "; ".join(readiness.get("reasons") or []) or "pack is not ready"
            vision_warning = f"Ensemble geometric grouping used (Multi-model Vision Review is not ready: {reasons})."

    clustering_mode = str(getattr(ai_cfg, "clustering_mode", "legacy_pairwise") or "legacy_pairwise")
    prefer_512d = bool(getattr(ai_cfg, "prefer_512d_backbone", True))
    if clustering_mode == "global_graph":
        from .graph_cluster import cluster_groups_global_graph
        must_links: set[tuple[int, int]] = set()
        with db.read() as conn:
            if _table_exists(conn, "borderline_suggestions"):
                for r in conn.execute(
                    "SELECT actress_a, actress_b FROM borderline_suggestions WHERE status = 'same'"
                ).fetchall():
                    must_links.add(_canon_pair(int(r["actress_a"]), int(r["actress_b"])))
        result = cluster_groups_global_graph(
            groups,
            exclusions=exclusions,
            must_links=must_links,
            sface_floor=float(th["graph_edge_min_sface"]),
            floor_512=float(th["graph_edge_min_512"]),
            enable_multi_prototypes=bool(getattr(ai_cfg, "enable_multi_prototypes", True)),
            prefer_512d_backbone=prefer_512d,
            cancel_check=cancel_check,
            vision_pair_reviewer=vision_cb,
            vision_batch_reviewer=vision_batch_cb,
        )
    else:
        result = cluster_face_groups_0153(
            groups,
            exclusions=exclusions,
            vision_pair_reviewer=vision_cb,
            vision_batch_reviewer=vision_batch_cb,
            source_roots=source_roots_db,
            enable_asnorm=enable_asnorm,
            enable_graph_community=enable_asnorm,
            enable_folder_assisted_grouping=enable_folder_assisted,
            prefer_512d_backbone=prefer_512d,
            strong_single_cos=float(th["strong_single_merge_cos"]),
            folder_coherent_max_min=float(th["folder_coherent_max_min"]),
            seq_exact_max_min=float(th["seq_exact_max_min"]),
            cancel_check=cancel_check,
        )
    # Persist vision vetoes BEFORE merges so vetoed pairs are excluded and purged from pending reviews.
    with db.tx() as conn:
        persist_vision_vetoes(conn, list(result.get("vision_vetoes") or []))

    if progress_cb and not (cancel_check and cancel_check()):
        progress_cb(
            f"Committing {result['groups_merged']} merges in bounded transactions...",
            0.75,
            {
                "face_detections": total_face_detections,
                "groups_examined": result["groups_examined"],
                "groups_merged": result["groups_merged"],
                "vision_calls": result["vision_calls"],
            },
        )

    # Commit merges in short bounded transactions (chunks of 150)
    merges = result["merges"]
    committed_ids: set[int] = set()
    chunk_size = 150
    for start in range(0, len(merges), chunk_size):
        if cancel_check and cancel_check():
            break
        batch = merges[start : start + chunk_size]
        with db.tx() as conn:
            for winner_id, absorbed_id, _score in batch:
                try:
                    res = merge_actress_records(conn, winner_id, absorbed_id, is_manual=False)
                    if res["merged"]:
                        committed_ids.add(absorbed_id)
                except KeyError:
                    continue
    # Build merge winner lookup so newly discovered borderline pairs map onto surviving groups.
    _merge_winner_map = {int(abs_id): int(win_id) for win_id, abs_id, _sc in merges if int(abs_id) in committed_ids}

    def _surviving_id(aid: int) -> int:
        cur = int(aid)
        seen: set[int] = set()
        while cur in _merge_winner_map and cur not in seen:
            seen.add(cur)
            cur = _merge_winner_map[cur]
        return cur

    remapped_borderline: list[dict[str, Any]] = []
    for bp in list(result.get("borderline_pairs") or []):
        sa = _surviving_id(int(bp["actress_a"]))
        sb = _surviving_id(int(bp["actress_b"]))
        if sa == sb:
            continue
        item = dict(bp)
        if sa > sb:
            item["actress_a"], item["actress_b"] = sb, sa
            item["crop_a"], item["crop_b"] = bp.get("crop_b"), bp.get("crop_a")
        else:
            item["actress_a"], item["actress_b"] = sa, sb
        remapped_borderline.append(item)

    with db.tx() as conn:
        committed_prov = [
            p for p in list(result.get("merge_provenance") or [])
            if int(p.get("absorbed_id") or -1) in committed_ids
        ]
        if committed_prov:
            persist_merge_provenance(conn, committed_prov)
        remap_borderline_after_merges(conn, merges, committed_ids)
        persist_borderline_suggestions(conn, remapped_borderline)
        try:
            from .grouping_calibration import remap_calibration_after_merges
            remap_calibration_after_merges(conn, merges, committed_ids)
        except Exception:
            pass

    with db.tx() as conn:
        videos_displayed = _recompute_primary_actresses(conn, filter_male_costars=filter_male_costars)
        pruned_count += _prune_noise_and_orphan_actresses(conn)
        pending_reviews = count_borderline_suggestions(conn)
        after_primary = {
            int(r["id"]): r["primary_actress_id"]
            for r in conn.execute("SELECT id, primary_actress_id FROM videos").fetchall()
        }

    # Count videos whose primary actress assignment actually changed after recheck.
    videos_reassigned = sum(
        1
        for vid, b_aid in before_primary.items()
        if b_aid != after_primary.get(vid)
    )
    videos_reassigned += sum(
        1
        for vid, a_aid in after_primary.items()
        if vid not in before_primary and a_aid is not None
    )

    summary = {
        "face_detections": total_face_detections,
        "groups_examined": result["groups_examined"],
        "groups_merged": within_merged + len(committed_ids),
        "filename_assisted_merges": len(committed_ids.intersection(result["filename_assisted_ids"])),
        "folder_assisted_merges": len(committed_ids.intersection(result["folder_assisted_ids"])),
        "groups_split": groups_split,
        "videos_rechecked": int(audit_res["videos_rechecked"]),
        "named_outliers_ejected": int(audit_res["named_ejected"]),
        "videos_reassigned": videos_reassigned,
        "groups_pruned": pruned_count,
        "videos_displayed": videos_displayed,
        "passes": result["passes"],
        "vision_calls": result["vision_calls"],
        "used_vision_review": result["vision_calls"] > 0,
        "secondary_face_model": active_aux_id,
        "aux_backfilled": aux_backfilled,
        "w600k_backfilled": w600k_backfilled,
        "adaface_backfilled": adaface_backfilled,
        "asnorm_rescued": int(result.get("asnorm_rescued", 0)),
        "asnorm_suppressed": int(result.get("asnorm_suppressed", 0)),
        "asnorm_enabled": enable_asnorm,
        "face_ensemble_stack": stack_info,
        "clustering_mode": clustering_mode,
        "prefer_512d_backbone": prefer_512d,
        "grouping_mode": "full",
        "adapter_retrained": _adapter_retrained,
        "adapter_active": bool(_adapter.get("active")),
        "pending_reviews": pending_reviews,
    }
    if save_index:
        try:
            from .incremental_grouping import sync_index_after_identity_change
            sync_index_after_identity_change(db, config_store, profile, preview_key=preview_key)
        except Exception:
            pass
    if bool(getattr(ai_cfg, "enable_multi_prototypes", True)):
        try:
            _rebuild_all_prototypes(db, config_store)
        except Exception:
            pass
    else:
        try:
            with db.tx() as conn:
                if _table_exists(conn, "actress_prototypes"):
                    conn.execute("DELETE FROM actress_prototypes")
        except Exception:
            pass
    if vision_warning:
        summary["vision_warning"] = vision_warning
    if cancel_check and cancel_check():
        summary["cancelled"] = True
    elif progress_cb:
        progress_cb("Completed saved-face grouping", 1.0, summary)
    return summary


def run_face_scan_job(
    *,
    db: ProfileDatabase,
    config_store: ConfigStore,
    face_engine: FaceEngine,
    profile: str,
    preview_key: Optional[bytes],
    scope: str = "new",  # "new" | "folder"
    source_id: Optional[int] = None,
    vision_reviewer: Optional[Any] = None,
    progress_cb: Optional[Callable[[str, float, dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    pause_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Run 'Scan new videos for faces' or 'Scan all videos in folder for faces', then auto-group."""
    force = (scope == "folder")
    where = ["probe_status = 'ok'", "is_missing = 0"]
    params: list[Any] = []
    if scope == "folder" and source_id is not None:
        where.append("source_id = ?")
        params.append(source_id)

    with db.read() as conn:
        videos = [dict(r) for r in conn.execute(f"SELECT * FROM videos WHERE {' AND '.join(where)} ORDER BY id", params).fetchall()]

    detections_this_run = 0
    videos_scanned = 0
    videos_skipped = 0
    sheet_errors: list[dict[str, Any]] = []
    video_errors: list[dict[str, Any]] = []
    cancelled = False

    for idx, v in enumerate(videos):
        while pause_check and pause_check():
            if cancel_check and cancel_check():
                cancelled = True
                break
            time.sleep(0.2)
        if cancelled or (cancel_check and cancel_check()):
            cancelled = True
            break
        try:
            res = scan_video_faces(
                db=db,
                config_store=config_store,
                face_engine=face_engine,
                profile=profile,
                preview_key=preview_key,
                video_row=v,
                force=force,
                cancel_check=cancel_check,
            )
            if res.get("cancelled"):
                cancelled = True
                break
            if res.get("skipped"):
                videos_skipped += 1
                if not res.get("cancelled"):
                    try:
                        refresh_thumbnails_from_face_scan(
                            db=db,
                            config_store=config_store,
                            face_engine=face_engine,
                            profile=profile,
                            preview_key=preview_key,
                            video_row=v,
                        )
                    except Exception:
                        pass
            else:
                videos_scanned += 1
                detections_this_run += int(res.get("face_detections", 0))
                if res.get("sheet_error"):
                    sheet_errors.append({"video_id": v["id"], "error": res["sheet_error"]})
        except Exception as exc:
            video_errors.append({"video_id": v["id"], "filename": v.get("filename"), "error": str(exc)[:240]})

        if progress_cb:
            progress_cb(
                f"Scanned faces {idx + 1}/{len(videos)}",
                0.65 * ((idx + 1) / float(max(1, len(videos)))),
                {
                    "face_detections": detections_this_run,
                    "videos_scanned": videos_scanned,
                    "videos_skipped": videos_skipped,
                    "video_errors": video_errors,
                },
            )

    if cancelled:
        return {
            "scope": scope,
            "source_id": source_id,
            "cancelled": True,
            "videos_scanned": videos_scanned,
            "videos_skipped": videos_skipped,
            "face_detections": detections_this_run,
            "groups_examined": 0,
            "groups_merged": 0,
            "groups_split": 0,
            "videos_rechecked": 0,
            "named_outliers_ejected": 0,
            "videos_reassigned": 0,
            "groups_pruned": 0,
            "videos_displayed": 0,
            "vision_calls": 0,
            "used_vision_review": False,
            "secondary_face_model": None,
            "aux_backfilled": 0,
            "vision_warning": None,
            "grouping_skipped": True,
            "sheet_errors": sheet_errors,
            "video_errors": video_errors,
        }

    skip_grouping = videos_scanned == 0
    if skip_grouping:
        # Finish grouping left behind by a cancelled or failed face job.
        with db.read() as conn:
            last_face_job = conn.execute(
                """
                SELECT status FROM job_history
                WHERE job_type IN ('face_scan_new', 'face_scan_folder', 'face_auto_group')
                  AND status NOT IN ('running', 'queued')
                ORDER BY started_at DESC LIMIT 1
                """
            ).fetchone()
        if last_face_job is not None and str(last_face_job["status"]) != "completed":
            skip_grouping = False
    if skip_grouping:
        return {
            "scope": scope,
            "source_id": source_id,
            "videos_scanned": 0,
            "videos_skipped": videos_skipped,
            "face_detections": detections_this_run,
            "groups_examined": 0,
            "groups_merged": 0,
            "groups_split": 0,
            "videos_rechecked": 0,
            "named_outliers_ejected": 0,
            "videos_reassigned": 0,
            "groups_pruned": 0,
            "videos_displayed": 0,
            "vision_calls": 0,
            "used_vision_review": False,
            "secondary_face_model": None,
            "aux_backfilled": 0,
            "vision_warning": None,
            "grouping_skipped": True,
            "sheet_errors": sheet_errors,
            "video_errors": video_errors,
        }

    # Face Scan always finishes with full Auto-group so it cannot take a weaker
    # merge path than the catalogue-wide regroup. Incremental remains available
    # from its own endpoint after the same visual gates were added.
    group_fn = auto_group_saved_faces
    group_summary = group_fn(
        db=db,
        config_store=config_store,
        profile=profile,
        preview_key=preview_key,
        face_engine=face_engine,
        vision_reviewer=vision_reviewer,
        progress_cb=lambda stage, p, data: progress_cb(
            stage,
            0.65 + 0.35 * p,
            {**data, "face_detections": detections_this_run, "videos_scanned": videos_scanned, "videos_skipped": videos_skipped},
        ) if progress_cb else None,
        cancel_check=cancel_check,
    )
    return {
        "scope": scope,
        "source_id": source_id,
        "videos_scanned": videos_scanned,
        "videos_skipped": videos_skipped,
        "face_detections": detections_this_run,
        "cancelled": bool(group_summary.get("cancelled")),
        "groups_examined": group_summary["groups_examined"],
        "groups_merged": group_summary["groups_merged"],
        "filename_assisted_merges": group_summary.get("filename_assisted_merges", 0),
        "folder_assisted_merges": group_summary.get("folder_assisted_merges", 0),
        "groups_split": group_summary.get("groups_split", 0),
        "videos_rechecked": group_summary.get("videos_rechecked", 0),
        "named_outliers_ejected": group_summary.get("named_outliers_ejected", 0),
        "videos_reassigned": group_summary.get("videos_reassigned", 0),
        "groups_pruned": group_summary.get("groups_pruned", 0),
        "videos_displayed": group_summary["videos_displayed"],
        "vision_calls": group_summary["vision_calls"],
        "used_vision_review": group_summary["used_vision_review"],
        "secondary_face_model": group_summary.get("secondary_face_model"),
        "aux_backfilled": group_summary.get("aux_backfilled", 0),
        "vision_warning": group_summary.get("vision_warning"),
        "grouping_skipped": False,
        "grouping_mode": group_summary.get("grouping_mode", "full"),
        "adapter_retrained": group_summary.get("adapter_retrained", False),
        "adapter_active": group_summary.get("adapter_active", False),
        "pending_reviews": group_summary.get("pending_reviews"),
        "sheet_errors": sheet_errors,
        "video_errors": video_errors,
    }


def list_portrait_candidates_for_actress(
    *,
    db: ProfileDatabase,
    actress_id: int,
) -> list[dict[str, Any]]:
    """Return portrait chooser items combining scan crops AND verified actress faces from catalogue thumbnails."""
    with db.read() as conn:
        obs = conn.execute(
            """
            SELECT id, video_id, source_kind, crop_asset_rel, det_score, sharpness
            FROM face_observations
            WHERE actress_id = ? AND crop_asset_rel IS NOT NULL
            ORDER BY CASE WHEN source_kind = 'thumbnail' THEN 0 ELSE 1 END, (det_score * sharpness) DESC
            LIMIT 48
            """,
            (actress_id,),
        ).fetchall()
        # Also include verified catalogue thumbnails of videos where this actress is primary
        thumbs = conn.execute(
            """
            SELECT id AS video_id, title, thumbnail_rel
            FROM videos
            WHERE primary_actress_id = ? AND thumbnail_rel IS NOT NULL AND probe_status = 'ok' AND is_missing = 0
            ORDER BY added_at DESC
            LIMIT 24
            """,
            (actress_id,),
        ).fetchall()

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in obs:
        rel = str(r["crop_asset_rel"]).replace("\\", "/")
        if rel in seen:
            continue
        seen.add(rel)
        items.append({
            "asset_rel": rel,
            "source": "thumbnail" if r["source_kind"] == "thumbnail" else "scan",
            "source_kind": r["source_kind"],
            "video_id": int(r["video_id"]),
            "sharpness": float(r["sharpness"]),
            "observation_id": int(r["id"]),
        })
    for t in thumbs:
        rel = str(t["thumbnail_rel"]).replace("\\", "/")
        if rel in seen:
            continue
        seen.add(rel)
        items.append({
            "asset_rel": rel,
            "source": "thumbnail",
            "source_kind": "catalogue_thumbnail",
            "video_id": int(t["video_id"]),
            "title": t["title"],
        })
    return items
