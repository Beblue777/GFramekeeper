"""Exemplar quality tiers for Face Scan crops.

Detection stays loose so appearances are found. Only the stricter exemplar tier
may enter grouping centroids. Lower-quality crops remain secondary views.
Thresholds are calibrated for real video face crops, not studio stills.
"""

from __future__ import annotations

import json
import math
from typing import Any, Optional


# Combined face-quality score in [0, 1]. Uses FIQA when present, otherwise a
# documented heuristic over detector score, sharpness, pose, size, and occlusion.
EXEMPLAR_QUALITY_MIN = 0.50
EXEMPLAR_SHARPNESS_MIN = 8.0
EXEMPLAR_YAW_MAX = 0.50
EXEMPLAR_PITCH_MAX = 0.45
EXEMPLAR_FACE_PX_MIN = 40.0
EXEMPLAR_OCCLUSION_MIN = 0.35
EXEMPLAR_DET_SCRFD = 0.58
EXEMPLAR_DET_YUNET = 0.74


def _bbox_min_side(obs: dict[str, Any]) -> Optional[float]:
    raw = obs.get("bbox_json", obs.get("bbox"))
    if raw is None:
        return None
    try:
        bb = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(bb, (list, tuple)) and len(bb) >= 4:
            return min(float(bb[2]), float(bb[3]))
    except Exception:
        return None
    return None


def face_quality_score(obs: dict[str, Any]) -> float:
    """Return a combined face-quality score in [0, 1].

    If `fiqa_quality` is present and positive, it is blended with the heuristic
    so a local FIQA-style signal can dominate without ignoring pose/size.
    Heuristic:
      0.30 * detector score
      0.25 * sharpness mapped with log1p / log1p(80)
      0.20 * (1 - min(1, |yaw| / 0.85))
      0.10 * (1 - min(1, |pitch| / 0.75))
      0.10 * min(1, min_side / 96)
      0.05 * occlusion (1.0 when unknown)
    """
    det = max(0.0, min(1.0, float(obs.get("det_score") or 0.0)))
    sharp = max(0.0, float(obs.get("sharpness") or 0.0))
    sharp_n = math.log1p(sharp) / math.log1p(80.0)
    yaw = abs(float(obs.get("pose_yaw") or 0.0))
    pitch = abs(float(obs.get("pose_pitch") or 0.0))
    yaw_n = 1.0 - min(1.0, yaw / 0.85)
    pitch_n = 1.0 - min(1.0, pitch / 0.75)
    side = _bbox_min_side(obs)
    size_n = 1.0 if side is None else min(1.0, max(0.0, side / 96.0))
    occ = obs.get("occlusion_score")
    occ_n = 1.0 if occ is None else max(0.0, min(1.0, float(occ)))
    heuristic = (
        0.30 * det
        + 0.25 * max(0.0, min(1.0, sharp_n))
        + 0.20 * yaw_n
        + 0.10 * pitch_n
        + 0.10 * size_n
        + 0.05 * occ_n
    )
    fiqa = obs.get("fiqa_quality")
    if fiqa is not None and float(fiqa) > 0.0:
        fiqa_val = float(fiqa)
        # Single smooth strictly-monotonic mapping for both unit-range and unbounded (~0.5–6.0) FIQA scores.
        # Avoids any discontinuity cliff at fiqa == 1.0 while keeping real crops well-separated in (0, 1).
        fiqa_n = fiqa_val / (fiqa_val + 2.0)
        return round(0.65 * fiqa_n + 0.35 * heuristic, 4)
    return round(max(0.0, min(1.0, heuristic)), 4)


def observation_is_exemplar_quality(obs: dict[str, Any]) -> bool:
    """True when a crop is clean enough to enter a grouping centroid."""
    det_kind = str(obs.get("detector_kind") or "yunet")
    min_det = EXEMPLAR_DET_SCRFD if det_kind.startswith("scrfd") else EXEMPLAR_DET_YUNET
    if float(obs.get("det_score") or 0.0) < min_det:
        return False
    if float(obs.get("sharpness") or 0.0) < EXEMPLAR_SHARPNESS_MIN:
        return False
    if abs(float(obs.get("pose_yaw") or 0.0)) > EXEMPLAR_YAW_MAX:
        return False
    if abs(float(obs.get("pose_pitch") or 0.0)) > EXEMPLAR_PITCH_MAX:
        return False
    occ = obs.get("occlusion_score")
    if occ is not None and float(occ) < EXEMPLAR_OCCLUSION_MIN:
        return False
    side = _bbox_min_side(obs)
    if side is not None and side < EXEMPLAR_FACE_PX_MIN:
        return False
    return face_quality_score(obs) >= EXEMPLAR_QUALITY_MIN
