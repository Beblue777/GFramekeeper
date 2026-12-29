"""Scene-aware and co-star-aware Face Scan sample planning."""

from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np


SCENE_DIFF_THRESHOLD = 18.0
SCENE_MAX_EXTRA = 6
COSTAR_MAX_EXTRA = 8
COSTAR_OFFSETS = (-0.8, 0.8, 1.6)


def plan_scene_sample_times(
    duration: float,
    already: set[float],
    *,
    read_gray: Callable[[float], Optional[np.ndarray]],
    cancel_check: Optional[Callable[[], bool]] = None,
    max_extra: int = SCENE_MAX_EXTRA,
    probe_count: int = 12,
) -> list[float]:
    """Pick sharp timestamps around cheap frame-difference scene changes."""
    if duration <= 2.0 or max_extra <= 0:
        return []
    start = max(0.5, duration * 0.06)
    end = max(start + 1.0, min(max(start + 1.0, duration - 0.5), duration - max(0.5, duration * 0.06)))
    probes = [round(start + (end - start) * (i / float(max(1, probe_count - 1))), 2) for i in range(probe_count)]
    prev = None
    cuts: list[tuple[float, float]] = []
    for ts in probes:
        if cancel_check and cancel_check():
            return []
        gray = read_gray(ts)
        if gray is None or getattr(gray, "size", 0) == 0:
            continue
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if gray.shape != (90, 160):
            gray = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        if prev is not None and prev.shape == gray.shape:
            diff = float(np.mean(cv2.absdiff(prev, gray)))
            if diff >= SCENE_DIFF_THRESHOLD:
                cuts.append((ts, diff))
        prev = gray
    # Evenly spread across the timeline instead of biasing strictly to the first half.
    if len(cuts) > max_extra:
        # Take the strongest cuts per evenly divided bucket so coverage stays balanced.
        bucket_cuts: list[float] = []
        n_cuts = len(cuts)
        for bi in range(max_extra):
            lo = (bi * n_cuts) // max_extra
            hi = max(lo + 1, ((bi + 1) * n_cuts) // max_extra)
            best_ts, _best_diff = max(cuts[lo:hi], key=lambda item: item[1])
            bucket_cuts.append(best_ts)
        chosen_cuts = bucket_cuts
    else:
        chosen_cuts = [ts for ts, _ in cuts]
    planned: list[float] = []
    seen = {round(float(t), 2) for t in already}
    lo_bound = 0.5
    hi_bound = max(lo_bound, duration - 0.5)
    for cut in chosen_cuts:
        # Prefer a nearby later frame so the new scene has settled.
        for dt in (0.35, 0.0, 0.8):
            ts = round(min(hi_bound, max(lo_bound, cut + dt)), 2)
            if ts in seen:
                continue
            seen.add(ts)
            planned.append(ts)
            break
        if len(planned) >= max_extra:
            break
    return planned


def plan_costar_sample_times(
    duration: float,
    costar_times: list[float],
    already: set[float],
    *,
    max_extra: int = COSTAR_MAX_EXTRA,
) -> list[float]:
    """Sample extra nearby frames when a video already showed 2+ faces."""
    planned: list[float] = []
    seen = {round(float(t), 2) for t in already}
    lo_bound = 0.5
    hi_bound = max(lo_bound, float(duration) - 0.5)
    for base in costar_times:
        for dt in COSTAR_OFFSETS:
            ts = round(min(hi_bound, max(lo_bound, float(base) + dt)), 2)
            if ts in seen:
                continue
            seen.add(ts)
            planned.append(ts)
            if len(planned) >= max_extra:
                return planned
    return planned
