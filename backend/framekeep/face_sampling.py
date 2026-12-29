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
    end = max(start + 1.0, duration - max(0.5, duration * 0.06))
    probes = [round(start + (end - start) * (i / float(max(1, probe_count - 1))), 2) for i in range(probe_count)]
    prev = None
    cuts: list[float] = []
    for ts in probes:
        if cancel_check and cancel_check():
            return []
        gray = read_gray(ts)
        if gray is None or getattr(gray, "size", 0) == 0:
            continue
        if prev is not None:
            diff = float(np.mean(cv2.absdiff(prev, gray)))
            if diff >= SCENE_DIFF_THRESHOLD:
                cuts.append(ts)
        prev = gray
    planned: list[float] = []
    seen = {round(float(t), 2) for t in already}
    for cut in cuts:
        # Prefer a nearby later frame so the new scene has settled.
        for dt in (0.35, 0.0, 0.8):
            ts = round(min(max(0.5, duration - 0.5), cut + dt), 2)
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
    for base in costar_times:
        for dt in COSTAR_OFFSETS:
            ts = round(min(max(0.5, float(duration) - 0.5), float(base) + dt), 2)
            if ts in seen:
                continue
            seen.add(ts)
            planned.append(ts)
            if len(planned) >= max_extra:
                return planned
    return planned
