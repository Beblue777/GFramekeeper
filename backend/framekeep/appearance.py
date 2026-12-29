"""Within-scene body / outfit / hair appearance cues.

No extra model is required. The descriptor is a documented colour + texture
vector taken from the hair band above the face and the torso band below it.
These cues may link tracks inside one video or scene only. They never merge
identities across different videos.
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

APPEARANCE_DIM = 144  # 128 HSV bins + 16 gradient-orientation bins
BODY_CUE_MIN_COS = 0.82
BODY_CUE_SCENE_SEC = 8.0


def _l2(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def appearance_descriptor(bgr: np.ndarray, bbox: list[float] | tuple[float, ...]) -> Optional[np.ndarray]:
    """Return a 144-D L2-normalized hair+torso descriptor, or None if the crop is unusable."""
    if bgr is None or getattr(bgr, "size", 0) == 0 or bbox is None or len(bbox) < 4:
        return None
    h, w = bgr.shape[:2]
    x, y, fw, fh = [float(v) for v in bbox[:4]]
    if fw < 8 or fh < 8:
        return None
    # Hair band sits above the face; torso band sits below it.
    x0 = int(max(0, x - 0.30 * fw))
    x1 = int(min(w, x + 1.30 * fw))
    hair_y0 = int(max(0, y - 0.60 * fh))
    hair_y1 = int(max(hair_y0 + 1, min(h, y + 0.15 * fh)))
    torso_y0 = int(min(h - 1, y + 0.85 * fh))
    torso_y1 = int(min(h, y + 2.60 * fh))
    regions = []
    if hair_y1 > hair_y0 and x1 > x0:
        regions.append(bgr[hair_y0:hair_y1, x0:x1])
    if torso_y1 > torso_y0 and x1 > x0:
        regions.append(bgr[torso_y0:torso_y1, x0:x1])
    if not regions:
        return None
    hsv_hist = np.zeros(128, dtype=np.float32)
    ori_hist = np.zeros(16, dtype=np.float32)
    for region in regions:
        if region.size == 0:
            continue
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).reshape(-1)
        hsv_hist += hist.astype(np.float32)
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        bins = np.clip((ang / 22.5).astype(np.int32), 0, 15)
        for b in range(16):
            ori_hist[b] += float(mag[bins == b].sum())
    vec = np.concatenate([_l2(hsv_hist), _l2(ori_hist)])
    return _l2(vec)


def appearance_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    if int(a.shape[0]) != int(b.shape[0]):
        return 0.0
    return float(np.dot(_l2(a), _l2(b)))


def observation_is_weak_face(obs: dict[str, Any]) -> bool:
    """True when the face itself is side-on, small, or blurry."""
    yaw = abs(float(obs.get("pose_yaw") or 0.0))
    sharp = float(obs.get("sharpness") or 0.0)
    bbox = obs.get("bbox") or obs.get("bbox_json")
    side = None
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        side = min(float(bbox[2]), float(bbox[3]))
    return yaw > 0.35 or sharp < 18.0 or (side is not None and side < 48.0)


def _obs_time(obs: dict[str, Any]) -> Optional[float]:
    ref = str(obs.get("source_ref") or "")
    if ref.endswith("s"):
        try:
            return float(ref[:-1])
        except ValueError:
            return None
    return None


def body_cue_can_link(a: dict[str, Any], b: dict[str, Any], *, scene_sec: float = BODY_CUE_SCENE_SEC) -> bool:
    """Within-video / same-scene body-cue link. Never used across videos."""
    if a.get("video_id") is not None and b.get("video_id") is not None and int(a["video_id"]) != int(b["video_id"]):
        return False
    if not (observation_is_weak_face(a) or observation_is_weak_face(b)):
        return False
    sim = appearance_similarity(a.get("appearance"), b.get("appearance"))
    if sim < BODY_CUE_MIN_COS:
        return False
    ta, tb = _obs_time(a), _obs_time(b)
    if ta is not None and tb is not None and abs(ta - tb) > scene_sec:
        return False
    return True


def appearance_to_bytes(vec: Optional[np.ndarray]) -> Optional[bytes]:
    if vec is None:
        return None
    return _l2(vec).astype(np.float32).tobytes()


def appearance_from_bytes(blob: Any) -> Optional[np.ndarray]:
    if not blob:
        return None
    return _l2(np.frombuffer(blob, dtype=np.float32))
