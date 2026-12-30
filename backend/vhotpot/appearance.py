"""Within-scene body / outfit / hair appearance cues.

No extra model is required. The descriptor is a documented colour + texture
vector taken from the hair band above the face and the torso band below it.
These cues may link tracks inside one video or scene only. They never merge
identities across different videos.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import cv2
import numpy as np

APPEARANCE_DIM = 144  # 72-D hair (64 HSV + 8 ori) + 72-D torso (64 HSV + 8 ori)
BODY_CUE_MIN_COS = 0.82
BODY_CUE_SCENE_SEC = 8.0


def _l2(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _region_hist_72(region: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    hsv_hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 2], [0, 180, 0, 256, 0, 256]).reshape(-1).astype(np.float32)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = np.clip((ang / 45.0).astype(np.int32), 0, 7)
    ori_hist = np.zeros(8, dtype=np.float32)
    for b in range(8):
        ori_hist[b] = float(mag[bins == b].sum())
    return np.concatenate([_l2(hsv_hist), _l2(ori_hist)])


def appearance_descriptor(bgr: np.ndarray, bbox: list[float] | tuple[float, ...]) -> Optional[np.ndarray]:
    """Return a 144-D L2-normalized hair (72-D) + torso (72-D) descriptor, or None if unusable."""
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
    hair_y1 = int(min(h, y + 0.15 * fh))
    torso_y0 = int(max(0, y + 0.85 * fh))
    torso_y1 = int(min(h, y + 2.60 * fh))
    hair_ok = (hair_y1 - hair_y0) >= 12 and (x1 - x0) >= 12
    torso_ok = (torso_y1 - torso_y0) >= 12 and (x1 - x0) >= 12
    if not hair_ok and not torso_ok:
        return None
    hair_vec = _region_hist_72(bgr[hair_y0:hair_y1, x0:x1]) if hair_ok else np.zeros(72, dtype=np.float32)
    torso_vec = _region_hist_72(bgr[torso_y0:torso_y1, x0:x1]) if torso_ok else np.zeros(72, dtype=np.float32)
    vec = np.concatenate([hair_vec, torso_vec])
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
    bbox = obs.get("bbox")
    if bbox is None:
        bbox = obs.get("bbox_json")
    if isinstance(bbox, str):
        try:
            bbox = json.loads(bbox)
        except Exception:
            bbox = None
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


def _emb_cos(ea: Any, eb: Any) -> Optional[float]:
    if ea is None or eb is None:
        return None
    va = np.asarray(ea, dtype=np.float32).reshape(-1)
    vb = np.asarray(eb, dtype=np.float32).reshape(-1)
    if va.size == 0 or va.shape != vb.shape:
        return None
    return float(np.dot(_l2(va), _l2(vb)))


def _roles_conflict(a: dict[str, Any], b: dict[str, Any]) -> bool:
    fa, fb = a.get("female_prob"), b.get("female_prob")
    if fa is None or fb is None:
        return False
    p1, p2 = float(fa), float(fb)
    return (p1 >= 0.65 and p2 <= 0.35) or (p2 >= 0.65 and p1 <= 0.35) or abs(p1 - p2) > 0.55


def body_cue_can_link(a: dict[str, Any], b: dict[str, Any], *, scene_sec: float = BODY_CUE_SCENE_SEC) -> bool:
    """Within-video / same-scene body-cue link. Never used across videos."""
    if a.get("video_id") is not None and b.get("video_id") is not None and int(a["video_id"]) != int(b["video_id"]):
        return False
    if not (observation_is_weak_face(a) or observation_is_weak_face(b)):
        return False
    if _roles_conflict(a, b):
        return False
    sim = appearance_similarity(a.get("appearance"), b.get("appearance"))
    if sim < BODY_CUE_MIN_COS:
        return False
    ta, tb = _obs_time(a), _obs_time(b)
    if ta is None or tb is None or abs(ta - tb) > scene_sec:
        return False
    sf_cos = _emb_cos(a.get("embedding"), b.get("embedding"))
    if sf_cos is not None and sf_cos < 0.25:
        return False
    ada_cos = _emb_cos(a.get("adaface"), b.get("adaface"))
    if ada_cos is not None and ada_cos < 0.20:
        return False
    w_cos = _emb_cos(a.get("w600k"), b.get("w600k"))
    if w_cos is not None and w_cos < 0.20:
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
