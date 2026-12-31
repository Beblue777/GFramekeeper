"""Face-oriented video thumbnails, alternate candidates, sidecar matching, and accompanying stills.

Key behaviors:
- Uses YuNet face detection to score candidate frames by face confidence, framing size,
  landmark symmetry/unobstructed pose, Laplacian variance sharpness, and exposure.
- Samples a denser initial timeline, prefers frames with a usable face, and crops a
  16:9 face-centered thumbnail so the first pick is a readable portrait rather than a
  distant full-frame still.
- Drops near-duplicate timestamps and visually identical decoded frames so Video Details
  does not list the same face crop twice.
- Preserves user-chosen thumbnails (`thumbnail_locked = 1`) across future scans.
- `find_better_face_thumbnails()` samples previously unexplored timeline positions and
  reports clearly when the timeline search is exhausted.
- Matches accompanying sidecar images by filename and common screenshot/cover/sheet suffixes,
  reading sheets even when many non-sheet sidecars precede them.
- Keeps video thumbnail, single accompanying still, and screenshot sheet strictly separate
  in both storage and metadata.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

if os.name == "nt":
    try:
        # Prevent OpenCV internal Win32 thread-pool handle contention across Python background threads
        cv2.setNumThreads(1)
    except Exception:
        pass

from . import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from .config import ConfigStore
from .crypto import read_profile_asset, resolve_encrypted_asset_path, write_profile_asset
from .models_registry import ModelRegistry


SHEET_SUFFIXES = (
    "-sheet", "_sheet", ".sheet", " sheet",
    "-sheets", "_sheets", ".sheets", " sheets",
    "-contact", "_contact", "-contactsheet", "_contactsheet",
    "-contact-sheet", "_contact_sheet", " contact sheet",
    "-mosaic", "_mosaic", "-thumbnails", "_thumbnails",
    "-thumbs", "_thumbs", "-preview", "_preview", "-grid", "_grid",
    "-storyboard", "_storyboard", "-montage", "_montage",
    "-screenshots", "_screenshots", " screenshots",
    "-screencaps", "_screencaps", "-caps", "_caps",
    "-tiles", "_tiles", "-tile", "_tile", "-s", "_s",
)

COVER_SUFFIXES = (
    "", "-cover", "_cover", ".cover", " cover",
    "-poster", "_poster", ".poster", " poster",
    "-front", "_front", " front",
    "-jacket", "_jacket", " jacket",
    "-boxart", "_boxart", " boxart",
    "-folder", "_folder", " folder",
    "-fanart", "_fanart", " fanart",
    "-keyart", "_keyart", " keyart",
    "-artwork", "_artwork", " artwork",
)

STILL_SUFFIXES = (
    "-thumb", "_thumb",
    "-screen", "_screen", "-screenshot", "_screenshot",
    "-still", "_still", "-backdrop", "_backdrop", "-banner", "_banner",
)

FOLDER_SHEET_STEMS = {
    "sheet", "sheets", "contactsheet", "contact_sheet", "contact-sheet",
    "screenshots", "thumbnails", "thumbs", "mosaic", "grid",
    "montage", "storyboard", "screencaps", "caps",
}

FOLDER_COVER_STEMS = {
    "cover", "poster", "folder", "front", "jacket", "boxart",
    "fanart", "keyart", "artwork",
}


@dataclass
class DetectedFace:
    x: float
    y: float
    w: float
    h: float
    score: float
    landmarks: list[tuple[float, float]]  # right_eye, left_eye, nose, right_mouth, left_mouth
    sharpness: float
    yaw_est: float
    pitch_est: float
    raw_row: np.ndarray
    detector_kind: str = "yunet"
    roll_deg: float = 0.0
    eye_roll_deg: float = 0.0


# Canonical InsightFace / ArcFace 112x112 5-point similarity alignment template
ARCFACE_REF_PTS_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# Shared process-wide DirectML execution lock to prevent concurrent DX12 command-queue contention
_DML_EXEC_LOCK = threading.RLock()

# Cached elliptical face oval mask for XSeg 256x256 output (excludes hair/neck/background corners)
_XSEG_OVAL_MASK_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_xseg_oval_mask(h: int, w: int) -> np.ndarray:
    key = (int(h), int(w))
    m = _XSEG_OVAL_MASK_CACHE.get(key)
    if m is not None:
        return m
    yy, xx = np.ogrid[:h, :w]
    cx, cy = 0.50 * w, 0.525 * h
    rx, ry = max(1.0, 0.205 * w), max(1.0, 0.25 * h)
    m = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
    _XSEG_OVAL_MASK_CACHE[key] = m
    return m


def _estimate_roll_aligned_pose(lm: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Compute (yaw_est, pitch_est, eye_roll_deg) in the roll-aligned eye coordinate frame.

    Prevents pitch explosion (-8..-77) on tilted, reclining, or sideways faces.
    """
    dx = lm[1][0] - lm[0][0]
    dy = lm[1][1] - lm[0][1]
    eye_dist = max(1.0, math.hypot(dx, dy))
    eye_roll_deg = math.degrees(math.atan2(dy, dx))
    ux, uy = dx / eye_dist, dy / eye_dist
    vx, vy = -uy, ux
    eye_mid_x = 0.5 * (lm[0][0] + lm[1][0])
    eye_mid_y = 0.5 * (lm[0][1] + lm[1][1])
    mouth_mid_x = 0.5 * (lm[3][0] + lm[4][0])
    mouth_mid_y = 0.5 * (lm[3][1] + lm[4][1])
    nose_dx = lm[2][0] - eye_mid_x
    nose_dy = lm[2][1] - eye_mid_y
    yaw_est = (nose_dx * ux + nose_dy * uy) / eye_dist
    mouth_v = (mouth_mid_x - eye_mid_x) * vx + (mouth_mid_y - eye_mid_y) * vy
    nose_v = nose_dx * vx + nose_dy * vy
    if mouth_v <= 1.0:
        # Inverted / severely mangled landmarks — signal strong bad pitch for counter-rotation refinement
        pitch_est = -1.5
    else:
        pitch_est = (nose_v / mouth_v) - 0.5
    return float(yaw_est), float(pitch_est), float(eye_roll_deg)


def _snap_counter_rotation_angle(eye_roll_deg: float) -> float:
    """Snap a detected eye-line roll angle to the nearest canonical counter-rotation."""
    # Positive cv2 rotation angle rotates CCW; to undo clockwise eye roll (+angle), rotate +eye_roll_deg
    options = (-90.0, -40.0, 40.0, 90.0, 180.0)
    def _circ_dist(a: float, b: float) -> float:
        d = (a - b) % 360.0
        return min(d, 360.0 - d)
    return min(options, key=lambda ang: _circ_dist(ang, eye_roll_deg))


def select_ort_providers(prefer_gpu: bool = True) -> list[str]:
    """Return prioritized ONNX Runtime Execution Providers (CUDA -> DirectML -> CPU)."""
    try:
        avail = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]
    ordered: list[str] = []
    if prefer_gpu:
        for ep in ("CUDAExecutionProvider", "DmlExecutionProvider"):
            if ep in avail:
                ordered.append(ep)
    if "CPUExecutionProvider" in avail or not ordered:
        ordered.append("CPUExecutionProvider")
    return ordered


def create_ort_session(
    onnx_path: str,
    *,
    prefer_gpu: bool = True,
    is_quantized: bool = True,
) -> ort.InferenceSession:
    """Create an optimized ONNX Runtime session with DirectML/CUDA settings and safe CPU fallback."""
    providers = select_ort_providers(prefer_gpu=prefer_gpu)
    if "DmlExecutionProvider" in providers or "CUDAExecutionProvider" in providers:
        gpu_opts = ort.SessionOptions()
        gpu_opts.log_severity_level = 3
        if "DmlExecutionProvider" in providers:
            # DirectML requires sequential + no mem_pattern. FP32 CNNs get 7-17% speedup with ORT_ENABLE_ALL;
            # keep ORT_ENABLE_BASIC only for INT8 quantized ViT graphs where full fusion can segfault.
            gpu_opts.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                if is_quantized
                else ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )
            gpu_opts.enable_mem_pattern = False
            gpu_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        else:
            gpu_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            return ort.InferenceSession(onnx_path, sess_options=gpu_opts, providers=providers)
        except Exception:
            pass
    cpu_opts = ort.SessionOptions()
    cpu_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cpu_opts.log_severity_level = 3
    return ort.InferenceSession(onnx_path, sess_options=cpu_opts, providers=["CPUExecutionProvider"])


def _umeyama_2d(src: np.ndarray, dst: np.ndarray) -> Optional[np.ndarray]:
    """Deterministic closed-form 2D Umeyama similarity transform (matches InsightFace norm_crop)."""
    if src.shape != dst.shape or src.shape[0] < 3 or src.shape[1] != 2:
        return None
    src_f = src.astype(np.float64)
    dst_f = dst.astype(np.float64)
    src_mean = src_f.mean(axis=0)
    dst_mean = dst_f.mean(axis=0)
    src_demean = src_f - src_mean
    dst_demean = dst_f - dst_mean
    src_var = float(np.sum(src_demean * src_demean) / src_f.shape[0])
    if src_var <= 1e-12:
        return None
    cov = (dst_demean.T @ src_demean) / float(src_f.shape[0])
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    det_c = float(np.linalg.det(cov))
    if det_c < 0.0 or (abs(det_c) < 1e-12 and float(np.linalg.det(U)) * float(np.linalg.det(Vt)) < 0.0):
        d[1] = -1.0
    R = U @ np.diag(d) @ Vt
    scale = float(np.sum(S * d)) / src_var
    if not math.isfinite(scale) or scale <= 1e-9:
        return None
    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = scale * R
    M[:, 2] = dst_mean - (scale * R @ src_mean)
    if not np.all(np.isfinite(M)):
        return None
    return M.astype(np.float32)


def align_face_5pt(
    bgr_img: np.ndarray,
    landmarks: list[tuple[float, float]],
    out_size: int = 112,
    bbox: Optional[tuple[float, float, float, float] | list[float]] = None,
) -> np.ndarray:
    """Warp a face upright to canonical 5-point ArcFace/AdaFace geometry using Umeyama similarity transform."""
    src = np.asarray(landmarks, dtype=np.float32)
    dst = ARCFACE_REF_PTS_112 * (float(out_size) / 112.0)
    M = _umeyama_2d(src, dst)
    if M is None or np.isnan(M).any():
        M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
    if M is None or np.isnan(M).any():
        h, w = bgr_img.shape[:2]
        if bbox is not None and len(bbox) >= 4:
            bx, by, bw, bh = [float(v) for v in bbox[:4]]
            x0 = max(0, int(round(bx)))
            y0 = max(0, int(round(by)))
            x1 = min(w, int(round(bx + bw)))
            y1 = min(h, int(round(by + bh)))
            if x1 - x0 >= 12 and y1 - y0 >= 12:
                crop = bgr_img[y0:y1, x0:x1]
                interp = cv2.INTER_AREA if max(crop.shape[:2]) > out_size * 2 else cv2.INTER_LINEAR
                return cv2.resize(crop, (out_size, out_size), interpolation=interp)
        if src.shape[0] >= 2:
            xs = src[:, 0]
            ys = src[:, 1]
            span = max(16.0, float(max(xs.max() - xs.min(), ys.max() - ys.min()))) * 2.1
            cx, cy = float(xs.mean()), float(ys.mean())
            x0 = max(0, int(round(cx - span * 0.5)))
            y0 = max(0, int(round(cy - span * 0.5)))
            x1 = min(w, int(round(cx + span * 0.5)))
            y1 = min(h, int(round(cy + span * 0.5)))
            if x1 - x0 >= 12 and y1 - y0 >= 12:
                crop = bgr_img[y0:y1, x0:x1]
                interp = cv2.INTER_AREA if max(crop.shape[:2]) > out_size * 2 else cv2.INTER_LINEAR
                return cv2.resize(crop, (out_size, out_size), interpolation=interp)
        return cv2.resize(bgr_img, (out_size, out_size), interpolation=cv2.INTER_AREA if max(h, w) > out_size * 2 else cv2.INTER_LINEAR)
    # Pre-downscale with INTER_AREA when shrinking >2x to avoid aliasing on 4K close-ups.
    scale_mag = math.hypot(float(M[0, 0]), float(M[0, 1]))
    if 0.0 < scale_mag < 0.5:
        pre = min(0.5, scale_mag * 1.5)
        h, w = bgr_img.shape[:2]
        nw = max(16, int(round(w * pre)))
        nh = max(16, int(round(h * pre)))
        work = cv2.resize(bgr_img, (nw, nh), interpolation=cv2.INTER_AREA)
        M_scaled = M.copy()
        M_scaled[:, :2] /= pre
        return cv2.warpAffine(work, M_scaled, (out_size, out_size), borderValue=(0, 0, 0))
    return cv2.warpAffine(bgr_img, M, (out_size, out_size), borderValue=(0, 0, 0))


def _warp_xseg_context_crop(
    bgr_img: np.ndarray,
    landmarks: list[tuple[float, float]],
    out_size: int = 256,
    context_scale: float = 1.56,
) -> Optional[np.ndarray]:
    """Warp a natural wider-context 256x256 face crop directly from full image for DFL XSeg."""
    try:
        src = np.asarray(landmarks, dtype=np.float32)
        center_112 = np.array([56.0, 56.0], dtype=np.float32)
        dst = (ARCFACE_REF_PTS_112 - center_112) / float(context_scale) + center_112
        dst = dst * (float(out_size) / 112.0)
        M = _umeyama_2d(src, dst)
        if M is None or np.isnan(M).any():
            return None
        return cv2.warpAffine(
            bgr_img,
            M,
            (out_size, out_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except Exception:
        return None


def _crop_role_context(bgr_img: np.ndarray, face: DetectedFace, out_size: int = 96) -> Optional[np.ndarray]:
    """Extract upright landmark-aligned 1.5x context crop for age-free genderage.onnx (bbox fallback)."""
    if face.landmarks and len(face.landmarks) >= 5:
        warped = _warp_xseg_context_crop(bgr_img, face.landmarks, out_size=out_size, context_scale=1.50)
        if warped is not None and warped.size > 0:
            return warped
    try:
        h, w = bgr_img.shape[:2]
        side = max(face.w, face.h) * 1.5
        if side < 16.0:
            return None
        cx = face.x + face.w * 0.5
        cy = face.y + face.h * 0.5
        x0 = int(round(cx - side * 0.5))
        y0 = int(round(cy - side * 0.5))
        x1 = int(round(cx + side * 0.5))
        y1 = int(round(cy + side * 0.5))
        pad_l = max(0, -x0)
        pad_t = max(0, -y0)
        pad_r = max(0, x1 - w)
        pad_b = max(0, y1 - h)
        crop = bgr_img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        if crop.size == 0:
            return None
        if pad_l or pad_t or pad_r or pad_b:
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    except Exception:
        return None


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> list[int]:
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-8)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDDetector:
    """Pure NumPy + ONNX Runtime SCRFD-10GF 5-point face detector."""

    def __init__(self, onnx_path: str, *, prefer_gpu: bool = True, input_size: tuple[int, int] = (640, 640)):
        self.onnx_path = onnx_path
        self.input_size = input_size
        self.sess = create_ort_session(onnx_path, prefer_gpu=prefer_gpu, is_quantized=False)
        self.input_name = self.sess.get_inputs()[0].name
        self._strides = (8, 16, 32)
        self._num_anchors = 2
        self._center_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._infer_lock = _DML_EXEC_LOCK

    def _centers(self, h: int, w: int, stride: int) -> np.ndarray:
        key = (h, w, stride)
        cached = self._center_cache.get(key)
        if cached is not None:
            return cached
        centers = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32) * float(stride)
        centers = centers.reshape((-1, 2))
        centers = np.stack([centers] * self._num_anchors, axis=1).reshape((-1, 2))
        self._center_cache[key] = centers
        return centers

    def _detect_on_canvas(
        self,
        canvas: np.ndarray,
        det_scale: float,
        pad_x: float,
        pad_y: float,
        score_threshold: float,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        tw, th = self.input_size
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = np.transpose((rgb - 127.5) / 128.0, (2, 0, 1))[None, :, :, :].astype(np.float32)
        with self._infer_lock:
            outs = self.sess.run(None, {self.input_name: blob})

        fmc = 3
        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kps_list: list[np.ndarray] = []
        for idx, stride in enumerate(self._strides):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + fmc] * float(stride)
            kps_preds = outs[idx + fmc * 2] * float(stride)
            fh = th // stride
            fw = tw // stride
            centers = self._centers(fh, fw, stride)
            pos = np.where(scores >= score_threshold)[0]
            if pos.size == 0:
                continue
            cx = centers[pos, 0]
            cy = centers[pos, 1]
            bp = bbox_preds[pos]
            bx1 = (cx - bp[:, 0] - pad_x) / det_scale
            by1 = (cy - bp[:, 1] - pad_y) / det_scale
            bx2 = (cx + bp[:, 2] - pad_x) / det_scale
            by2 = (cy + bp[:, 3] - pad_y) / det_scale
            bboxes = np.stack([bx1, by1, bx2, by2], axis=-1)
            kp = kps_preds[pos].reshape((-1, 5, 2))
            kp[:, :, 0] = (kp[:, :, 0] + cx[:, None] - pad_x) / det_scale
            kp[:, :, 1] = (kp[:, :, 1] + cy[:, None] - pad_y) / det_scale
            scores_list.append(scores[pos])
            bboxes_list.append(bboxes)
            kps_list.append(kp)
        return scores_list, bboxes_list, kps_list

    def detect(
        self,
        bgr_img: np.ndarray,
        *,
        score_threshold: float = 0.50,
        nms_threshold: float = 0.40,
        top_k: int = 50,
        allow_closeup_retry: bool = True,
    ) -> list[tuple[np.ndarray, float, np.ndarray]]:
        """Return list of (xyxy_box, score, kps_5x2) in original image coordinates."""
        ih, iw = bgr_img.shape[:2]
        tw, th = self.input_size
        im_ratio = float(ih) / float(max(1, iw))
        model_ratio = float(th) / float(max(1, tw))
        if im_ratio > model_ratio:
            new_h = th
            new_w = max(1, int(round(new_h / im_ratio)))
        else:
            new_w = tw
            new_h = max(1, int(round(new_w * im_ratio)))
        det_scale = float(new_h) / float(max(1, ih))
        resized = cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        canvas[:new_h, :new_w, :] = resized

        scores_list, bboxes_list, kps_list = self._detect_on_canvas(
            canvas, det_scale, 0.0, 0.0, score_threshold
        )

        # Close-up / tight-portrait fallback: SCRFD stride-32 anchors miss faces filling >65% of canvas.
        # Allow standard 9:16 portrait and 16:9 widescreen aspect ratios while skipping solid/blank frames.
        aspect = float(iw) / float(max(1, ih))
        if (
            not scores_list
            and allow_closeup_retry
            and min(ih, iw) >= 48
            and 0.50 <= aspect <= 1.85
            and float(resized.std()) >= 4.0
        ):
            zoom = 0.56
            zw = max(1, int(round(new_w * zoom)))
            zh = max(1, int(round(new_h * zoom)))
            z_scale = float(zh) / float(max(1, ih))
            border_bgr = np.mean(resized, axis=(0, 1)).astype(np.uint8)
            z_canvas = np.empty((th, tw, 3), dtype=np.uint8)
            z_canvas[:, :] = border_bgr
            px = (tw - zw) // 2
            py = (th - zh) // 2
            z_resized = cv2.resize(resized, (zw, zh), interpolation=cv2.INTER_AREA)
            z_canvas[py:py + zh, px:px + zw, :] = z_resized
            scores_list, bboxes_list, kps_list = self._detect_on_canvas(
                z_canvas, z_scale, float(px), float(py), score_threshold
            )

        if not scores_list:
            return []
        all_scores = np.concatenate(scores_list, axis=0)
        all_boxes = np.concatenate(bboxes_list, axis=0)
        all_boxes[:, 0] = np.clip(all_boxes[:, 0], 0.0, float(iw))
        all_boxes[:, 1] = np.clip(all_boxes[:, 1], 0.0, float(ih))
        all_boxes[:, 2] = np.clip(all_boxes[:, 2], 0.0, float(iw))
        all_boxes[:, 3] = np.clip(all_boxes[:, 3], 0.0, float(ih))
        all_kps = np.concatenate(kps_list, axis=0)
        keep = _nms_boxes(all_boxes, all_scores, iou_thresh=nms_threshold)[:top_k]
        return [(all_boxes[i], float(all_scores[i]), all_kps[i]) for i in keep]


def _make_detected_face_from_xyxy_kps(
    bgr_img: np.ndarray,
    box: np.ndarray,
    score: float,
    kps: np.ndarray,
    *,
    detector_kind: str,
    roll_deg: float = 0.0,
) -> Optional[DetectedFace]:
    h, w = bgr_img.shape[:2]
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    fw = max(0.0, x2 - x1)
    fh = max(0.0, y2 - y1)
    x0 = max(0, int(x1))
    y0 = max(0, int(y1))
    xc1 = min(w, int(x2))
    yc1 = min(h, int(y2))
    if xc1 - x0 < 16 or yc1 - y0 < 16:
        return None
    crop = bgr_img[y0:yc1, x0:xc1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray_112 = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA if max(gray.shape[:2]) > 112 else cv2.INTER_LINEAR)
    sharpness = float(cv2.Laplacian(gray_112, cv2.CV_64F).var())
    lm = [(float(kps[i, 0]), float(kps[i, 1])) for i in range(5)]
    yaw_est, pitch_est, eye_roll_deg = _estimate_roll_aligned_pose(lm)
    raw_row = np.array(
        [
            x1, y1, fw, fh,
            lm[0][0], lm[0][1], lm[1][0], lm[1][1],
            lm[2][0], lm[2][1], lm[3][0], lm[3][1], lm[4][0], lm[4][1],
            score,
        ],
        dtype=np.float32,
    )
    return DetectedFace(
        x=x1, y=y1, w=fw, h=fh,
        score=float(score),
        landmarks=lm,
        sharpness=sharpness,
        yaw_est=yaw_est,
        pitch_est=pitch_est,
        raw_row=raw_row,
        detector_kind=detector_kind,
        roll_deg=float(roll_deg),
        eye_roll_deg=eye_roll_deg,
    )


def _rotate_image_expanded(bgr_img: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate image around center with expanded canvas and return (rotated_bgr, inv_affine_2x3)."""
    h, w = bgr_img.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    nw = max(1, int(round((h * sin_a) + (w * cos_a))))
    nh = max(1, int(round((h * cos_a) + (w * sin_a))))
    M[0, 2] += (nw * 0.5) - cx
    M[1, 2] += (nh * 0.5) - cy
    rotated = cv2.warpAffine(bgr_img, M, (nw, nh), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    inv_M = cv2.invertAffineTransform(M)
    return rotated, inv_M


def _map_points_affine(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    homo = np.hstack([pts.astype(np.float32), ones])
    return (homo @ M.T).astype(np.float32)


class FaceEngine:
    """Thread-safe full visual ensemble: SCRFD-10GF/YuNet, SFace, ArcFace W600K, AdaFace IR-101,
    Face Occluder (FIQA), and Age-Free Performer Role filter.
    """

    CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self._lock = threading.Lock()
        self._cv_lock = threading.Lock()
        self._infer_lock = _DML_EXEC_LOCK
        self._pack_path_cache: dict[tuple[str, str], tuple[float, Optional[str]]] = {}
        self._yunet_path: Optional[str] = None
        self._sface_path: Optional[str] = None
        self._yunet_det: Optional[Any] = None
        self._yunet_det_path: Optional[str] = None
        self._sface_rec: Optional[Any] = None
        self._sface_rec_path: Optional[str] = None
        self._sface_ort_sess: Optional[ort.InferenceSession] = None
        self._sface_ort_path: Optional[str] = None
        self._scrfd_path: Optional[str] = None
        self._scrfd: Optional[SCRFDDetector] = None
        self._w600k_path: Optional[str] = None
        self._w600k_sess: Optional[ort.InferenceSession] = None
        self._adaface_path: Optional[str] = None
        self._adaface_sess: Optional[ort.InferenceSession] = None
        self._adaface_is_bgr: bool = True
        self._occluder_path: Optional[str] = None
        self._occluder_sess: Optional[ort.InferenceSession] = None
        self._role_path: Optional[str] = None
        self._role_sess: Optional[ort.InferenceSession] = None
        self._aux_model_id: Optional[str] = None
        self._aux_path: Optional[str] = None
        self._aux_sess: Optional[ort.InferenceSession] = None
        self._aux_arcface_raw_255: bool = False
        self._clip_scene_path: Optional[str] = None
        self._clip_scene_sess: Optional[ort.InferenceSession] = None
        self._sess_batch2_ok: dict[int, bool] = {}

    def invalidate_cache(self) -> None:
        """Reset all cached ONNX/OpenCV sessions and pack path lookups so updated models load immediately."""
        with self._lock:
            with self._infer_lock:
                with self._cv_lock:
                    self._pack_path_cache.clear()
                    self._sess_batch2_ok.clear()
                    self._yunet_path = None
                    self._sface_path = None
                    self._yunet_det = None
                    self._yunet_det_path = None
                    self._sface_rec = None
                    self._sface_rec_path = None
                    self._sface_ort_sess = None
                    self._sface_ort_path = None
                    self._scrfd = None
                    self._scrfd_path = None
                    self._w600k_sess = None
                    self._w600k_path = None
                    self._adaface_sess = None
                    self._adaface_path = None
                    self._adaface_is_bgr = True
                    self._occluder_sess = None
                    self._occluder_path = None
                    self._role_sess = None
                    self._role_path = None
                    self._aux_sess = None
                    self._aux_model_id = None
                    self._aux_path = None
                    self._aux_arcface_raw_255 = False
                    self._clip_scene_sess = None
                    self._clip_scene_path = None

    def _prefer_gpu(self) -> bool:
        try:
            return bool(self.registry.config_store.config.ai.prefer_gpu)
        except Exception:
            return True

    def _gpu_batching_enabled(self) -> bool:
        try:
            return bool(getattr(self.registry.config_store.config.ai, "enable_gpu_batching", True))
        except Exception:
            return True

    def _pack_file_path(self, pack_id: str, filename: str) -> Optional[str]:
        import time as _time
        key = (pack_id, filename)
        now = _time.monotonic()
        with self._lock:
            cached = self._pack_path_cache.get(key)
            if cached is not None and (now - cached[0]) < 60.0:
                cpath = cached[1]
                if cpath is None or Path(cpath).is_file():
                    return cpath
        resolved: Optional[str] = None
        try:
            info = self.registry.inspect_pack(pack_id, verify_hash=False)
            if info.get("ready"):
                f = (info.get("files") or {}).get(filename)
                if f and Path(f["path"]).is_file():
                    resolved = str(f["path"])
        except Exception:
            resolved = None
        with self._lock:
            self._pack_path_cache[key] = (now, resolved)
        return resolved

    def _ensure_scrfd(self) -> Optional[SCRFDDetector]:
        path = self._pack_file_path("scrfd-10g", "det_10g.onnx")
        if not path:
            return None
        with self._lock:
            if self._scrfd is not None and self._scrfd_path == path:
                return self._scrfd
            try:
                self._scrfd = SCRFDDetector(path, prefer_gpu=self._prefer_gpu())
                self._scrfd_path = path
                return self._scrfd
            except Exception:
                return None

    def _ensure_w600k(self) -> Optional[ort.InferenceSession]:
        path = self._pack_file_path("arcface-w600k", "w600k_r50.onnx")
        if not path:
            return None
        with self._lock:
            if self._w600k_sess is not None and self._w600k_path == path:
                return self._w600k_sess
            try:
                self._w600k_sess = create_ort_session(path, prefer_gpu=self._prefer_gpu(), is_quantized=False)
                self._w600k_path = path
                return self._w600k_sess
            except Exception:
                return None

    def _ensure_sface_ort(self) -> Optional[ort.InferenceSession]:
        try:
            _, sface_path = self._ensure_paths()
        except Exception:
            return None
        with self._lock:
            if self._sface_ort_sess is not None and self._sface_ort_path == sface_path:
                return self._sface_ort_sess
            try:
                self._sface_ort_sess = create_ort_session(sface_path, prefer_gpu=self._prefer_gpu(), is_quantized=False)
                self._sface_ort_path = sface_path
                return self._sface_ort_sess
            except Exception:
                self._sface_ort_sess = None
                self._sface_ort_path = None
                return None

    def _detect_adaface_expects_bgr(self, onnx_path: str) -> bool:
        """Detect whether AdaFace ONNX expects BGR or already contains CVLFace's internal channel flip."""
        try:
            head = Path(onnx_path).open("rb").read(131072)
            # CVLFace BaseModel wrapper inserts an internal channel flip (Slice/ReverseSequence/Gather on channel axis)
            # or names the flip op before the first Conv layer, meaning the ONNX itself accepts RGB.
            if b"flip" in head.lower() or b"reversesequence" in head.lower() or b"input_color_flip" in head.lower():
                return False
        except Exception:
            pass
        return True

    def _ensure_adaface(self) -> Optional[ort.InferenceSession]:
        path = self._pack_file_path("adaface-ir101", "adaface_ir101.onnx")
        if not path:
            return None
        with self._lock:
            if self._adaface_sess is not None and self._adaface_path == path:
                return self._adaface_sess
            try:
                self._adaface_sess = create_ort_session(path, prefer_gpu=self._prefer_gpu(), is_quantized=False)
                self._adaface_path = path
                self._adaface_is_bgr = self._detect_adaface_expects_bgr(path)
                return self._adaface_sess
            except Exception:
                return None

    def _ensure_occluder(self) -> Optional[ort.InferenceSession]:
        path = self._pack_file_path("face-occluder", "face_occluder.onnx")
        if not path:
            return None
        with self._lock:
            if self._occluder_sess is not None and self._occluder_path == path:
                return self._occluder_sess
            try:
                self._occluder_sess = create_ort_session(path, prefer_gpu=self._prefer_gpu(), is_quantized=False)
                self._occluder_path = path
                return self._occluder_sess
            except Exception:
                return None

    def _ensure_role(self) -> Optional[ort.InferenceSession]:
        path = self._pack_file_path("performer-role-face", "genderage.onnx")
        if not path:
            return None
        with self._lock:
            if self._role_sess is not None and self._role_path == path:
                return self._role_sess
            try:
                # Tiny 1.3 MB CNN runs faster on CPU (0.50ms vs 0.61ms DML, 33ms vs 492ms compile, 0 MB VRAM)
                self._role_sess = create_ort_session(path, prefer_gpu=False)
                self._role_path = path
                return self._role_sess
            except Exception:
                return None

    def _ensure_clip_scene(self) -> Optional[ort.InferenceSession]:
        path = self._pack_file_path("clip-vit-b32", "clip-vit-b32-visual.onnx")
        if not path:
            return None
        with self._lock:
            if self._clip_scene_sess is not None and self._clip_scene_path == path:
                return self._clip_scene_sess
            try:
                self._clip_scene_sess = create_ort_session(
                    path, prefer_gpu=self._prefer_gpu(), is_quantized=True
                )
                self._clip_scene_path = path
                return self._clip_scene_sess
            except Exception:
                return None

    def _ensemble_enabled(self) -> bool:
        try:
            return bool(self.registry.config_store.config.ai.face_ensemble_enabled)
        except Exception:
            return True

    def active_detector_mode(self) -> str:
        """Deterministic detector mode string ('scrfd' or 'yunet') that does not depend on lazy init order."""
        if self._ensemble_enabled() and self._pack_file_path("scrfd-10g", "det_10g.onnx") is not None:
            return "scrfd"
        return "yunet"

    def active_face_stack_info(self) -> dict[str, Any]:
        """Summarize active ensemble detectors, 512-D recognition backbones, FIQA, role filter & provider."""
        ensemble_on = self._ensemble_enabled()
        has_scrfd = self._pack_file_path("scrfd-10g", "det_10g.onnx") is not None
        has_w600k = self._pack_file_path("arcface-w600k", "w600k_r50.onnx") is not None
        has_adaface = self._pack_file_path("adaface-ir101", "adaface_ir101.onnx") is not None
        has_arc_r100 = self._pack_file_path("arcface-r100", "arcfaceresnet100-8.onnx") is not None
        has_occ = self._pack_file_path("face-occluder", "face_occluder.onnx") is not None
        has_role = self._pack_file_path("performer-role-face", "genderage.onnx") is not None
        backbones = ["SFace (128-D)"]
        if ensemble_on:
            if has_w600k:
                backbones.insert(0, "ArcFace WebFace600K R50 (512-D)")
            if has_adaface:
                backbones.insert(0, "AdaFace IR-101 WebFace12M (512-D)")
            if not has_w600k and has_arc_r100:
                backbones.insert(0, "ArcFace R100 (512-D)")
        providers = select_ort_providers(prefer_gpu=self._prefer_gpu())
        active_ep = providers[0] if providers else "CPUExecutionProvider"
        for live_sess in (self._w600k_sess, self._adaface_sess, self._scrfd.sess if self._scrfd is not None else None):
            if live_sess is not None:
                try:
                    live_ps = live_sess.get_providers()
                    if live_ps:
                        active_ep = live_ps[0]
                        break
                except Exception:
                    pass
        return {
            "detector": "SCRFD-10GF + YuNet fallback" if (ensemble_on and has_scrfd) else "YuNet",
            "ensemble_enabled": ensemble_on,
            "scrfd_ready": has_scrfd,
            "w600k_ready": has_w600k,
            "adaface_ready": has_adaface,
            "occluder_ready": has_occ,
            "role_filter_ready": has_role,
            "backbones": backbones,
            "providers": providers,
            "active_provider": active_ep,
        }

    def _ensure_paths(self) -> tuple[str, str]:
        with self._lock:
            if self._yunet_path and self._sface_path and Path(self._yunet_path).exists() and Path(self._sface_path).exists():
                return self._yunet_path, self._sface_path
        info = self.registry.inspect_pack("yunet-sface")
        if not info.get("ready"):
            raise RuntimeError("YuNet + SFace model pack is not ready")
        files = info["files"]
        yp = files["face_detection_yunet_2023mar.onnx"]["path"]
        sp = files["face_recognition_sface_2021dec.onnx"]["path"]
        with self._lock:
            self._yunet_path = yp
            self._sface_path = sp
            return yp, sp

    def is_available(self) -> bool:
        try:
            self._ensure_paths()
            return True
        except Exception:
            return False

    def _detect_upright_single(
        self,
        bgr_img: np.ndarray,
        *,
        score_threshold: float = 0.62,
        nms_threshold: float = 0.3,
        max_side: int = 1280,
        use_scrfd: bool = True,
        roll_deg: float = 0.0,
        allow_closeup_retry: bool = True,
    ) -> list[DetectedFace]:
        h, w = bgr_img.shape[:2]
        if h < 20 or w < 20:
            return []

        if use_scrfd:
            scrfd = self._ensure_scrfd()
            if scrfd is not None:
                try:
                    # SCRFD scores are calibrated lower than YuNet; map 0.76 -> 0.56 to preserve small-face recall
                    scrfd_thr = max(0.38, min(0.70, score_threshold - 0.20))
                    dets = scrfd.detect(
                        bgr_img,
                        score_threshold=scrfd_thr,
                        nms_threshold=max(0.35, nms_threshold),
                        allow_closeup_retry=allow_closeup_retry,
                    )
                    scrfd_results: list[DetectedFace] = []
                    for box, sc, kps in dets:
                        df = _make_detected_face_from_xyxy_kps(
                            bgr_img, box, sc, kps, detector_kind="scrfd", roll_deg=roll_deg
                        )
                        if df is not None:
                            scrfd_results.append(df)
                    scrfd_results.sort(key=lambda f: f.score * math.sqrt(max(1.0, f.w * f.h)), reverse=True)
                    # Return directly even when empty so we don't burn redundant YuNet passes on every empty frame
                    return scrfd_results
                except Exception:
                    pass

        yunet_path, _ = self._ensure_paths()
        scale = 1.0
        work = bgr_img
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            work = cv2.resize(bgr_img, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)

        wh, ww = work.shape[:2]
        with self._cv_lock:
            if self._yunet_det is None or self._yunet_det_path != yunet_path:
                self._yunet_det = cv2.FaceDetectorYN.create(
                    yunet_path,
                    "",
                    (ww, wh),
                    score_threshold=float(score_threshold),
                    nms_threshold=float(nms_threshold),
                    top_k=50,
                )
                self._yunet_det_path = yunet_path
            else:
                self._yunet_det.setInputSize((ww, wh))
                self._yunet_det.setScoreThreshold(float(score_threshold))
                self._yunet_det.setNMSThreshold(float(nms_threshold))
            _, faces = self._yunet_det.detect(work)
        if faces is None or len(faces) == 0:
            return []

        results: list[DetectedFace] = []
        inv_scale = 1.0 / scale
        for row in faces:
            scaled = row.copy().astype(np.float32)
            scaled[0:14] *= inv_scale
            x, y, fw, fh = float(scaled[0]), float(scaled[1]), float(scaled[2]), float(scaled[3])
            score = float(scaled[14])
            x0 = max(0, int(x))
            y0 = max(0, int(y))
            x1 = min(w, int(x + fw))
            y1 = min(h, int(y + fh))
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            crop = bgr_img[y0:y1, x0:x1]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray_112 = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA if max(gray.shape[:2]) > 112 else cv2.INTER_LINEAR)
            sharpness = float(cv2.Laplacian(gray_112, cv2.CV_64F).var())

            lm = [
                (float(scaled[4]), float(scaled[5])),
                (float(scaled[6]), float(scaled[7])),
                (float(scaled[8]), float(scaled[9])),
                (float(scaled[10]), float(scaled[11])),
                (float(scaled[12]), float(scaled[13])),
            ]
            # Roll-aligned yaw, pitch, and eye roll from 5-point landmarks
            yaw_est, pitch_est, eye_roll_deg = _estimate_roll_aligned_pose(lm)

            results.append(
                DetectedFace(
                    x=x, y=y, w=fw, h=fh,
                    score=score,
                    landmarks=lm,
                    sharpness=sharpness,
                    yaw_est=yaw_est,
                    pitch_est=pitch_est,
                    raw_row=scaled,
                    detector_kind="yunet",
                    roll_deg=float(roll_deg),
                    eye_roll_deg=eye_roll_deg,
                )
            )
        results.sort(key=lambda f: f.score * math.sqrt(max(1.0, f.w * f.h)), reverse=True)
        return results

    def detect_faces(
        self,
        bgr_img: np.ndarray,
        *,
        score_threshold: float = 0.62,
        nms_threshold: float = 0.3,
        max_side: int = 1280,
        allow_rotated: bool = False,
        allow_closeup_retry: bool = True,
    ) -> list[DetectedFace]:
        if bgr_img is None or bgr_img.size == 0:
            return []
        ensemble_on = self._ensemble_enabled()

        upright = self._detect_upright_single(
            bgr_img,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            max_side=max_side,
            use_scrfd=ensemble_on,
            roll_deg=0.0,
            allow_closeup_retry=allow_closeup_retry,
        )
        if not allow_rotated:
            return upright

        h, w = bgr_img.shape[:2]

        # Refine any upright detection whose landmarks indicate severe roll (>35 deg) or inverted geometry.
        # SCRFD often triggers upright on 60-180 deg faces with distorted landmarks; re-detecting at the
        # counter-rotation angle restores clean landmarks and high-fidelity embeddings.
        if upright:
            refined: list[DetectedFace] = []
            for df in upright:
                if abs(df.eye_roll_deg) <= 35.0 and abs(df.pitch_est) <= 0.75:
                    refined.append(df)
                    continue
                pad = max(df.w, df.h) * 0.65
                rx0 = max(0, int(math.floor(df.x - pad)))
                ry0 = max(0, int(math.floor(df.y - pad)))
                rx1 = min(w, int(math.ceil(df.x + df.w + pad)))
                ry1 = min(h, int(math.ceil(df.y + df.h + pad)))
                roi = bgr_img[ry0:ry1, rx0:rx1]
                best_ref: Optional[DetectedFace] = None
                if roi.shape[0] >= 24 and roi.shape[1] >= 24:
                    target_ang = _snap_counter_rotation_angle(df.eye_roll_deg)
                    # Try snapped angle first, then opposite/180 fallback if pitch still inverted
                    try_angles = [target_ang]
                    if target_ang != 180.0 and df.pitch_est < -1.0:
                        try_angles.append(180.0)
                    for ang in try_angles:
                        rot_roi, inv_roi = _rotate_image_expanded(roi, ang)
                        rfound = self._detect_upright_single(
                            rot_roi,
                            score_threshold=max(0.45, score_threshold - 0.08),
                            nms_threshold=nms_threshold,
                            max_side=640,
                            use_scrfd=ensemble_on,
                            roll_deg=ang,
                            allow_closeup_retry=False,
                        )
                        if not rfound:
                            continue
                        rf = max(rfound, key=lambda c: c.score * (1.0 - min(0.5, abs(c.eye_roll_deg) / 180.0)))
                        if abs(rf.eye_roll_deg) > 42.0 or abs(rf.pitch_est) > 0.85:
                            continue
                        orig_kps = _map_points_affine(np.asarray(rf.landmarks, dtype=np.float32), inv_roi)
                        orig_kps[:, 0] += float(rx0)
                        orig_kps[:, 1] += float(ry0)
                        rot_center = np.array([[rf.x + rf.w * 0.5, rf.y + rf.h * 0.5]], dtype=np.float32)
                        orig_center = _map_points_affine(rot_center, inv_roi)[0]
                        ocx = float(orig_center[0]) + float(rx0)
                        ocy = float(orig_center[1]) + float(ry0)
                        tight_w = max(1.0, float(rf.w))
                        tight_h = max(1.0, float(rf.h))
                        ox1 = max(0.0, min(float(w) - 1.0, ocx - tight_w * 0.5))
                        oy1 = max(0.0, min(float(h) - 1.0, ocy - tight_h * 0.5))
                        ox2 = min(float(w), max(ox1 + 1.0, ocx + tight_w * 0.5))
                        oy2 = min(float(h), max(oy1 + 1.0, ocy + tight_h * 0.5))
                        tight_w = max(1.0, ox2 - ox1)
                        tight_h = max(1.0, oy2 - oy1)
                        sharp_crop = bgr_img[int(oy1):int(oy2), int(ox1):int(ox2)]
                        if sharp_crop.size > 0:
                            s_gray = cv2.cvtColor(sharp_crop, cv2.COLOR_BGR2GRAY)
                            s_112 = cv2.resize(s_gray, (112, 112), interpolation=cv2.INTER_AREA if max(s_gray.shape[:2]) > 112 else cv2.INTER_LINEAR)
                            ref_sharp = float(cv2.Laplacian(s_112, cv2.CV_64F).var())
                        else:
                            ref_sharp = rf.sharpness
                        raw_row = np.array(
                            [
                                ox1, oy1, tight_w, tight_h,
                                orig_kps[0, 0], orig_kps[0, 1], orig_kps[1, 0], orig_kps[1, 1],
                                orig_kps[2, 0], orig_kps[2, 1], orig_kps[3, 0], orig_kps[3, 1],
                                orig_kps[4, 0], orig_kps[4, 1], rf.score,
                            ],
                            dtype=np.float32,
                        )
                        best_ref = DetectedFace(
                            x=ox1, y=oy1, w=tight_w, h=tight_h,
                            score=rf.score,
                            landmarks=[(float(orig_kps[i, 0]), float(orig_kps[i, 1])) for i in range(5)],
                            sharpness=ref_sharp,
                            yaw_est=rf.yaw_est,
                            pitch_est=rf.pitch_est,
                            raw_row=raw_row,
                            detector_kind=f"{rf.detector_kind}_rot",
                            roll_deg=ang,
                            eye_roll_deg=rf.eye_roll_deg,
                        )
                        break
                refined.append(best_ref if best_ref is not None else df)
            return refined

        # Pre-downscale ONCE before rotating to avoid 4x full-4K single-threaded warpAffine (~5x faster!)
        rot_max_side = 640 if ensemble_on else min(max_side, 960)
        pre_scale = 1.0
        base_small = bgr_img
        if max(h, w) > rot_max_side:
            pre_scale = rot_max_side / float(max(h, w))
            base_small = cv2.resize(
                bgr_img,
                (max(32, int(round(w * pre_scale))), max(32, int(round(h * pre_scale)))),
                interpolation=cv2.INTER_AREA,
            )
        inv_pre_scale = 1.0 / pre_scale

        # Rotated fallback for tilted, reclining, sideways, or upside-down POV shots
        candidates: list[DetectedFace] = []
        for angle in (-40.0, 40.0, -90.0, 90.0, 180.0):
            rot_img, inv_M = _rotate_image_expanded(base_small, angle)
            found = self._detect_upright_single(
                rot_img,
                score_threshold=max(0.55, score_threshold - 0.04),
                nms_threshold=nms_threshold,
                max_side=rot_max_side,
                use_scrfd=ensemble_on,
                roll_deg=angle,
                allow_closeup_retry=False,
            )
            strong_upright_hit = False
            for f in found:
                rot_center = np.array([[f.x + f.w * 0.5, f.y + f.h * 0.5]], dtype=np.float32)
                orig_center = _map_points_affine(rot_center, inv_M)[0] * inv_pre_scale
                ocx, ocy = float(orig_center[0]), float(orig_center[1])
                raw_tw = max(1.0, float(f.w) * inv_pre_scale)
                raw_th = max(1.0, float(f.h) * inv_pre_scale)
                ox1 = max(0.0, min(float(w) - 1.0, ocx - raw_tw * 0.5))
                oy1 = max(0.0, min(float(h) - 1.0, ocy - raw_th * 0.5))
                ox2 = min(float(w), max(ox1 + 1.0, ocx + raw_tw * 0.5))
                oy2 = min(float(h), max(oy1 + 1.0, ocy + raw_th * 0.5))
                orig_kps = _map_points_affine(np.asarray(f.landmarks, dtype=np.float32), inv_M) * inv_pre_scale
                tight_w = max(1.0, ox2 - ox1)
                tight_h = max(1.0, oy2 - oy1)
                if tight_w < 16.0 or tight_h < 16.0:
                    continue
                sharp_crop = bgr_img[int(oy1):int(oy2), int(ox1):int(ox2)]
                if sharp_crop.size > 0:
                    s_gray = cv2.cvtColor(sharp_crop, cv2.COLOR_BGR2GRAY)
                    s_112 = cv2.resize(s_gray, (112, 112), interpolation=cv2.INTER_AREA if max(s_gray.shape[:2]) > 112 else cv2.INTER_LINEAR)
                    cand_sharp = float(cv2.Laplacian(s_112, cv2.CV_64F).var())
                else:
                    cand_sharp = f.sharpness
                raw_row = np.array(
                    [
                        ox1, oy1, tight_w, tight_h,
                        orig_kps[0, 0], orig_kps[0, 1], orig_kps[1, 0], orig_kps[1, 1],
                        orig_kps[2, 0], orig_kps[2, 1], orig_kps[3, 0], orig_kps[3, 1],
                        orig_kps[4, 0], orig_kps[4, 1], f.score,
                    ],
                    dtype=np.float32,
                )
                candidates.append(
                    DetectedFace(
                        x=ox1, y=oy1, w=tight_w, h=tight_h,
                        score=f.score,
                        landmarks=[(float(orig_kps[i, 0]), float(orig_kps[i, 1])) for i in range(5)],
                        sharpness=cand_sharp,
                        yaw_est=f.yaw_est,
                        pitch_est=f.pitch_est,
                        raw_row=raw_row,
                        detector_kind=f"{f.detector_kind}_rot",
                        roll_deg=angle,
                        eye_roll_deg=f.eye_roll_deg,
                    )
                )
                if f.score >= 0.78 and abs(f.eye_roll_deg) < 25.0:
                    strong_upright_hit = True
            if strong_upright_hit:
                break

        if not candidates:
            return []
        boxes_arr = np.array([[c.x, c.y, c.x + c.w, c.y + c.h] for c in candidates], dtype=np.float32)
        scores_arr = np.array([c.score for c in candidates], dtype=np.float32)
        keep = _nms_boxes(boxes_arr, scores_arr, iou_thresh=0.40)
        deduped = [candidates[i] for i in keep]
        deduped.sort(key=lambda f: f.score * math.sqrt(max(1.0, f.w * f.h)), reverse=True)
        return deduped

    def align_and_embed(self, bgr_img: np.ndarray, face: DetectedFace) -> tuple[np.ndarray, np.ndarray]:
        """Return (aligned_112x112_bgr, l2_normalized_128d_float32) via ORT DirectML/CPU SFace (41.6x faster)."""
        aligned = align_face_5pt(bgr_img, face.landmarks, out_size=112, bbox=(face.x, face.y, face.w, face.h))
        ort_sess = self._ensure_sface_ort()
        if ort_sess is not None:
            try:
                # face_recognition_sface_2021dec.onnx embeds _minusscalar0 (127.5) + _mulscalar0 (0.0078125)
                rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
                inp = np.transpose(rgb, (2, 0, 1))[None, :, :, :]
                in_name = ort_sess.get_inputs()[0].name
                with self._infer_lock:
                    feat = np.asarray(ort_sess.run(None, {in_name: inp})[0], dtype=np.float32).reshape(-1)
                if np.all(np.isfinite(feat)):
                    norm = float(np.linalg.norm(feat))
                    if math.isfinite(norm) and norm > 1e-8:
                        return aligned, (feat / norm).astype(np.float32)
            except Exception:
                pass
        _, sface_path = self._ensure_paths()
        with self._cv_lock:
            if self._sface_rec is None or self._sface_rec_path != sface_path:
                self._sface_rec = cv2.FaceRecognizerSF.create(sface_path, "")
                self._sface_rec_path = sface_path
            recognizer = self._sface_rec
            if abs(face.roll_deg) < 15.0 and not face.detector_kind.startswith("scrfd"):
                aligned = recognizer.alignCrop(bgr_img, face.raw_row)
            feat = recognizer.feature(aligned).reshape(-1).astype(np.float32)
        if not np.all(np.isfinite(feat)):
            return aligned, np.zeros_like(feat, dtype=np.float32)
        norm = float(np.linalg.norm(feat))
        if math.isfinite(norm) and norm > 1e-8:
            feat = feat / norm
        return aligned, feat

    def _embed_512_with_flip_tta(
        self,
        sess: ort.InferenceSession,
        aligned_bgr: np.ndarray,
        *,
        is_bgr: bool = False,
    ) -> tuple[Optional[np.ndarray], float]:
        """Compute L2-normalized 512-D embedding using batched Horizontal-Flip TTA; returns (vec, pre_l2_norm)."""
        crop = aligned_bgr
        if crop.shape[0] != 112 or crop.shape[1] != 112:
            crop = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)
        in_name = sess.get_inputs()[0].name
        flipped = cv2.flip(crop, 1)

        def _prep_chw(img: np.ndarray) -> np.ndarray:
            arr = img if is_bgr else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            norm = (arr.astype(np.float32) - 127.5) / 127.5
            return np.transpose(norm, (2, 0, 1)).astype(np.float32)

        batch = np.stack([_prep_chw(crop), _prep_chw(flipped)], axis=0)
        sid = id(sess)
        v1: Optional[np.ndarray] = None
        v2: Optional[np.ndarray] = None
        with self._infer_lock:
            can_batch2 = self._sess_batch2_ok.get(sid)
            if can_batch2 is None:
                # Inspect output batch dim metadata so dynamic-batch models (e.g. AdaFace) can use batch=2
                # even on DirectML, while static batch=1 W600K safely runs 2x batch=1 without errors.
                try:
                    out_dim0 = sess.get_outputs()[0].shape[0]
                    if isinstance(out_dim0, int) and out_dim0 == 1:
                        can_batch2 = False
                    else:
                        can_batch2 = True
                except Exception:
                    can_batch2 = False
                self._sess_batch2_ok[sid] = can_batch2
            if can_batch2:
                try:
                    out = np.asarray(sess.run(None, {in_name: batch})[0], dtype=np.float32)
                    if out.ndim >= 2 and out.shape[0] == 2 and np.all(np.isfinite(out)):
                        v1 = out[0].reshape(-1)
                        v2 = out[1].reshape(-1)
                        self._sess_batch2_ok[sid] = True
                    else:
                        self._sess_batch2_ok[sid] = False
                except Exception:
                    self._sess_batch2_ok[sid] = False
            if v1 is None or v2 is None:
                v1 = np.asarray(sess.run(None, {in_name: batch[0:1]})[0], dtype=np.float32).reshape(-1)
                v2 = np.asarray(sess.run(None, {in_name: batch[1:2]})[0], dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(v1)) or not np.all(np.isfinite(v2)):
            return None, 0.0
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if not math.isfinite(n1) or not math.isfinite(n2) or n1 <= 1e-8 or n2 <= 1e-8:
            return None, 0.0
        avg_norm = 0.5 * (n1 + n2)
        fused = (v1 / n1) + (v2 / n2)
        fn = float(np.linalg.norm(fused))
        if not math.isfinite(fn) or fn <= 1e-8:
            return None, 0.0
        return (fused / fn).astype(np.float32), avg_norm

    def _embed_512_batch(
        self,
        sess: Optional[Any],
        crops: list[np.ndarray],
        *,
        is_bgr: bool,
        max_chunk: int = 16,
    ) -> list[tuple[Optional[np.ndarray], float]]:
        """Batch W600K/AdaFace crops (chunked to max_chunk=16, 32 with flip TTA).

        Honors static batch=1 models (e.g., W600K BN_129) and caches batch failures
        in `self._sess_batch2_ok` so DirectML never crashes repeatedly per batch.
        """
        if sess is None or not crops:
            return [(None, 0.0) for _ in crops]
        sid = id(sess)
        with self._infer_lock:
            can_batch = self._sess_batch2_ok.get(sid)
            if can_batch is None:
                try:
                    out_shape = sess.get_outputs()[0].shape
                    in_shape = sess.get_inputs()[0].shape
                    if (out_shape and out_shape[0] == 1) or (in_shape and in_shape[0] == 1):
                        can_batch = False
                        self._sess_batch2_ok[sid] = False
                except Exception:
                    pass
        if can_batch is False:
            fallback: list[tuple[Optional[np.ndarray], float]] = []
            for crop in crops:
                try:
                    fallback.append(self._embed_512_with_flip_tta(sess, crop, is_bgr=is_bgr))
                except Exception:
                    fallback.append((None, 0.0))
            return fallback

        prepped = []
        for crop in crops:
            img = crop
            if img is None or getattr(img, "size", 0) == 0:
                prepped.append(None)
                continue
            if img.shape[0] != 112 or img.shape[1] != 112:
                img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_LINEAR)
            arr = img if is_bgr else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            norm = (arr.astype(np.float32) - 127.5) / 127.5
            chw = np.transpose(norm, (2, 0, 1)).astype(np.float32)
            flipped_img = cv2.flip(img, 1)
            flipped_arr = flipped_img if is_bgr else cv2.cvtColor(flipped_img, cv2.COLOR_BGR2RGB)
            flipped = np.transpose((flipped_arr.astype(np.float32) - 127.5) / 127.5, (2, 0, 1)).astype(np.float32)
            prepped.append((chw, flipped))
        valid = [i for i, item in enumerate(prepped) if item is not None]
        out: list[tuple[Optional[np.ndarray], float]] = [(None, 0.0) for _ in crops]
        if not valid:
            return out
        in_name = sess.get_inputs()[0].name
        chunk_sz = max(1, int(max_chunk))
        for start in range(0, len(valid), chunk_sz):
            sub_valid = valid[start : start + chunk_sz]
            # Stop invoking large batches on remaining chunks once a batch failure has been cached.
            with self._infer_lock:
                batch_disabled = self._sess_batch2_ok.get(sid) is False
            if batch_disabled:
                for idx in sub_valid:
                    try:
                        out[idx] = self._embed_512_with_flip_tta(sess, crops[idx], is_bgr=is_bgr)
                    except Exception:
                        out[idx] = (None, 0.0)
                continue
            try:
                batch = np.stack([prepped[i][0] for i in sub_valid] + [prepped[i][1] for i in sub_valid], axis=0)
                with self._infer_lock:
                    raw = np.asarray(sess.run(None, {in_name: batch})[0], dtype=np.float32)
                    if raw.ndim < 2 or raw.shape[0] != len(sub_valid) * 2 or not np.all(np.isfinite(raw)):
                        raise RuntimeError("unexpected or non-finite batch output")
                    self._sess_batch2_ok[sid] = True
                half = len(sub_valid)
                for j, idx in enumerate(sub_valid):
                    v1 = raw[j].reshape(-1)
                    v2 = raw[half + j].reshape(-1)
                    n1 = float(np.linalg.norm(v1))
                    n2 = float(np.linalg.norm(v2))
                    if n1 <= 1e-8 or n2 <= 1e-8:
                        continue
                    fused = (v1 / n1) + (v2 / n2)
                    fn = float(np.linalg.norm(fused))
                    if fn <= 1e-8:
                        continue
                    out[idx] = ((fused / fn).astype(np.float32), 0.5 * (n1 + n2))
            except Exception:
                with self._infer_lock:
                    self._sess_batch2_ok[sid] = False
                for idx in sub_valid:
                    try:
                        out[idx] = self._embed_512_with_flip_tta(sess, crops[idx], is_bgr=is_bgr)
                    except Exception:
                        out[idx] = (None, 0.0)
        return out

    def embed_w600k(self, aligned_bgr: np.ndarray) -> tuple[Optional[np.ndarray], float]:
        sess = self._ensure_w600k()
        if sess is None or aligned_bgr is None or aligned_bgr.size == 0:
            return None, 0.0
        try:
            return self._embed_512_with_flip_tta(sess, aligned_bgr, is_bgr=False)
        except Exception:
            return None, 0.0

    def embed_adaface(self, aligned_bgr: np.ndarray) -> tuple[Optional[np.ndarray], float]:
        sess = self._ensure_adaface()
        if sess is None or aligned_bgr is None or aligned_bgr.size == 0:
            return None, 0.0
        try:
            with self._lock:
                is_bgr = self._adaface_is_bgr
            return self._embed_512_with_flip_tta(sess, aligned_bgr, is_bgr=is_bgr)
        except Exception:
            return None, 0.0

    def _prep_xseg_nhwc(self, img_bgr: np.ndarray, *, already_context_crop: bool = False) -> np.ndarray:
        if already_context_crop:
            src = img_bgr
        else:
            ch, cw = img_bgr.shape[:2]
            pad_y = max(1, int(round(ch * 0.28)))
            pad_x = max(1, int(round(cw * 0.28)))
            src = cv2.copyMakeBorder(img_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
        rgb = cv2.cvtColor(cv2.resize(src, (256, 256), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        return rgb.astype(np.float32) / 255.0

    def estimate_occlusion(
        self,
        aligned_bgr: np.ndarray,
        *,
        context_bgr: Optional[np.ndarray] = None,
    ) -> Optional[float]:
        """Return visible unoccluded face fraction in [0.0, 1.0] (higher = cleaner/less occluded)."""
        sess = self._ensure_occluder()
        if sess is None or (context_bgr is None and (aligned_bgr is None or aligned_bgr.size == 0)):
            return None
        try:
            if context_bgr is not None and context_bgr.size > 0:
                inp = self._prep_xseg_nhwc(context_bgr, already_context_crop=True)[None, :, :, :]
            else:
                inp = self._prep_xseg_nhwc(aligned_bgr, already_context_crop=False)[None, :, :, :]
            in_name = sess.get_inputs()[0].name
            with self._infer_lock:
                mask = np.asarray(sess.run(None, {in_name: inp})[0], dtype=np.float32).squeeze()
            if mask.ndim != 2 or mask.shape[0] < 16 or not np.all(np.isfinite(mask)):
                return None
            # Elliptical face oval mask excludes hair/neck/background corners that dilute square ROIs
            oval = _get_xseg_oval_mask(mask.shape[0], mask.shape[1])
            val = float(np.mean(mask[oval]))
            if not math.isfinite(val):
                return None
            score = float(np.clip(val, 0.0, 1.0))
            return round(score, 4)
        except Exception:
            return None

    def estimate_occlusion_batch(
        self,
        crops_bgr: list[np.ndarray],
        *,
        batch_size: int = 16,
        already_context_crops: Optional[list[bool]] = None,
    ) -> list[Optional[float]]:
        """Batched DFL XSeg inference (DirectML bs=16 is ~3.2x faster per face than bs=1)."""
        sess = self._ensure_occluder()
        n = len(crops_bgr)
        if sess is None or n == 0:
            return [None] * n
        out: list[Optional[float]] = [None] * n
        in_name = sess.get_inputs()[0].name
        for start in range(0, n, batch_size):
            chunk = crops_bgr[start:start + batch_size]
            flags = (
                already_context_crops[start:start + batch_size]
                if already_context_crops is not None
                else [False] * len(chunk)
            )
            try:
                batch = np.stack(
                    [self._prep_xseg_nhwc(c, already_context_crop=bool(fl)) for c, fl in zip(chunk, flags)],
                    axis=0,
                )
                with self._infer_lock:
                    masks = np.asarray(sess.run(None, {in_name: batch})[0], dtype=np.float32)
                if masks.ndim == 4:
                    masks = masks[..., 0]
                if masks.ndim == 3 and masks.shape[0] == len(chunk):
                    oval = _get_xseg_oval_mask(masks.shape[1], masks.shape[2])
                    for i in range(len(chunk)):
                        if not np.all(np.isfinite(masks[i])):
                            continue
                        val = float(np.mean(masks[i][oval]))
                        if math.isfinite(val):
                            out[start + i] = round(float(np.clip(val, 0.0, 1.0)), 4)
                    continue
            except Exception:
                pass
            for i, (c, fl) in enumerate(zip(chunk, flags)):
                out[start + i] = self.estimate_occlusion(c, context_bgr=c if fl else None)
        return out

    def estimate_female_prob(
        self,
        aligned_bgr: np.ndarray,
        *,
        context_bgr: Optional[np.ndarray] = None,
    ) -> Optional[float]:
        """Age-free binary presentation role prior: returns female_prob in [0.0, 1.0].

        STRICT SPEC COMPLIANCE: Slices ONLY binary gender logits `out[0:2]`.
        Age index `out[2]` is NEVER read, computed, stored, or returned.
        """
        sess = self._ensure_role()
        src = context_bgr if (context_bgr is not None and context_bgr.size > 0) else aligned_bgr
        if sess is None or src is None or src.size == 0:
            return None
        try:
            rgb = cv2.cvtColor(cv2.resize(src, (96, 96), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            inp = np.transpose(rgb.astype(np.float32), (2, 0, 1))[None, :, :, :]
            in_name = sess.get_inputs()[0].name
            raw_out = np.asarray(sess.run(None, {in_name: inp})[0], dtype=np.float32).reshape(-1)
            if raw_out.size < 2 or not np.all(np.isfinite(raw_out[:2])):
                return None
            gender_logits = raw_out[:2].astype(np.float64)
            shifted = gender_logits - float(np.max(gender_logits))
            exps = np.exp(shifted)
            # InsightFace genderage.onnx: index 0 = female, index 1 = male
            prob = float(exps[0] / (float(np.sum(exps)) + 1e-12))
            return round(prob, 4) if math.isfinite(prob) else None
        except Exception:
            return None

    def estimate_female_prob_batch(self, crops_bgr: list[np.ndarray], *, batch_size: int = 16) -> list[Optional[float]]:
        """Batched CPU genderage.onnx inference (~0.07 ms/face at bs=8+, age index unread)."""
        sess = self._ensure_role()
        n = len(crops_bgr)
        if sess is None or n == 0:
            return [None] * n
        out: list[Optional[float]] = [None] * n
        in_name = sess.get_inputs()[0].name
        for start in range(0, n, batch_size):
            chunk = crops_bgr[start:start + batch_size]
            try:
                arrs = [
                    np.transpose(
                        cv2.cvtColor(cv2.resize(c, (96, 96), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32),
                        (2, 0, 1),
                    )
                    for c in chunk
                ]
                batch = np.stack(arrs, axis=0)
                raw = np.asarray(sess.run(None, {in_name: batch})[0], dtype=np.float32)
                if raw.ndim == 2 and raw.shape[0] == len(chunk) and raw.shape[1] >= 2:
                    g = raw[:, :2].astype(np.float64)
                    g = g - np.max(g, axis=1, keepdims=True)
                    ex = np.exp(g)
                    probs = ex[:, 0] / (np.sum(ex, axis=1) + 1e-12)
                    for i in range(len(chunk)):
                        if not np.all(np.isfinite(g[i])):
                            continue
                        prob = float(probs[i])
                        if math.isfinite(prob):
                            out[start + i] = round(prob, 4)
                    continue
            except Exception:
                pass
            for i, c in enumerate(chunk):
                out[start + i] = self.estimate_female_prob(c)
        return out

    def _compute_fiqa_quality(
        self,
        *,
        det_score: float,
        sharpness: float,
        occlusion_score: Optional[float],
        emb_norm: float,
    ) -> float:
        base = max(0.05, float(det_score)) * (1.0 + math.log1p(max(0.0, float(sharpness))))
        if occlusion_score is not None:
            # Strongly downweight heavily occluded faces (<0.45 visible)
            occ_factor = max(0.15, min(1.0, float(occlusion_score) / 0.85))
            base *= occ_factor
        if emb_norm > 1.0:
            # Pre-L2 norm of AdaFace/ArcFace correlates with image clarity/quality
            norm_factor = max(0.65, min(1.30, emb_norm / 22.0))
            base *= norm_factor
        return round(float(base), 4)

    def active_secondary_model_info(self) -> tuple[Optional[str], Optional[str]]:
        """Return (model_id, onnx_path) for the active secondary face embedding model.

        Priority: adaface-ir101 > arcface-w600k > arcface-r100 > clip-vit-b32.
        """
        for pid, fname in (
            ("adaface-ir101", "adaface_ir101.onnx"),
            ("arcface-w600k", "w600k_r50.onnx"),
            ("arcface-r100", "arcfaceresnet100-8.onnx"),
            ("clip-vit-b32", "clip-vit-b32-visual.onnx"),
        ):
            p = self._pack_file_path(pid, fname)
            if p:
                return pid, p
        return None, None

    def _ensure_secondary_session(self) -> tuple[Optional[str], Optional[ort.InferenceSession]]:
        model_id, path = self.active_secondary_model_info()
        if not model_id or not path:
            return None, None
        if model_id == "adaface-ir101":
            return model_id, self._ensure_adaface()
        if model_id == "arcface-w600k":
            return model_id, self._ensure_w600k()
        with self._lock:
            if self._aux_sess is not None and self._aux_model_id == model_id and self._aux_path == path:
                return model_id, self._aux_sess
            try:
                sess = create_ort_session(path, prefer_gpu=self._prefer_gpu())
                raw_255 = False
                if model_id == "arcface-r100":
                    # ONNX Model Zoo arcfaceresnet100-8.onnx embeds `minusscalar0` + `mulscalar0` inside graph
                    with Path(path).open("rb") as hf:
                        raw_255 = b"minusscalar0" in hf.read(65536)
                self._aux_sess = sess
                self._aux_model_id = model_id
                self._aux_path = path
                self._aux_arcface_raw_255 = raw_255
                return model_id, sess
            except Exception:
                return None, None

    def embed_clip_scene(self, bgr_frame: np.ndarray) -> tuple[Optional[np.ndarray], Optional[str]]:
        """Compute L2-normalized CLIP ViT-B/32 visual embedding for full scene frames (never face encoders)."""
        if bgr_frame is None or bgr_frame.size == 0:
            return None, None
        sess = self._ensure_clip_scene()
        if sess is None:
            return None, None
        try:
            fh, fw = bgr_frame.shape[:2]
            side = min(fh, fw)
            y0 = (fh - side) // 2
            x0 = (fw - side) // 2
            sq = bgr_frame[y0:y0 + side, x0:x0 + side] if side >= 16 else bgr_frame
            rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
            norm = (resized - self.CLIP_MEAN) / self.CLIP_STD
            inp = np.transpose(norm, (2, 0, 1))[None, :, :, :].astype(np.float32)
            in_name = sess.get_inputs()[0].name
            out_names = [o.name for o in sess.get_outputs()]
            with self._infer_lock:
                outputs = sess.run(None, {in_name: inp})
            chosen = None
            for name, arr in zip(out_names, outputs):
                if "embed" in name.lower() or (arr.ndim == 2 and arr.shape[1] == 512):
                    chosen = arr[0]
                    break
            if chosen is None:
                chosen = outputs[0][0]
            vec = np.asarray(chosen, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(vec))
            if n <= 1e-8:
                return None, None
            return (vec / n).astype(np.float32), "clip-vit-b32"
        except Exception:
            return None, None

    def embed_secondary(self, aligned_bgr: np.ndarray) -> tuple[Optional[np.ndarray], Optional[str]]:
        """Compute L2-normalized secondary embedding on aligned crop."""
        if aligned_bgr is None or aligned_bgr.size == 0:
            return None, None
        model_id, sess = self._ensure_secondary_session()
        if not model_id or sess is None:
            return None, None
        if model_id == "adaface-ir101":
            vec, _ = self.embed_adaface(aligned_bgr)
            return vec, (model_id if vec is not None else None)
        if model_id == "arcface-w600k":
            vec, _ = self.embed_w600k(aligned_bgr)
            return vec, (model_id if vec is not None else None)
        try:
            in_name = sess.get_inputs()[0].name
            out_names = [o.name for o in sess.get_outputs()]
            if model_id == "arcface-r100":
                with self._lock:
                    raw_255 = self._aux_arcface_raw_255
                crop = aligned_bgr
                if crop.shape[0] != 112 or crop.shape[1] != 112:
                    crop = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
                if not raw_255:
                    rgb = (rgb - 127.5) / 127.5
                inp = np.transpose(rgb, (2, 0, 1))[None, :, :, :].astype(np.float32)
                with self._infer_lock:
                    outputs = sess.run(None, {in_name: inp})
                vec = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            else:
                rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
                norm = (resized - self.CLIP_MEAN) / self.CLIP_STD
                inp = np.transpose(norm, (2, 0, 1))[None, :, :, :].astype(np.float32)
                with self._infer_lock:
                    outputs = sess.run(None, {in_name: inp})
                chosen = None
                for name, arr in zip(out_names, outputs):
                    if "embed" in name.lower() or (arr.ndim == 2 and arr.shape[1] == 512):
                        chosen = arr[0]
                        break
                if chosen is None:
                    chosen = outputs[0][0]
                vec = np.asarray(chosen, dtype=np.float32).reshape(-1)

            n = float(np.linalg.norm(vec))
            if n <= 1e-8:
                return None, None
            return (vec / n).astype(np.float32), model_id
        except Exception:
            return None, None

    def embed_ensemble_from_crop(
        self,
        aligned_bgr: np.ndarray,
        *,
        det_score: float = 0.85,
        sharpness: float = 40.0,
        need_w600k: bool = True,
        need_adaface: bool = True,
        need_occlusion: bool = True,
        need_role: bool = True,
        need_aux: bool = False,
        existing_occlusion: Optional[float] = None,
        xseg_context_bgr: Optional[np.ndarray] = None,
        role_context_bgr: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """Compute available ensemble embeddings, occlusion score, FIQA quality, and role prior from a 112x112 crop."""
        ensemble_on = self._ensemble_enabled()
        w600k_vec, w600k_norm = self.embed_w600k(aligned_bgr) if (ensemble_on and need_w600k) else (None, 0.0)
        ada_vec, ada_norm = self.embed_adaface(aligned_bgr) if (ensemble_on and need_adaface) else (None, 0.0)
        occ = (
            self.estimate_occlusion(aligned_bgr, context_bgr=xseg_context_bgr)
            if (ensemble_on and need_occlusion)
            else None
        )
        female_prob = (
            self.estimate_female_prob(aligned_bgr, context_bgr=role_context_bgr)
            if (ensemble_on and need_role)
            else None
        )
        emb_norm = ada_norm if ada_norm > 0.0 else w600k_norm
        eff_occ = occ if occ is not None else existing_occlusion
        # Avoid overwriting a good norm-weighted fiqa_quality during partial backfills with emb_norm == 0
        fiqa: Optional[float] = None
        if emb_norm > 0.0 or occ is not None:
            fiqa = self._compute_fiqa_quality(
                det_score=det_score,
                sharpness=sharpness,
                occlusion_score=eff_occ,
                emb_norm=emb_norm,
            )
        # Do NOT duplicate emb_w600k/emb_adaface into aux_embedding (saves 2 KB BLOB/row);
        # reserve aux_embedding strictly for legacy arcface-r100/clip-vit-b32 when requested.
        aux_vec: Optional[np.ndarray] = None
        aux_mid: Optional[str] = None
        if ensemble_on and need_aux and w600k_vec is None and ada_vec is None:
            sec_id, _ = self.active_secondary_model_info()
            if sec_id not in ("adaface-ir101", "arcface-w600k"):
                aux_vec, aux_mid = self.embed_secondary(aligned_bgr)
        return {
            "w600k": w600k_vec,
            "adaface": ada_vec,
            "aux_embedding": aux_vec,
            "aux_model_id": aux_mid,
            "occlusion_score": occ,
            "fiqa_quality": fiqa,
            "female_prob": female_prob,
            "emb_norm": round(float(emb_norm), 3),
        }

    def embed_ensemble_batch(
        self,
        crops_bgr: list[np.ndarray],
        *,
        det_scores: list[float],
        sharpnesses: list[float],
        need_w600k: list[bool],
        need_adaface: list[bool],
        need_occlusion: list[bool],
        need_role: list[bool],
        existing_occlusions: list[Optional[float]],
        xseg_contexts_bgr: Optional[list[Optional[np.ndarray]]] = None,
        role_contexts_bgr: Optional[list[Optional[np.ndarray]]] = None,
    ) -> list[dict[str, Any]]:
        """Batched ensemble backfill across up to 64 crops (batches XSeg bs=16 DML & genderage bs=16 CPU)."""
        n = len(crops_bgr)
        if n == 0:
            return []
        ensemble_on = self._ensemble_enabled()
        occ_results: list[Optional[float]] = [None] * n
        role_results: list[Optional[float]] = [None] * n
        if ensemble_on:
            occ_idxs = [i for i in range(n) if need_occlusion[i]]
            if occ_idxs:
                occ_inputs: list[np.ndarray] = []
                occ_flags: list[bool] = []
                for i in occ_idxs:
                    ctx = xseg_contexts_bgr[i] if (xseg_contexts_bgr is not None and i < len(xseg_contexts_bgr)) else None
                    if ctx is not None and ctx.size > 0:
                        occ_inputs.append(ctx)
                        occ_flags.append(True)
                    else:
                        occ_inputs.append(crops_bgr[i])
                        occ_flags.append(False)
                vals = self.estimate_occlusion_batch(occ_inputs, batch_size=16, already_context_crops=occ_flags)
                for idx, val in zip(occ_idxs, vals):
                    occ_results[idx] = val
            role_idxs = [i for i in range(n) if need_role[i]]
            if role_idxs:
                role_inputs: list[np.ndarray] = []
                for i in role_idxs:
                    ctx = role_contexts_bgr[i] if (role_contexts_bgr is not None and i < len(role_contexts_bgr)) else None
                    role_inputs.append(ctx if (ctx is not None and ctx.size > 0) else crops_bgr[i])
                vals = self.estimate_female_prob_batch(role_inputs, batch_size=16)
                for idx, val in zip(role_idxs, vals):
                    role_results[idx] = val
        w_batch: list[tuple[Optional[np.ndarray], float]] = [(None, 0.0)] * n
        a_batch: list[tuple[Optional[np.ndarray], float]] = [(None, 0.0)] * n
        gpu_batching = self._gpu_batching_enabled()
        if ensemble_on and gpu_batching:
            w_idxs = [i for i in range(n) if need_w600k[i]]
            a_idxs = [i for i in range(n) if need_adaface[i]]
            if w_idxs:
                w_batch_vals = self._embed_512_batch(
                    self._ensure_w600k(), [crops_bgr[i] for i in w_idxs], is_bgr=False
                )
                for idx, val in zip(w_idxs, w_batch_vals):
                    w_batch[idx] = val
            if a_idxs:
                # Call _ensure_adaface() BEFORE reading _adaface_is_bgr so channel order is detected first.
                ada_sess = self._ensure_adaface()
                with self._lock:
                    ada_bgr = self._adaface_is_bgr
                a_batch_vals = self._embed_512_batch(
                    ada_sess, [crops_bgr[i] for i in a_idxs], is_bgr=ada_bgr
                )
                for idx, val in zip(a_idxs, a_batch_vals):
                    a_batch[idx] = val
        out: list[dict[str, Any]] = []
        for i in range(n):
            crop = crops_bgr[i]
            if ensemble_on and need_w600k[i]:
                w_vec, w_norm = w_batch[i] if gpu_batching else self.embed_w600k(crop)
            else:
                w_vec, w_norm = None, 0.0
            if ensemble_on and need_adaface[i]:
                a_vec, a_norm = a_batch[i] if gpu_batching else self.embed_adaface(crop)
            else:
                a_vec, a_norm = None, 0.0
            occ = occ_results[i]
            fp = role_results[i]
            emb_norm = a_norm if a_norm > 0.0 else w_norm
            eff_occ = occ if occ is not None else existing_occlusions[i]
            fiqa: Optional[float] = None
            if emb_norm > 0.0 or occ is not None:
                fiqa = self._compute_fiqa_quality(
                    det_score=det_scores[i],
                    sharpness=sharpnesses[i],
                    occlusion_score=eff_occ,
                    emb_norm=emb_norm,
                )
            out.append({
                "w600k": w_vec,
                "adaface": a_vec,
                "aux_embedding": None,
                "aux_model_id": None,
                "occlusion_score": occ,
                "fiqa_quality": fiqa,
                "female_prob": fp,
                "emb_norm": round(float(emb_norm), 3),
            })
        return out

    def align_and_embed_ensemble(self, bgr_img: np.ndarray, face: DetectedFace) -> dict[str, Any]:
        """Full visual ensemble extraction using natural 1.56x XSeg & 1.5x role context warps."""
        aligned, sface = self.align_and_embed(bgr_img, face)
        ensemble_on = self._ensemble_enabled()
        xseg_ctx = _warp_xseg_context_crop(bgr_img, face.landmarks) if (ensemble_on and self._ensure_occluder() is not None) else None
        role_ctx = _crop_role_context(bgr_img, face) if (ensemble_on and self._ensure_role() is not None) else None
        ens = self.embed_ensemble_from_crop(
            aligned,
            det_score=face.score,
            sharpness=face.sharpness,
            xseg_context_bgr=xseg_ctx,
            role_context_bgr=role_ctx,
        )
        ens["aligned_bgr"] = aligned
        ens["sface"] = sface
        ens["detector_kind"] = face.detector_kind
        return ens

    def align_and_embed_dual(
        self, bgr_img: np.ndarray, face: DetectedFace
    ) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[str]]:
        """Return (aligned_112x112_bgr, sface_128d, aux_emb_or_None, aux_model_id_or_None)."""
        aligned, sface = self.align_and_embed(bgr_img, face)
        aux_vec, aux_mid = self.embed_secondary(aligned)
        return aligned, sface, aux_vec, aux_mid


def _extract_frame_ffmpeg(video_path: Path, timestamp_sec: float, timeout_sec: float = 12.0) -> Optional[np.ndarray]:
    """Decode a single BGR frame near timestamp_sec via bundled FFmpeg fallback (WMV/TS/AV1/10-bit HEVC)."""
    import subprocess
    from .media import _subprocess_kwargs, find_ffmpeg_binary

    ffmpeg = find_ffmpeg_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{max(0.0, float(timestamp_sec)):.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "3",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, timeout=timeout_sec, **_subprocess_kwargs())
        if proc.returncode == 0 and proc.stdout:
            arr = np.frombuffer(proc.stdout, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                return img
    except Exception:
        return None
    return None


def extract_frame_at(video_path: Path, timestamp_sec: float) -> Optional[np.ndarray]:
    """Decode a single BGR frame near timestamp_sec using OpenCV with bundled FFmpeg fallback."""
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_sec) * 1000.0)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return frame
        finally:
            cap.release()
    else:
        try:
            cap.release()
        except Exception:
            pass
    return _extract_frame_ffmpeg(video_path, timestamp_sec)


def extract_frames_batch(video_path: Path, timestamps: list[float]) -> list[Optional[np.ndarray]]:
    """Decode multiple frames using ONE VideoCapture handle, falling back to FFmpeg per failed timestamp."""
    if not timestamps:
        return []
    out: list[Optional[np.ndarray]] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        is_open = cap.isOpened()
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if is_open else 0.0
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0) if is_open else 0.0
        for ts in timestamps:
            frame: Optional[np.ndarray] = None
            if is_open:
                try:
                    if fps > 0.5:
                        frame_idx = int(round(max(0.0, float(ts)) * fps))
                        if frame_count > 1:
                            frame_idx = min(frame_idx, max(0, int(frame_count) - 1))
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    else:
                        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(ts)) * 1000.0)
                    ok, f = cap.read()
                    if ok and f is not None and f.size > 0:
                        frame = f
                except Exception:
                    frame = None
            if frame is None:
                frame = _extract_frame_ffmpeg(video_path, float(ts))
            out.append(frame)
    finally:
        try:
            cap.release()
        except Exception:
            pass
    return out


def _exposure_score(bgr_or_gray: np.ndarray) -> float:
    """Return 0..1 exposure quality favoring well-lit, non-clipped frames."""
    gray = bgr_or_gray if bgr_or_gray.ndim == 2 else cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY)
    mean_lum = float(gray.mean())
    std_lum = float(gray.std())
    if mean_lum < 18 or mean_lum > 242:
        return 0.05
    # Ideal mid-tone luminance around 95-165 with healthy contrast
    lum_penalty = abs(mean_lum - 125.0) / 125.0
    contrast_bonus = min(1.0, std_lum / 55.0)
    return max(0.05, min(1.0, (1.0 - 0.65 * lum_penalty) * (0.4 + 0.6 * contrast_bonus)))


def score_thumbnail_frame(bgr: np.ndarray, face_engine: Optional[FaceEngine]) -> dict[str, Any]:
    """Score frame suitability for a face-oriented thumbnail."""
    h, w = bgr.shape[:2]
    if max(h, w) > 640:
        sc = 640.0 / float(max(h, w))
        small = cv2.resize(bgr, (max(16, int(round(w * sc))), max(16, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
    else:
        small = bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    frame_sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    exposure = _exposure_score(gray)

    best_face: Optional[DetectedFace] = None
    face_score = 0.0
    if face_engine is not None and face_engine.is_available():
        try:
            faces = face_engine.detect_faces(bgr, score_threshold=0.55, max_side=720, allow_closeup_retry=True)
            if faces:
                # Favor sharp, well-lit, unobstructed frontal faces of decent relative size
                def _f_rank(f: DetectedFace) -> float:
                    rel_area = (f.w * f.h) / float(max(1, w * h))
                    size_factor = min(1.0, math.sqrt(rel_area) * 4.2)
                    frontal_factor = max(0.2, 1.0 - min(0.8, abs(f.yaw_est) * 0.9 + abs(f.pitch_est) * 0.6))
                    sharp_factor = min(1.0, math.log1p(f.sharpness) / 6.0)
                    return f.score * (0.42 * size_factor + 0.30 * frontal_factor + 0.28 * sharp_factor)

                best_face = max(faces, key=_f_rank)
                face_score = _f_rank(best_face)
        except Exception:
            best_face = None

    sharp_norm = min(1.0, math.log1p(frame_sharp) / 6.5)
    if best_face:
        rel_area = (best_face.w * best_face.h) / float(max(1, w * h))
        size_bonus = min(1.0, math.sqrt(max(0.0, rel_area)) * 3.6)
        total_score = 0.58 * face_score + 0.16 * exposure + 0.16 * sharp_norm + 0.10 * size_bonus
    else:
        # Keep no-face frames well below any usable face crop so the first pick is a portrait.
        total_score = 0.08 * exposure + 0.08 * sharp_norm
    bbox = [best_face.x, best_face.y, best_face.w, best_face.h] if best_face else None
    return {
        "score": round(float(total_score), 5),
        "face_score": round(float(face_score), 5),
        "sharpness": round(float(best_face.sharpness if best_face else frame_sharp), 2),
        "exposure": round(float(exposure), 4),
        "bbox": bbox,
        "has_face": best_face is not None,
    }


def _clamp_crop_rect(x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> tuple[int, int, int, int]:
    cw = max(1.0, x1 - x0)
    ch = max(1.0, y1 - y0)
    if cw > w:
        x0, x1 = 0.0, float(w)
        cw = float(w)
    if ch > h:
        y0, y1 = 0.0, float(h)
        ch = float(h)
    if x0 < 0:
        x1 -= x0
        x0 = 0.0
    if y0 < 0:
        y1 -= y0
        y0 = 0.0
    if x1 > w:
        x0 -= x1 - w
        x1 = float(w)
    if y1 > h:
        y0 -= y1 - h
        y1 = float(h)
    ix0 = max(0, min(w - 1, int(round(x0))))
    iy0 = max(0, min(h - 1, int(round(y0))))
    ix1 = max(ix0 + 1, min(w, int(round(x1))))
    iy1 = max(iy0 + 1, min(h, int(round(y1))))
    return ix0, iy0, ix1, iy1


def _crop_face_oriented_thumb(bgr: np.ndarray, bbox: Optional[list[float]], target_w: int = 480, target_h: int = 270) -> bytes:
    """Create a 16:9 face-centered JPEG thumbnail without squashing aspect ratio."""
    h, w = bgr.shape[:2]
    target_ar = target_w / float(target_h)

    if bbox and len(bbox) >= 4 and bbox[2] > 1 and bbox[3] > 1:
        fx, fy, fw, fh = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        # Keep shoulders and a little scene context while making the face readable.
        x0 = fx - fw * 0.85
        y0 = fy - fh * 0.95
        x1 = fx + fw + fw * 0.85
        y1 = fy + fh + fh * 0.70
        cw = max(8.0, x1 - x0)
        ch = max(8.0, y1 - y0)
        if cw / ch > target_ar:
            need_h = cw / target_ar
            extra = need_h - ch
            y0 -= extra * 0.42
            y1 += extra * 0.58
        else:
            need_w = ch * target_ar
            extra = need_w - cw
            x0 -= extra * 0.5
            x1 += extra * 0.5
        # If the face already fills most of the frame, keep a wider crop instead of over-zooming.
        face_frac = (fw * fh) / float(max(1, w * h))
        if face_frac >= 0.28:
            x0, y0, x1, y1 = 0.0, 0.0, float(w), float(h)
            src_ar = w / float(h)
            if src_ar > target_ar:
                crop_w = h * target_ar
                cx = fx + fw * 0.5
                x0 = cx - crop_w * 0.5
                x1 = x0 + crop_w
                y0, y1 = 0.0, float(h)
            elif src_ar < target_ar:
                crop_h = w / target_ar
                cy = fy + fh * 0.42
                y0 = cy - crop_h * 0.42
                y1 = y0 + crop_h
                x0, x1 = 0.0, float(w)
        ix0, iy0, ix1, iy1 = _clamp_crop_rect(x0, y0, x1, y1, w, h)
        roi = bgr[iy0:iy1, ix0:ix1]
    else:
        src_ar = w / float(h)
        if src_ar > target_ar:
            crop_w = int(round(h * target_ar))
            x0 = max(0, (w - crop_w) // 2)
            roi = bgr[0:h, x0 : x0 + crop_w]
        else:
            crop_h = max(1, int(round(w / target_ar)))
            if crop_h <= h:
                y0 = max(0, min(h - crop_h, int(h * 0.38) - int(crop_h * 0.42)))
                roi = bgr[y0 : y0 + crop_h, 0:w]
            else:
                roi = bgr

    if roi.size == 0:
        roi = bgr
    resized = cv2.resize(roi, (target_w, target_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to encode thumbnail JPEG")
    return buf.tobytes()


def _encode_still_jpeg(bgr: np.ndarray, max_long_side: int = 1280) -> bytes:
    h, w = bgr.shape[:2]
    long_side = max(h, w)
    if long_side > max_long_side:
        scale = max_long_side / float(long_side)
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to encode still JPEG")
    return buf.tobytes()


INITIAL_SAMPLE_COUNT = 12
INITIAL_KEEP_COUNT = 8
NEAR_DUP_HAMMING = 6
NEAR_DUP_IDENTICAL_HAMMING = 2
NEAR_DUP_TIMESTAMP_SEC = 0.75
NEAR_DUP_LOOKALIKE_WINDOW_SEC = 12.0


def build_initial_sample_positions(duration: float, count: int = INITIAL_SAMPLE_COUNT) -> list[float]:
    if duration <= 0:
        return [1.0]
    start = min(max(duration * 0.06, 0.8), 10.0)
    end = max(start + 1.0, duration * 0.94)
    if count <= 1:
        return [round(duration * 0.35, 2)]
    step = (end - start) / float(count - 1)
    return [round(start + i * step, 2) for i in range(count)]


def thumbnail_dhash(bgr: np.ndarray, hash_size: int = 8) -> int:
    """64-bit difference hash used to drop visually identical decoded frames."""
    gray = bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bool(bit))
    return int(value)


def thumbnail_dhash_from_bytes(data: bytes) -> Optional[int]:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    return thumbnail_dhash(img)


def hash_distance(a: int, b: int) -> int:
    return int((int(a) ^ int(b)).bit_count())


def is_near_duplicate_thumb(
    *,
    timestamp_sec: float,
    frame_hash: Optional[int],
    existing: list[tuple[float, Optional[int]]],
    timestamp_gap: float = NEAR_DUP_TIMESTAMP_SEC,
    max_hamming: int = NEAR_DUP_HAMMING,
) -> bool:
    for prev_ts, prev_hash in existing:
        dt = abs(float(timestamp_sec) - float(prev_ts))
        if dt < timestamp_gap:
            return True
        if frame_hash is None or prev_hash is None:
            continue
        dist = hash_distance(frame_hash, prev_hash)
        if dist <= NEAR_DUP_IDENTICAL_HAMMING:
            return True
        if dt <= NEAR_DUP_LOOKALIKE_WINDOW_SEC and dist <= max_hamming:
            return True
    return False


def _resolve_candidate_asset_path(profile_dir: Path, asset_rel: str) -> Path:
    rel = Path(str(asset_rel).replace("\\", "/"))
    return resolve_encrypted_asset_path(profile_dir / rel)


def candidate_asset_hash(
    *,
    config_store: ConfigStore,
    profile: str,
    preview_key: Optional[bytes],
    asset_rel: Optional[str],
) -> Optional[int]:
    if not asset_rel:
        return None
    path = _resolve_candidate_asset_path(config_store.profile_dir(profile), str(asset_rel))
    if not path.is_file():
        return None
    try:
        payload = read_profile_asset(path, profile=profile, preview_key=preview_key)
    except Exception:
        return None
    return thumbnail_dhash_from_bytes(payload)


def dedupe_thumbnail_candidates(
    candidates: list[dict[str, Any]],
    *,
    hashes: Optional[dict[int, Optional[int]]] = None,
) -> list[dict[str, Any]]:
    """Keep the selected candidate and the highest-scoring unique frames."""
    ranked = sorted(
        candidates,
        key=lambda c: (
            1 if int(c.get("is_selected") or 0) else 0,
            1 if float(c.get("face_score") or 0) > 0 else 0,
            float(c.get("score") or 0),
        ),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    seen: list[tuple[float, Optional[int]]] = []
    for cand in ranked:
        cid = int(cand["id"])
        frame_hash = None if hashes is None else hashes.get(cid)
        ts = float(cand.get("timestamp_sec") or 0.0)
        selected = bool(int(cand.get("is_selected") or 0))
        if not selected and is_near_duplicate_thumb(timestamp_sec=ts, frame_hash=frame_hash, existing=seen):
            continue
        kept.append(cand)
        seen.append((ts, frame_hash))
    kept.sort(
        key=lambda c: (
            1 if float(c.get("face_score") or 0) > 0 else 0,
            float(c.get("score") or 0),
        ),
        reverse=True,
    )
    return kept


def build_unexplored_positions(duration: float, explored: list[float], batch_size: int = 8) -> tuple[list[float], bool]:
    """Select genuinely unexplored timeline positions across progressive resolution tiers.

    Returns (new_timestamps, search_exhausted_after_this_batch).
    """
    if duration <= 1.0:
        return [], True
    # Build a deterministic multi-tier grid spanning 4%..96% of the video
    # Tier 1: 12 positions, Tier 2: 24 positions, Tier 3: 48 positions (capped at ~1 position per 5s)
    max_slots = min(48, max(8, int(duration // 5.0)))
    grid: list[float] = []
    seen_buckets: set[int] = set()
    # Keep the gap tight enough that a denser initial pass still leaves Find Better room.
    min_gap = max(1.25, min(2.0, duration / float(max_slots * 2.0)))

    def _is_explored(ts: float) -> bool:
        return any(abs(ts - e) < min_gap for e in explored)

    for tiers in (12, 24, max_slots):
        if tiers <= 1:
            continue
        start = duration * 0.04
        end = duration * 0.96
        step = (end - start) / float(tiers - 1)
        for i in range(tiers):
            ts = round(start + i * step, 2)
            bucket = int(round(ts / max(0.5, min_gap * 0.5)))
            if bucket not in seen_buckets and not _is_explored(ts):
                seen_buckets.add(bucket)
                grid.append(ts)

    if not grid:
        return [], True

    batch = grid[:batch_size]
    exhausted = len(grid) <= batch_size
    return batch, exhausted


def _dedup_timestamps(timestamps: list[float], min_gap: float = 0.5) -> list[float]:
    deduped: list[float] = []
    for raw_ts in timestamps:
        ts = round(float(raw_ts), 2)
        if not any(abs(ts - prev) < min_gap for prev in deduped):
            deduped.append(ts)
    return deduped


def _safe_unlink_profile_asset(config_store: ConfigStore, profile: str, rel_path: Optional[str]) -> None:
    if not rel_path:
        return
    p = Path(rel_path)
    if p.is_absolute():
        return
    base = config_store.profile_dir(profile).resolve()
    target = (base / p).resolve()
    try:
        if str(target).startswith(str(base)) and target.is_file():
            target.unlink()
    except OSError:
        pass


def generate_thumbnails_for_video(
    *,
    conn: Any = None,
    db: Optional[Any] = None,
    config_store: ConfigStore,
    face_engine: Optional[FaceEngine],
    profile: str,
    preview_key: Optional[bytes],
    video_row: dict[str, Any],
    find_more: bool = False,
) -> dict[str, Any]:
    """Sample candidate thumbnails for a video; supports progressive 'Find better face thumbnails'.

    Pass `db=ProfileDatabase` (with `conn=None`) to perform all frame decoding, ONNX detection,
    and JPEG encoding outside any DB write lock.
    """
    video_id = int(video_row["id"])
    video_path = Path(video_row["path"])
    if not video_path.is_file():
        raise FileNotFoundError(f"Original video drive is offline or file unavailable: {video_path}")
    duration = float(video_row.get("duration") or 120.0)
    locked = bool(video_row.get("thumbnail_locked", 0))

    try:
        explored = [float(x) for x in json.loads(video_row.get("explored_timestamps_json") or "[]")]
    except Exception:
        explored = []

    def _update_exhausted() -> dict[str, Any]:
        if db is not None and conn is None:
            with db.tx() as c:
                c.execute(
                    "UPDATE videos SET thumbnail_search_exhausted = 1, updated_at = ? WHERE id = ?",
                    (time.time(), video_id),
                )
        else:
            conn.execute(
                "UPDATE videos SET thumbnail_search_exhausted = 1, updated_at = ? WHERE id = ?",
                (time.time(), video_id),
            )
        return {
            "video_id": video_id,
            "added_candidates": 0,
            "exhausted": True,
            "preserved_manual_thumbnail": locked,
            "message": "All timeline positions have already been explored for this video.",
        }

    existing_keys: list[tuple[float, Optional[int]]] = []
    if find_more:
        existing_rows: list[Any] = []
        if db is not None and conn is None:
            with db.read() as c:
                existing_rows = c.execute(
                    "SELECT timestamp_sec, asset_rel FROM thumbnail_candidates WHERE video_id = ?",
                    (video_id,),
                ).fetchall()
        elif conn is not None:
            existing_rows = conn.execute(
                "SELECT timestamp_sec, asset_rel FROM thumbnail_candidates WHERE video_id = ?",
                (video_id,),
            ).fetchall()
        for row in existing_rows:
            existing_keys.append(
                (
                    float(row["timestamp_sec"]),
                    candidate_asset_hash(
                        config_store=config_store,
                        profile=profile,
                        preview_key=preview_key,
                        asset_rel=row["asset_rel"],
                    ),
                )
            )

    thumb_dir = config_store.profile_media_dir(profile, "thumbnails")
    staged: list[dict[str, Any]] = []
    now = time.time()
    seen_keys = list(existing_keys)
    exhausted = False

    def _clamp_ts(ts: float) -> float:
        if duration <= 0:
            return max(0.0, ts)
        return min(max(0.2, ts), max(0.2, duration - 0.2))

    def _stage_positions(positions: list[float]) -> None:
        neighborhoods: list[list[float]] = []
        decode_ts: list[float] = []
        for target_ts in positions:
            explored.append(target_ts)
            neighborhood = _dedup_timestamps(
                [_clamp_ts(target_ts), _clamp_ts(target_ts + 0.40), _clamp_ts(target_ts - 0.40)],
                min_gap=0.2,
            )
            neighborhoods.append(neighborhood)
            decode_ts.extend(neighborhood)
        decoded = extract_frames_batch(video_path, decode_ts)
        decoded_by_ts = {round(ts, 2): frame for ts, frame in zip(decode_ts, decoded)}

        for neighborhood in neighborhoods:
            best_item: Optional[dict[str, Any]] = None
            for ts in neighborhood:
                explored.append(ts)
                frame = decoded_by_ts.get(round(ts, 2))
                if frame is None:
                    continue
                frame_hash = thumbnail_dhash(frame)
                if is_near_duplicate_thumb(timestamp_sec=ts, frame_hash=frame_hash, existing=seen_keys):
                    continue
                metrics = score_thumbnail_frame(frame, face_engine)
                item = {"timestamp_sec": ts, "frame": frame, "frame_hash": frame_hash, **metrics}
                if best_item is None:
                    best_item = item
                    continue
                best_rank = (1 if best_item.get("has_face") else 0, float(best_item["score"]))
                item_rank = (1 if item.get("has_face") else 0, float(item["score"]))
                if item_rank > best_rank:
                    best_item = item
            if best_item is None:
                continue
            jpg = _crop_face_oriented_thumb(best_item["frame"], best_item["bbox"])
            crop_hash = thumbnail_dhash_from_bytes(jpg)
            ts = float(best_item["timestamp_sec"])
            if is_near_duplicate_thumb(timestamp_sec=ts, frame_hash=crop_hash, existing=seen_keys):
                continue
            fname = f"v{video_id}_t{int(round(ts * 100))}_{int(now * 1000) % 100000}_{len(staged)}.jpg"
            written = write_profile_asset(
                thumb_dir / fname,
                jpg,
                profile=profile,
                preview_key=preview_key,
                aad_label=f"thumb:{video_id}:{fname}",
            )
            rel = written.relative_to(config_store.profile_dir(profile)).as_posix()
            staged.append(
                {
                    "asset_rel": rel,
                    "timestamp_sec": ts,
                    "score": best_item["score"],
                    "face_score": best_item["face_score"],
                    "sharpness": best_item["sharpness"],
                    "exposure": best_item["exposure"],
                    "bbox": best_item["bbox"],
                    "has_face": best_item["has_face"],
                    "frame_hash": crop_hash,
                }
            )
            seen_keys.append((ts, crop_hash if crop_hash is not None else best_item["frame_hash"]))

    if find_more:
        # Keep walking the unexplored grid until at least one unique crop is stored or the timeline is exhausted.
        for _ in range(8):
            positions, exhausted = build_unexplored_positions(duration, explored, batch_size=8)
            if not positions:
                if not staged:
                    return _update_exhausted()
                exhausted = True
                break
            _stage_positions(positions)
            if staged or exhausted:
                break
    else:
        _stage_positions(build_initial_sample_positions(duration, count=INITIAL_SAMPLE_COUNT))
        exhausted = False

    if not find_more:
        face_staged = [item for item in staged if item.get("has_face")]
        pool = face_staged if len(face_staged) >= 3 else staged
        pool.sort(key=lambda item: (1 if item.get("has_face") else 0, float(item["score"])), reverse=True)
        keep = pool[:INITIAL_KEEP_COUNT]
        keep_rels = {item["asset_rel"] for item in keep}
        for item in staged:
            if item["asset_rel"] not in keep_rels:
                _safe_unlink_profile_asset(config_store, profile, item["asset_rel"])
        staged = keep

    explored = _dedup_timestamps(explored, min_gap=0.5)
    old_rels_to_prune: list[str] = []
    new_candidates: list[dict[str, Any]] = []

    def _commit(c: Any) -> tuple[Optional[str], Optional[float], list[str]]:
        prune_list: list[str] = []
        if not find_more:
            prev_rows = c.execute(
                "SELECT id, asset_rel FROM thumbnail_candidates WHERE video_id = ?",
                (video_id,),
            ).fetchall()
            prune_list = [str(r["asset_rel"]) for r in prev_rows if r["asset_rel"]]
            c.execute("DELETE FROM thumbnail_candidates WHERE video_id = ?", (video_id,))

        for item in staged:
            cur = c.execute(
                """
                INSERT INTO thumbnail_candidates
                (video_id, timestamp_sec, asset_rel, score, face_score, sharpness, exposure, face_bbox_json, is_selected, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    video_id,
                    item["timestamp_sec"],
                    item["asset_rel"],
                    item["score"],
                    item["face_score"],
                    item["sharpness"],
                    item["exposure"],
                    json.dumps(item["bbox"]) if item["bbox"] else None,
                    now,
                ),
            )
            new_candidates.append({"id": int(cur.lastrowid), **item})

        sel_rel = video_row.get("thumbnail_rel")
        sel_ts = video_row.get("thumbnail_timestamp")
        if not locked:
            best_row = c.execute(
                """
                SELECT id, asset_rel, timestamp_sec FROM thumbnail_candidates
                WHERE video_id = ?
                ORDER BY CASE WHEN face_score > 0 THEN 1 ELSE 0 END DESC, score DESC
                LIMIT 1
                """,
                (video_id,),
            ).fetchone()
            if best_row:
                c.execute("UPDATE thumbnail_candidates SET is_selected = 0 WHERE video_id = ?", (video_id,))
                c.execute("UPDATE thumbnail_candidates SET is_selected = 1 WHERE id = ?", (best_row["id"],))
                sel_rel = best_row["asset_rel"]
                sel_ts = best_row["timestamp_sec"]
        else:
            c.execute("UPDATE thumbnail_candidates SET is_selected = 0 WHERE video_id = ?", (video_id,))
            if sel_rel:
                c.execute(
                    "UPDATE thumbnail_candidates SET is_selected = 1 WHERE video_id = ? AND asset_rel = ?",
                    (video_id, sel_rel),
                )

        c.execute(
            """
            UPDATE videos
            SET thumbnail_rel = ?, thumbnail_timestamp = ?,
                explored_timestamps_json = ?, thumbnail_search_exhausted = ?, updated_at = ?
            WHERE id = ?
            """,
            (sel_rel, sel_ts, json.dumps(explored), int(exhausted), time.time(), video_id),
        )

        # Never delete any file still referenced by videos.thumbnail_rel, thumbnail_candidates, or actresses.cover_asset_rel
        safe_prune: list[str] = []
        if prune_list:
            new_set = {item["asset_rel"] for item in staged}
            for cand_rel in set(prune_list) - new_set:
                if cand_rel == sel_rel:
                    continue
                in_vid = c.execute("SELECT 1 FROM videos WHERE thumbnail_rel = ? LIMIT 1", (cand_rel,)).fetchone()
                if in_vid:
                    continue
                in_cand = c.execute("SELECT 1 FROM thumbnail_candidates WHERE asset_rel = ? LIMIT 1", (cand_rel,)).fetchone()
                if in_cand:
                    continue
                in_act = c.execute("SELECT 1 FROM actresses WHERE cover_asset_rel = ? LIMIT 1", (cand_rel,)).fetchone()
                if in_act:
                    continue
                safe_prune.append(cand_rel)
        return sel_rel, sel_ts, safe_prune

    if db is not None and conn is None:
        with db.tx() as c:
            selected_rel, _selected_ts, old_rels_to_prune = _commit(c)
    else:
        selected_rel, _selected_ts, old_rels_to_prune = _commit(conn)

    for rel_old in old_rels_to_prune:
        _safe_unlink_profile_asset(config_store, profile, rel_old)

    return {
        "video_id": video_id,
        "added_candidates": len(new_candidates),
        "exhausted": exhausted,
        "selected_thumbnail_rel": selected_rel,
        "preserved_manual_thumbnail": locked,
    }


def _restore_locked_main_thumbnail(
    db: Any,
    video_id: int,
    thumbnail_rel: Optional[str],
    thumbnail_timestamp: Any,
) -> None:
    """Put a locked main thumbnail back if a refresh replaced or unlocked it."""
    with db.tx() as conn:
        conn.execute(
            """
            UPDATE videos
            SET thumbnail_rel = ?, thumbnail_timestamp = ?, thumbnail_locked = 1, updated_at = ?
            WHERE id = ?
            """,
            (thumbnail_rel, thumbnail_timestamp, time.time(), video_id),
        )


def refresh_thumbnails_batch(
    *,
    db: Any,
    config_store: ConfigStore,
    face_engine: Optional[FaceEngine],
    profile: str,
    preview_key: Optional[bytes],
    video_rows: list[dict[str, Any]],
    progress_cb: Optional[Any] = None,
    cancel_check: Optional[Any] = None,
) -> dict[str, Any]:
    """Refresh face thumbnails for a folder or actress group.

    Reuses generate_thumbnails_for_video (face-aware sampling, scoring, duplicate skip).
    A locked main thumbnail is restored afterwards and never left unlocked or replaced.
    Unlocked videos take the newly scored main thumbnail. The summary counts refreshed,
    skipped_locked, and failed videos.
    """
    total = len(video_rows)
    refreshed = 0
    skipped_locked = 0
    failed = 0
    failures: list[dict[str, Any]] = []

    def _report(done: int) -> None:
        if progress_cb is None:
            return
        summary = {
            "total": total,
            "refreshed": refreshed,
            "skipped_locked": skipped_locked,
            "failed": failed,
        }
        stage = (
            f"Refreshing thumbnails {done}/{total} — "
            f"{refreshed} refreshed, {skipped_locked} locked, {failed} failed"
        )
        progress_cb(stage, (done / float(total)) if total else 1.0, summary)

    _report(0)
    for idx, row in enumerate(video_rows):
        if cancel_check is not None and cancel_check():
            break
        video_id = int(row["id"])
        was_locked = bool(int(row.get("thumbnail_locked") or 0))
        saved_rel = row.get("thumbnail_rel")
        saved_ts = row.get("thumbnail_timestamp")
        try:
            video_path = Path(str(row.get("path") or ""))
            if not video_path.is_file():
                raise FileNotFoundError("Original video file is unavailable.")
            generate_thumbnails_for_video(
                db=db,
                conn=None,
                config_store=config_store,
                face_engine=face_engine,
                profile=profile,
                preview_key=preview_key,
                video_row=row,
                find_more=False,
            )
            if was_locked:
                _restore_locked_main_thumbnail(db, video_id, saved_rel, saved_ts)
                skipped_locked += 1
            else:
                refreshed += 1
        except Exception as exc:
            if was_locked:
                try:
                    _restore_locked_main_thumbnail(db, video_id, saved_rel, saved_ts)
                except Exception:
                    pass
            failed += 1
            if len(failures) < 20:
                failures.append({"video_id": video_id, "error": str(exc)})
        _report(idx + 1)

    return {
        "total": total,
        "refreshed": refreshed,
        "skipped_locked": skipped_locked,
        "failed": failed,
        "failures": failures,
    }


def parse_face_scan_timestamp(source_ref: Optional[str]) -> Optional[float]:
    raw = str(source_ref or "").strip().lower()
    if raw.endswith("s"):
        raw = raw[:-1]
    try:
        ts = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ts) or ts < 0:
        return None
    return round(ts, 2)


def refresh_thumbnails_from_face_scan(
    *,
    db: Any,
    config_store: ConfigStore,
    face_engine: Optional[FaceEngine],
    profile: str,
    preview_key: Optional[bytes],
    video_row: dict[str, Any],
) -> dict[str, Any]:
    """Snap Face Scan frame timestamps into Video Details face-thumbnail candidates."""
    video_id = int(video_row["id"])
    video_path = Path(video_row["path"])
    if not video_path.is_file():
        return {"video_id": video_id, "added_candidates": 0, "skipped": True, "reason": "offline"}

    with db.read() as conn:
        current = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone() or video_row)
        obs_rows = conn.execute(
            """
            SELECT source_ref, bbox_json, det_score, sharpness
            FROM face_observations
            WHERE video_id = ? AND source_kind = 'frame'
            ORDER BY det_score DESC, sharpness DESC
            """,
            (video_id,),
        ).fetchall()
        existing_rows = conn.execute(
            "SELECT id, timestamp_sec, asset_rel, score, face_score, is_selected FROM thumbnail_candidates WHERE video_id = ?",
            (video_id,),
        ).fetchall()

    best_by_ts: dict[float, dict[str, Any]] = {}
    for row in obs_rows:
        ts = parse_face_scan_timestamp(row["source_ref"])
        if ts is None:
            continue
        prev = best_by_ts.get(ts)
        rank = (float(row["det_score"] or 0), float(row["sharpness"] or 0))
        if prev is None or rank > (float(prev["det_score"]), float(prev["sharpness"])):
            bbox = None
            try:
                parsed = json.loads(row["bbox_json"]) if row["bbox_json"] else None
                if isinstance(parsed, list) and len(parsed) >= 4:
                    bbox = [float(parsed[0]), float(parsed[1]), float(parsed[2]), float(parsed[3])]
            except Exception:
                bbox = None
            best_by_ts[ts] = {"timestamp_sec": ts, "bbox": bbox, "det_score": rank[0], "sharpness": rank[1]}

    timestamps = sorted(best_by_ts)
    if not timestamps:
        return {"video_id": video_id, "added_candidates": 0, "skipped": True, "reason": "no_frame_timestamps"}

    locked = bool(current.get("thumbnail_locked", 0))
    seen_keys: list[tuple[float, Optional[int]]] = []
    for row in existing_rows:
        seen_keys.append(
            (
                float(row["timestamp_sec"]),
                candidate_asset_hash(
                    config_store=config_store,
                    profile=profile,
                    preview_key=preview_key,
                    asset_rel=row["asset_rel"],
                ),
            )
        )

    thumb_dir = config_store.profile_media_dir(profile, "thumbnails")
    now = time.time()
    staged: list[dict[str, Any]] = []
    frames = extract_frames_batch(video_path, timestamps)
    for ts, frame in zip(timestamps, frames):
        if frame is None:
            continue
        metrics = score_thumbnail_frame(frame, face_engine)
        bbox = metrics.get("bbox") or best_by_ts[ts]["bbox"]
        jpg = _crop_face_oriented_thumb(frame, bbox)
        crop_hash = thumbnail_dhash_from_bytes(jpg)
        if is_near_duplicate_thumb(timestamp_sec=ts, frame_hash=crop_hash, existing=seen_keys):
            continue
        fname = f"v{video_id}_fs{int(round(ts * 100))}_{int(now * 1000) % 100000}_{len(staged)}.jpg"
        written = write_profile_asset(
            thumb_dir / fname,
            jpg,
            profile=profile,
            preview_key=preview_key,
            aad_label=f"thumb:{video_id}:{fname}",
        )
        rel = written.relative_to(config_store.profile_dir(profile)).as_posix()
        staged.append(
            {
                "asset_rel": rel,
                "timestamp_sec": ts,
                "score": metrics["score"],
                "face_score": metrics["face_score"],
                "sharpness": metrics["sharpness"],
                "exposure": metrics["exposure"],
                "bbox": bbox,
            }
        )
        seen_keys.append((ts, crop_hash))

    if not staged:
        return {"video_id": video_id, "added_candidates": 0, "skipped": False, "preserved_manual_thumbnail": locked}

    def _commit(c: Any) -> Optional[str]:
        for item in staged:
            c.execute(
                """
                INSERT INTO thumbnail_candidates
                (video_id, timestamp_sec, asset_rel, score, face_score, sharpness, exposure, face_bbox_json, is_selected, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    video_id,
                    item["timestamp_sec"],
                    item["asset_rel"],
                    item["score"],
                    item["face_score"],
                    item["sharpness"],
                    item["exposure"],
                    json.dumps(item["bbox"]) if item["bbox"] else None,
                    now,
                ),
            )
        sel_rel = current.get("thumbnail_rel")
        sel_ts = current.get("thumbnail_timestamp")
        if not locked:
            best_row = c.execute(
                """
                SELECT id, asset_rel, timestamp_sec FROM thumbnail_candidates
                WHERE video_id = ?
                ORDER BY CASE WHEN face_score > 0 THEN 1 ELSE 0 END DESC, score DESC
                LIMIT 1
                """,
                (video_id,),
            ).fetchone()
            if best_row:
                c.execute("UPDATE thumbnail_candidates SET is_selected = 0 WHERE video_id = ?", (video_id,))
                c.execute("UPDATE thumbnail_candidates SET is_selected = 1 WHERE id = ?", (best_row["id"],))
                sel_rel = best_row["asset_rel"]
                sel_ts = best_row["timestamp_sec"]
        try:
            explored = [float(x) for x in json.loads(current.get("explored_timestamps_json") or "[]")]
        except Exception:
            explored = []
        explored.extend(item["timestamp_sec"] for item in staged)
        explored = _dedup_timestamps(explored, min_gap=0.5)
        c.execute(
            """
            UPDATE videos
            SET thumbnail_rel = ?, thumbnail_timestamp = ?, explored_timestamps_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (sel_rel, sel_ts, json.dumps(explored), time.time(), video_id),
        )
        return sel_rel

    with db.tx() as conn:
        selected_rel = _commit(conn)
    return {
        "video_id": video_id,
        "added_candidates": len(staged),
        "skipped": False,
        "selected_thumbnail_rel": selected_rel,
        "preserved_manual_thumbnail": locked,
    }


def generate_still_from_frame(
    *,
    conn: Any = None,
    db: Optional[Any] = None,
    config_store: ConfigStore,
    profile: str,
    preview_key: Optional[bytes],
    video_row: dict[str, Any],
    timestamp_sec: Optional[float] = None,
) -> dict[str, Any]:
    """Generate a single accompanying still (distinct from thumbnail & screenshot sheet).

    Pass `db=ProfileDatabase` (with `conn=None`) to keep frame extraction, JPEG encoding,
    and disk writes outside any DB write lock.
    """
    video_id = int(video_row["id"])
    video_path = Path(video_row["path"])
    if not video_path.is_file():
        raise FileNotFoundError(f"Original video drive is offline or file unavailable: {video_path}")

    raw_duration = video_row.get("duration")
    duration = float(raw_duration) if raw_duration is not None else 0.0
    if timestamp_sec is not None:
        ts = float(timestamp_sec)
        if not math.isfinite(ts) or ts < 0.0:
            raise ValueError("Timestamp must be >= 0 seconds.")
        if duration > 0.0:
            if ts > duration + 1.0:
                raise ValueError(f"Timestamp {ts:.1f}s exceeds video duration ({duration:.1f}s).")
            max_ts = max(0.0, duration - 0.1)
            if ts > max_ts:
                ts = max_ts
        ts = round(ts, 2)
    else:
        ts = round((duration if duration > 0.0 else 120.0) * 0.33, 2)

    frame = extract_frame_at(video_path, ts)
    if frame is None:
        raise RuntimeError(f"Could not extract frame at {ts:.2f}s from {video_path}")
    jpg = _encode_still_jpeg(frame, max_long_side=1440)
    still_dir = config_store.profile_media_dir(profile, "stills")
    fname = f"v{video_id}_still_{int(round(ts * 100))}.jpg"
    written = write_profile_asset(
        still_dir / fname,
        jpg,
        profile=profile,
        preview_key=preview_key,
        aad_label=f"still:{video_id}:{fname}",
    )
    rel = written.relative_to(config_store.profile_dir(profile)).as_posix()
    kind = "frame" if timestamp_sec is not None else "generated"

    def _commit_still(c: Any) -> Optional[str]:
        prev_row = c.execute("SELECT still_path FROM videos WHERE id = ?", (video_id,)).fetchone()
        old_rel = prev_row["still_path"] if prev_row else None
        c.execute(
            "UPDATE videos SET still_path = ?, still_kind = ?, updated_at = ? WHERE id = ?",
            (rel, kind, time.time(), video_id),
        )
        if (
            old_rel
            and old_rel != rel
            and not Path(old_rel).is_absolute()
            and old_rel.replace("\\", "/").startswith("cache/stills/")
        ):
            in_use = c.execute("SELECT 1 FROM videos WHERE still_path = ? LIMIT 1", (old_rel,)).fetchone()
            if not in_use:
                return old_rel
        return None

    if db is not None and conn is None:
        with db.tx() as c:
            prune_rel = _commit_still(c)
    else:
        prune_rel = _commit_still(conn)

    if prune_rel:
        _safe_unlink_profile_asset(config_store, profile, prune_rel)

    return {"video_id": video_id, "still_path": rel, "still_kind": kind, "timestamp_sec": ts}


def generate_ai_cover_for_video(
    *,
    conn: Any = None,
    db: Optional[Any] = None,
    config_store: ConfigStore,
    profile: str,
    preview_key: Optional[bytes],
    video_row: dict[str, Any],
    face_engine: FaceEngine,
) -> dict[str, Any]:
    """Select & render the best cover image from video content using local AI scoring.

    Combines three signals across up to 14 evenly distributed timeline frames (avoiding the
    already-selected thumbnail timestamp so Cover and Thumbnail complement each other):
      1. Active face detector (SCRFD or YuNet) framing quality (sharp, well-lit, unobstructed face).
      2. Visual aesthetics (Laplacian sharpness, exposure balance, contrast/color richness).
      3. CLIP ViT-B/32 (or active secondary encoder) content-centroid cosine relevance so
         the chosen cover genuinely represents the video's visual content rather than an
         intro slate, logo, or black frame.

    Pass `db=ProfileDatabase` (with `conn=None`) to keep frame decode, ONNX inference,
    and disk writes outside any DB write lock.
    """
    video_id = int(video_row["id"])
    video_path = Path(video_row["path"])
    if not video_path.is_file():
        raise FileNotFoundError(f"Original video drive is offline or file unavailable: {video_path}")

    duration = float(video_row.get("duration") or 120.0)
    thumb_ts = video_row.get("thumbnail_timestamp")
    thumb_ts_f = float(thumb_ts) if thumb_ts is not None else None

    # Sample 14 diverse positions between 8% and 90% of video duration
    raw_fracs = [0.08 + i * (0.82 / 13.0) for i in range(14)]
    timestamps = [round(duration * f, 2) for f in raw_fracs]
    # Prefer timestamps at least 3% away from the main thumbnail when possible
    if thumb_ts_f is not None and duration > 30.0:
        min_gap = max(2.5, duration * 0.03)
        filtered = [t for t in timestamps if abs(t - thumb_ts_f) >= min_gap]
        if len(filtered) >= 6:
            timestamps = filtered

    use_face_detector = face_engine.is_available()
    detector_used: Optional[str] = None
    candidates: list[dict[str, Any]] = []
    embeddings: list[np.ndarray] = []
    emb_model_used: Optional[str] = None

    frames = extract_frames_batch(video_path, timestamps)
    for ts, frame in zip(timestamps, frames):
        if frame is None or frame.size == 0:
            continue
        fh0, fw0 = frame.shape[:2]
        if max(fh0, fw0) > 640:
            sc = 640.0 / float(max(fh0, fw0))
            small = cv2.resize(frame, (max(16, int(round(fw0 * sc))), max(16, int(round(fh0 * sc)))), interpolation=cv2.INTER_AREA)
        else:
            small = frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mean_luma = float(gray.mean())
        if mean_luma < 14.0 or mean_luma > 246.0:
            # Skip near-black or blown-out frames
            continue
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharp_norm = min(1.0, math.log1p(max(0.0, lap_var)) / math.log1p(900.0))
        exposure = _exposure_score(gray)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        sat_norm = min(1.0, float(hsv[:, :, 1].mean()) / 135.0)
        std_norm = min(1.0, float(gray.std()) / 68.0)
        aesthetic = 0.40 * sharp_norm + 0.30 * exposure + 0.15 * sat_norm + 0.15 * std_norm

        face_score = 0.0
        face_count = 0
        if use_face_detector:
            try:
                faces = face_engine.detect_faces(frame, score_threshold=0.58, max_side=960)
                face_count = len(faces)
                if faces:
                    fh, fw = frame.shape[:2]
                    frame_area = float(max(1, fw * fh))
                    best_f = faces[0]
                    dk = str(getattr(best_f, "detector_kind", "") or "").lower()
                    if dk == "scrfd" or (dk and detector_used is None):
                        detector_used = dk
                    area_frac = (best_f.w * best_f.h) / frame_area
                    # Ideal cover framing: prominent clear face (3%..36% of frame area)
                    if 0.025 <= area_frac <= 0.40:
                        size_bonus = 1.0 - abs(area_frac - 0.14) / 0.28
                    else:
                        size_bonus = max(0.15, min(0.75, area_frac / 0.03 if area_frac < 0.025 else 0.55))
                    pose_penalty = min(0.65, abs(best_f.yaw_est) * 0.55 + abs(best_f.pitch_est) * 0.45)
                    f_sharp = min(1.0, math.log1p(max(0.0, best_f.sharpness)) / math.log1p(700.0))
                    face_score = max(
                        0.0,
                        min(1.0, 0.38 * best_f.score + 0.28 * size_bonus + 0.22 * f_sharp + 0.12 * (1.0 - pose_penalty)),
                    )
            except Exception:
                face_score = 0.0

        emb: Optional[np.ndarray] = None
        try:
            # Use CLIP ViT-B/32 for uncropped 16:9 scene content relevance (never face encoders!)
            vec, mid = face_engine.embed_clip_scene(frame)
            if vec is not None and mid is not None:
                emb = vec
                emb_model_used = mid
                embeddings.append(vec)
        except Exception:
            pass

        candidates.append({
            "ts": ts,
            "frame": frame,
            "aesthetic": aesthetic,
            "face_score": face_score,
            "face_count": face_count,
            "sharp_norm": sharp_norm,
            "emb": emb,
        })

    if not candidates:
        raise RuntimeError(f"Could not decode any usable frames from {video_path}")

    # Compute L2-normalized content centroid across sampled frames when embeddings exist
    centroid: Optional[np.ndarray] = None
    if len(embeddings) >= 2:
        mat = np.stack(embeddings, axis=0)
        mean_vec = mat.mean(axis=0)
        n = float(np.linalg.norm(mean_vec))
        if n > 1e-8:
            centroid = (mean_vec / n).astype(np.float32)

    best_item: Optional[dict[str, Any]] = None
    best_total = -1.0
    for c in candidates:
        if centroid is not None and c["emb"] is not None:
            rel = float(np.clip((float(np.dot(c["emb"], centroid)) + 1.0) * 0.5, 0.0, 1.0))
            total = 0.42 * c["face_score"] + 0.33 * c["aesthetic"] + 0.25 * rel
            c["relevance"] = rel
        else:
            total = 0.55 * c["face_score"] + 0.45 * c["aesthetic"]
            c["relevance"] = None
        c["total_score"] = total
        if total > best_total:
            best_total = total
            best_item = c

    assert best_item is not None
    jpg = _encode_still_jpeg(best_item["frame"], max_long_side=1600)
    still_dir = config_store.profile_media_dir(profile, "stills")
    fname = f"v{video_id}_ai_cover_{int(round(best_item['ts'] * 100))}.jpg"
    written = write_profile_asset(
        still_dir / fname,
        jpg,
        profile=profile,
        preview_key=preview_key,
        aad_label=f"still:{video_id}:{fname}",
    )
    rel_path = written.relative_to(config_store.profile_dir(profile)).as_posix()
    now = time.time()

    def _commit_cover(c: Any) -> Optional[str]:
        prev_row = c.execute("SELECT still_path FROM videos WHERE id = ?", (video_id,)).fetchone()
        old_rel = prev_row["still_path"] if prev_row else None
        c.execute(
            "UPDATE videos SET still_path = ?, still_kind = 'ai_cover', updated_at = ? WHERE id = ?",
            (rel_path, now, video_id),
        )
        if (
            old_rel
            and old_rel != rel_path
            and not Path(old_rel).is_absolute()
            and old_rel.replace("\\", "/").startswith("cache/stills/")
        ):
            in_use = c.execute("SELECT 1 FROM videos WHERE still_path = ? LIMIT 1", (old_rel,)).fetchone()
            if not in_use:
                return old_rel
        return None

    if db is not None and conn is None:
        with db.tx() as c:
            prune_rel = _commit_cover(c)
    else:
        prune_rel = _commit_cover(conn)

    if prune_rel:
        _safe_unlink_profile_asset(config_store, profile, prune_rel)

    models_used = []
    if use_face_detector:
        if detector_used is None:
            detector_used = "scrfd" if getattr(face_engine, "_scrfd", None) is not None else "yunet"
        models_used.append(detector_used)
    if centroid is not None and emb_model_used:
        models_used.append(emb_model_used)
    if not models_used:
        models_used.append("visual-aesthetics")
    model_label = "+".join(models_used)

    reason_parts = []
    if best_item["face_count"] > 0:
        reason_parts.append(f"face framing ({best_item['face_score']:.2f})")
    reason_parts.append(f"sharpness/exposure ({best_item['aesthetic']:.2f})")
    if best_item["relevance"] is not None:
        reason_parts.append(f"content match ({best_item['relevance']:.2f})")

    return {
        "video_id": video_id,
        "still_path": rel_path,
        "still_kind": "ai_cover",
        "timestamp_sec": float(best_item["ts"]),
        "score": round(float(best_total), 3),
        "model_used": model_label,
        "reason": "Selected via " + ", ".join(reason_parts),
    }


# ---- Sidecar Image Matching (Stills/Covers vs Screenshot Sheets) ----

def _looks_like_contact_sheet_image(img_path: Path, width: int, height: int) -> bool:
    """Detect contact sheets visually even when named loosely or laid out in landscape 3x3/4x4 grids."""
    if width <= 0 or height <= 0:
        return False
    # Tall vertical contact sheet (e.g. vHotpot / MPC-HC / PotPlayer / VTM)
    if (height / float(width) >= 1.75) and height >= 720:
        return True
    # Landscape/square grid contact sheet (large image with regular dark/light divider lines)
    if width >= 900 and height >= 600 and (width * height) >= 700_000:
        try:
            with Image.open(img_path) as im:
                gray = np.asarray(im.convert("L").resize((360, max(180, int(round(360 * height / float(width)))))))
            row_std = gray.std(axis=1)
            col_std = gray.std(axis=0)
            row_mean = gray.mean(axis=1)
            col_mean = gray.mean(axis=0)
            # Uniform border/gutter rows or columns (either dark or white/light gray)
            h_gutters = (row_std < 9.0) & ((row_mean < 42.0) | (row_mean > 225.0))
            v_gutters = (col_std < 9.0) & ((col_mean < 42.0) | (col_mean > 225.0))
            def _count_interior_runs(mask: np.ndarray) -> int:
                n = len(mask)
                interior = mask[max(1, n // 12): n - max(1, n // 12)]
                runs = 0
                in_run = False
                for flag in interior:
                    if flag and not in_run:
                        runs += 1
                        in_run = True
                    elif not flag:
                        in_run = False
                return runs
            if _count_interior_runs(h_gutters) >= 2 and _count_interior_runs(v_gutters) >= 1:
                return True
        except Exception:
            return False
    return False


def _classify_sidecar_image(
    stem_lower: str,
    img_stem_lower: str,
    width: int,
    height: int,
    *,
    img_path: Optional[Path] = None,
    allow_folder_level: bool = False,
) -> Optional[str]:
    """Classify an image next to a video as 'sheet', 'cover', 'still', or None if unrelated."""
    # Single-video folder generic names (e.g. `cover.jpg`, `poster.jpg`, `sheet.jpg`, `thumbnails.jpg`)
    if allow_folder_level:
        norm_img = img_stem_lower.strip()
        if norm_img in FOLDER_SHEET_STEMS:
            return "sheet"
        if norm_img in FOLDER_COVER_STEMS:
            return "cover"

    if not img_stem_lower.startswith(stem_lower):
        return None
    suffix = img_stem_lower[len(stem_lower):]
    # Normalize spaced separator variants like `<stem> - sheet` -> `-sheet`
    suffix_norm = re.sub(r"\s*([-_.\s])\s*", r"\1", suffix).lower()

    # Exact sheet suffixes ALWAYS map to sheet regardless of dimensions
    for sfx in SHEET_SUFFIXES:
        if suffix == sfx or suffix_norm == sfx or suffix_norm.startswith(sfx + "-") or suffix_norm.startswith(sfx + "_") or suffix_norm.startswith(sfx + " "):
            return "sheet"
        if sfx in ("-s", "_s"):
            continue
        if re.match(rf"^[-_.\s]+{re.escape(sfx.lstrip('-_. '))}\d*$", suffix_norm):
            return "sheet"

    # Visual contact sheet detection (tall vertical sheets AND 3x3 / 4x4 landscape grids)
    if img_path is not None and _looks_like_contact_sheet_image(img_path, width, height):
        return "sheet"
    if width > 0 and height > 0 and (height / float(width) >= 1.75) and height >= 720:
        return "sheet"

    if suffix in COVER_SUFFIXES or suffix_norm in COVER_SUFFIXES:
        return "cover"
    if suffix in STILL_SUFFIXES or suffix_norm in STILL_SUFFIXES:
        return "still"

    # Numbered cover/still variants like `<stem>_cover1.jpg`, `<stem>_01.jpg`, `<stem> (1).jpg`
    if re.match(r"^[-_.\s]+(cover|poster|front|jacket|boxart|fanart|keyart)\d*$", suffix_norm):
        return "cover"
    if re.match(r"^[-_.\s]+(screen|still|cap|shot|thumb|img)?\d*$", suffix_norm):
        return "still"
    if re.match(r"^\s*\(\d+\)$", suffix):
        return "still"
    return None


def build_dir_sidecar_index(parent: Path) -> dict[str, Any]:
    """Scan a directory ONCE and return indexed video stems + image entries for O(N) sidecar discovery."""
    video_stems: set[str] = set()
    images: list[dict[str, Any]] = []
    if not parent.exists():
        return {"video_stems": video_stems, "video_count": 0, "images": images}
    try:
        entries = sorted(os.scandir(parent), key=lambda e: e.name.lower())
    except OSError:
        return {"video_stems": video_stems, "video_count": 0, "images": images}

    video_count = 0
    for entry in entries:
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        p = Path(entry.path)
        ext = p.suffix.lower()
        if ext in VIDEO_EXTENSIONS:
            video_count += 1
            video_stems.add(p.stem.lower())
        elif ext in IMAGE_EXTENSIONS:
            try:
                st = entry.stat()
                images.append({
                    "path": p,
                    "stem_lower": p.stem.lower(),
                    "size_bytes": int(st.st_size),
                    "mtime_ns": int(st.st_mtime_ns),
                })
            except OSError:
                continue
    return {"video_stems": video_stems, "video_count": video_count, "images": images}


def _sidecar_image_size(path: Path, size_bytes: int, mtime_ns: int, probe_cache: Optional[dict[Any, Any]]) -> tuple[int, int]:
    key = ("size", str(path), int(size_bytes), int(mtime_ns))
    if probe_cache is not None and key in probe_cache:
        return probe_cache[key]
    width, height = 0, 0
    try:
        with Image.open(path) as im:
            width, height = im.size
    except Exception:
        pass
    if probe_cache is not None:
        probe_cache[key] = (width, height)
    return width, height


def discover_sidecars_for_video(
    video_path: Path,
    *,
    dir_index: Optional[dict[str, Any]] = None,
    known_sidecars: Optional[list[dict[str, Any]]] = None,
    probe_cache: Optional[dict[Any, Any]] = None,
) -> list[dict[str, Any]]:
    """Find all matching sidecar images in the video's folder (stills, covers, and sheets).

    Scans every image in the folder (using optional precomputed `dir_index` for O(N) speed),
    prevents sibling video prefix collisions (`video1.mp4` never steals `video1_2.jpg` when
    `video1_2.mp4` exists), and supports generic names in single-video folders.

    When `known_sidecars` is provided, an unchanged image (same path, size, and mtime) reuses
    the stored kind and dimensions. New or modified images are still opened and classified.
    """
    idx = dir_index if dir_index is not None else build_dir_sidecar_index(video_path.parent)
    video_stems: set[str] = idx["video_stems"]
    allow_folder_level = idx["video_count"] == 1
    stem_lower = video_path.stem.lower()
    longer_sibling_stems = [s for s in video_stems if len(s) > len(stem_lower) and s.startswith(stem_lower)]
    known_by_path = {
        str(row.get("path") or "").lower(): row
        for row in (known_sidecars or [])
        if row.get("path")
    }
    results: list[dict[str, Any]] = []

    for img_info in idx["images"]:
        img_stem_lower: str = img_info["stem_lower"]
        is_generic = allow_folder_level and (img_stem_lower in FOLDER_SHEET_STEMS or img_stem_lower in FOLDER_COVER_STEMS)
        if not img_stem_lower.startswith(stem_lower) and not is_generic:
            continue

        p: Path = img_info["path"]
        w, h = 0, 0
        # Guard against prefix collisions: if another sibling video owns this exact or longer stem, skip it!
        if not is_generic and longer_sibling_stems:
            owned_by_sibling = False
            for other_stem in longer_sibling_stems:
                if img_stem_lower == other_stem:
                    owned_by_sibling = True
                    break
                if img_stem_lower.startswith(other_stem):
                    if _classify_sidecar_image(other_stem, img_stem_lower, 0, 0, allow_folder_level=False) is not None:
                        owned_by_sibling = True
                        break
            if owned_by_sibling:
                continue

        resolved = str(p.resolve())
        known = known_by_path.get(resolved.lower())
        if (
            known is not None
            and int(known.get("size_bytes") or 0) == int(img_info["size_bytes"])
            and int(known.get("mtime_ns") or 0) == int(img_info["mtime_ns"])
            and known.get("kind")
        ):
            results.append({
                "path": str(known.get("path") or resolved),
                "kind": str(known["kind"]),
                "size_bytes": img_info["size_bytes"],
                "mtime_ns": img_info["mtime_ns"],
                "width": int(known.get("width") or 0),
                "height": int(known.get("height") or 0),
            })
            continue

        w, h = _sidecar_image_size(p, int(img_info["size_bytes"]), int(img_info["mtime_ns"]), probe_cache)
        kind = _classify_sidecar_image(
            stem_lower,
            img_stem_lower,
            w,
            h,
            img_path=p,
            allow_folder_level=allow_folder_level,
        )
        if kind is None:
            continue
        results.append({
            "path": resolved,
            "kind": kind,
            "size_bytes": img_info["size_bytes"],
            "mtime_ns": img_info["mtime_ns"],
            "width": w,
            "height": h,
        })
    return results


def sync_video_sidecars(
    conn: Any,
    video_id: int,
    video_path: Path,
    *,
    prefound: Optional[list[dict[str, Any]]] = None,
    profile_dir: Optional[Path] = None,
    prefer_folder_media: bool = False,
) -> dict[str, Any]:
    """Detect newly added, modified, or removed sidecars for a video (even if video itself is unchanged)."""
    def _asset_exists(p_str: Optional[str]) -> bool:
        if not p_str:
            return False
        p = Path(p_str)
        if p.is_absolute():
            return p.is_file()
        if profile_dir is not None:
            return resolve_encrypted_asset_path(profile_dir / p).is_file()
        return True

    found = prefound if prefound is not None else discover_sidecars_for_video(video_path)
    existing_rows = conn.execute("SELECT path, size_bytes, mtime_ns, kind FROM video_sidecars WHERE video_id = ?", (video_id,)).fetchall()
    existing_map = {r["path"]: dict(r) for r in existing_rows}
    found_paths = {item["path"] for item in found}

    added = 0
    updated = 0
    removed = 0
    video_cols_changed = False
    now = time.time()

    for old_path in set(existing_map.keys()) - found_paths:
        conn.execute("DELETE FROM video_sidecars WHERE video_id = ? AND path = ?", (video_id, old_path))
        removed += 1

    for item in found:
        prev = existing_map.get(item["path"])
        if prev is None:
            conn.execute(
                """
                INSERT OR REPLACE INTO video_sidecars (video_id, path, kind, size_bytes, mtime_ns, width, height, discovered_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (video_id, item["path"], item["kind"], item["size_bytes"], item["mtime_ns"], item["width"], item["height"], now),
            )
            added += 1
        elif prev["size_bytes"] != item["size_bytes"] or prev["mtime_ns"] != item["mtime_ns"] or prev["kind"] != item["kind"]:
            conn.execute(
                """
                UPDATE video_sidecars SET kind = ?, size_bytes = ?, mtime_ns = ?, width = ?, height = ?, discovered_at = ?
                WHERE video_id = ? AND path = ?
                """,
                (item["kind"], item["size_bytes"], item["mtime_ns"], item["width"], item["height"], now, video_id, item["path"]),
            )
            updated += 1

    # Wire best sidecar cover/still and sidecar sheet into video record cleanly (never duplicating a sheet as cover!)
    vrow = conn.execute("SELECT still_path, still_kind, sheet_path FROM videos WHERE id = ?", (video_id,)).fetchone()
    if vrow:
        covers = [x for x in found if x["kind"] == "cover"]
        stills = [x for x in found if x["kind"] == "still"]
        sheets = [x for x in found if x["kind"] == "sheet"]
        sheet_paths_norm = {str(Path(x["path"]).resolve()).lower() for x in sheets}

        cur_sheet = vrow["sheet_path"]
        cur_sheet_exists = _asset_exists(cur_sheet)
        new_sheet = cur_sheet
        if sheets:
            # Prefer a real sheet file in the video folder whenever sheet_path is empty, missing on disk,
            # or when user explicitly clicked Scan folder media over a generated cache sheet.
            sheets.sort(key=lambda s: (0 if "sheet" in Path(s["path"]).stem.lower() else 1, len(Path(s["path"]).name)))
            if not cur_sheet or not cur_sheet_exists or (prefer_folder_media and cur_sheet and not Path(cur_sheet).is_absolute()):
                new_sheet = sheets[0]["path"]
        elif cur_sheet and Path(cur_sheet).is_absolute() and not cur_sheet_exists:
            # Sidecar sheet was deleted from disk -> clear stale reference, geometry meta & cached sheet faces!
            new_sheet = None
            conn.execute("DELETE FROM sheet_scan_cache WHERE video_id = ?", (video_id,))
            conn.execute("DELETE FROM face_observations WHERE video_id = ? AND source_kind = 'sheet_tile'", (video_id,))

        new_still = vrow["still_path"]
        new_still_kind = vrow["still_kind"]

        # Anti-duplication guard: NEVER leave a screenshot sheet in the Cover/Still slot!
        if new_still and Path(new_still).is_absolute():
            if str(Path(new_still).resolve()).lower() in sheet_paths_norm or (
                new_sheet and str(Path(new_still).resolve()).lower() == str(Path(new_sheet).resolve()).lower()
            ):
                new_still = None
                new_still_kind = None

        cur_still_exists = _asset_exists(new_still)
        if new_still and not cur_still_exists and new_still_kind in ("cover", "sidecar", "generated", "frame", "ai_cover"):
            new_still = None
            new_still_kind = None

        # Prefer explicit folder covers over generic stills; preserve manual/ai_cover/generated unless missing
        # or unless the user explicitly clicked Scan folder media (`prefer_folder_media=True`).
        if covers and (
            not new_still
            or new_still_kind in ("sidecar", "cover")
            or (prefer_folder_media and new_still_kind in ("generated", "frame", "ai_cover"))
        ):
            covers.sort(key=lambda s: (0 if ("cover" in Path(s["path"]).stem.lower() or "poster" in Path(s["path"]).stem.lower()) else 1, len(Path(s["path"]).name)))
            new_still = covers[0]["path"]
            new_still_kind = "cover"
        elif stills and (
            not new_still
            or new_still_kind == "sidecar"
            or (prefer_folder_media and new_still_kind in ("generated", "frame"))
        ):
            stills.sort(key=lambda s: len(Path(s["path"]).name))
            new_still = stills[0]["path"]
            new_still_kind = "sidecar"
        elif not covers and not stills and new_still_kind in ("sidecar", "cover"):
            new_still = None
            new_still_kind = None

        if new_still != vrow["still_path"] or new_still_kind != vrow["still_kind"] or new_sheet != vrow["sheet_path"]:
            video_cols_changed = True
            if new_sheet != vrow["sheet_path"]:
                conn.execute("DELETE FROM sheet_scan_cache WHERE video_id = ?", (video_id,))
                conn.execute("DELETE FROM face_observations WHERE video_id = ? AND source_kind = 'sheet_tile'", (video_id,))
                conn.execute(
                    "UPDATE videos SET still_path = ?, still_kind = ?, sheet_path = ?, sheet_preview_rel = NULL, sheet_meta_json = NULL, sheet_sig = NULL, updated_at = ? WHERE id = ?",
                    (new_still, new_still_kind, new_sheet, now, video_id),
                )
            else:
                conn.execute(
                    "UPDATE videos SET still_path = ?, still_kind = ?, sheet_path = ?, updated_at = ? WHERE id = ?",
                    (new_still, new_still_kind, new_sheet, now, video_id),
                )

    return {
        "added": added,
        "updated": updated,
        "removed": removed,
        "total": len(found),
        "changed": bool(added or updated or removed or video_cols_changed),
        "sidecars": found,
    }
