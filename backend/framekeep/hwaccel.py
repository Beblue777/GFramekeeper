"""Hardware video decode helpers for Face Scan frame extraction.

Tries CUDA, then D3D11VA, then DXVA2. Any failure falls back to software decode.
Sheet serving keeps its existing extractor. Hardware probe results are cached.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

HWACCEL_CANDIDATES = ("cuda", "d3d11va", "dxva2")
_PROBE_CACHE: tuple[float, list[str]] | None = None
_PROBE_TTL_SEC = 300.0


def probe_hwaccels(*, force: bool = False) -> list[str]:
    global _PROBE_CACHE
    now = time.monotonic()
    if not force and _PROBE_CACHE is not None and (now - _PROBE_CACHE[0]) < _PROBE_TTL_SEC:
        return list(_PROBE_CACHE[1])
    try:
        from .media import _subprocess_kwargs, find_ffmpeg_binary
        ffmpeg = find_ffmpeg_binary("ffmpeg")
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-hwaccels"],
            timeout=6,
            capture_output=True,
            text=True,
            **_subprocess_kwargs(),
        )
        text = (proc.stdout or "") + (proc.stderr or "")
        found = [name for name in HWACCEL_CANDIDATES if name in text]
    except Exception:
        found = []
    _PROBE_CACHE = (now, found)
    return list(found)


def extract_frame_hwaccel(
    video_path: Path,
    timestamp_sec: float,
    *,
    timeout_sec: float = 12.0,
    prefer_hwaccel: bool = True,
) -> tuple[Optional[np.ndarray], str]:
    """Return (frame, method). method is cuda/d3d11va/dxva2/software/none."""
    from .media import _subprocess_kwargs, find_ffmpeg_binary
    from .thumbnails import _extract_frame_ffmpeg

    if prefer_hwaccel:
        accels = probe_hwaccels()
        if accels:
            try:
                ffmpeg = find_ffmpeg_binary("ffmpeg")
            except Exception:
                ffmpeg = None
            if ffmpeg:
                for accel in accels:
                    cmd = [
                        ffmpeg, "-hide_banner", "-loglevel", "error",
                        "-hwaccel", accel,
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
                                return img, accel
                    except Exception:
                        continue
    frame = _extract_frame_ffmpeg(video_path, timestamp_sec, timeout_sec=timeout_sec)
    return frame, ("software" if frame is not None else "none")
