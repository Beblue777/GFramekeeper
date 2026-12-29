"""Hardware video decode helpers for Face Scan frame extraction.

Tries CUDA, then D3D11VA, then DXVA2. Any failure falls back to software decode.
Sheet serving keeps its existing extractor.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

HWACCEL_CANDIDATES = ("cuda", "d3d11va", "dxva2")


def probe_hwaccels() -> list[str]:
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
        return [name for name in HWACCEL_CANDIDATES if name in text]
    except Exception:
        return []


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
        try:
            ffmpeg = find_ffmpeg_binary("ffmpeg")
        except Exception:
            ffmpeg = None
        if ffmpeg:
            for accel in probe_hwaccels() or list(HWACCEL_CANDIDATES):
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
