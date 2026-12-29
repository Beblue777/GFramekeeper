"""Hardware video decode helpers for Face Scan frame extraction.

Tries CUDA, then D3D11VA, then DXVA2. Only blacklists an accelerator on clear
device/driver initialization errors, or after consecutive failures where the
software FFmpeg fallback succeeded (so a single corrupt/truncated video never
disables valid GPU hardware decode for the rest of the process).
"""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

HWACCEL_CANDIDATES = ("cuda", "d3d11va", "dxva2")
_DEVICE_INIT_ERROR_TOKENS = (
    "cannot load nvcuda",
    "failed to create direct3d",
    "device creation failed",
    "no device available",
    "hwaccel initialisation returned error",
    "could not dynamically load cuda",
)
_CONSEC_FAIL_BLACKLIST = 3
_PROBE_CACHE: tuple[float, list[str]] | None = None
_PROBE_TTL_SEC = 300.0
_FAILED_LOCK = threading.Lock()
_FAILED_ACCELS: set[str] = set()
_ACCEL_CONSEC_FAILS: dict[str, int] = {}


def _reset_failed_accels() -> None:
    """Test helper to clear blacklisted hardware accelerators and failure counters."""
    with _FAILED_LOCK:
        _FAILED_ACCELS.clear()
        _ACCEL_CONSEC_FAILS.clear()


def _is_device_init_error(stderr_bytes: bytes | str | None) -> bool:
    if not stderr_bytes:
        return False
    text = stderr_bytes.decode("utf-8", errors="ignore") if isinstance(stderr_bytes, (bytes, bytearray)) else str(stderr_bytes)
    low = text.lower()
    return any(tok in low for tok in _DEVICE_INIT_ERROR_TOKENS)


def probe_hwaccels(*, force: bool = False) -> list[str]:
    global _PROBE_CACHE
    now = time.monotonic()
    if not force and _PROBE_CACHE is not None and (now - _PROBE_CACHE[0]) < _PROBE_TTL_SEC:
        with _FAILED_LOCK:
            failed = set(_FAILED_ACCELS)
        return [name for name in _PROBE_CACHE[1] if name not in failed]
    try:
        from .media import _subprocess_kwargs, find_ffmpeg_binary
        ffmpeg = find_ffmpeg_binary("ffmpeg")
        # Do NOT pass capture_output=True alongside _subprocess_kwargs() which already sets stdout/stderr=PIPE.
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-hwaccels"],
            timeout=6,
            text=True,
            **_subprocess_kwargs(),
        )
        text = (proc.stdout or "") + (proc.stderr or "")
        found = [name for name in HWACCEL_CANDIDATES if name in text.lower()]
    except Exception:
        found = []
    _PROBE_CACHE = (now, found)
    with _FAILED_LOCK:
        failed = set(_FAILED_ACCELS)
    return [name for name in found if name not in failed]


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

    pending_soft_fails: list[str] = []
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
                                with _FAILED_LOCK:
                                    _ACCEL_CONSEC_FAILS[accel] = 0
                                return img, accel
                        if _is_device_init_error(getattr(proc, "stderr", None)):
                            with _FAILED_LOCK:
                                _FAILED_ACCELS.add(accel)
                        else:
                            pending_soft_fails.append(accel)
                    except Exception:
                        pending_soft_fails.append(accel)
                        continue
    frame = _extract_frame_ffmpeg(video_path, timestamp_sec, timeout_sec=timeout_sec)
    # Only penalize failed hwaccels when the software fallback succeeded on this exact frame.
    if frame is not None and pending_soft_fails:
        with _FAILED_LOCK:
            for accel in pending_soft_fails:
                cnt = _ACCEL_CONSEC_FAILS.get(accel, 0) + 1
                _ACCEL_CONSEC_FAILS[accel] = cnt
                if cnt >= _CONSEC_FAIL_BLACKLIST:
                    _FAILED_ACCELS.add(accel)
    return frame, ("software" if frame is not None else "none")
