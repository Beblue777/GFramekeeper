"""Media discovery, FFprobe inspection, file signatures, readable titles, and drive availability."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import IMAGE_EXTENSIONS, MIN_DURATION_SECONDS, VIDEO_EXTENSIONS


def find_ffmpeg_binary(name: str) -> str:
    """Locate ffmpeg or ffprobe: bundled runtime -> env override -> C:\\ffmpeg\\bin -> PATH."""
    env_key = f"VHOTPOT_{name.upper()}_PATH"
    legacy_env_key = f"FRAMEKEEP_{name.upper()}_PATH"
    env_bin = os.environ.get(env_key) or os.environ.get(legacy_env_key)
    if env_bin:
        cand = Path(env_bin)
        if cand.exists():
            return str(cand)

    exe = f"{name}.exe" if os.name == "nt" else name
    here = Path(__file__).resolve().parent
    app_dir = Path(os.environ.get("VHOTPOT_APP_DIR") or os.environ.get("FRAMEKEEP_APP_DIR") or str(here.parent.parent))
    candidates = [
        app_dir / "runtime" / "ffmpeg" / "bin" / exe,
        app_dir / "runtime" / "ffmpeg" / exe,
        app_dir / "ffmpeg" / "bin" / exe,
        app_dir / "ffmpeg" / exe,
        here.parent.parent / "packaging" / "runtime" / "ffmpeg" / "bin" / exe,
        here.parent.parent / "packaging" / "runtime" / "ffmpeg" / exe,
        Path(r"C:\ffmpeg\bin") / exe,
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)

    found = shutil.which(name) or shutil.which(exe)
    if found:
        return found
    return exe


def _subprocess_kwargs() -> dict:
    kw: dict = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    if os.name == "nt":
        # Avoid flashing console windows on Windows
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return kw


@dataclass
class ProbeResult:
    status: str                  # "ok" | "excluded_short" | "unreadable"
    duration: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    bitrate: Optional[int] = None
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None
    container: Optional[str] = None
    error: Optional[str] = None


def compute_quick_signature(path: Path) -> tuple[int, int, str]:
    """Compute fast, content-aware file signature (size, mtime_ns, quick_hash).

    Samples head, middle, and tail 64 KB blocks + size so changed files are detected
    reliably even if mtime is coarse, without hashing multi-GB files on every scan.
    """
    st = path.stat()
    size = int(st.st_size)
    mtime_ns = int(st.st_mtime_ns)
    h = hashlib.sha256()
    h.update(str(size).encode("ascii"))
    chunk = 65536
    with path.open("rb") as f:
        h.update(f.read(chunk))
        if size > chunk * 2:
            f.seek(size // 2)
            h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(0, size - chunk))
            h.update(f.read(chunk))
    return size, mtime_ns, h.hexdigest()[:32]


def compute_full_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def probe_video(path: Path, timeout_sec: float = 25.0) -> ProbeResult:
    """Probe duration and technical streams early using ffprobe (with OpenCV fallback).

    Duration rules:
    - Known duration < 120.0s -> status='excluded_short'
    - Known duration >= 120.0s (including exact 120.0s) -> status='ok'
    - Unknown or unreadable duration -> status='unreadable' (stored separately for retry)
    """
    ffprobe = find_ffmpeg_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    duration: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    bitrate: Optional[int] = None
    video_codec: Optional[str] = None
    audio_codec: Optional[str] = None
    container: Optional[str] = path.suffix.lstrip(".").lower() or None
    err_msg: Optional[str] = None

    try:
        proc = subprocess.run(cmd, timeout=timeout_sec, **_subprocess_kwargs())
        if proc.returncode == 0 and proc.stdout:
            data = json.loads(proc.stdout.decode("utf-8", errors="replace"))
            fmt = data.get("format") or {}
            streams = data.get("streams") or []

            raw_dur = fmt.get("duration")
            if raw_dur is not None and raw_dur != "N/A":
                try:
                    duration = float(raw_dur)
                except ValueError:
                    duration = None
            raw_br = fmt.get("bit_rate")
            if raw_br is not None and raw_br != "N/A":
                try:
                    bitrate = int(float(raw_br))
                except ValueError:
                    bitrate = None

            v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
            a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
            if v_stream:
                video_codec = v_stream.get("codec_name")
                if v_stream.get("width"):
                    width = int(v_stream["width"])
                if v_stream.get("height"):
                    height = int(v_stream["height"])
                # Handle rotation tags (portrait phone videos!)
                rotation = 0
                tags = v_stream.get("tags") or {}
                if "rotate" in tags:
                    try:
                        rotation = int(tags["rotate"])
                    except ValueError:
                        rotation = 0
                for sd in v_stream.get("side_data_list") or []:
                    if "rotation" in sd:
                        try:
                            rotation = int(sd["rotation"])
                        except (ValueError, TypeError):
                            pass
                if abs(rotation) in (90, 270) and width and height:
                    width, height = height, width

                rate_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or ""
                if "/" in rate_str:
                    num, den = rate_str.split("/", 1)
                    try:
                        if float(den) > 0:
                            fps = round(float(num) / float(den), 3)
                    except ValueError:
                        pass
                if duration is None and v_stream.get("duration") not in (None, "N/A"):
                    try:
                        duration = float(v_stream["duration"])
                    except ValueError:
                        pass
            if a_stream:
                audio_codec = a_stream.get("codec_name")
        else:
            err_msg = (proc.stderr or b"").decode("utf-8", errors="replace").strip() or f"ffprobe exit {proc.returncode}"
    except Exception as exc:
        err_msg = str(exc)

    # OpenCV fallback if ffprobe failed to read duration
    if duration is None:
        try:
            import cv2
            cap = cv2.VideoCapture(str(path))
            if cap.isOpened():
                cv_fps = cap.get(cv2.CAP_PROP_FPS)
                frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                cv_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                cv_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                cap.release()
                if cv_fps and cv_fps > 0 and frames and frames > 0:
                    duration = frames / cv_fps
                    fps = fps or round(cv_fps, 3)
                    width = width or (cv_w if cv_w > 0 else None)
                    height = height or (cv_h if cv_h > 0 else None)
            else:
                cap.release()
        except Exception as cv_exc:
            err_msg = err_msg or str(cv_exc)

    if duration is None or duration <= 0 or (duration != duration):  # NaN check
        return ProbeResult(
            status="unreadable",
            duration=None,
            width=width,
            height=height,
            fps=fps,
            bitrate=bitrate,
            video_codec=video_codec,
            audio_codec=audio_codec,
            container=container,
            error=err_msg or "Unable to determine video duration",
        )

    # Strict duration boundary: < 120.0s excluded; >= 120.0s (including exact 120.0s) qualifies.
    if duration < MIN_DURATION_SECONDS - 1e-6:
        return ProbeResult(
            status="excluded_short",
            duration=round(duration, 3),
            width=width,
            height=height,
            fps=fps,
            bitrate=bitrate,
            video_codec=video_codec,
            audio_codec=audio_codec,
            container=container,
        )

    return ProbeResult(
        status="ok",
        duration=round(duration, 3),
        width=width,
        height=height,
        fps=fps,
        bitrate=bitrate,
        video_codec=video_codec,
        audio_codec=audio_codec,
        container=container,
    )


_NOISE_BRACKETS = re.compile(r"\[[^\]]{1,24}\]")
_RELEASE_TOKENS = re.compile(
    r"\b(2160p|1080p|720p|480p|4k|uhd|fhd|hd|x264|x265|h264|h265|hevc|av1|aac|mp4|mkv|web-dl|webrip|bluray|60fps|30fps)\b",
    re.IGNORECASE,
)


def derive_readable_title(filename: str) -> str:
    """Create a clean, readable title from the original video filename."""
    stem = Path(filename).stem
    cleaned = _NOISE_BRACKETS.sub(" ", stem)
    cleaned = re.sub(r"[._]+", " ", cleaned)
    cleaned = re.sub(r"\s+-\s+", " — ", cleaned)
    cleaned = _RELEASE_TOKENS.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" -—_")
    if not cleaned:
        cleaned = stem
    # Preserve mixed case if already formatted; title-case all-lower/all-upper strings
    if cleaned.islower() or cleaned.isupper():
        cleaned = " ".join(w.capitalize() if len(w) > 2 else w for w in cleaned.split())
    return cleaned


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def check_source_root_availability(root_path: str) -> tuple[bool, Optional[str]]:
    """Distinguish an offline/disconnected drive or missing root from readable local folders.

    Returns (is_online, reason).
    """
    p = Path(root_path)
    drive = p.drive
    if os.name == "nt" and drive:
        drive_root = Path(drive + "\\")
        if not drive_root.exists():
            return False, f"Drive {drive} is disconnected or unavailable"
    try:
        if not p.exists():
            return False, f"Source folder not found: {root_path}"
        if not p.is_dir():
            return False, f"Source path is not a directory: {root_path}"
        # Verify directory is actually listable (catches unmounted network shares & permission blocks)
        with os.scandir(p) as it:
            next(it, None)
        return True, None
    except PermissionError as exc:
        return False, f"Permission denied accessing {root_path}: {exc}"
    except OSError as exc:
        return False, f"Source unavailable ({exc})"


def check_file_confirmed_missing(file_path: str, source_root: str) -> tuple[str, Optional[str]]:
    """Verify whether a video file is confirmed deleted vs on an offline drive vs permission error.

    Returns one of:
    - ("present", None)
    - ("confirmed_missing", None)
    - ("offline", reason)
    - ("inaccessible", reason)  # temporary permission error — NEVER mark deleted!
    """
    online, reason = check_source_root_availability(source_root)
    if not online:
        return "offline", reason

    p = Path(file_path)
    parent = p.parent
    try:
        if p.exists():
            return "present", None
    except PermissionError as exc:
        return "inaccessible", f"Permission error: {exc}"
    except OSError as exc:
        return "offline", f"I/O error checking file: {exc}"

    # Verify parent directory is readable before declaring the file deleted.
    try:
        if parent.exists():
            with os.scandir(parent) as it:
                names = {entry.name.lower() for entry in it}
            if p.name.lower() in names:
                return "present", None
            return "confirmed_missing", None
        # Parent subdir removed while source root IS online & listable -> confirmed missing
        return "confirmed_missing", None
    except PermissionError as exc:
        return "inaccessible", f"Temporary permission error reading parent folder: {exc}"
    except OSError as exc:
        return "offline", f"Filesystem error reading parent folder: {exc}"


def resolution_bucket(width: Optional[int], height: Optional[int]) -> str:
    if not width or not height:
        return "unknown"
    short_side = min(width, height)
    long_side = max(width, height)
    if short_side >= 2160 or long_side >= 3840:
        return "4k"
    if short_side >= 1080 or long_side >= 1920:
        return "1080p"
    if short_side >= 720 or long_side >= 1280:
        return "720p"
    return "sd"
