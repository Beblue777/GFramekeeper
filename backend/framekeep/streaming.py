"""On-demand seekable HLS streaming (AV1 / HEVC / H.264 fMP4 & MPEG-TS), Direct Play, and original-file sharing.

Specification:
- Supports Auto, 720p, 1080p, and Native resolution.
- Preserves aspect ratio, NEVER upscales above source dimensions, and supports random seeking.
- Supports HLS v7 fragmented MP4 (AV1, HEVC hvc1, H.264) via continuous FFmpeg windows with
  byte-identical init.mp4 reuse and exact sidx/tfdt timestamp shifting, plus HLS v3 MPEG-TS fallback
  with monotonic PTS (no -avoid_negative_ts reset).
- Supports zero-transcode Direct Play for native iOS-compatible MP4/M4V/MOV sources.
- Negotiates codec strictly from client capability (e.g. iOS VTIsHardwareDecodeSupported) and
  PC hardware encoder availability (RTX NVENC AV1/HEVC/H.264).
- Profile-isolated HLS disk cache with immediate purge support for locked/switched Super User sessions.
- External player handoff (VLC, Infuse, compatible URL) uses strictly scoped, expiring,
  revocable stream tokens containing ZERO credentials.
- Keeps original-file Share download endpoint completely distinct from HLS stream handoff.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Optional

from .media import find_ffmpeg_binary

HLS_SEGMENT_DURATION = 4.0  # 4-second seekable segments
_FMP4_GPU_BATCH_SEGS = 3    # 12s continuous window per NVENC invocation (zero AAC boundary clicks)


def _even(n: int) -> int:
    return max(2, n - (n % 2))


def _normalize_video_codec(raw: Optional[str]) -> str:
    c = (raw or "").strip().lower()
    if c in ("av1", "av01", "libdav1d", "libaom-av1", "libsvtav1"):
        return "av1"
    if c in ("hevc", "h265", "h.265", "hvc1", "hev1", "x265"):
        return "hevc"
    if c in ("h264", "avc", "avc1", "h.264", "x264"):
        return "h264"
    return c


def _normalize_audio_codec(raw: Optional[str]) -> str:
    c = (raw or "").strip().lower()
    if c.startswith("aac") or c.startswith("mp4a"):
        return "aac"
    return c


def compute_rendition_dimensions(
    src_w: int,
    src_h: int,
    quality: str,
    codec: str = "h264",
    src_bitrate_bps: Optional[int] = None,
) -> tuple[int, int, int]:
    """Compute (target_w, target_h, video_bitrate_kbps) without upscaling and preserving aspect ratio."""
    src_w = max(2, int(src_w or 1280))
    src_h = max(2, int(src_h or 720))
    short_side = min(src_w, src_h)

    if quality == "native":
        w, h = _even(src_w), _even(src_h)
    else:
        target_short = 720 if quality == "720p" else (1080 if quality == "1080p" else short_side)
        # NEVER upscale!
        if short_side <= target_short:
            w, h = _even(src_w), _even(src_h)
        else:
            scale = target_short / float(short_side)
            w = _even(int(round(src_w * scale)))
            h = _even(int(round(src_h * scale)))

    out_short = min(w, h)
    if out_short <= 480:
        h264_base = 1500
    elif out_short <= 720:
        h264_base = 2800
    elif out_short <= 1080:
        h264_base = 5500
    else:
        h264_base = 12000

    if src_bitrate_bps is not None and int(src_bitrate_bps) >= 300_000:
        src_kbps = int(round((int(src_bitrate_bps) / 1000.0) * 1.15))
        h264_base = min(h264_base, max(600, src_kbps))

    eff = {"av1": 0.58, "hevc": 0.72, "h264": 1.0}.get(_normalize_video_codec(codec), 1.0)
    bitrate_kbps = max(600, int(round(h264_base * eff)))
    return w, h, bitrate_kbps


def available_qualities_for_video(
    src_w: int,
    src_h: int,
    codec: str = "h264",
    src_bitrate_bps: Optional[int] = None,
) -> list[dict[str, Any]]:
    """List non-upscaled renditions for Auto master playlist & quality picker."""
    src_w = max(2, int(src_w or 1280))
    src_h = max(2, int(src_h or 720))
    short_side = min(src_w, src_h)

    renditions: list[dict[str, Any]] = []
    if short_side > 720:
        w720, h720, br720 = compute_rendition_dimensions(src_w, src_h, "720p", codec=codec, src_bitrate_bps=src_bitrate_bps)
        renditions.append({"id": "720p", "width": w720, "height": h720, "bandwidth": (br720 + 128) * 1000})
    if short_side > 1080:
        w1080, h1080, br1080 = compute_rendition_dimensions(src_w, src_h, "1080p", codec=codec, src_bitrate_bps=src_bitrate_bps)
        renditions.append({"id": "1080p", "width": w1080, "height": h1080, "bandwidth": (br1080 + 128) * 1000})

    wn, hn, brn = compute_rendition_dimensions(src_w, src_h, "native", codec=codec, src_bitrate_bps=src_bitrate_bps)
    renditions.append({"id": "native", "width": wn, "height": hn, "bandwidth": (brn + 192) * 1000})
    return renditions


def _hls_codecs_attr(codec: str, w: int, h: int, has_audio: bool) -> str:
    norm = _normalize_video_codec(codec)
    hi_res = max(w, h) > 1920
    if norm == "av1":
        # Main Profile, Level 5.1 (12M) for >1080p or Level 4.0 (08M) up to 1080p, 8-bit
        v_codec = "av01.0.12M.08" if hi_res else "av01.0.08M.08"
    elif norm == "hevc":
        # Main Profile, Level 5.0 (L150) for >1080p or Level 4.1 (L123) up to 1080p
        v_codec = "hvc1.1.6.L150.90" if hi_res else "hvc1.1.6.L123.90"
    else:
        # H.264 High@L5.1 for >1080p, High@L4.1 up to 1080p
        v_codec = "avc1.640033" if hi_res else "avc1.640029"
    return f"{v_codec},mp4a.40.2" if has_audio else v_codec


def build_master_playlist(
    token: str,
    src_w: int,
    src_h: int,
    requested_quality: str = "auto",
    has_audio: bool = True,
    codec: str = "h264",
    container: str = "ts",
    src_bitrate_bps: Optional[int] = None,
) -> str:
    """Build HLS master playlist (M3U8) with root-relative URIs and RFC-compliant CODECS."""
    hls_ver = 7 if container == "fmp4" else 3
    prefix = f"/api/stream/{token}/" if token else ""
    lines = ["#EXTM3U", f"#EXT-X-VERSION:{hls_ver}"]
    if container == "fmp4":
        lines.append("#EXT-X-INDEPENDENT-SEGMENTS")
    if requested_quality in ("720p", "1080p", "native"):
        w, h, br = compute_rendition_dimensions(src_w, src_h, requested_quality, codec=codec, src_bitrate_bps=src_bitrate_bps)
        bw = (br + 160) * 1000
        lines.append(
            f'#EXT-X-STREAM-INF:BANDWIDTH={bw},RESOLUTION={w}x{h},CODECS="{_hls_codecs_attr(codec, w, h, has_audio)}"'
        )
        lines.append(f"{prefix}variant/{requested_quality}.m3u8")
    else:
        for r in available_qualities_for_video(src_w, src_h, codec=codec, src_bitrate_bps=src_bitrate_bps):
            rw, rh = int(r["width"]), int(r["height"])
            lines.append(
                f'#EXT-X-STREAM-INF:BANDWIDTH={r["bandwidth"]},RESOLUTION={rw}x{rh},CODECS="{_hls_codecs_attr(codec, rw, rh, has_audio)}"'
            )
            lines.append(f'{prefix}variant/{r["id"]}.m3u8')
    return "\n".join(lines) + "\n"


def build_variant_playlist(
    duration: float,
    quality: str,
    seg_duration: float = HLS_SEGMENT_DURATION,
    *,
    token: str = "",
    container: str = "ts",
) -> str:
    """Build deterministic VOD HLS media playlist so iOS/VLC/Infuse can seek to any timestamp immediately."""
    dur = max(1.0, float(duration or 120.0))
    seg_count = max(1, int(math.ceil(dur / seg_duration)))
    target_dur = int(math.ceil(seg_duration))
    seg_prefix = f"/api/stream/{token}/" if token else "../"
    if container == "fmp4":
        lines = [
            "#EXTM3U",
            "#EXT-X-VERSION:7",
            f"#EXT-X-TARGETDURATION:{target_dur}",
            "#EXT-X-MEDIA-SEQUENCE:0",
            "#EXT-X-PLAYLIST-TYPE:VOD",
            "#EXT-X-INDEPENDENT-SEGMENTS",
            f'#EXT-X-MAP:URI="{seg_prefix}init/{quality}/init.mp4"',
        ]
        ext = "m4s"
    else:
        lines = [
            "#EXTM3U",
            "#EXT-X-VERSION:3",
            f"#EXT-X-TARGETDURATION:{target_dur}",
            "#EXT-X-MEDIA-SEQUENCE:0",
            "#EXT-X-PLAYLIST-TYPE:VOD",
        ]
        ext = "ts"
    for idx in range(seg_count):
        start = idx * seg_duration
        rem = min(seg_duration, max(0.25, dur - start))
        lines.append(f"#EXTINF:{rem:.3f},")
        lines.append(f"{seg_prefix}segment/{quality}/{idx}.{ext}")
    lines.append("#EXT-X-ENDLIST")
    return "\n".join(lines) + "\n"


# ---- Pure-Python ISO-BMFF (fMP4) timestamp shifting helpers ----

def _iter_mp4_boxes(buf: bytes, start: int = 0, end: Optional[int] = None):
    if end is None:
        end = len(buf)
    pos = start
    while pos + 8 <= end:
        sz, btype = struct.unpack(">I4s", buf[pos:pos + 8])
        hdr = 8
        if sz == 0:
            sz = end - pos
        elif sz == 1 and pos + 16 <= end:
            sz = struct.unpack(">Q", buf[pos + 8:pos + 16])[0]
            hdr = 16
        if sz < hdr or pos + sz > end:
            break
        yield btype, pos, pos + hdr, pos + sz
        pos += sz


def parse_fmp4_track_timescales(init_bytes: bytes) -> dict[int, int]:
    """Read `{track_id: mdhd_timescale}` from an fMP4 `init.mp4` (`moov/trak`)."""
    scales: dict[int, int] = {}
    for btype, _, body, end in _iter_mp4_boxes(init_bytes):
        if btype == b"moov":
            for ttype, _, tbody, tend in _iter_mp4_boxes(init_bytes, body, end):
                if ttype != b"trak":
                    continue
                tid: Optional[int] = None
                ts: Optional[int] = None
                for stype, _, sbody, send in _iter_mp4_boxes(init_bytes, tbody, tend):
                    if stype == b"tkhd" and sbody + 16 <= send:
                        ver = init_bytes[sbody]
                        off = sbody + (20 if ver == 1 else 12)
                        if off + 4 <= send:
                            tid = struct.unpack(">I", init_bytes[off:off + 4])[0]
                    elif stype == b"mdia":
                        for mtype, _, mbody, mend in _iter_mp4_boxes(init_bytes, sbody, send):
                            if mtype == b"mdhd" and mbody + 16 <= mend:
                                ver = init_bytes[mbody]
                                off = mbody + (20 if ver == 1 else 12)
                                if off + 4 <= mend:
                                    ts = struct.unpack(">I", init_bytes[off:off + 4])[0]
                if tid is not None and ts is not None:
                    scales[tid] = ts
    return scales


def shift_fmp4_segment_timestamps(
    seg_bytes: bytes,
    offset_sec: float,
    track_timescales: dict[int, int],
) -> bytes:
    """Shift `sidx` earliest_presentation_time and `moof/traf/tfdt` baseMediaDecodeTime by `offset_sec`.

    This keeps a single `init.mp4` byte-identical across arbitrary seek windows while guaranteeing
    exact monotonic presentation & decode timestamps for `AVPlayer` random seeking.
    """
    if offset_sec <= 0.0:
        return seg_bytes
    buf = bytearray(seg_bytes)
    for btype, _, body, end in _iter_mp4_boxes(seg_bytes):
        if btype == b"sidx" and body + 16 <= end:
            ver = buf[body]
            _ref_id, ts = struct.unpack(">II", buf[body + 4:body + 12])
            delta = int(round(offset_sec * ts))
            if ver == 0 and body + 16 <= end:
                ept = struct.unpack(">I", buf[body + 12:body + 16])[0]
                struct.pack_into(">I", buf, body + 12, min(0xFFFFFFFF, ept + delta))
            elif ver == 1 and body + 20 <= end:
                ept = struct.unpack(">Q", buf[body + 12:body + 20])[0]
                struct.pack_into(">Q", buf, body + 12, ept + delta)
        elif btype == b"moof":
            for ctype, _, cbody, cend in _iter_mp4_boxes(seg_bytes, body, end):
                if ctype != b"traf":
                    continue
                tid: Optional[int] = None
                for ttype, _, tbody, tend in _iter_mp4_boxes(seg_bytes, cbody, cend):
                    if ttype == b"tfhd" and tbody + 8 <= tend:
                        tid = struct.unpack(">I", buf[tbody + 4:tbody + 8])[0]
                    elif ttype == b"tfdt" and tid in track_timescales and tbody + 8 <= tend:
                        ver = buf[tbody]
                        delta = int(round(offset_sec * track_timescales[tid]))
                        if ver == 0 and tbody + 8 <= tend:
                            val = struct.unpack(">I", buf[tbody + 4:tbody + 8])[0]
                            struct.pack_into(">I", buf, tbody + 4, min(0xFFFFFFFF, val + delta))
                        elif ver == 1 and tbody + 12 <= tend:
                            val = struct.unpack(">Q", buf[tbody + 4:tbody + 12])[0]
                            struct.pack_into(">Q", buf, tbody + 4, val + delta)
    return bytes(buf)


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class HLSStreamCache:
    """On-demand FFmpeg HLS (fMP4 AV1/HEVC/H.264 & MPEG-TS H.264) generator with profile-isolated LRU cache."""

    def __init__(self, cache_root: Optional[Path] = None, max_cache_mb: int = 512):
        self.cache_root = (cache_root or Path(tempfile.gettempdir()) / "framekeep_hls_cache").resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.max_cache_bytes = max_cache_mb * 1024 * 1024
        self._locks: dict[str, threading.Lock] = {}
        self._meta_lock = threading.Lock()
        self._encode_sem = threading.Semaphore(3)
        self._in_flight_prewarms: set[str] = set()
        self._profile_gen: dict[str, int] = {"default": 0, "superuser": 0}
        self._active_procs: dict[str, set[subprocess.Popen]] = {"default": set(), "superuser": set()}
        self._last_prune_at: float = 0.0
        self._encoder_info: Optional[dict[str, bool]] = None
        self._nvenc_available: Optional[bool] = None

    def _current_gen(self, profile: str) -> int:
        safe = "superuser" if profile == "superuser" else "default"
        with self._meta_lock:
            return int(self._profile_gen.get(safe, 0))

    def probe_encoders(self, ffmpeg: Optional[str] = None) -> dict[str, bool]:
        """Probe available CPU and live GPU NVENC encoders once and cache the result."""
        with self._meta_lock:
            if self._encoder_info is not None:
                return dict(self._encoder_info)

        ff = ffmpeg or find_ffmpeg_binary("ffmpeg")
        info: dict[str, bool] = {
            "h264_nvenc": False,
            "hevc_nvenc": False,
            "av1_nvenc": False,
            "libx264": False,
            "libx265": False,
            "libsvtav1": False,
        }
        kw: dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "timeout": 5.0}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        try:
            res = subprocess.run([ff, "-hide_banner", "-encoders"], **kw)
            enc_text = (res.stdout or b"").decode("utf-8", errors="ignore")
            lines = enc_text.splitlines()
            for sw in ("libx264", "libx265", "libsvtav1"):
                info[sw] = any(f" {sw} " in ln for ln in lines)
            for hw in ("h264_nvenc", "hevc_nvenc", "av1_nvenc"):
                if any(f" {hw} " in ln for ln in lines):
                    try:
                        probe = subprocess.run(
                            [
                                ff, "-hide_banner", "-loglevel", "error",
                                "-f", "lavfi", "-i", "color=c=black:s=256x144:d=0.1",
                                "-c:v", hw, "-f", "null", "-",
                            ],
                            **kw,
                        )
                        info[hw] = probe.returncode == 0
                    except Exception:
                        info[hw] = False
        except Exception:
            pass

        with self._meta_lock:
            self._encoder_info = info
            self._nvenc_available = bool(info["h264_nvenc"])
            return dict(info)

    def fmp4_batch_step(self, codec: str) -> int:
        """Return lookahead segment stride matching _build_fmp4_window batch size."""
        norm = _normalize_video_codec(codec)
        enc_info = self.probe_encoders()
        return _FMP4_GPU_BATCH_SEGS if bool(enc_info.get(f"{norm}_nvenc", False)) else 1

    def _has_nvenc(self, ffmpeg: str) -> bool:
        return bool(self.probe_encoders(ffmpeg).get("h264_nvenc"))

    def negotiate_stream_profile(
        self,
        *,
        requested_codec: str = "auto",
        supported_codecs: Optional[list[str]] = None,
        requested_container: str = "auto",
        src_video_codec: str = "",
        src_audio_codec: str = "",
        src_ext: str = "",
        quality: str = "auto",
        force_hls: bool = False,
    ) -> dict[str, Any]:
        """Select optimal (codec, container, direct_play) honoring client HW decode & PC encoders.

        `force_hls` is the PC WebView2 path: always H.264 HLS and never Direct Play.
        WebView2 often cannot decode HEVC/AV1, and a failed direct play cannot report
        watch progress. iOS callers leave this false so Direct Play and HEVC/AV1 stay available.
        """
        req_c = (requested_codec or "auto").strip().lower()
        req_cont = (requested_container or "auto").strip().lower()
        enc = self.probe_encoders()

        if force_hls:
            container = "ts" if req_cont == "ts" else "fmp4"
            return {"codec": "h264", "container": container, "direct_play": False, "hw_encoders": enc}

        # Backward compatibility: legacy callers omitting supported_codecs & asking for auto/auto get H.264 MPEG-TS
        if supported_codecs is None and req_c == "auto" and req_cont == "auto":
            return {"codec": "h264", "container": "ts", "direct_play": False, "hw_encoders": enc}

        client_set = {_normalize_video_codec(c) for c in (supported_codecs or ["h264"]) if c}
        client_set.add("h264")
        src_v = _normalize_video_codec(src_video_codec)
        src_a = _normalize_audio_codec(src_audio_codec)
        ext_norm = (src_ext or "").lower().lstrip(".")

        # Auto is the companion default. Compatible MP4/M4V/MOV should Direct Play
        # at Auto as well as Native; 720p/1080p still transcode. An explicit codec
        # choice (H.264 / HEVC / AV1) keeps HLS so the PC can honor that request.
        direct_play = (
            quality in ("auto", "native")
            and req_c == "auto"
            and ext_norm in ("mp4", "m4v", "mov")
            and src_v in client_set
            and src_v in ("h264", "hevc", "av1")
            and src_a in ("aac", "")
        )

        # Pick HLS transcode codec + container
        if req_c == "av1" and (enc["av1_nvenc"] or enc["libsvtav1"]) and "av1" in client_set:
            codec, container = "av1", "fmp4"
        elif req_c == "auto" and "av1" in client_set and enc["av1_nvenc"]:
            codec, container = "av1", "fmp4"
        elif req_c == "hevc" and (enc["hevc_nvenc"] or enc["libx265"]) and "hevc" in client_set:
            codec, container = "hevc", "fmp4"
        elif req_c == "auto" and "hevc" in client_set and enc["hevc_nvenc"]:
            codec, container = "hevc", "fmp4"
        else:
            codec = "h264"
            container = "fmp4" if req_cont == "fmp4" else "ts"

        return {
            "codec": codec,
            "container": container,
            "direct_play": direct_play,
            "hw_encoders": enc,
        }

    def _seg_dir(
        self,
        *,
        profile: str,
        video_id: int,
        video_sig: str,
        codec: str,
        container: str,
        quality: str,
    ) -> Path:
        safe_profile = "superuser" if profile == "superuser" else "default"
        safe_sig = hashlib.sha256(video_sig.encode("utf-8", errors="ignore")).hexdigest()[:16]
        safe_codec = _normalize_video_codec(codec) or "h264"
        safe_cont = "fmp4" if container == "fmp4" else "ts"
        d = self.cache_root / safe_profile / f"v{video_id}_{safe_sig}_{safe_codec}_{safe_cont}_{quality}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _seg_lock(self, key: str) -> threading.Lock:
        with self._meta_lock:
            if len(self._locks) > 256:
                stale = [k for k, lk in self._locks.items() if k != key and not lk.locked()]
                for k in stale[:128]:
                    self._locks.pop(k, None)
            lk = self._locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._locks[key] = lk
            return lk

    def get_or_build_init(
        self,
        *,
        video_id: int,
        video_path: Path,
        video_sig: str,
        duration: float,
        src_w: int,
        src_h: int,
        quality: str,
        codec: str = "av1",
        profile: str = "default",
        src_bitrate_bps: Optional[int] = None,
    ) -> Path:
        """Return (generating segment 0 batch if needed) the fMP4 `init.mp4` for this rendition."""
        seg_dir = self._seg_dir(
            profile=profile,
            video_id=video_id,
            video_sig=video_sig,
            codec=codec,
            container="fmp4",
            quality=quality,
        )
        init_path = seg_dir / "init.mp4"
        if init_path.is_file() and init_path.stat().st_size > 128:
            return init_path
        self.get_or_build_segment(
            video_id=video_id,
            video_path=video_path,
            video_sig=video_sig,
            duration=duration,
            src_w=src_w,
            src_h=src_h,
            quality=quality,
            segment_index=0,
            codec=codec,
            container="fmp4",
            profile=profile,
            src_bitrate_bps=src_bitrate_bps,
        )
        if not init_path.is_file():
            raise RuntimeError("FFmpeg did not emit fMP4 init.mp4")
        return init_path

    def _video_encoder_args(
        self,
        *,
        codec: str,
        container: str,
        use_hw: bool,
        target_w: int,
        target_h: int,
        bitrate_kbps: int,
    ) -> list[str]:
        norm = _normalize_video_codec(codec)
        maxrate = int(bitrate_kbps * 1.4)
        bufsize = bitrate_kbps * 2
        if container == "fmp4":
            if norm == "av1":
                if use_hw:
                    return [
                        "-c:v", "av1_nvenc",
                        "-preset", "p2",
                        "-tune", "ll",
                        "-rc", "vbr",
                        "-cq", "28",
                        "-b:v", f"{bitrate_kbps}k",
                        "-maxrate", f"{maxrate}k",
                        "-bufsize", f"{bufsize}k",
                        "-g", "120",
                        "-force_key_frames", f"expr:gte(t,n_forced*{int(HLS_SEGMENT_DURATION)})",
                    ]
                return [
                    "-c:v", "libsvtav1",
                    "-preset", "10",
                    "-crf", "32",
                    "-pix_fmt", "yuv420p",
                    "-b:v", f"{bitrate_kbps}k",
                    "-maxrate", f"{maxrate}k",
                    "-bufsize", f"{bufsize}k",
                    "-g", "120",
                    "-force_key_frames", f"expr:gte(t,n_forced*{int(HLS_SEGMENT_DURATION)})",
                ]
            if norm == "hevc":
                if use_hw:
                    return [
                        "-c:v", "hevc_nvenc",
                        "-preset", "p2",
                        "-tune", "ll",
                        "-rc", "vbr",
                        "-cq", "25",
                        "-b:v", f"{bitrate_kbps}k",
                        "-maxrate", f"{maxrate}k",
                        "-bufsize", f"{bufsize}k",
                        "-tag:v", "hvc1",
                        "-g", "120",
                        "-force_key_frames", f"expr:gte(t,n_forced*{int(HLS_SEGMENT_DURATION)})",
                    ]
                return [
                    "-c:v", "libx265",
                    "-preset", "veryfast",
                    "-crf", "26",
                    "-pix_fmt", "yuv420p",
                    "-tag:v", "hvc1",
                    "-b:v", f"{bitrate_kbps}k",
                    "-maxrate", f"{maxrate}k",
                    "-bufsize", f"{bufsize}k",
                    "-g", "120",
                    "-force_key_frames", f"expr:gte(t,n_forced*{int(HLS_SEGMENT_DURATION)})",
                ]
            # H.264 fMP4
            h264_level = "5.1" if max(target_w, target_h) > 1920 else "4.1"
            if use_hw:
                return [
                    "-c:v", "h264_nvenc",
                    "-preset", "p2",
                    "-tune", "ll",
                    "-rc", "vbr",
                    "-cq", "23",
                    "-profile:v", "high",
                    "-pix_fmt", "yuv420p",
                    "-b:v", f"{bitrate_kbps}k",
                    "-maxrate", f"{maxrate}k",
                    "-bufsize", f"{bufsize}k",
                    "-g", "120",
                    "-forced-idr", "1",
                    "-force_key_frames", f"expr:gte(t,n_forced*{int(HLS_SEGMENT_DURATION)})",
                ]
            # ultrafast disables CABAC, so libx264 silently emits Constrained Baseline
            # even with -profile:v high. AVPlayer then sees CODECS=avc1.640029 (High)
            # and can refuse the fMP4 HLS stream. veryfast keeps CABAC and High.
            return [
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-profile:v", "high",
                "-level", h264_level,
                "-pix_fmt", "yuv420p",
                "-b:v", f"{bitrate_kbps}k",
                "-maxrate", f"{maxrate}k",
                "-bufsize", f"{bufsize}k",
                "-g", "120",
                "-keyint_min", "60",
                "-sc_threshold", "0",
                "-force_key_frames", f"expr:gte(t,n_forced*{int(HLS_SEGMENT_DURATION)})",
                "-flags", "+cgop",
            ]

        # MPEG-TS (H.264 only)
        h264_level = "5.1" if max(target_w, target_h) > 1920 else "4.1"
        if use_hw:
            return [
                "-c:v", "h264_nvenc",
                "-preset", "p2",
                "-tune", "ll",
                "-rc", "vbr",
                "-cq", "23",
                "-profile:v", "high",
                "-pix_fmt", "yuv420p",
                "-b:v", f"{bitrate_kbps}k",
                "-maxrate", f"{maxrate}k",
                "-bufsize", f"{bufsize}k",
                "-g", "60",
                "-forced-idr", "1",
            ]
        return [
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-profile:v", "high",
            "-level", h264_level,
            "-pix_fmt", "yuv420p",
            "-b:v", f"{bitrate_kbps}k",
            "-maxrate", f"{maxrate}k",
            "-bufsize", f"{bufsize}k",
            "-g", "60",
            "-keyint_min", "60",
            "-sc_threshold", "0",
            "-force_key_frames", "expr:gte(t,0)",
            "-flags", "+cgop",
        ]

    def _run_ffmpeg_tracked(self, profile: str, cmd: list[str], *, cwd: Optional[Path] = None, timeout: float = 90.0) -> subprocess.CompletedProcess:
        safe = "superuser" if profile == "superuser" else "default"
        kw: dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        if cwd is not None:
            kw["cwd"] = str(cwd)
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        proc = subprocess.Popen(cmd, **kw)
        with self._meta_lock:
            self._active_procs[safe].add(proc)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            return subprocess.CompletedProcess(cmd, proc.returncode or 0, stdout, stderr)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except Exception:
                pass
            stdout, stderr = proc.communicate()
            raise subprocess.TimeoutExpired(cmd, timeout, output=stdout, stderr=stderr)
        finally:
            with self._meta_lock:
                self._active_procs[safe].discard(proc)

    def _build_fmp4_window(
        self,
        *,
        ffmpeg: str,
        video_path: Path,
        seg_dir: Path,
        start_index: int,
        batch_count: int,
        duration: float,
        target_w: int,
        target_h: int,
        bitrate_kbps: int,
        codec: str,
        seg_duration: float,
        profile: str = "default",
    ) -> None:
        enc_info = self.probe_encoders(ffmpeg)
        norm = _normalize_video_codec(codec)
        hw_key = f"{norm}_nvenc"
        use_hw = bool(enc_info.get(hw_key, False))
        # Clamp batch to remaining video duration
        batch_start = start_index * seg_duration
        batch_dur = min(batch_count * seg_duration, max(0.25, duration - batch_start))

        kw_base: dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "timeout": 90.0}
        if os.name == "nt":
            kw_base["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        def _run_attempt(hw: bool, tmp_win: Path) -> subprocess.CompletedProcess[bytes]:
            v_args = self._video_encoder_args(
                codec=norm,
                container="fmp4",
                use_hw=hw,
                target_w=target_w,
                target_h=target_h,
                bitrate_kbps=bitrate_kbps,
            )
            # Do NOT pass -hwaccel cuda/-vf scale_cuda (avoids Blackwell PTX JIT cold-start penalty)
            # and do NOT pass -output_ts_offset (breaks init.mp4 byte-identity via elst; we shift tfdt/sidx).
            cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel", "error",
                "-y",
                "-ss", f"{batch_start:.3f}",
                "-i", str(video_path),
                "-t", f"{batch_dur:.3f}",
                "-map", "0:v:0",
                "-map", "0:a:0?",
                "-vf", f"scale={target_w}:{target_h}:flags=fast_bilinear,setsar=1",
                *v_args,
                "-c:a", "aac",
                "-ac", "2",
                "-b:a", "128k",
                "-ar", "48000",
                "-f", "hls",
                "-hls_time", f"{seg_duration:.3f}",
                "-hls_list_size", "0",
                "-hls_segment_type", "fmp4",
                "-hls_flags", "independent_segments",
                "-hls_fmp4_init_filename", "init.mp4",
                "-hls_segment_filename", "seg_%05d.m4s",
                "index.m3u8",
            ]
            return self._run_ffmpeg_tracked(profile, cmd, cwd=tmp_win, timeout=90.0)

        with tempfile.TemporaryDirectory(prefix="fk_fmp4_") as tmp_str:
            tmp_win = Path(tmp_str)
            proc = _run_attempt(use_hw, tmp_win)
            if (proc.returncode != 0 or not (tmp_win / "init.mp4").is_file()) and use_hw:
                for p in tmp_win.iterdir():
                    p.unlink(missing_ok=True)
                proc = _run_attempt(False, tmp_win)
            init_tmp = tmp_win / "init.mp4"
            if proc.returncode != 0 or not init_tmp.is_file():
                err = (proc.stderr or b"").decode("utf-8", errors="replace")
                raise RuntimeError(f"FFmpeg fMP4 HLS transcode ({norm}) failed at segment {start_index}: {err[:320]}")

            init_bytes = init_tmp.read_bytes()
            init_target = seg_dir / "init.mp4"
            if not init_target.is_file() or init_target.stat().st_size <= 128:
                _atomic_write_bytes(init_target, init_bytes)
                timescales = parse_fmp4_track_timescales(init_bytes)
            else:
                timescales = parse_fmp4_track_timescales(init_target.read_bytes())

            generated = sorted(tmp_win.glob("seg_*.m4s"))
            if not generated:
                raise RuntimeError(f"FFmpeg fMP4 produced no segments for index {start_index}")
            for k, gen_path in enumerate(generated):
                raw_seg = gen_path.read_bytes()
                shifted = shift_fmp4_segment_timestamps(raw_seg, batch_start, timescales)
                dest = seg_dir / f"seg_{start_index + k:05d}.m4s"
                if not dest.is_file() or dest.stat().st_size <= 128:
                    _atomic_write_bytes(dest, shifted)

    def get_or_build_segment(
        self,
        *,
        video_id: int,
        video_path: Path,
        video_sig: str,
        duration: float,
        src_w: int,
        src_h: int,
        quality: str,
        segment_index: int,
        seg_duration: float = HLS_SEGMENT_DURATION,
        codec: str = "h264",
        container: str = "ts",
        profile: str = "default",
        src_bitrate_bps: Optional[int] = None,
    ) -> Path:
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not available on PC: {video_path}")
        max_idx = max(0, int(math.ceil(max(1.0, duration) / seg_duration)) - 1)
        if segment_index < 0 or segment_index > max_idx:
            raise IndexError(f"Segment index {segment_index} out of range 0..{max_idx}")

        safe_cont = "fmp4" if container == "fmp4" else "ts"
        ext = "m4s" if safe_cont == "fmp4" else "ts"
        seg_dir = self._seg_dir(
            profile=profile,
            video_id=video_id,
            video_sig=video_sig,
            codec=codec,
            container=safe_cont,
            quality=quality,
        )
        seg_path = seg_dir / f"seg_{segment_index:05d}.{ext}"

        lock_key = str(seg_dir) if safe_cont == "fmp4" else str(seg_path)
        lock = self._seg_lock(lock_key)
        start_gen = self._current_gen(profile)
        with lock:
            if seg_path.is_file() and seg_path.stat().st_size > 188:
                if safe_cont != "fmp4" or (seg_dir / "init.mp4").is_file():
                    return seg_path

            ffmpeg = find_ffmpeg_binary("ffmpeg")
            target_w, target_h, bitrate_kbps = compute_rendition_dimensions(
                src_w, src_h, quality, codec=codec, src_bitrate_bps=src_bitrate_bps
            )

            with self._encode_sem:
                if self._current_gen(profile) != start_gen:
                    raise PermissionError("HLS stream cache was cleared during encoding")
                if seg_path.is_file() and seg_path.stat().st_size > 188:
                    if safe_cont != "fmp4" or (seg_dir / "init.mp4").is_file():
                        return seg_path

                try:
                    if safe_cont == "fmp4":
                        enc_info = self.probe_encoders(ffmpeg)
                        norm = _normalize_video_codec(codec)
                        use_hw = bool(enc_info.get(f"{norm}_nvenc", False))
                        batch_count = _FMP4_GPU_BATCH_SEGS if use_hw else 1
                        self._build_fmp4_window(
                            ffmpeg=ffmpeg,
                            video_path=video_path,
                            seg_dir=seg_dir,
                            start_index=segment_index,
                            batch_count=batch_count,
                            duration=duration,
                            target_w=target_w,
                            target_h=target_h,
                            bitrate_kbps=bitrate_kbps,
                            codec=norm,
                            seg_duration=seg_duration,
                            profile=profile,
                        )
                    else:
                        start_sec = segment_index * seg_duration
                        actual_dur = min(seg_duration, max(0.25, duration - start_sec))
                        tmp_out = seg_dir / f".seg_{segment_index:05d}.{os.getpid()}.ts"

                        def _build_ts_cmd(use_nvenc: bool) -> list[str]:
                            v_args = self._video_encoder_args(
                                codec="h264",
                                container="ts",
                                use_hw=use_nvenc,
                                target_w=target_w,
                                target_h=target_h,
                                bitrate_kbps=bitrate_kbps,
                            )
                            # NOTE: Do NOT combine -avoid_negative_ts make_zero with -output_ts_offset,
                            # or FFmpeg resets every segment's PTS back to 0.000s!
                            return [
                                ffmpeg,
                                "-hide_banner",
                                "-loglevel", "error",
                                "-y",
                                "-ss", f"{start_sec:.3f}",
                                "-i", str(video_path),
                                "-t", f"{actual_dur:.3f}",
                                "-map", "0:v:0",
                                "-map", "0:a:0?",
                                "-vf", f"scale={target_w}:{target_h}:flags=fast_bilinear,setsar=1",
                                *v_args,
                                "-c:a", "aac",
                                "-ac", "2",
                                "-b:a", "128k",
                                "-ar", "48000",
                                "-muxdelay", "0",
                                "-output_ts_offset", f"{start_sec:.3f}",
                                "-f", "mpegts",
                                str(tmp_out),
                            ]

                        seg_dir.mkdir(parents=True, exist_ok=True)
                        use_nvenc = self._has_nvenc(ffmpeg)
                        proc = self._run_ffmpeg_tracked(profile, _build_ts_cmd(use_nvenc), timeout=60.0)
                        if (proc.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0) and use_nvenc:
                            tmp_out.unlink(missing_ok=True)
                            if self._current_gen(profile) != start_gen:
                                raise PermissionError("HLS stream cache was cleared during encoding")
                            seg_dir.mkdir(parents=True, exist_ok=True)
                            proc = self._run_ffmpeg_tracked(profile, _build_ts_cmd(False), timeout=60.0)
                        if proc.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
                            tmp_out.unlink(missing_ok=True)
                            err = (proc.stderr or b"").decode("utf-8", errors="replace")
                            raise RuntimeError(f"FFmpeg HLS transcode failed for segment {segment_index}: {err[:300]}")
                        os.replace(tmp_out, seg_path)
                finally:
                    if self._current_gen(profile) != start_gen:
                        shutil.rmtree(seg_dir, ignore_errors=True)

            if self._current_gen(profile) != start_gen:
                shutil.rmtree(seg_dir, ignore_errors=True)
                raise PermissionError("HLS stream cache was cleared during encoding")

        self._prune_cache_if_needed(protected_dir=seg_dir)
        if not seg_path.is_file():
            raise RuntimeError(f"Segment {segment_index} missing after FFmpeg run")
        return seg_path

    def prewarm_segment_async(
        self,
        *,
        video_id: int,
        video_path: Path,
        video_sig: str,
        duration: float,
        src_w: int,
        src_h: int,
        quality: str,
        segment_index: int = 0,
        codec: str = "h264",
        container: str = "ts",
        profile: str = "default",
        src_bitrate_bps: Optional[int] = None,
    ) -> None:
        """Warm a segment (deduplicated) in a daemon thread so AVPlayer playback & lookahead stay smooth."""
        max_idx = max(0, int(math.ceil(max(1.0, duration) / HLS_SEGMENT_DURATION)) - 1)
        if segment_index < 0 or segment_index > max_idx:
            return
        safe_cont = "fmp4" if container == "fmp4" else "ts"
        ext = "m4s" if safe_cont == "fmp4" else "ts"
        seg_dir = self._seg_dir(
            profile=profile,
            video_id=video_id,
            video_sig=video_sig,
            codec=codec,
            container=safe_cont,
            quality=quality,
        )
        seg_path = seg_dir / f"seg_{segment_index:05d}.{ext}"
        if seg_path.is_file() and seg_path.stat().st_size > 188:
            if safe_cont != "fmp4" or (seg_dir / "init.mp4").is_file():
                return

        dedup_key = str(seg_path)
        with self._meta_lock:
            if dedup_key in self._in_flight_prewarms:
                return
            self._in_flight_prewarms.add(dedup_key)

        def _run() -> None:
            try:
                self.get_or_build_segment(
                    video_id=video_id,
                    video_path=video_path,
                    video_sig=video_sig,
                    duration=duration,
                    src_w=src_w,
                    src_h=src_h,
                    quality=quality,
                    segment_index=segment_index,
                    codec=codec,
                    container=safe_cont,
                    profile=profile,
                    src_bitrate_bps=src_bitrate_bps,
                )
            except Exception:
                pass
            finally:
                with self._meta_lock:
                    self._in_flight_prewarms.discard(dedup_key)

        threading.Thread(target=_run, name=f"hls-warm-{video_id}-{segment_index}", daemon=True).start()

    def clear_profile(self, profile: str) -> None:
        """Immediately terminate active FFmpeg encodes and purge cached plaintext segments for a profile."""
        safe_profile = "superuser" if profile == "superuser" else "default"
        with self._meta_lock:
            self._profile_gen[safe_profile] = int(self._profile_gen.get(safe_profile, 0)) + 1
            procs = list(self._active_procs.get(safe_profile, set()))
        for proc in procs:
            try:
                proc.terminate()
            except Exception:
                pass
        for proc in procs:
            try:
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        target = self.cache_root / safe_profile
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)

    def _prune_cache_if_needed(self, protected_dir: Optional[Path] = None, force: bool = False) -> None:
        now = time.monotonic()
        with self._meta_lock:
            if not force and (now - self._last_prune_at) < 20.0:
                return
            self._last_prune_at = now
        try:
            prot_resolved = protected_dir.resolve() if protected_dir is not None else None
            files = []
            total = 0
            for pattern in ("*.ts", "*.m4s", "*.mp4"):
                for p in self.cache_root.rglob(pattern):
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    total += st.st_size
                    # Never prune init.mp4 or files inside the currently active segment directory directly
                    if prot_resolved is not None:
                        try:
                            if p.resolve().parent == prot_resolved:
                                continue
                        except OSError:
                            pass
                    if p.name == "init.mp4":
                        try:
                            if any(p.parent.glob("*.m4s")):
                                continue
                        except OSError:
                            pass
                    files.append((st.st_mtime, st.st_size, p))
            if total <= self.max_cache_bytes:
                return
            files.sort(key=lambda x: x[0])
            for _, sz, p in files:
                p.unlink(missing_ok=True)
                total -= sz
                # Remove orphaned init.mp4 once its directory has zero .m4s segments left
                if p.suffix == ".m4s":
                    init_p = p.parent / "init.mp4"
                    if init_p.is_file() and not any(p.parent.glob("*.m4s")):
                        try:
                            total -= init_p.stat().st_size
                        except OSError:
                            pass
                        init_p.unlink(missing_ok=True)
                if total <= self.max_cache_bytes * 0.7:
                    break
        except Exception:
            pass

    def cleanup_all(self) -> None:
        self.clear_profile("default")
        self.clear_profile("superuser")
        shutil.rmtree(self.cache_root, ignore_errors=True)


def build_external_player_handoff(stream_url: str, title: str) -> dict[str, str]:
    """Generate compatible external-player URL schemes (VLC, Infuse, generic HLS) without credentials."""
    enc_url = urllib.parse.quote(stream_url, safe="")
    enc_title = urllib.parse.quote(title, safe="")
    return {
        "hls_url": stream_url,
        "vlc_url": f"vlc-x-callback://x-callback-url/stream?url={enc_url}",
        "infuse_url": f"infuse://x-callback-url/play?url={enc_url}",
        "external_url": stream_url,
        "title": title,
        "title_encoded": enc_title,
    }
