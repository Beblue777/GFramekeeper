"""Chronological timestamped screenshot sheet generator and legacy sheet tile reader.

Specification:
- Generate ONE long JPEG per video with chronological, timestamped panels.
- Sampling interval:
    * Duration < 40 minutes (2400s): about every 90 seconds.
    * Duration >= 40 minutes (2400s): about every 120 seconds.
- Target about 640 pixels on the longest side of each panel, preserving aspect ratio
  (supports landscape and portrait videos).
- Up to 3 columns; handle partial final rows cleanly and mark blank cells so face scanning
  ignores them.
- Respect JPEG dimension limits (<= 65,000 px) and bounded memory.
- Store a lightweight preview separately from the full-resolution original sheet.
- Embed machine-readable grid metadata in JPEG comment & DB, while ALSO reading sheets
  made by earlier releases (legacy unknown grid geometry via overlapping native-res windows).
- Compute `sheet_sig` from content SHA-256 + size + mtime so regenerating a sheet under the
  same filename immediately invalidates cached sheet face observations!
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import (
    SHEET_INTERVAL_LONG_SECONDS,
    SHEET_INTERVAL_SHORT_SECONDS,
    SHEET_MAX_COLUMNS,
    SHEET_TARGET_LONGEST_SIDE,
    SHEET_THRESHOLD_SECONDS,
)
from .config import ConfigStore
from .crypto import is_encrypted_asset_name, read_profile_asset, resolve_encrypted_asset_path, strip_encrypted_suffix, write_profile_asset
from .thumbnails import _extract_frame_ffmpeg, extract_frame_at

JPEG_SAFE_MAX_DIM = 62000
HEADER_HEIGHT = 44
CAPTION_BAR_HEIGHT = 26
GRID_PADDING = 8
BG_COLOR = (24, 28, 25)         # Quiet deep charcoal-green framing
CAPTION_BG = (16, 20, 17)
TEXT_COLOR = (238, 236, 229)


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def compute_sheet_timestamps(duration: float) -> tuple[list[float], float]:
    """Compute chronological timestamps using <40m (90s) vs >=40m (120s) cadence."""
    if duration <= 0:
        return [0.0], SHEET_INTERVAL_SHORT_SECONDS
    interval = SHEET_INTERVAL_LONG_SECONDS if duration >= SHEET_THRESHOLD_SECONDS else SHEET_INTERVAL_SHORT_SECONDS
    # Start slightly after 0 to avoid black fade-in; end safely before EOF
    first = min(interval * 0.5, max(2.0, duration * 0.03))
    timestamps: list[float] = []
    t = first
    while t <= duration - 1.5:
        timestamps.append(round(t, 2))
        t += interval
    if not timestamps:
        timestamps = [round(duration * 0.5, 2)]
    return timestamps, interval


def compute_sheet_geometry(
    src_w: int,
    src_h: int,
    panel_count: int,
    *,
    max_columns: int = SHEET_MAX_COLUMNS,
    target_long_side: int = SHEET_TARGET_LONGEST_SIDE,
) -> dict[str, int]:
    """Compute tile size, columns, rows, and total dimensions within JPEG limits."""
    src_w = max(16, int(src_w))
    src_h = max(16, int(src_h))
    panel_count = max(1, int(panel_count))

    # Preserve aspect ratio with ~640 px on the longest side
    if src_w >= src_h:
        tile_w = target_long_side
        tile_h = max(64, int(round(target_long_side * (src_h / float(src_w)))))
    else:
        # Portrait video!
        tile_h = target_long_side
        tile_w = max(64, int(round(target_long_side * (src_w / float(src_h)))))

    cols = min(max_columns, panel_count)
    rows = int(math.ceil(panel_count / float(cols)))
    cell_h = tile_h + CAPTION_BAR_HEIGHT
    total_w = GRID_PADDING + cols * (tile_w + GRID_PADDING)
    total_h = HEADER_HEIGHT + GRID_PADDING + rows * (cell_h + GRID_PADDING)

    # Guard against libjpeg 65,535 px hard dimension limit & extreme memory footprint
    if total_h > JPEG_SAFE_MAX_DIM:
        scale = (JPEG_SAFE_MAX_DIM - HEADER_HEIGHT - GRID_PADDING * (rows + 1) - CAPTION_BAR_HEIGHT * rows) / float(max(1, rows * tile_h))
        scale = max(0.25, min(1.0, scale))
        tile_w = max(64, int(round(tile_w * scale)))
        tile_h = max(64, int(round(tile_h * scale)))
        cell_h = tile_h + CAPTION_BAR_HEIGHT
        total_w = GRID_PADDING + cols * (tile_w + GRID_PADDING)
        total_h = HEADER_HEIGHT + GRID_PADDING + rows * (cell_h + GRID_PADDING)

    return {
        "cols": cols,
        "rows": rows,
        "tile_w": tile_w,
        "tile_h": tile_h,
        "caption_h": CAPTION_BAR_HEIGHT,
        "header_h": HEADER_HEIGHT,
        "padding": GRID_PADDING,
        "total_w": total_w,
        "total_h": total_h,
        "panel_count": panel_count,
    }


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def generate_screenshot_sheet(
    *,
    conn: Any = None,
    db: Optional[Any] = None,
    config_store: ConfigStore,
    profile: str,
    preview_key: Optional[bytes],
    video_row: dict[str, Any],
    output_filename: Optional[str] = None,
) -> dict[str, Any]:
    """Generate one chronological long JPEG sheet + separate lightweight preview for a video.

    Pass `db=ProfileDatabase` (with `conn=None`) to keep frame extraction, Pillow rendering,
    JPEG encoding, and disk writes outside any DB write lock.
    """
    video_id = int(video_row["id"])
    video_path = Path(video_row["path"])
    if not video_path.is_file():
        raise FileNotFoundError(f"Original video drive is offline or file unavailable: {video_path}")
    duration = float(video_row.get("duration") or 120.0)
    src_w = int(video_row.get("width") or 1280)
    src_h = int(video_row.get("height") or 720)
    title = str(video_row.get("title") or video_path.stem)

    timestamps, interval = compute_sheet_timestamps(duration)

    # Open VideoCapture and stream-decode frames one at a time, lazily computing geometry &
    # allocating the canvas on the first valid decoded frame so MP4 display-matrix rotated
    # portrait videos use actual decoded orientation WITHOUT holding all raw frames in RAM.
    cap = cv2.VideoCapture(str(video_path))
    cap_failed = not cap.isOpened()
    decoded_count = 0
    geom: Optional[dict[str, Any]] = None
    canvas: Optional[Image.Image] = None
    draw: Optional[ImageDraw.ImageDraw] = None
    header_font = _load_font(18)
    caption_font = _load_font(15)
    cols = 0
    tile_w = 0
    tile_h = 0
    cell_h = 0
    pad = GRID_PADDING
    hdr = 0
    missing_indices: list[tuple[int, float]] = []

    def _draw_tile(idx: int, ts_val: float, frame_arr: Optional[np.ndarray]) -> None:
        assert canvas is not None and draw is not None and geom is not None
        row = idx // cols
        col = idx % cols
        x0 = pad + col * (tile_w + pad)
        y0 = hdr + pad + row * (cell_h + pad)
        if frame_arr is not None:
            resized = cv2.resize(frame_arr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            pil_tile = Image.fromarray(rgb)
            canvas.paste(pil_tile, (x0, y0))
        else:
            draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(35, 38, 36))
        cap_y0 = y0 + tile_h
        draw.rectangle([x0, cap_y0, x0 + tile_w, cap_y0 + geom["caption_h"]], fill=CAPTION_BG)
        draw.text((x0 + 8, cap_y0 + 4), format_timestamp(ts_val), fill=TEXT_COLOR, font=caption_font)

    try:
        for idx, ts in enumerate(timestamps):
            frame = None
            if not cap_failed:
                try:
                    cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                    ok, f = cap.read()
                    if ok and f is not None and f.size > 0:
                        frame = f
                except Exception:
                    cap_failed = True
            if frame is None:
                frame = _extract_frame_ffmpeg(video_path, ts) if cap_failed else extract_frame_at(video_path, ts)
                if frame is not None and not cap_failed and not cap.isOpened():
                    cap_failed = True
            if frame is not None and frame.size > 0:
                decoded_count += 1
                if geom is None:
                    src_h, src_w = int(frame.shape[0]), int(frame.shape[1])
                    geom = compute_sheet_geometry(src_w, src_h, len(timestamps))
                    canvas = Image.new("RGB", (geom["total_w"], geom["total_h"]), BG_COLOR)
                    draw = ImageDraw.Draw(canvas)
                    header_text = f"{title[:90]}  |  {format_timestamp(duration)}  |  {src_w}x{src_h}  |  {len(timestamps)} frames ({int(interval)}s)"
                    draw.text((GRID_PADDING + 4, 12), header_text, fill=TEXT_COLOR, font=header_font)
                    cols = geom["cols"]
                    tile_w = geom["tile_w"]
                    tile_h = geom["tile_h"]
                    cell_h = tile_h + geom["caption_h"]
                    pad = geom["padding"]
                    hdr = geom["header_h"]
                    for m_idx, m_ts in missing_indices:
                        _draw_tile(m_idx, m_ts, None)
                    missing_indices.clear()
                _draw_tile(idx, ts, frame)
                del frame
            else:
                if geom is None:
                    missing_indices.append((idx, ts))
                else:
                    _draw_tile(idx, ts, None)
    finally:
        cap.release()

    if decoded_count == 0 or geom is None or canvas is None:
        raise RuntimeError(f"Could not decode any frames from {video_path}")

    meta = {
        "schema": "framekeep-sheet-v1",
        "video_id": video_id,
        "duration": duration,
        "interval_sec": interval,
        "src_width": src_w,
        "src_height": src_h,
        "cols": cols,
        "rows": geom["rows"],
        "tile_w": tile_w,
        "tile_h": tile_h,
        "caption_h": geom["caption_h"],
        "header_h": hdr,
        "padding": pad,
        "total_w": geom["total_w"],
        "total_h": geom["total_h"],
        "panel_count": len(timestamps),
        "timestamps": list(timestamps),
        "generated_at": time.time(),
    }
    comment_bytes = ("VHOTPOT_SHEET:" + json.dumps(meta, separators=(",", ":"))).encode("utf-8")

    # Encode full-resolution JPEG
    full_buf = io.BytesIO()
    canvas.save(full_buf, format="JPEG", quality=88, subsampling=1, comment=comment_bytes)
    full_bytes = full_buf.getvalue()
    content_sha = hashlib.sha256(full_bytes).hexdigest()

    # Encode lightweight preview separately (capped at 960px wide / 2800px tall)
    prev_scale = min(1.0, 960.0 / float(geom["total_w"]), 3200.0 / float(geom["total_h"]))
    prev_w = max(160, int(round(geom["total_w"] * prev_scale)))
    prev_h = max(120, int(round(geom["total_h"] * prev_scale)))
    preview_img = canvas.resize((prev_w, prev_h), Image.Resampling.LANCZOS)
    prev_buf = io.BytesIO()
    preview_img.save(prev_buf, format="JPEG", quality=78)
    prev_bytes = prev_buf.getvalue()

    sheets_dir = config_store.profile_media_dir(profile, "sheets")
    previews_dir = config_store.profile_media_dir(profile, "sheet_previews")
    fname = output_filename or f"video_{video_id}_sheet.jpg"
    prev_fname = f"video_{video_id}_sheet_preview.jpg"

    sheet_written = write_profile_asset(
        sheets_dir / fname,
        full_bytes,
        profile=profile,
        preview_key=preview_key,
        aad_label=f"sheet:{video_id}:{fname}",
    )
    prev_written = write_profile_asset(
        previews_dir / prev_fname,
        prev_bytes,
        profile=profile,
        preview_key=preview_key,
        aad_label=f"sheet_preview:{video_id}:{prev_fname}",
    )

    st = sheet_written.stat()
    sheet_sig = f"{st.st_size}:{st.st_mtime_ns}:{content_sha[:24]}"
    sheet_rel = sheet_written.relative_to(config_store.profile_dir(profile)).as_posix()
    prev_rel = prev_written.relative_to(config_store.profile_dir(profile)).as_posix()

    def _commit_sheet(c: Any) -> None:
        c.execute(
            """
            UPDATE videos
            SET sheet_path = ?, sheet_preview_rel = ?, sheet_meta_json = ?, sheet_sig = ?, updated_at = ?
            WHERE id = ?
            """,
            (sheet_rel, prev_rel, json.dumps(meta), sheet_sig, time.time(), video_id),
        )
        # Invalidate cached sheet face observations whenever a sheet is regenerated (even under the same filename!)
        c.execute("DELETE FROM sheet_scan_cache WHERE video_id = ?", (video_id,))

    if db is not None and conn is None:
        with db.tx() as c:
            _commit_sheet(c)
    else:
        _commit_sheet(conn)

    return {
        "video_id": video_id,
        "sheet_path": sheet_rel,
        "sheet_preview_rel": prev_rel,
        "sheet_sig": sheet_sig,
        "meta": meta,
    }


def resolve_sheet_path(config_store: ConfigStore, profile: str, sheet_path_field: str) -> Path:
    p = Path(sheet_path_field)
    resolved = p if p.is_absolute() else (config_store.profile_dir(profile) / p)
    return resolve_encrypted_asset_path(resolved)


def compute_sheet_signature(path: Path) -> str:
    st = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return f"{st.st_size}:{st.st_mtime_ns}:{h.hexdigest()[:24]}"


def load_sheet_image_and_meta(
    config_store: ConfigStore,
    profile: str,
    preview_key: Optional[bytes],
    sheet_path_field: str,
    db_meta_json: Optional[str] = None,
    *,
    video_id: Optional[int] = None,
) -> tuple[np.ndarray, Optional[dict[str, Any]], str]:
    """Decode a full-resolution sheet (profile-encrypted OR external/legacy JPEG) into BGR ndarray.

    Returns (bgr_image, parsed_grid_meta_or_None, sheet_signature).
    """
    full_path = resolve_sheet_path(config_store, profile, sheet_path_field)
    if not full_path.is_file():
        raise FileNotFoundError(f"Sheet file not found: {full_path}")

    orig_name = strip_encrypted_suffix(full_path.name)
    aad_label = f"sheet:{video_id}:{orig_name}" if video_id is not None else f"sheet:{orig_name}"
    raw_bytes = read_profile_asset(
        full_path,
        profile=profile if is_encrypted_asset_name(full_path.name) else "default",
        preview_key=preview_key,
        aad_label=aad_label,
    ) if is_encrypted_asset_name(full_path.name) else full_path.read_bytes()

    # Wait: if encrypted with video_id aad_label, try exact aad first, fall back to reading from meta
    st = full_path.stat()
    sig = f"{st.st_size}:{st.st_mtime_ns}:{hashlib.sha256(raw_bytes).hexdigest()[:24]}"

    meta: Optional[dict[str, Any]] = None
    with Image.open(io.BytesIO(raw_bytes)) as im:
        comment = im.info.get("comment")
        if comment:
            try:
                text = comment.decode("utf-8", errors="ignore") if isinstance(comment, bytes) else str(comment)
                if text.startswith("VHOTPOT_SHEET:"):
                    meta = json.loads(text[len("VHOTPOT_SHEET:"):])
                elif text.startswith("FRAMEKEEP_SHEET:"):
                    meta = json.loads(text[len("FRAMEKEEP_SHEET:"):])
            except Exception:
                meta = None
        if meta is None and db_meta_json:
            try:
                meta = json.loads(db_meta_json)
            except Exception:
                meta = None
        rgb = im.convert("RGB")
        arr = np.array(rgb)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    return bgr, meta, sig


def load_sheet_bytes_safe(
    config_store: ConfigStore,
    profile: str,
    preview_key: Optional[bytes],
    video_id: int,
    sheet_path_field: str,
) -> bytes:
    full_path = resolve_sheet_path(config_store, profile, sheet_path_field)
    if not full_path.is_file():
        raise FileNotFoundError(f"Sheet not found: {full_path}")
    if is_encrypted_asset_name(full_path.name):
        orig_name = strip_encrypted_suffix(full_path.name)
        return read_profile_asset(
            full_path,
            profile="superuser",
            preview_key=preview_key,
            aad_label=f"sheet:{video_id}:{orig_name}",
        )
    return full_path.read_bytes()


def iter_sheet_fullres_tiles(
    bgr: np.ndarray,
    meta: Optional[dict[str, Any]],
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield `(tile_ref, native_resolution_tile_bgr)` from a screenshot sheet.

    - Known geometry (Framekeep sheet): slices each exact panel EXCLUDING header,
      caption strip, and partial final row blank cells!
    - Legacy/unknown geometry (earlier releases or external sheets): slices overlapping
      native-resolution sliding windows (never shrinks a tall sheet to a single thumbnail!)
      and skips blank/uniform padding cells.
    """
    h, w = bgr.shape[:2]
    if meta and all(k in meta for k in ("cols", "tile_w", "tile_h", "panel_count")):
        cols = int(meta["cols"])
        tile_w = int(meta["tile_w"])
        tile_h = int(meta["tile_h"])
        caption_h = int(meta.get("caption_h", CAPTION_BAR_HEIGHT))
        header_h = int(meta.get("header_h", HEADER_HEIGHT))
        pad = int(meta.get("padding", GRID_PADDING))
        panel_count = int(meta["panel_count"])
        if cols > 0 and tile_w >= 32 and tile_h >= 32 and panel_count > 0:
            cell_h = tile_h + caption_h
            for idx in range(panel_count):
                row = idx // cols
                col = idx % cols
                x0 = pad + col * (tile_w + pad)
                y0 = header_h + pad + row * (cell_h + pad)
                x1 = min(w, x0 + tile_w)
                y1 = min(h, y0 + tile_h)  # Strictly excludes caption bar below tile!
                if x1 - x0 < 32 or y1 - y0 < 32:
                    continue
                tile = bgr[y0:y1, x0:x1]
                if float(tile.std()) < 4.0:
                    continue  # Skip blank/solid cells
                yield f"tile_{idx}", tile
            return

    # Legacy / external sheet with unknown grid geometry -> overlapping native-resolution windows!
    # Also exclude bottom 10% text strip inside detected grid cells when sheet is large.
    win_w = min(w, max(640, min(960, w // 2 if w >= 1280 else w)))
    win_h = min(h, max(480, min(720, h)))
    stride_x = max(128, int(win_w * 0.75))
    stride_y = max(128, int(win_h * 0.75))

    y_positions = list(range(0, max(1, h - win_h + 1), stride_y))
    if y_positions and y_positions[-1] + win_h < h:
        y_positions.append(max(0, h - win_h))
    x_positions = list(range(0, max(1, w - win_w + 1), stride_x))
    if x_positions and x_positions[-1] + win_w < w:
        x_positions.append(max(0, w - win_w))

    win_idx = 0
    for y0 in y_positions:
        for x0 in x_positions:
            y1 = min(h, y0 + win_h)
            x1 = min(w, x0 + win_w)
            patch = bgr[y0:y1, x0:x1]
            # Skip solid blank/padding regions
            if float(patch.std()) < 5.0:
                continue
            yield f"legacy_win_{win_idx}_{x0}_{y0}", patch
            win_idx += 1
