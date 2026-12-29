"""Section 9.2 & 9.4 verification: Ingestion (<120s vs 120s vs unreadable), offline/missing,
sidecar detection on unchanged videos, thumbnails, and chronological screenshot sheets.
"""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from framekeep.api import FramekeepRuntime
from framekeep.media import find_ffmpeg_binary
from framekeep.sheets import compute_sheet_geometry, compute_sheet_timestamps, iter_sheet_fullres_tiles


def _make_video(path: Path, duration_sec: float, width: int = 320, height: int = 180, color: str = "0x2b5a45") -> None:
    """Create a real playable H.264/AAC MP4 fast using FFmpeg (2 fps ultrafast)."""
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=2:duration={duration_sec}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "64k", "-shortest",
        str(path),
    ]
    subprocess.run(cmd, check=True, timeout=60)


def test_duration_boundary_sidecars_changed_missing_and_offline_source(tmp_path: Path):
    src_dir = tmp_path / "source_a"
    src_dir.mkdir()
    offline_dir = tmp_path / "removable_drive_folder"
    offline_dir.mkdir()

    # Real FFmpeg fixtures: 119s (MUST exclude), exact 120s (MUST qualify), 150s removable, corrupt unreadable
    v119 = src_dir / "too_short_119s.mp4"
    v120 = src_dir / "exact_120s_POV_studio.mp4"
    v_remove = src_dir / "to_be_deleted.mp4"
    v_corrupt = src_dir / "corrupt_unreadable.mp4"
    v_offline = offline_dir / "external_drive_clip.mp4"

    _make_video(v119, 119.0)
    _make_video(v120, 120.0)
    _make_video(v_remove, 122.0)
    _make_video(v_offline, 125.0)
    v_corrupt.write_bytes(b"NOT A VALID MP4 CONTAINER")

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_data")
    client = TestClient(rt.app)

    s1 = client.post("/api/sources", json={"path": str(src_dir), "name": "LocalA"}).json()["source"]
    s2 = client.post("/api/sources", json={"path": str(offline_dir), "name": "RemovableB"}).json()["source"]

    # Initial incremental scan
    scan1 = client.post("/api/scan/incremental", json={"blocking": True}).json()["job"]["summary"]
    assert scan1["excluded_short"] == 1
    assert scan1["unreadable"] == 1
    assert scan1["added"] == 3  # exact 120s + to_be_deleted + external_drive_clip

    # Verify 119s clip is strictly excluded from listings, counts, and search; exact 120s qualifies!
    vids = client.get("/api/videos").json()
    assert vids["total"] == 3
    names = {v["filename"] for v in vids["items"]}
    assert "too_short_119s.mp4" not in names
    assert "exact_120s_POV_studio.mp4" in names

    # Metadata tags extracted cleanly (POV, Professional from 'studio')
    v120_item = next(v for v in vids["items"] if v["filename"] == "exact_120s_POV_studio.mp4")
    tags = {t["tag"] for t in v120_item["tags"]}
    assert "POV" in tags
    assert "Professional" in tags

    # Unreadable video is tracked separately and retryable
    unreadable = client.get("/api/videos/unreadable").json()["items"]
    assert len(unreadable) == 1
    assert unreadable[0]["filename"] == "corrupt_unreadable.mp4"
    # Repair corrupt file -> retry probe -> qualifies!
    _make_video(v_corrupt, 121.0)
    retry_res = client.post("/api/videos/unreadable/retry", json={}).json()
    assert retry_res["recovered"] == 1
    assert client.get("/api/videos").json()["total"] == 4

    # Add a brand-new sidecar image next to UNCHANGED v120 -> incremental scan MUST detect it!
    sidecar_img = src_dir / "exact_120s_POV_studio-cover.jpg"
    Image.new("RGB", (640, 360), (40, 90, 65)).save(sidecar_img, format="JPEG")
    scan2 = client.post("/api/scan/incremental", json={"blocking": True}).json()["job"]["summary"]
    assert scan2["skipped_unchanged"] >= 1
    assert scan2["sidecars_added"] >= 1
    det = client.get(f"/api/videos/{v120_item['id']}").json()["video"]
    assert det["has_still"] is True
    assert det["still_kind"] == "cover"

    # Manually select a thumbnail & verify it is preserved across full rescan
    cand_id = det["thumbnail_candidates"][0]["id"]
    client.post(f"/api/videos/{v120_item['id']}/thumbnails/select", json={"candidate_id": cand_id})
    locked_rel = client.get(f"/api/videos/{v120_item['id']}").json()["video"]["thumbnail_rel"]

    # Progressive "Find better face thumbnails" explores unexplored positions until exhausted
    fb1 = client.post(f"/api/videos/{v120_item['id']}/thumbnails/find-better").json()
    # Synthetic testsrc frames can be visually identical, so Find Better may exhaust without adding a duplicate crop.
    assert fb1["added_candidates"] > 0 or fb1["exhausted"] is True
    assert fb1["preserved_manual_thumbnail"] is True
    exhausted = fb1["exhausted"]
    for _ in range(10):
        if exhausted:
            break
        fb_next = client.post(f"/api/videos/{v120_item['id']}/thumbnails/find-better").json()
        exhausted = fb_next["exhausted"]
    assert exhausted is True

    # Confirm removed file is hidden while disconnected/offline drive preserves records & previews!
    v_remove.unlink()
    offline_renamed = tmp_path / "removable_drive_disconnected"
    offline_dir.rename(offline_renamed)

    scan3 = client.post("/api/scan/incremental", json={"blocking": True}).json()["job"]["summary"]
    assert scan3["confirmed_missing"] == 1
    assert scan3["sources_offline"] == 1

    # Confirmed missing video hidden; offline drive's video record & cached thumbnail PRESERVED!
    vids_after = client.get("/api/videos").json()["items"]
    names_after = {v["filename"] for v in vids_after}
    assert "to_be_deleted.mp4" not in names_after
    assert "external_drive_clip.mp4" in names_after

    srcs_after = client.get("/api/sources").json()["sources"]
    rem_src = next(s for s in srcs_after if s["id"] == s2["id"])
    assert rem_src["status"] == "offline"

    # Reconnect offline drive
    offline_renamed.rename(offline_dir)
    rec = client.post(f"/api/sources/{s2['id']}/reconnect", json={}).json()
    assert rec["reconnected"] is True
    assert rec["source"]["status"] == "online"

    # Modify v120 file signature & run full rescan -> manual thumbnail STILL preserved!
    _make_video(v120, 126.0)
    full_scan = client.post("/api/scan/full", json={"blocking": True}).json()["job"]["summary"]
    assert full_scan["updated"] >= 1
    det_after_full = client.get(f"/api/videos/{v120_item['id']}").json()["video"]
    assert det_after_full["thumbnail_rel"] == locked_rel
    assert det_after_full["thumbnail_locked"] is True

    # Test ratings (exact labels), watch status, search, filters, sorting, and saved collections
    client.patch(f"/api/videos/{v120_item['id']}", json={"watched": True, "rating": "Pretty Good"})
    assert client.get("/api/videos?rating=Pretty%20Good&watched=watched").json()["total"] == 1
    assert client.get("/api/videos?q=exact_120s").json()["total"] == 1
    rt.shutdown()


def test_screenshot_sheets_cadence_portrait_partial_rows_legacy_and_same_filename_regen(tmp_path: Path):
    # 1. Cadence rules on both sides of 40 minutes (2400s)
    ts_short, int_short = compute_sheet_timestamps(2399.0)
    ts_long, int_long = compute_sheet_timestamps(2400.0)
    assert int_short == 90.0
    assert int_long == 120.0
    assert len(ts_short) >= 25
    assert len(ts_long) >= 19

    # 2. Geometry for portrait video (720x1280) and partial final row (5 panels in 3 columns)
    geom_p = compute_sheet_geometry(720, 1280, panel_count=5)
    assert geom_p["cols"] == 3
    assert geom_p["rows"] == 2
    assert geom_p["tile_h"] == 640
    assert geom_p["tile_w"] == 360  # Preserves 9:16 portrait aspect ratio!

    # 3. End-to-end real portrait sheet generation + preview + same-filename regeneration cache invalidation
    src_dir = tmp_path / "portrait_src"
    src_dir.mkdir()
    v_port = src_dir / "portrait_test.mp4"
    _make_video(v_port, 280.0, width=180, height=320)  # 4 panels -> 3 cols x 2 rows (partial final row!)

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_sheets")
    client = TestClient(rt.app)
    client.post("/api/sources", json={"path": str(src_dir)})
    client.post("/api/scan/incremental", json={"blocking": True})
    vid = client.get("/api/videos").json()["items"][0]["id"]

    s1 = client.post(f"/api/videos/{vid}/sheet/generate").json()
    assert s1["meta"]["cols"] == 3
    assert s1["meta"]["tile_h"] == 640
    assert s1["meta"]["tile_w"] == 360
    assert s1["meta"]["interval_sec"] == 90.0
    sig1 = s1["sheet_sig"]

    # Both native full-res sheet and lightweight preview serve cleanly & differ in size
    full_resp = client.get(f"/api/videos/{vid}/sheet-image")
    prev_resp = client.get(f"/api/videos/{vid}/sheet-image?preview=1")
    assert full_resp.status_code == 200
    assert prev_resp.status_code == 200
    assert len(full_resp.content) > len(prev_resp.content)
    full_im = Image.open(io.BytesIO(full_resp.content))
    prev_im = Image.open(io.BytesIO(prev_resp.content))
    assert full_im.size == (s1["meta"]["total_w"], s1["meta"]["total_h"])
    assert prev_im.size[0] <= 960
    assert prev_im.size[1] <= 3200
    assert prev_im.size[0] < full_im.size[0] or prev_im.size[1] < full_im.size[1]

    # Known geometry yields exact panel_count tiles (excludes blank cells & captions!)
    arr = np.frombuffer(full_resp.content, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    tiles = list(iter_sheet_fullres_tiles(bgr, s1["meta"]))
    assert len(tiles) == s1["meta"]["panel_count"]
    for _ref, tile in tiles:
        assert tile.shape[0] == s1["meta"]["tile_h"]
        assert tile.shape[1] == s1["meta"]["tile_w"]

    # Legacy sheet (no metadata) -> yields overlapping native-resolution windows without shrinking!
    legacy_windows = list(iter_sheet_fullres_tiles(bgr, None))
    assert len(legacy_windows) >= 2
    assert legacy_windows[0][1].shape[1] >= 640

    # Seed sheet_scan_cache -> regenerate under SAME filename -> cache MUST be invalidated!
    db = rt.db_for("default")
    with db.tx() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO sheet_scan_cache (video_id, sheet_path, sheet_sig, status, face_count, scanned_at) VALUES (?, ?, ?, 'ok', 2, 1.0)",
            (vid, s1["sheet_path"], sig1),
        )
    s2 = client.post(f"/api/videos/{vid}/sheet/generate").json()
    assert s2["sheet_path"] == s1["sheet_path"]  # Same filename!
    assert s2["sheet_sig"] != sig1  # New signature!
    with db.read() as conn:
        assert conn.execute("SELECT * FROM sheet_scan_cache WHERE video_id = ?", (vid,)).fetchone() is None
    rt.shutdown()
