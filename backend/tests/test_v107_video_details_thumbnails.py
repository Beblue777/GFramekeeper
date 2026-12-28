"""Video Details face-thumbnail uniqueness, initial pick quality, and sheet-only media."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime
from framekeep.media import find_ffmpeg_binary
from framekeep.thumbnails import (
    INITIAL_KEEP_COUNT,
    _crop_face_oriented_thumb,
    build_initial_sample_positions,
    dedupe_thumbnail_candidates,
    generate_thumbnails_for_video,
    is_near_duplicate_thumb,
    parse_face_scan_timestamp,
    refresh_thumbnails_from_face_scan,
    score_thumbnail_frame,
    thumbnail_dhash,
)


def _make_mp4(path: Path, dur: float, w: int = 320, h: int = 180) -> None:
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=4:duration={dur}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )


def test_initial_sample_is_denser_than_legacy_six_points() -> None:
    positions = build_initial_sample_positions(180.0)
    assert len(positions) >= 10
    assert positions[0] < positions[-1]
    assert min(positions) >= 1.0


def test_no_face_frames_score_below_usable_portraits() -> None:
    blank = np.full((180, 320, 3), 120, dtype=np.uint8)
    metrics = score_thumbnail_frame(blank, face_engine=None)
    assert metrics["has_face"] is False
    assert metrics["score"] < 0.20


def test_face_crop_is_16x9_and_zooms_toward_a_small_face() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)
    frame[40:120, 280:360] = (40, 180, 220)
    jpg = _crop_face_oriented_thumb(frame, [280.0, 40.0, 80.0, 80.0])
    decoded = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[1] == 480
    assert decoded.shape[0] == 270
    # The cropped thumbnail should keep the bright face patch, not a distant full-frame gray field.
    assert float(decoded.mean()) > float(frame.mean()) + 5.0


def test_dedupe_drops_identical_hashes_and_keeps_selected() -> None:
    frame = np.full((90, 160, 3), 80, dtype=np.uint8)
    frame_hash = thumbnail_dhash(frame)
    kept = dedupe_thumbnail_candidates(
        [
            {"id": 1, "timestamp_sec": 10.0, "score": 0.4, "face_score": 0.5, "is_selected": 0},
            {"id": 2, "timestamp_sec": 18.0, "score": 0.9, "face_score": 0.8, "is_selected": 1},
            {"id": 3, "timestamp_sec": 40.0, "score": 0.7, "face_score": 0.6, "is_selected": 0},
        ],
        hashes={1: frame_hash, 2: frame_hash, 3: frame_hash ^ 0xFFFF},
    )
    ids = [int(c["id"]) for c in kept]
    assert 2 in ids
    assert 1 not in ids
    assert 3 in ids


def test_near_duplicate_detects_close_timestamps() -> None:
    assert is_near_duplicate_thumb(timestamp_sec=12.2, frame_hash=1, existing=[(12.0, 0xFFFFFFFFFFFFFFFF)])
    assert not is_near_duplicate_thumb(timestamp_sec=40.0, frame_hash=1, existing=[(12.0, 0xFFFFFFFFFFFFFFFF)])
    assert is_near_duplicate_thumb(timestamp_sec=40.0, frame_hash=1, existing=[(12.0, 1)])


def test_generate_and_detail_hide_duplicate_face_thumbnails(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    video_path = lib / "clip.mp4"
    _make_mp4(video_path, 125.0)
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        client = TestClient(rt.app)
        client.post("/api/sources", json={"path": str(lib)})
        scan = client.post("/api/scan/incremental", json={"blocking": True}).json()["job"]["summary"]
        assert scan["added"] == 1
        vid = client.get("/api/videos").json()["items"][0]["id"]
        detail = client.get(f"/api/videos/{vid}").json()["video"]
        cands = detail["thumbnail_candidates"]
        assert 1 <= len(cands) <= INITIAL_KEEP_COUNT
        timestamps = [round(float(c["timestamp_sec"]), 2) for c in cands]
        assert len(timestamps) == len(set(timestamps))

        db = rt.db_for("default")
        with db.tx() as conn:
            src = conn.execute(
                "SELECT timestamp_sec, asset_rel, score, face_score, sharpness, exposure FROM thumbnail_candidates WHERE video_id = ? LIMIT 1",
                (vid,),
            ).fetchone()
            conn.execute(
                """
                INSERT INTO thumbnail_candidates
                (video_id, timestamp_sec, asset_rel, score, face_score, sharpness, exposure, face_bbox_json, is_selected, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 0, ?)
                """,
                (
                    vid,
                    float(src["timestamp_sec"]) + 0.1,
                    src["asset_rel"],
                    float(src["score"]) - 0.01,
                    src["face_score"],
                    src["sharpness"],
                    src["exposure"],
                    time.time(),
                ),
            )
        hidden = client.get(f"/api/videos/{vid}").json()["video"]["thumbnail_candidates"]
        hidden_ts = [round(float(c["timestamp_sec"]), 1) for c in hidden]
        assert len(hidden_ts) == len(set(hidden_ts))
        assert len(hidden) <= len(cands)

        with db.read() as conn:
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())
        before = client.get(f"/api/videos/{vid}").json()["video"]["thumbnail_candidates"]
        fb = generate_thumbnails_for_video(
            db=db,
            conn=None,
            config_store=rt.config_store,
            face_engine=rt.face_engine,
            profile="default",
            preview_key=None,
            video_row=vrow,
            find_more=True,
        )
        after = client.get(f"/api/videos/{vid}").json()["video"]["thumbnail_candidates"]
        after_ts = [round(float(c["timestamp_sec"]), 2) for c in after]
        assert len(after_ts) == len(set(after_ts))
        assert fb["added_candidates"] >= 0
        assert len(after) >= len(before) or fb["exhausted"]
    finally:
        rt.shutdown()


def test_parse_face_scan_timestamp() -> None:
    assert parse_face_scan_timestamp("12.3s") == 12.3
    assert parse_face_scan_timestamp("8") == 8.0
    assert parse_face_scan_timestamp("sheet") is None
    assert parse_face_scan_timestamp("-1s") is None


def test_face_scan_timestamps_refresh_video_details_thumbnails(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    video_path = lib / "clip.mp4"
    _make_mp4(video_path, 125.0)
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        client = TestClient(rt.app)
        client.post("/api/sources", json={"path": str(lib)})
        scan = client.post("/api/scan/incremental", json={"blocking": True}).json()["job"]["summary"]
        assert scan["added"] == 1
        vid = client.get("/api/videos").json()["items"][0]["id"]
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            conn.execute(
                """
                INSERT INTO face_observations
                (video_id, actress_id, source_kind, source_ref, sheet_sig, frame_key, crop_asset_rel,
                 bbox_json, det_score, sharpness, pose_yaw, pose_pitch, embedding, within_video_margin,
                 eligible_cross_video, created_at)
                VALUES (?, NULL, 'frame', '13.7s', NULL, 'v:fx', NULL, ?, 0.91, 40.0, 0, 0, ?, 1.0, 1, ?)
                """,
                (vid, "[40, 20, 80, 80]", b"\x00" * 16, now),
            )
            conn.execute("DELETE FROM thumbnail_candidates WHERE video_id = ?", (vid,))
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())
        result = refresh_thumbnails_from_face_scan(
            db=db,
            config_store=rt.config_store,
            face_engine=rt.face_engine,
            profile="default",
            preview_key=None,
            video_row=vrow,
        )
        assert result["skipped"] is False
        with db.read() as conn:
            after_ts = {
                round(float(r["timestamp_sec"]), 1)
                for r in conn.execute(
                    "SELECT timestamp_sec FROM thumbnail_candidates WHERE video_id = ?",
                    (vid,),
                ).fetchall()
            }
        assert result["added_candidates"] >= 1
        assert 13.7 in after_ts
        detail = client.get(f"/api/videos/{vid}").json()["video"]
        assert detail["thumbnail_candidates"]

        with db.tx() as conn:
            conn.execute("UPDATE videos SET thumbnail_locked = 1 WHERE id = ?", (vid,))
            locked_rel = conn.execute("SELECT thumbnail_rel FROM videos WHERE id = ?", (vid,)).fetchone()["thumbnail_rel"]
            conn.execute(
                """
                INSERT INTO face_observations
                (video_id, actress_id, source_kind, source_ref, sheet_sig, frame_key, crop_asset_rel,
                 bbox_json, det_score, sharpness, pose_yaw, pose_pitch, embedding, within_video_margin,
                 eligible_cross_video, created_at)
                VALUES (?, NULL, 'frame', '28.0s', NULL, 'v:fx2', NULL, ?, 0.95, 50.0, 0, 0, ?, 1.0, 1, ?)
                """,
                (vid, "[50, 20, 80, 80]", b"\x00" * 16, now),
            )
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())
        locked = refresh_thumbnails_from_face_scan(
            db=db,
            config_store=rt.config_store,
            face_engine=rt.face_engine,
            profile="default",
            preview_key=None,
            video_row=vrow,
        )
        assert locked["preserved_manual_thumbnail"] is True
        detail = client.get(f"/api/videos/{vid}").json()["video"]
        assert detail["thumbnail_locked"] is True
        assert detail["thumbnail_rel"] == locked_rel
    finally:
        rt.shutdown()
