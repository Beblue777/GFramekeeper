"""Regression tests for GFramekeep 0.30.4 Video Details audit fixes."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from framekeep import APP_VERSION
from framekeep.api import FramekeepRuntime
from framekeep.media import find_ffmpeg_binary
from framekeep.thumbnails import DetectedFace, generate_ai_cover_for_video


def _make_sample_video(path: Path, duration_sec: int = 125) -> None:
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    assert ffmpeg, "ffmpeg binary must be available for test video generation"
    cmd = [
        ffmpeg,
        "-y",
        "-f", "lavfi",
        "-i", f"testsrc=size=320x240:rate=2:duration={duration_sec}",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "ultrafast",
        "-movflags", "+faststart",
        str(path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _setup_scanned_video(tmp_path: Path):
    src = tmp_path / "media"
    src.mkdir(parents=True, exist_ok=True)
    vid_path = src / "Demo_Movie_HD.mp4"
    _make_sample_video(vid_path, duration_sec=125)

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_data")
    client = TestClient(rt.app)
    assert client.post("/api/sources", json={"path": str(src), "name": "Demo"}).status_code == 200
    assert client.post("/api/scan/incremental", json={"blocking": True}).status_code == 200
    videos = client.get("/api/videos").json()["items"]
    assert len(videos) == 1
    return rt, client, videos[0]["id"], src, vid_path


def test_v0304_slash_tag_delete_reject_restore_and_legacy_routes(tmp_path: Path):
    assert APP_VERSION == "1.0.5"
    rt, client, vid, _src, _vp = _setup_scanned_video(tmp_path)
    try:
        # 1. Manual slash tag via query-param routes
        r_add = client.post(f"/api/videos/{vid}/tags", json={"tag": "fetish/BDSM"})
        assert r_add.status_code == 200, r_add.text
        assert any(t["tag"] == "fetish/BDSM" for t in r_add.json()["tags"])

        r_del_q = client.delete(f"/api/videos/{vid}/tags", params={"tag": "fetish/BDSM"})
        assert r_del_q.status_code == 200, r_del_q.text
        assert not any(t["tag"] == "fetish/BDSM" for t in r_del_q.json()["tags"])

        # 2. Visual (AI) slash tag rejected + restored via query-param routes
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            conn.execute(
                """
                INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at)
                VALUES (?, 'fetish/BDSM', 'visual', 'applied', 0.9, 'test-ai', ?, ?)
                """,
                (vid, now, now),
            )
        r_rej_q = client.delete(f"/api/videos/{vid}/tags", params={"tag": "fetish/BDSM"})
        assert r_rej_q.status_code == 200, r_rej_q.text
        det = client.get(f"/api/videos/{vid}").json()["video"]
        assert "fetish/BDSM" in det["rejected_tags"]

        r_res_q = client.post(f"/api/videos/{vid}/tags/restore", params={"tag": "fetish/BDSM"})
        assert r_res_q.status_code == 200, r_res_q.text
        assert "fetish/BDSM" not in r_res_q.json()["rejected_tags"]
        assert any(t["tag"] == "fetish/BDSM" for t in r_res_q.json()["tags"])

        # 3. Same slash tag rejected + restored via {tag:path} routes
        r_rej_p = client.delete(f"/api/videos/{vid}/tags/fetish/BDSM")
        assert r_rej_p.status_code == 200, r_rej_p.text
        r_res_p = client.post(f"/api/videos/{vid}/tags/fetish/BDSM/restore")
        assert r_res_p.status_code == 200, r_res_p.text
        assert any(t["tag"] == "fetish/BDSM" for t in r_res_p.json()["tags"])

        # 4. Legacy single-segment routes still work
        with db.tx() as conn:
            conn.execute(
                """
                INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at)
                VALUES (?, 'solo', 'visual', 'applied', 0.85, 'test-ai', ?, ?)
                """,
                (vid, now, now),
            )
        assert client.delete(f"/api/videos/{vid}/tags/solo").status_code == 200
        assert client.post(f"/api/videos/{vid}/tags/solo/restore").status_code == 200
    finally:
        rt.shutdown()


def test_v0304_offline_video_returns_409_and_preserves_sheet_tags_and_explored_timestamps(tmp_path: Path):
    rt, client, vid, _src, vp = _setup_scanned_video(tmp_path)
    try:
        # Prepare valid sheet, still, sheet_scan_cache row, AI visual tag, and explored timestamps
        s_res = client.post(f"/api/videos/{vid}/sheet/generate")
        assert s_res.status_code == 200, s_res.text
        sheet_rel = s_res.json()["sheet_path"]
        sheet_file = rt.config_store.profile_dir("default") / sheet_rel
        orig_sheet_bytes = sheet_file.read_bytes()

        st_res = client.post(f"/api/videos/{vid}/still/generate", json={"timestamp_sec": 12.0})
        assert st_res.status_code == 200, st_res.text
        orig_still_rel = st_res.json()["still_path"]

        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sheet_scan_cache (video_id, sheet_path, sheet_sig, status, face_count, scanned_at)
                VALUES (?, ?, ?, 'ok', 0, ?)
                """,
                (vid, sheet_rel, s_res.json()["sheet_sig"], now),
            )
            conn.execute(
                """
                INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at)
                VALUES (?, 'solo', 'visual', 'applied', 0.9, 'clip-vit-b32', ?, ?)
                """,
                (vid, now, now),
            )
            before_row = conn.execute(
                "SELECT explored_timestamps_json, thumbnail_search_exhausted FROM videos WHERE id = ?",
                (vid,),
            ).fetchone()
            orig_explored = before_row["explored_timestamps_json"]
            orig_exhausted = before_row["thumbnail_search_exhausted"]

        # Simulate offline drive
        offline_vp = vp.with_suffix(".mp4.offline")
        vp.rename(offline_vp)

        assert client.post(f"/api/videos/{vid}/still/generate", json={"timestamp_sec": 20.0}).status_code == 409
        assert client.post(f"/api/videos/{vid}/cover/generate-ai").status_code == 409
        assert client.post(f"/api/videos/{vid}/sheet/generate").status_code == 409
        assert client.post(f"/api/videos/{vid}/reanalyze-tags").status_code == 409
        assert client.post(f"/api/videos/{vid}/thumbnails/find-better").status_code == 409
        assert client.post(f"/api/videos/{vid}/sidecars/resync").status_code == 409

        # Verify ZERO corruption or data loss
        assert sheet_file.read_bytes() == orig_sheet_bytes
        with db.read() as conn:
            vrow = conn.execute(
                "SELECT still_path, sheet_path, explored_timestamps_json, thumbnail_search_exhausted FROM videos WHERE id = ?",
                (vid,),
            ).fetchone()
            assert vrow["still_path"] == orig_still_rel
            assert vrow["sheet_path"] == sheet_rel
            assert vrow["explored_timestamps_json"] == orig_explored
            assert vrow["thumbnail_search_exhausted"] == orig_exhausted
            cache_row = conn.execute("SELECT 1 FROM sheet_scan_cache WHERE video_id = ?", (vid,)).fetchone()
            assert cache_row is not None
            vtag = conn.execute("SELECT tag FROM video_tags WHERE video_id = ? AND source = 'visual' AND status = 'applied'", (vid,)).fetchone()
            assert vtag is not None and vtag["tag"] == "solo"
    finally:
        rt.shutdown()


def test_v0304_timestamp_validation_orphan_cleanup_resync_prefer_folder_and_missing_404(tmp_path: Path):
    rt, client, vid, src, _vp = _setup_scanned_video(tmp_path)
    try:
        # 1. Invalid timestamps rejected with 400
        assert client.post(f"/api/videos/{vid}/still/generate", json={"timestamp_sec": -50.0}).status_code == 400
        assert client.post(f"/api/videos/{vid}/still/generate", json={"timestamp_sec": 99999.0}).status_code == 400

        # 2. Valid still generations + AI cover prune superseded orphan files in cache/stills/
        st1 = client.post(f"/api/videos/{vid}/still/generate", json={"timestamp_sec": 10.0})
        assert st1.status_code == 200 and st1.json()["still_kind"] == "frame"
        st2 = client.post(f"/api/videos/{vid}/still/generate", json={"timestamp_sec": 22.0})
        assert st2.status_code == 200 and st2.json()["still_kind"] == "frame"
        ai = client.post(f"/api/videos/{vid}/cover/generate-ai")
        assert ai.status_code == 200 and ai.json()["still_kind"] == "ai_cover"

        stills_dir = rt.config_store.profile_media_dir("default", "stills")
        still_files = [p.name for p in stills_dir.iterdir() if p.is_file()]
        assert len(still_files) == 1, f"Expected orphaned stills to be cleaned up, found: {still_files}"
        assert ai.json()["still_path"].endswith(still_files[0])

        # 3. Generate a sheet, then drop folder sheet + folder cover and explicitly Scan folder media
        sh = client.post(f"/api/videos/{vid}/sheet/generate")
        assert sh.status_code == 200
        folder_sheet = src / "Demo_Movie_HD-sheet.jpg"
        folder_cover = src / "Demo_Movie_HD-cover.jpg"
        Image.new("RGB", (600, 1400), (40, 80, 50)).save(folder_sheet, "JPEG")
        Image.new("RGB", (640, 480), (90, 50, 70)).save(folder_cover, "JPEG")

        resync = client.post(f"/api/videos/{vid}/sidecars/resync")
        assert resync.status_code == 200, resync.text
        vdet = resync.json()["video"]
        assert Path(vdet["sheet_path"]).resolve() == folder_sheet.resolve()
        assert Path(vdet["still_path"]).resolve() == folder_cover.resolve()
        assert vdet["still_kind"] == "cover"
        assert vdet["sheet_preview_rel"] is None

        # 4. Missing video returns 404 on GET /api/videos/{id}
        db = rt.db_for("default")
        with db.tx() as conn:
            conn.execute("UPDATE videos SET is_missing = 1 WHERE id = ?", (vid,))
        assert client.get(f"/api/videos/{vid}").status_code == 404
    finally:
        rt.shutdown()


def test_v0304_ai_cover_reports_actual_detector_kind(tmp_path: Path):
    rt, _client, vid, _src, vp = _setup_scanned_video(tmp_path)
    try:
        db = rt.db_for("default")
        with db.read() as conn:
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())

        fake_scrfd_face = DetectedFace(
            x=40, y=30, w=80, h=100,
            score=0.92,
            landmarks=[(60, 60), (95, 60), (78, 82), (65, 105), (92, 105)],
            sharpness=200.0,
            yaw_est=0.05,
            pitch_est=0.02,
            raw_row=np.zeros((15,), dtype=np.float32),
            detector_kind="scrfd",
            roll_deg=0.0,
        )
        with (
            patch.object(rt.face_engine, "is_available", return_value=True),
            patch.object(rt.face_engine, "detect_faces", return_value=[fake_scrfd_face]),
            patch.object(rt.face_engine, "embed_secondary", return_value=(None, None)),
        ):
            res = generate_ai_cover_for_video(
                db=db,
                conn=None,
                config_store=rt.config_store,
                profile="default",
                preview_key=None,
                video_row=vrow,
                face_engine=rt.face_engine,
            )
        assert "scrfd" in res["model_used"]
        assert "yunet" not in res["model_used"]
    finally:
        rt.shutdown()
