"""GFramekeep 1.0.3 Round-2 adversarial audit regression tests."""

from __future__ import annotations

import io
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from framekeep import APP_VERSION, SCHEMA_VERSION
from framekeep.api import FramekeepRuntime
from framekeep.file_actions import delete_folder
from framekeep.online_lookup import API_KEY_SECRET_NAME, run_online_performer_lookup, set_online_lookup_enabled
from framekeep.sessions import RequestContext
from framekeep.streaming import HLSStreamCache


def _seed_video(db, source_id: int, path: str, *, duration: float = 180.0, size_bytes: int = 10_000, mtime_ns: int = 1, quick_hash: str = "qh1") -> int:
    now = time.time()
    fn = Path(path).name
    with db.tx() as conn:
        cur = conn.execute(
            """
            INSERT INTO videos (
                source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                duration, width, height, probe_status, is_missing, added_at, updated_at
            ) VALUES (?, ?, ?, ?, 'mp4', ?, ?, ?, ?, 1280, 720, 'ok', 0, ?, ?)
            """,
            (source_id, path, fn, Path(path).stem, size_bytes, mtime_ns, quick_hash, duration, now, now),
        )
        return int(cur.lastrowid)


def _seed_source(db, path: str, name: str = "Src", status: str = "online") -> int:
    now = time.time()
    with db.tx() as conn:
        cur = conn.execute(
            "INSERT INTO sources (path, name, status, created_at) VALUES (?, ?, ?, ?)",
            (path, name, status, now),
        )
        return int(cur.lastrowid)


def _seed_actress(db, name: str = "Test Actress", cover_rel: str | None = None) -> int:
    now = time.time()
    with db.tx() as conn:
        cur = conn.execute(
            "INSERT INTO actresses (name, is_named, cover_asset_rel, created_at, updated_at) VALUES (?, 1, ?, ?, ?)",
            (name, cover_rel, now, now),
        )
        return int(cur.lastrowid)


def test_version_and_schema():
    assert APP_VERSION == "1.0.8"
    assert SCHEMA_VERSION == 15


def test_cors_exposes_etag_and_content_disposition(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        client = TestClient(rt.app)
        resp = client.get("/api/health", headers={"Origin": "http://tauri.localhost"})
        assert resp.status_code == 200
        exposed = resp.headers.get("access-control-expose-headers", "").lower()
        assert "etag" in exposed
        assert "content-disposition" in exposed
    finally:
        rt.shutdown()


def test_patch_actress_cover_asset_rel_blocks_traversal_and_allows_cache(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        aid = _seed_actress(db, "Cover Guard")
        client = TestClient(rt.app)

        for bad in ("../catalogue.db", "..\\catalogue.db", "cache/../secrets.vault", "/etc/passwd", "C:\\Windows\\win.ini", "cache/face_crops/bad.db"):
            r = client.patch(f"/api/actresses/{aid}", json={"cover_asset_rel": bad, "cover_source": "manual"})
            assert r.status_code == 400, f"Expected 400 for {bad}, got {r.status_code}: {r.text}"

        crop_dir = rt.config_store.profile_media_dir("default", "face_crops")
        (crop_dir / "ok.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        r_ok = client.patch(
            f"/api/actresses/{aid}",
            json={"cover_asset_rel": "cache\\face_crops\\ok.jpg", "cover_source": "manual"},
        )
        assert r_ok.status_code == 200, r_ok.text
        assert r_ok.json()["actress"]["cover_asset_rel"] == "cache/face_crops/ok.jpg"
    finally:
        rt.shutdown()


def test_online_lookup_rejects_crop_outside_cache(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        aid = _seed_actress(db, "Lookup Guard", cover_rel="catalogue.db")
        set_online_lookup_enabled(db, True)
        sec = rt.secret_store_for("default")
        sec.set(API_KEY_SECRET_NAME, "dummy-test-key")
        with pytest.raises((PermissionError, ValueError, RuntimeError)):
            run_online_performer_lookup(
                db=db,
                config_store=rt.config_store,
                secret_store=sec,
                profile="default",
                actress_id=aid,
                preview_key=None,
                confirmed=True,
            )
    finally:
        rt.shutdown()


def test_reference_face_missing_actress_returns_404_without_writing_crop(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        img = np.full((64, 64, 3), 120, dtype=np.uint8)
        ok, jpg = cv2.imencode(".jpg", img)
        assert ok
        crop_dir = rt.config_store.profile_media_dir("default", "face_crops")
        before = set(crop_dir.glob("*"))

        client = TestClient(rt.app)
        resp = client.post(
            "/api/actresses/999999/reference-face",
            files={"file": ("face.jpg", io.BytesIO(jpg.tobytes()), "image/jpeg")},
        )
        assert resp.status_code == 404
        assert set(crop_dir.glob("*")) == before
    finally:
        rt.shutdown()


def test_empty_selection_vision_ai_does_not_analyze_whole_catalogue(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        sid = _seed_source(db, str(tmp_path))
        _seed_video(db, sid, str(tmp_path / "v1.mp4"))

        preview = rt.analyzer.preview_analysis(
            db=db,
            scope="selection",
            video_ids=[],
        )
        assert preview["video_count"] == 0
        assert preview["ready"] is False

        with pytest.raises(ValueError):
            rt.analyzer.analyze_catalogue(
                db=db,
                scope="selection",
                video_ids=[],
            )
    finally:
        rt.shutdown()


def test_sync_delta_snapshot_start_rev_is_preserved(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        sid = _seed_source(db, str(tmp_path))
        _seed_video(db, sid, str(tmp_path / "a.mp4"))
        client = TestClient(rt.app)

        c1 = client.get("/api/sync/delta?since_rev=0&cursor_type=videos&cursor_id=0&limit=50")
        assert c1.status_code == 200
        d1 = c1.json()
        assert d1["reset_required"] is True
        start_rev = int(d1["snapshot_start_rev"])
        assert start_rev > 0

        # Mutate DB mid-snapshot
        _seed_video(db, sid, str(tmp_path / "b.mp4"), quick_hash="qh2")

        c2 = client.get(
            f"/api/sync/delta?since_rev=0&sync_epoch={d1['sync_epoch']}&cursor_type=actresses&cursor_id=0&snapshot_start_rev={start_rev}&limit=50"
        )
        assert c2.status_code == 200
        d2 = c2.json()
        assert d2["snapshot_start_rev"] == start_rev
        assert d2["next_rev"] == start_rev
        assert d2["latest_rev"] > start_rev
    finally:
        rt.shutdown()


def test_reconnect_source_blocks_overlap_and_preserves_sibling_prefix(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        src_a = tmp_path / "Movies"
        src_b = tmp_path / "Movies2"
        src_new = tmp_path / "MoviesRelocated"
        src_a.mkdir()
        src_b.mkdir()
        src_new.mkdir()

        sid_a = _seed_source(db, str(src_a), name="Movies", status="offline")
        sid_b = _seed_source(db, str(src_b), name="Movies2", status="online")
        vid_a = _seed_video(db, sid_a, str(src_a / "clip1.mp4"))
        vid_b = _seed_video(db, sid_b, str(src_b / "clip2.mp4"), quick_hash="qh2")

        client = TestClient(rt.app)
        # Overlapping / duplicate path must return 409
        r_conflict = client.post(f"/api/sources/{sid_a}/reconnect", json={"new_path": str(src_b)})
        assert r_conflict.status_code == 409

        # Reconnecting Movies -> MoviesRelocated must NOT touch Movies2
        r_ok = client.post(f"/api/sources/{sid_a}/reconnect", json={"new_path": str(src_new)})
        assert r_ok.status_code == 200, r_ok.text
        with db.read() as conn:
            pa = conn.execute("SELECT path FROM videos WHERE id = ?", (vid_a,)).fetchone()["path"]
            pb = conn.execute("SELECT path FROM videos WHERE id = ?", (vid_b,)).fetchone()["path"]
        assert pa == str(src_new / "clip1.mp4")
        assert pb == str(src_b / "clip2.mp4")
    finally:
        rt.shutdown()


def test_delete_folder_allows_subfolder_under_drive_root_source(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        drive_root = tmp_path.anchor or "C:\\"
        sid = _seed_source(db, drive_root, name="DriveRoot")
        sub_dir = tmp_path / "DisposableSub"
        sub_dir.mkdir()
        dummy_file = sub_dir / "temp.mp4"
        dummy_file.write_bytes(b"data")
        _seed_video(db, sid, str(dummy_file))

        res = delete_folder(
            db=db,
            config_store=rt.config_store,
            folder_path=str(sub_dir),
            delete_original_files=False,
            permanent=False,
            confirmed=True,
        )
        assert res["success"] is True
        assert res["removed_videos"] == 1
    finally:
        rt.shutdown()


def test_pc_local_superuser_stream_token_invalidated_on_lock_and_returns_401(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        client = TestClient(rt.app)
        # Initialize & unlock Super User on PC
        r_sw = client.post(
            "/api/profiles/superuser/setup",
            json={"password": "StrongPassword123!", "confirm_password": "StrongPassword123!"},
        )
        assert r_sw.status_code == 200, r_sw.text
        su_db = rt.db_for("superuser")
        sid = _seed_source(su_db, str(tmp_path))
        vid = _seed_video(su_db, sid, str(tmp_path / "secret.mp4"))

        pc_ctx = RequestContext(source="pc", profile="superuser", epoch=r_sw.json()["epoch"])
        st = rt.sessions.issue_stream_token(
            pc_ctx,
            video_id=vid,
            quality="720p",
        )
        assert rt.sessions.validate_stream_token(st.token).video_id == vid

        # Lock Super User -> pc-local token MUST immediately fail with 401 (never 500)
        r_lock = client.post("/api/profiles/switch", json={"profile": "default"})
        assert r_lock.status_code == 200
        with pytest.raises(PermissionError):
            rt.sessions.validate_stream_token(st.token)

        r_stream = client.get(f"/api/stream/{st.token}/master.m3u8")
        assert r_stream.status_code == 401

        # Even if a fake token bypassed validate_stream_token while SU is locked, route must return 401
        with patch.object(rt.sessions, "validate_stream_token", return_value=st):
            r_locked = client.get(f"/api/stream/{st.token}/master.m3u8")
            assert r_locked.status_code == 401
    finally:
        rt.shutdown()


def test_bounded_wal_reader_pool_drains_and_raises_after_close(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    db = rt.db_for("default")
    assert db._reader_pool_max == 8
    with db.read() as conn:
        assert conn.execute("SELECT 1").fetchone()[0] == 1
    db.close()
    with pytest.raises(RuntimeError):
        with db.read():
            pass
    rt.shutdown()


def test_hls_seg_dir_hashes_full_long_signature(tmp_path: Path):
    cache = HLSStreamCache(tmp_path / "hls")
    shared_prefix = "1234567890123456789012345678901234567890_same_prefix_"
    d1 = cache._seg_dir(profile="default", video_id=1, video_sig=shared_prefix + "alpha", codec="h264", container="ts", quality="720p")
    d2 = cache._seg_dir(profile="default", video_id=1, video_sig=shared_prefix + "beta", codec="h264", container="ts", quality="720p")
    assert d1 != d2
