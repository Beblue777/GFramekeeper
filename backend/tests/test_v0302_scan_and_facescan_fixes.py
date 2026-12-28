"""Regression tests for GFramekeep 0.30.2 Folder Scan & Face Scanning audit fixes (all 15 findings)."""
from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from framekeep.api import FramekeepRuntime
from framekeep.grouping import (
    FACE_DETECTOR_SCAN_REV,
    auto_group_saved_faces,
    run_face_scan_job,
    scan_video_faces,
)
from framekeep.media import find_ffmpeg_binary
from framekeep.scanner import scan_sources
from framekeep.sheets import generate_screenshot_sheet
from framekeep.thumbnails import (
    FaceEngine,
    discover_sidecars_for_video,
    extract_frame_at,
    generate_thumbnails_for_video,
)


def _make_mp4(path: Path, dur: float, w: int = 320, h: int = 180) -> None:
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=2:duration={dur}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
        timeout=60,
    )


def _unit(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def test_0302_01_cancel_face_scan_does_not_shatter_groups(tmp_path: Path) -> None:
    """Cancelling run_face_scan_job or auto_group_saved_faces must never split existing groups."""
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        now = time.time()
        u1, u2 = _unit(1), _unit(2)
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 's', 'online', ?)", (str(tmp_path), now)).lastrowid)
            aid = int(conn.execute("INSERT INTO actresses (name, is_named, is_favorite, created_at, updated_at) VALUES (NULL, 0, 0, ?, ?)", (now, now)).lastrowid)
            for k, vec in enumerate([u1, u1, u2]):
                vid = int(conn.execute(
                    "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, is_missing, primary_actress_id, added_at, updated_at) "
                    "VALUES (?, ?, ?, ?, 'mp4', 100, 1, 'q', 'ok', 150, 0, ?, ?, ?)",
                    (sid, str(tmp_path / f"c{k}.mp4"), f"c{k}.mp4", f"c{k}", aid, now, now),
                ).lastrowid)
                conn.execute(
                    "INSERT INTO face_observations (video_id, actress_id, source_kind, source_ref, frame_key, bbox_json, det_score, sharpness, pose_yaw, pose_pitch, embedding, eligible_cross_video, created_at) "
                    "VALUES (?, ?, 'frame', '1s', 'f0', '[0,0,80,80]', 0.9, 50, 0, 0, ?, 1, ?)",
                    (vid, aid, vec.tobytes(), now),
                )
        res1 = run_face_scan_job(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, scope="new", cancel_check=lambda: True)
        res2 = auto_group_saved_faces(db=db, config_store=rt.config_store, profile="default", preview_key=None, cancel_check=lambda: True)
        assert res1["groups_split"] == 0 and res1.get("cancelled") is True
        assert res2["groups_split"] == 0 and res2.get("cancelled") is True
    finally:
        rt.shutdown()


def test_0302_02_single_video_exception_does_not_abort_face_scan_job(tmp_path: Path, monkeypatch: Any) -> None:
    """One video raising inside scan_video_faces must be recorded in video_errors while others continue."""
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 's', 'online', ?)", (str(tmp_path), now)).lastrowid)
            v1 = int(conn.execute("INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, is_missing, added_at, updated_at) VALUES (?, ?, 'bad.mp4', 'bad', 'mp4', 100, 1, 'q', 'ok', 150, 0, ?, ?)", (sid, str(tmp_path / "bad.mp4"), now, now)).lastrowid)
            v2 = int(conn.execute("INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, is_missing, added_at, updated_at) VALUES (?, ?, 'ok.mp4', 'ok', 'mp4', 100, 1, 'q', 'ok', 150, 0, ?, ?)", (sid, str(tmp_path / "ok.mp4"), now, now)).lastrowid)

        import framekeep.grouping as gmod
        orig = gmod.scan_video_faces

        def _flaky(**kw: Any) -> dict[str, Any]:
            if int(kw["video_row"]["id"]) == v1:
                raise RuntimeError("Simulated corrupt frame crash")
            return orig(**kw)

        monkeypatch.setattr(gmod, "scan_video_faces", _flaky)
        res = run_face_scan_job(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, scope="new")
        assert len(res["video_errors"]) == 1
        assert res["video_errors"][0]["video_id"] == v1
        assert res["videos_scanned"] == 1
        with db.read() as conn:
            sig2 = conn.execute("SELECT face_scanned_sig FROM videos WHERE id = ?", (v2,)).fetchone()[0]
        assert sig2 is not None
    finally:
        rt.shutdown()


def test_0302_03_nested_source_rejected_and_cross_source_no_crash(tmp_path: Path) -> None:
    """POST /api/sources rejects parent/child overlaps; direct DB overlap skips without IntegrityError."""
    parent = tmp_path / "videos"
    child = parent / "sub"
    child.mkdir(parents=True)
    _make_mp4(child / "clip.mp4", 122.0)

    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        client = TestClient(rt.app)
        r_parent = client.post("/api/sources", json={"path": str(parent)})
        assert r_parent.status_code == 200
        r_child = client.post("/api/sources", json={"path": str(child)})
        assert r_child.status_code == 400
        assert "overlaps" in r_child.json()["detail"].lower()

        # Defensive DB test: even if both rows already exist in DB, scan_sources skips instead of crashing
        db = rt.db_for("default")
        scan_sources(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, mode="incremental")
        with db.tx() as conn:
            sid_child = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'sub', 'online', ?)", (str(child.resolve()), time.time())).lastrowid)
        s_res = scan_sources(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, mode="incremental", source_id=sid_child)
        assert any("overlapping" in w.lower() for w in s_res["warnings"])
    finally:
        rt.shutdown()


def test_0302_04_offline_face_scan_rescans_after_drive_reconnect(tmp_path: Path) -> None:
    """Offline face scan stamps :offline before :det0292 so reconnect automatically scans video frames."""
    ext_dir = tmp_path / "ext"
    _make_mp4(ext_dir / "ext.mp4", 122.0)
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'ext', 'online', ?)", (str(ext_dir.resolve()), time.time())).lastrowid)
        scan_sources(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, mode="incremental", source_id=sid)
        with db.read() as conn:
            vrow = dict(conn.execute("SELECT * FROM videos LIMIT 1").fetchone())

        unplugged = tmp_path / "ext_unplugged"
        ext_dir.rename(unplugged)
        scan_video_faces(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, video_row=vrow, force=True)
        with db.read() as conn:
            vrow_off = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vrow["id"],)).fetchone())
        assert f":offline:{FACE_DETECTOR_SCAN_REV}" in str(vrow_off["face_scanned_sig"])

        # Re-scanning while still offline skips
        r_still_off = scan_video_faces(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, video_row=vrow_off, force=False)
        assert r_still_off["skipped"] is True

        # Reconnect drive -> scan-new MUST re-scan frames!
        unplugged.rename(ext_dir)
        r_reconn = scan_video_faces(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, video_row=vrow_off, force=False)
        assert r_reconn["skipped"] is False
        with db.read() as conn:
            sig_on = str(conn.execute("SELECT face_scanned_sig FROM videos WHERE id = ?", (vrow["id"],)).fetchone()[0])
        assert ":offline:" not in sig_on
        assert sig_on.endswith(f":{FACE_DETECTOR_SCAN_REV}")
    finally:
        rt.shutdown()


def test_0302_05_sidecar_prefix_collision_does_not_steal_sibling_cover(tmp_path: Path) -> None:
    """video1.mp4 must never steal video1_2.jpg or video1_2-cover.jpg owned by sibling video1_2.mp4."""
    d = tmp_path / "coll"
    d.mkdir()
    (d / "video1.mp4").write_bytes(b"")
    (d / "video1_2.mp4").write_bytes(b"")
    Image.new("RGB", (640, 360), (50, 80, 90)).save(d / "video1_2.jpg")
    Image.new("RGB", (640, 360), (50, 80, 90)).save(d / "video1_2-cover.jpg")
    Image.new("RGB", (640, 360), (50, 80, 90)).save(d / "video1-cover.jpg")

    found_v1 = [Path(x["path"]).name for x in discover_sidecars_for_video(d / "video1.mp4")]
    found_v12 = [Path(x["path"]).name for x in discover_sidecars_for_video(d / "video1_2.mp4")]
    assert found_v1 == ["video1-cover.jpg"]
    assert set(found_v12) == {"video1_2.jpg", "video1_2-cover.jpg"}


def test_0302_06_deleted_sidecar_sheet_clears_videos_sheet_path(tmp_path: Path) -> None:
    """Deleting a sidecar sheet from disk clears videos.sheet_path and sheet_scan_cache."""
    lib = tmp_path / "lib"
    _make_mp4(lib / "scene_a.mp4", 122.0)
    sheet_file = lib / "scene_a-sheet.jpg"
    Image.new("RGB", (640, 1400), (30, 40, 50)).save(sheet_file)

    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'lib', 'online', ?)", (str(lib.resolve()), time.time())).lastrowid)
        scan_sources(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, mode="incremental", source_id=sid)
        with db.tx() as conn:
            vid = int(conn.execute("SELECT id FROM videos LIMIT 1").fetchone()[0])
            sp1 = conn.execute("SELECT sheet_path FROM videos WHERE id = ?", (vid,)).fetchone()[0]
            conn.execute("INSERT OR REPLACE INTO sheet_scan_cache (video_id, sheet_path, sheet_sig, status, face_count, scanned_at) VALUES (?, ?, 'sig', 'ok', 0, 1.0)", (vid, sp1))
        assert sp1 is not None

        sheet_file.unlink()
        scan_sources(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, mode="incremental", source_id=sid)
        with db.read() as conn:
            sp2 = conn.execute("SELECT sheet_path FROM videos WHERE id = ?", (vid,)).fetchone()[0]
            sc = conn.execute("SELECT * FROM sheet_scan_cache WHERE video_id = ?", (vid,)).fetchone()
        assert sp2 is None
        assert sc is None
    finally:
        rt.shutdown()


def test_0302_07_changed_video_invalidates_generated_sheet_and_ai_tags(tmp_path: Path) -> None:
    """Replacing a video file clears generated relative sheet_path, sheet_scan_cache, and AI tags while keeping manual tags."""
    lib = tmp_path / "lib"
    vp = lib / "clip.mp4"
    _make_mp4(vp, 122.0)
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'lib', 'online', ?)", (str(lib.resolve()), time.time())).lastrowid)
        scan_sources(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, mode="incremental", source_id=sid)
        with db.read() as conn:
            vrow = dict(conn.execute("SELECT * FROM videos LIMIT 1").fetchone())
        generate_screenshot_sheet(db=db, conn=None, config_store=rt.config_store, profile="default", preview_key=None, video_row=vrow)
        with db.tx() as conn:
            conn.execute("INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at) VALUES (?, 'Cosplay', 'ai', 'applied', 0.9, 'clip-vit-b32', 1, 1)", (vrow["id"],))
            conn.execute("INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at) VALUES (?, 'Favorite', 'manual', 'applied', 1.0, 'user', 1, 1)", (vrow["id"],))
            conn.execute("INSERT OR REPLACE INTO sheet_scan_cache (video_id, sheet_path, sheet_sig, status, face_count, scanned_at) VALUES (?, 'cache/sheets/video_1_sheet.jpg', 's', 'ok', 0, 1)", (vrow["id"],))

        _make_mp4(vp, 128.0)
        scan_sources(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, mode="incremental", source_id=sid)
        with db.read() as conn:
            v_after = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vrow["id"],)).fetchone())
            tags = {r["tag"]: r["source"] for r in conn.execute("SELECT tag, source FROM video_tags WHERE video_id = ?", (vrow["id"],)).fetchall()}
            sc = conn.execute("SELECT * FROM sheet_scan_cache WHERE video_id = ?", (vrow["id"],)).fetchone()
        assert v_after["sheet_path"] is None
        assert sc is None
        assert "Cosplay" not in tags
        assert tags.get("Favorite") == "manual"
    finally:
        rt.shutdown()


def test_0302_08_full_rescan_runs_duplicates_and_ai_reanalysis_without_thumb_bloat(tmp_path: Path) -> None:
    """POST /api/scan/full indexes duplicates, invokes AI re-analysis when ready, and keeps unlocked candidates bounded."""
    lib = tmp_path / "lib"
    _make_mp4(lib / "a.mp4", 122.0)
    _make_mp4(lib / "b.mp4", 122.0)
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        client = TestClient(rt.app)
        client.post("/api/sources", json={"path": str(lib)})
        r_inc = client.post("/api/scan/incremental", json={"blocking": True}).json()["job"]["summary"]
        assert r_inc["added"] == 2
        assert "perceptual_computed" in r_inc

        db = rt.db_for("default")
        with db.read() as conn:
            cands_1 = int(conn.execute("SELECT COUNT(*) FROM thumbnail_candidates WHERE video_id = 1").fetchone()[0])
            thumbs_1 = len(list(rt.config_store.profile_media_dir("default", "thumbnails").glob("v1_*")))

        r_full = client.post("/api/scan/full", json={"blocking": True}).json()["job"]["summary"]
        assert r_full["updated"] == 2
        assert "exact_groups" in r_full
        assert "ai_analyzed" in r_full or "analysis_warning" in r_full
        with db.read() as conn:
            cands_2 = int(conn.execute("SELECT COUNT(*) FROM thumbnail_candidates WHERE video_id = 1").fetchone()[0])
            thumbs_2 = len(list(rt.config_store.profile_media_dir("default", "thumbnails").glob("v1_*")))
        assert 1 <= cands_1 <= 8
        assert cands_2 == cands_1
        assert thumbs_2 == thumbs_1 == cands_1
    finally:
        rt.shutdown()


def test_0302_09_empty_frame_detection_avoids_15_call_explosion(tmp_path: Path) -> None:
    """When SCRFD is active, an empty frame runs <= 6 SCRFD calls and 0 YuNet calls."""
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        fe = rt.face_engine
        blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
        _ = fe.detect_faces(blank, score_threshold=0.76, allow_rotated=False)
        if fe._scrfd is None:
            return
        scrfd_calls = 0
        yunet_calls = 0
        orig_scrfd = fe._scrfd._detect_on_canvas

        def _wrap_scrfd(*a: Any, **kw: Any) -> Any:
            nonlocal scrfd_calls
            scrfd_calls += 1
            return orig_scrfd(*a, **kw)

        fe._scrfd._detect_on_canvas = _wrap_scrfd  # type: ignore[method-assign]
        orig_yn = fe._yunet_det
        if orig_yn is not None:
            class _YnCnt:
                def __getattr__(self, k: str) -> Any:
                    return getattr(orig_yn, k)

                def detect(self, img: Any) -> Any:
                    nonlocal yunet_calls
                    yunet_calls += 1
                    return orig_yn.detect(img)

            fe._yunet_det = _YnCnt()
        res = fe.detect_faces(blank, score_threshold=0.76, allow_rotated=True)
        assert res == []
        assert scrfd_calls <= 6
        assert yunet_calls == 0
    finally:
        rt.shutdown()


def test_0302_10_db_read_not_starved_during_scan_and_sheet_generation(tmp_path: Path) -> None:
    """Concurrent db.read() queries must stay fast (< 50 ms) during scan_sources and generate_screenshot_sheet."""
    lib = tmp_path / "lib"
    _make_mp4(lib / "clip.mp4", 125.0)
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        with db.tx() as conn:
            conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'lib', 'online', ?)", (str(lib.resolve()), time.time()))
        max_stall_ms = 0.0
        stop = threading.Event()

        def _probe() -> None:
            nonlocal max_stall_ms
            while not stop.is_set():
                t0 = time.perf_counter()
                with db.read() as c:
                    c.execute("SELECT COUNT(*) FROM videos").fetchone()
                dt = (time.perf_counter() - t0) * 1000.0
                if dt > max_stall_ms:
                    max_stall_ms = dt
                time.sleep(0.005)

        th = threading.Thread(target=_probe)
        th.start()
        scan_sources(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, mode="incremental")
        with db.read() as conn:
            vrow = dict(conn.execute("SELECT * FROM videos LIMIT 1").fetchone())
        generate_screenshot_sheet(db=db, conn=None, config_store=rt.config_store, profile="default", preview_key=None, video_row=vrow)
        stop.set()
        th.join()
        assert max_stall_ms < 50.0, f"db.read() stalled for {max_stall_ms:.1f}ms"
    finally:
        rt.shutdown()


def test_0302_11_single_videocapture_for_thumbnails_and_ffmpeg_fallback(tmp_path: Path, monkeypatch: Any) -> None:
    """generate_thumbnails_for_video opens VideoCapture ONCE; extract_frame_at falls back to FFmpeg when OpenCV fails."""
    vp = tmp_path / "clip.mp4"
    _make_mp4(vp, 125.0)
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 's', 'online', ?)", (str(tmp_path), time.time())).lastrowid)
            vid = int(conn.execute("INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, is_missing, added_at, updated_at) VALUES (?, ?, 'clip.mp4', 'clip', 'mp4', 100, 1, 'q', 'ok', 125.0, 0, 1, 1)", (sid, str(vp))).lastrowid)
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())

        opens = 0
        orig_vc = cv2.VideoCapture

        def _cnt_vc(*a: Any, **kw: Any) -> Any:
            nonlocal opens
            opens += 1
            return orig_vc(*a, **kw)

        monkeypatch.setattr(cv2, "VideoCapture", _cnt_vc)
        res = generate_thumbnails_for_video(db=db, conn=None, config_store=rt.config_store, face_engine=None, profile="default", preview_key=None, video_row=vrow, find_more=False)
        assert 1 <= res["added_candidates"] <= 8
        assert opens == 1

        # Simulate OpenCV VideoCapture failing -> extract_frame_at MUST recover via bundled FFmpeg!
        class _DeadCap:
            def isOpened(self) -> bool:
                return False

            def release(self) -> None:
                pass

        monkeypatch.setattr(cv2, "VideoCapture", lambda *_a, **_kw: _DeadCap())
        frame = extract_frame_at(vp, 10.0)
        assert frame is not None and frame.shape[0] > 0 and frame.shape[1] > 0
    finally:
        rt.shutdown()


def test_0302_12_face_rescan_prunes_orphaned_crop_files(tmp_path: Path) -> None:
    """Repeated forced face scans must unlink superseded face_crops files instead of leaking disk space."""
    from sklearn.datasets import fetch_olivetti_faces
    oliv = fetch_olivetti_faces(data_home=str(Path(__file__).resolve().parent.parent.parent / ".toolchains" / "olivetti_cache"), shuffle=False)
    f_u8 = np.clip(oliv.images[0] * 255.0, 0, 255).astype(np.uint8)
    canvas = np.full((720, 1280, 3), 80, dtype=np.uint8)
    canvas[200:456, 512:768] = cv2.resize(cv2.cvtColor(f_u8, cv2.COLOR_GRAY2BGR), (256, 256), interpolation=cv2.INTER_CUBIC)
    img_p = tmp_path / "f.png"
    cv2.imwrite(str(img_p), canvas)
    vp = tmp_path / "lib" / "face.mp4"
    vp.parent.mkdir(parents=True)
    subprocess.run(
        [find_ffmpeg_binary("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-loop", "1", "-i", str(img_p), "-t", "122", "-r", "2", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(vp)],
        check=True,
        timeout=60,
    )
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'lib', 'online', ?)", (str(vp.parent.resolve()), time.time())).lastrowid)
        scan_sources(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, mode="incremental", source_id=sid)
        with db.read() as conn:
            vrow = dict(conn.execute("SELECT * FROM videos LIMIT 1").fetchone())
        crop_dir = rt.config_store.profile_media_dir("default", "face_crops")
        scan_video_faces(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, video_row=vrow, force=True)
        n1 = len(list(crop_dir.glob("*")))
        time.sleep(0.02)
        with db.read() as conn:
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vrow["id"],)).fetchone())
        scan_video_faces(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, video_row=vrow, force=True)
        n2 = len(list(crop_dir.glob("*")))
        assert n1 > 0
        assert n2 == n1, f"Expected crop files pruned: scan1={n1}, scan2={n2}"
    finally:
        rt.shutdown()


def test_0302_13_sheet_only_face_scan_and_vision_toggle_skip_video_redecode(tmp_path: Path, monkeypatch: Any) -> None:
    """Adding a sheet to an already-scanned video opens 0 VideoCapture handles; toggling use_vision_for_faces skips video re-decode."""
    lib = tmp_path / "lib"
    _make_mp4(lib / "v.mp4", 122.0)
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'lib', 'online', ?)", (str(lib.resolve()), time.time())).lastrowid)
        scan_sources(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, mode="incremental", source_id=sid)
        with db.read() as conn:
            vrow = dict(conn.execute("SELECT * FROM videos LIMIT 1").fetchone())

        scan_video_faces(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, video_row=vrow, force=False)
        with db.read() as conn:
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vrow["id"],)).fetchone())

        # Toggling use_vision_for_faces must NOT re-decode video!
        rt.config_store.config.ai.use_vision_for_faces = not rt.config_store.config.ai.use_vision_for_faces
        r_toggle = scan_video_faces(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, video_row=vrow, force=False)
        assert r_toggle["skipped"] is True

        # Generate a new screenshot sheet -> face scan must take sheet_only fast path (0 VideoCapture opens!)
        generate_screenshot_sheet(db=db, conn=None, config_store=rt.config_store, profile="default", preview_key=None, video_row=vrow)
        with db.read() as conn:
            vrow_sheet = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vrow["id"],)).fetchone())
        opens = 0
        orig_vc = cv2.VideoCapture
        monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("VideoCapture should not open in sheet_only mode")))
        r_sheet = scan_video_faces(db=db, config_store=rt.config_store, face_engine=rt.face_engine, profile="default", preview_key=None, video_row=vrow_sheet, force=False)
        assert r_sheet["skipped"] is False
        assert r_sheet.get("sheet_only") is True
        assert opens == 0
        monkeypatch.setattr(cv2, "VideoCapture", orig_vc)
    finally:
        rt.shutdown()


def test_0302_14_single_flight_exclusive_group_rejects_overlapping_scans(tmp_path: Path) -> None:
    """Overlapping folder_scan or face_scan jobs must be rejected with HTTP 409 Conflict."""
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        started = threading.Event()
        release = threading.Event()

        def _hold_job(_cb: Any, _cancel: Any) -> dict[str, Any]:
            started.set()
            release.wait(timeout=5.0)
            return {"ok": True}

        rt.jobs.submit(profile="default", job_type="scan_incremental", db=db, blocking=False, exclusive_group="folder_scan", fn=_hold_job)
        assert started.wait(timeout=2.0)
        client = TestClient(rt.app)
        r_conflict = client.post("/api/scan/full", json={"blocking": False})
        assert r_conflict.status_code == 409
        release.set()
    finally:
        rt.shutdown()
