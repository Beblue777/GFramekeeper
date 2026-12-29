from __future__ import annotations

import io
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from framekeep.api import FramekeepRuntime
from framekeep.config import ConfigStore
from framekeep.db import ProfileDatabase
from framekeep.duplicates import index_duplicates
from framekeep.grouping import scan_video_faces
from framekeep.jobs import JobManager
from framekeep.sheets import generate_screenshot_sheet
from framekeep.streaming import HLSStreamCache
from framekeep.thumbnails import DetectedFace


def _unit(seed: int, dim: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / (float(np.linalg.norm(v)) + 1e-8)


def _seed_source(conn, path: str) -> int:
    return int(
        conn.execute(
            "INSERT INTO sources (path, name, status, created_at) VALUES (?, 'src', 'online', ?)",
            (path, time.time()),
        ).lastrowid
    )


def _seed_video(conn, sid: int, path: str, filename: str, **extra) -> int:
    now = time.time()
    cols = {
        "source_id": sid,
        "path": path,
        "filename": filename,
        "ext": Path(filename).suffix.lstrip(".").lower() or "mp4",
        "title": Path(filename).stem,
        "size_bytes": 1024,
        "mtime_ns": 100,
        "quick_hash": "qh1",
        "duration": 240.0,
        "probe_status": "ok",
        "is_missing": 0,
        "added_at": now,
        "updated_at": now,
    }
    cols.update(extra)
    keys = ", ".join(cols.keys())
    qs = ", ".join("?" for _ in cols)
    return int(conn.execute(f"INSERT INTO videos ({keys}) VALUES ({qs})", list(cols.values())).lastrowid)


def test_streaming_sheet_generation_handles_leading_missing_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ConfigStore(tmp_path / "cfg_sheet")
    db = ProfileDatabase("default", tmp_path / "sheet.db", encrypted=False)
    vid_file = tmp_path / "sample.mp4"
    vid_file.write_bytes(b"fake-video")
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(vid_file), "sample.mp4", duration=180.0, width=1280, height=720)

    # Simulate cv2.VideoCapture failing to open; ffmpeg returns None for first frame then valid portrait frames.
    class _FakeCap:
        def __init__(self, *_a, **_kw):
            pass

        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    calls = {"n": 0}

    def _fake_extract(_path: Path, _ts: float):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return np.full((640, 360, 3), 120, dtype=np.uint8)

    monkeypatch.setattr("framekeep.sheets.cv2.VideoCapture", _FakeCap)
    monkeypatch.setattr("framekeep.sheets._extract_frame_ffmpeg", _fake_extract)

    try:
        res = generate_screenshot_sheet(
            db=db,
            config_store=cfg,
            profile="default",
            preview_key=None,
            video_row={"id": vid, "path": str(vid_file), "duration": 180.0, "width": 1280, "height": 720, "title": "Portrait Test"},
        )
        assert res["meta"]["src_width"] == 360
        assert res["meta"]["src_height"] == 640
        abs_sheet = cfg.profile_dir("default") / res["sheet_path"]
        assert abs_sheet.is_file()
        with Image.open(abs_sheet) as im:
            assert im.width == res["meta"]["total_w"]
            assert im.height == res["meta"]["total_h"]
    finally:
        db.close()


def test_job_manager_cleans_exclusive_group_on_persist_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jm = JobManager()
    db = ProfileDatabase("default", tmp_path / "jobs.db", encrypted=False)
    try:
        def _boom(*_a, **_kw):
            raise RuntimeError("sqlite busy")

        orig_persist = jm._persist_job
        monkeypatch.setattr(jm, "_persist_job", _boom)
        with pytest.raises(RuntimeError, match="sqlite busy"):
            jm.submit(
                profile="default",
                job_type="face_scan",
                db=db,
                fn=lambda _p, _c: {"ok": True},
                exclusive_group="face_scan",
            )

        # Exclusive group must NOT be deadlocked after the failed submit
        monkeypatch.setattr(jm, "_persist_job", orig_persist)
        rec = jm.submit(
            profile="default",
            job_type="face_scan",
            db=db,
            fn=lambda _p, _c: {"ok": True},
            blocking=True,
            exclusive_group="face_scan",
        )
        assert rec["status"] == "completed"
    finally:
        db.close()


def test_streaming_fmp4_batch_step_and_cleanup_all_terminates_procs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = HLSStreamCache(tmp_path / "hls_cache")
    monkeypatch.setattr(cache, "probe_encoders", lambda ffmpeg=None: {"h264_nvenc": True, "hevc_nvenc": False, "av1_nvenc": False})
    assert cache.fmp4_batch_step("h264") == 3
    assert cache.fmp4_batch_step("hevc") == 1
    assert cache.fmp4_batch_step("av1") == 1

    fake_proc = MagicMock()
    cache._active_procs["default"] = {fake_proc}
    cache.cleanup_all()
    fake_proc.terminate.assert_called_once()
    fake_proc.wait.assert_called_once()


def test_scan_video_faces_uses_single_batched_ensemble_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ConfigStore(tmp_path / "cfg_batch")
    db = ProfileDatabase("default", tmp_path / "batch.db", encrypted=False)
    thumb_rel = "cache/thumbs/v1.jpg"
    thumb_abs = cfg.profile_dir("default") / thumb_rel
    thumb_abs.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 320), (140, 120, 110)).save(thumb_abs, format="JPEG")

    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(tmp_path / "missing_offline.mp4"), "missing_offline.mp4", thumbnail_rel=thumb_rel)
        vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())

    class _FakeBatchEngine:
        detector_kind = "scrfd"

        def __init__(self):
            self.batch_calls = 0

        def _ensemble_enabled(self) -> bool:
            return True

        def _ensure_occluder(self):
            return None

        def _ensure_role(self):
            return None

        def detect_faces(self, _bgr, score_threshold: float = 0.7, allow_rotated: bool = True):
            lm = np.array([[100, 100], [160, 100], [130, 130], [105, 160], [155, 160]], dtype=np.float32)
            return [
                DetectedFace(x=60, y=50, w=120, h=140, score=0.95, landmarks=lm, raw_row=np.zeros(15, dtype=np.float32), sharpness=45.0, yaw_est=0.05, pitch_est=0.02),
                DetectedFace(x=190, y=50, w=100, h=130, score=0.92, landmarks=lm + np.array([120, 0], dtype=np.float32), raw_row=np.zeros(15, dtype=np.float32), sharpness=42.0, yaw_est=0.04, pitch_est=0.01),
            ]

        def align_and_embed(self, _bgr, _face):
            crop = np.full((112, 112, 3), 128, dtype=np.uint8)
            return crop, _unit(1, 128)

        def embed_ensemble_batch(self, crops_bgr, **_kwargs):
            self.batch_calls += 1
            return [
                {
                    "w600k": _unit(10 + i, 512),
                    "adaface": _unit(20 + i, 512),
                    "aux_embedding": None,
                    "aux_model_id": None,
                    "occlusion_score": 0.9,
                    "fiqa_quality": 0.85,
                    "female_prob": 0.92,
                }
                for i in range(len(crops_bgr))
            ]

    engine = _FakeBatchEngine()
    try:
        res = scan_video_faces(
            db=db,
            config_store=cfg,
            face_engine=engine,
            profile="default",
            preview_key=None,
            video_row=vrow,
            force=True,
        )
        assert res["face_detections"] == 2
        assert engine.batch_calls == 1
    finally:
        db.close()


def test_api_sheet_etag_sync_reset_bulk_dedup_and_sources_missing(tmp_path: Path) -> None:
    rt = FramekeepRuntime(data_dir=tmp_path / "rt_data")
    try:
        db = rt.db_for("default")
        sheet_dir = rt.config_store.profile_media_dir("default", "sheets")
        sheet_dir.mkdir(parents=True, exist_ok=True)
        sheet_file = sheet_dir / "video_1_sheet.jpg"
        buf = io.BytesIO()
        Image.new("RGB", (320, 240), (40, 80, 120)).save(buf, format="JPEG")
        sheet_file.write_bytes(buf.getvalue())
        sheet_rel = sheet_file.relative_to(rt.config_store.profile_dir("default")).as_posix()

        with db.tx() as conn:
            sid = _seed_source(conn, str(tmp_path))
            v1 = _seed_video(conn, sid, str(tmp_path / "a.mp4"), "a.mp4", sheet_path=sheet_rel)
            _seed_video(conn, sid, str(tmp_path / "b.mp4"), "b.mp4", probe_status="unreadable", is_missing=1)
            _seed_video(conn, sid, str(tmp_path / "c.mp4"), "c.mp4", probe_status="unreadable", is_missing=0)
            sync_epoch, latest_rev = db.get_sync_cursor(conn)

        client = TestClient(rt.app)

        # Full-res sheet returns ETag and honors If-None-Match -> 304
        r1 = client.get(f"/api/videos/{v1}/sheet-image")
        assert r1.status_code == 200
        etag = r1.headers.get("etag")
        assert etag
        r2 = client.get(f"/api/videos/{v1}/sheet-image", headers={"If-None-Match": etag})
        assert r2.status_code == 304

        # sync_delta with since_rev > latest_rev MUST trigger reset_required
        r_sync = client.get(f"/api/sync/delta?sync_epoch={sync_epoch}&since_rev={latest_rev + 999}")
        assert r_sync.status_code == 200
        assert r_sync.json()["reset_required"] is True
        assert r_sync.json()["up_to_date"] is False

        # bulk_video_action deduplicates video_ids
        r_bulk = client.post("/api/videos/bulk", json={"video_ids": [v1, v1, v1], "action": "mark_watched"})
        assert r_bulk.status_code == 200
        assert r_bulk.json()["updated"] == 1

        # list_sources excludes is_missing=1 from unreadable_count
        r_src = client.get("/api/sources")
        assert r_src.status_code == 200
        assert r_src.json()["sources"][0]["unreadable_count"] == 1
    finally:
        rt.shutdown()


def test_duplicates_does_not_persist_stale_hash_on_read_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = ProfileDatabase("default", tmp_path / "dups.db", encrypted=False)
    f1 = tmp_path / "dup1.mp4"
    f2 = tmp_path / "dup2.mp4"
    f1.write_bytes(b"hello world 1")
    f2.write_bytes(b"hello world 2")
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        v1 = _seed_video(
            conn, sid, str(f1), "dup1.mp4",
            size_bytes=f1.stat().st_size,
            mtime_ns=200,
            quick_hash="new_qh",
            full_sha256="STALE_OLD_SHA",
            perceptual_sig_json="[1,2,3]",
            fingerprint_sig="13:100:old_qh",
        )
        _seed_video(
            conn, sid, str(f2), "dup2.mp4",
            size_bytes=f2.stat().st_size,
            mtime_ns=200,
            quick_hash="new_qh2",
        )

    monkeypatch.setattr("framekeep.duplicates.compute_full_sha256", lambda _p: (_ for _ in ()).throw(OSError("disk error")))
    monkeypatch.setattr("framekeep.duplicates.compute_video_perceptual_sig", lambda _p, _d: [])

    try:
        index_duplicates(db)
        with db.read() as conn:
            row = conn.execute("SELECT full_sha256, perceptual_sig_json, fingerprint_sig FROM videos WHERE id = ?", (v1,)).fetchone()
        assert row["full_sha256"] is None
        assert row["perceptual_sig_json"] is None
        assert row["fingerprint_sig"] is None
    finally:
        db.close()


def test_batched_burst_tracklet_propagates_post_cut_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round-2 regression: after a cut on b1, frame b2 matching b1 must inherit b1's NEW tracklet_id."""
    cfg = ConfigStore(tmp_path / "cfg_burst")
    cfg.update_ai(enable_temporal_tracklets=True)
    db = ProfileDatabase("default", tmp_path / "burst.db", encrypted=False)
    vid_file = tmp_path / "burst.mp4"
    vid_file.write_bytes(b"fake")
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(vid_file), "burst.mp4", duration=200.0)
        vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())

    # 3 burst frames at same bbox: SFace similar enough to link tentatively (~0.60, below DEDUP_SHOT_COSINE=0.96),
    # while w600k cuts on b1 then matches b1 on b2.
    s_base = _unit(1, 128)
    s_orth1 = _unit(2, 128)
    s_orth1 = s_orth1 - float(np.dot(s_orth1, s_base)) * s_base
    s_orth1 = s_orth1 / (float(np.linalg.norm(s_orth1)) + 1e-8)
    s_orth2 = _unit(3, 128)
    s_orth2 = s_orth2 - float(np.dot(s_orth2, s_base)) * s_base
    s_orth2 = s_orth2 / (float(np.linalg.norm(s_orth2)) + 1e-8)
    s_burst = [
        s_base,
        (0.65 * s_base + 0.76 * s_orth1).astype(np.float32),
        (0.65 * s_base + 0.76 * s_orth2).astype(np.float32),
    ]
    w_pre = _unit(100, 512)
    w_post = _unit(200, 512)
    seq_idx = {"i": 0}
    w_by_crop_id = {}

    class _FakeBurstEngine:
        detector_kind = "scrfd"

        def _ensemble_enabled(self) -> bool:
            return True

        def _ensure_occluder(self):
            return None

        def _ensure_role(self):
            return None

        def detect_faces(self, _bgr, score_threshold: float = 0.7, allow_rotated: bool = True):
            lm = np.array([[100, 100], [160, 100], [130, 130], [105, 160], [155, 160]], dtype=np.float32)
            return [DetectedFace(x=60, y=50, w=120, h=140, score=0.95, landmarks=lm, raw_row=np.zeros(15, dtype=np.float32), sharpness=45.0, yaw_est=0.05, pitch_est=0.02)]

        def align_and_embed(self, _bgr, _face):
            idx = seq_idx["i"]
            seq_idx["i"] += 1
            crop = np.full((112, 112, 3), idx % 250, dtype=np.uint8)
            w_by_crop_id[idx % 250] = w_pre if idx == 0 else w_post
            s_vec = s_burst[idx] if idx < len(s_burst) else _unit(50 + idx, 128)
            return crop, s_vec / (float(np.linalg.norm(s_vec)) + 1e-8)

        def embed_ensemble_batch(self, crops_bgr, **_kwargs):
            return [
                {
                    "w600k": w_by_crop_id[int(c[0, 0, 0])],
                    "adaface": None,
                    "aux_embedding": None,
                    "aux_model_id": None,
                    "occlusion_score": 0.9,
                    "fiqa_quality": 0.85,
                    "female_prob": 0.9,
                }
                for c in crops_bgr
            ]

    frame_counter = {"n": 0}

    class _BurstCap:
        def __init__(self, *_a, **_kw):
            pass

        def isOpened(self) -> bool:
            return True

        def get(self, *_a):
            return 0.0

        def set(self, *_a):
            return True

        def read(self):
            frame_counter["n"] += 1
            # Return non-dark/non-blurry textured frame only for the first 3 burst frames (idx=0)
            if frame_counter["n"] <= 3:
                rng = np.random.default_rng(frame_counter["n"])
                return True, rng.integers(80, 180, size=(320, 320, 3), dtype=np.uint8)
            return False, None

        def release(self):
            pass

    monkeypatch.setattr("framekeep.grouping.cv2.VideoCapture", _BurstCap)
    monkeypatch.setattr("framekeep.grouping.extract_frame_hwaccel", lambda *_a, **_kw: (None, "none"))
    monkeypatch.setattr("framekeep.grouping._extract_frame_ffmpeg", lambda *_a, **_kw: None)
    monkeypatch.setattr("framekeep.grouping.frame_is_dark_or_blurry", lambda _f: False)

    try:
        scan_video_faces(
            db=db,
            config_store=cfg,
            face_engine=_FakeBurstEngine(),
            profile="default",
            preview_key=None,
            video_row=vrow,
            force=True,
        )
        with db.read() as conn:
            rows = conn.execute(
                "SELECT frame_key, tracklet_id FROM face_observations WHERE video_id = ? ORDER BY frame_key",
                (vid,),
            ).fetchall()
        by_fk = {r["frame_key"]: r["tracklet_id"] for r in rows}
        t0 = by_fk[f"v{vid}:f0"]
        t1 = by_fk[f"v{vid}:f0_b1"]
        t2 = by_fk[f"v{vid}:f0_b2"]
        assert t1 != t0
        assert t2 == t1
    finally:
        db.close()


def test_scanner_incremental_detects_sidecar_mtime_and_stale_metadata_tag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round-2 regression: same-size sidecar mtime change & removed metadata tag must trigger sync."""
    from framekeep.scanner import scan_sources
    from framekeep.thumbnails import FaceEngine

    src_dir = tmp_path / "src"
    sub_dir = src_dir / "POV"
    sub_dir.mkdir(parents=True)
    vid_file = sub_dir / "clip_one.mp4"
    vid_file.write_bytes(b"0" * 4096)
    sidecar = sub_dir / "clip_one-cover.jpg"
    Image.new("RGB", (64, 64), (20, 40, 60)).save(sidecar, format="JPEG")

    cfg = ConfigStore(tmp_path / "cfg_scan_r2")
    db = ProfileDatabase("default", tmp_path / "scan_r2.db", encrypted=False)
    with db.tx() as conn:
        conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'src', 'online', ?)", (str(src_dir), time.time()))

    fake_probe = SimpleNamespace(
        status="ok", error=None, duration=180.0, width=1280, height=720,
        fps=30.0, bitrate=1000000, video_codec="h264", audio_codec="aac",
    )
    monkeypatch.setattr("framekeep.scanner.probe_video", lambda _p: fake_probe)

    try:
        fe = FaceEngine(cfg)
        scan_sources(db=db, config_store=cfg, face_engine=fe, profile="default", preview_key=None, mode="incremental", generate_thumbs=False)
        with db.read() as conn:
            sc_row = conn.execute("SELECT mtime_ns, size_bytes FROM video_sidecars").fetchone()
            assert sc_row is not None
            old_mtime = int(sc_row["mtime_ns"])

        # Same byte size, strictly newer mtime_ns
        import os
        new_ns = old_mtime + 2_000_000_000
        os.utime(sidecar, ns=(new_ns, new_ns))

        res2 = scan_sources(db=db, config_store=cfg, face_engine=fe, profile="default", preview_key=None, mode="incremental", generate_thumbs=False)
        assert res2["sidecars_updated"] == 1
        with db.read() as conn:
            assert int(conn.execute("SELECT mtime_ns FROM video_sidecars").fetchone()["mtime_ns"]) == new_ns

        # Move clip out of POV folder -> planned_relink should clear stale metadata tag 'pov'
        moved = src_dir / "clip_one.mp4"
        vid_file.rename(moved)
        res3 = scan_sources(db=db, config_store=cfg, face_engine=fe, profile="default", preview_key=None, mode="incremental", generate_thumbs=False)
        assert res3["relinked"] == 1
        with db.read() as conn:
            meta_tags = [r["tag"] for r in conn.execute("SELECT tag FROM video_tags WHERE source = 'metadata' AND status = 'applied'").fetchall()]
        assert "pov" not in meta_tags
    finally:
        db.close()


def test_model_registry_accepts_non_bundled_upstream_override_and_atomic_update(tmp_path: Path) -> None:
    """Round-2 regression: non-bundled packs with upstream_override=True must pass inspect_pack()."""
    import hashlib
    from framekeep.models_registry import PACKS_BY_ID, ModelRegistry

    cfg = ConfigStore(tmp_path / "cfg_reg")
    model_dir = cfg.model_dir()
    pack = PACKS_BY_ID["adaface-ir101"]
    pack_dir = model_dir / pack.id
    pack_dir.mkdir(parents=True, exist_ok=True)
    fspec = pack.files[0]
    fpath = pack_dir / fspec.filename
    payload = b"X" * max(fspec.min_size_bytes, 1024)
    # Write a file slightly different in size than pinned size_bytes if min_size_bytes allows
    if len(payload) == fspec.size_bytes:
        payload += b"Y"
    fpath.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    reg = ModelRegistry(cfg)
    reg.update_manifest(lambda m: (m.__setitem__(pack.id, {
        "version": pack.version,
        "files": {fspec.filename: {"size": len(payload), "sha256": digest, "upstream_override": True, "path": str(fpath.resolve())}},
    }) or True))

    info = reg.inspect_pack(pack.id, verify_hash=True)
    assert info["ready"] is True
    assert info["state"] == "Ready"
