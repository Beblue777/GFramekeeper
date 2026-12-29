"""GFramekeep 1.0.4 Face Scanning & Actress Auto-Grouping audit regression & benchmark tests."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from framekeep import APP_VERSION, SCHEMA_VERSION
from framekeep.api import FramekeepRuntime
from framekeep.config import ConfigStore
from framekeep.db import ProfileDatabase
from framekeep.grouping import (
    FACE_DETECTOR_SCAN_REV,
    GroupProfile,
    _audit_and_separate_misgrouped_videos,
    _compute_coherent_buckets,
    _consolidate_per_video_saved_evidence,
    _recompute_primary_actresses,
    _retrieve_candidates_0153,
    cluster_face_groups_0153,
    compute_filename_pair_clue,
    extract_filename_sequence_signature,
    merge_actress_records,
    scan_video_faces,
)
from framekeep.models_registry import ModelRegistry
from framekeep.thumbnails import (
    DetectedFace,
    FaceEngine,
    _crop_role_context,
    _estimate_roll_aligned_pose,
    _get_xseg_oval_mask,
    _rotate_image_expanded,
    _snap_counter_rotation_angle,
    _warp_xseg_context_crop,
    generate_ai_cover_for_video,
    sync_video_sidecars,
)
from framekeep.vision_ai import (
    MultiModelVisionReviewer,
    _parse_face_verdict,
    build_face_montage_bgr,
)


def _unit(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / (float(np.linalg.norm(v)) + 1e-8)


def _near(base: np.ndarray, seed: int, noise: float = 0.08) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = base + noise * rng.standard_normal(base.shape[0]).astype(np.float32)
    return v / (float(np.linalg.norm(v)) + 1e-8)


def _orth(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v = b - float(np.dot(a, b)) * a
    return v / (float(np.linalg.norm(v)) + 1e-8)


def _seed_source(db: ProfileDatabase, path: str, name: str = "Src") -> int:
    now = time.time()
    with db.tx() as conn:
        cur = conn.execute(
            "INSERT INTO sources (path, name, status, created_at) VALUES (?, ?, 'online', ?)",
            (path, name, now),
        )
        return int(cur.lastrowid)


def _seed_video(
    db: ProfileDatabase,
    source_id: int,
    path: str,
    *,
    duration: float = 240.0,
    size_bytes: int = 10_000,
    mtime_ns: int = 100,
    quick_hash: str = "qh",
    thumbnail_rel: str | None = None,
    still_path: str | None = None,
    sheet_path: str | None = None,
    sheet_meta_json: str | None = None,
    face_scanned_sig: str | None = None,
    primary_actress_id: int | None = None,
    primary_actress_locked: int = 0,
) -> int:
    now = time.time()
    fn = Path(path).name
    with db.tx() as conn:
        cur = conn.execute(
            """
            INSERT INTO videos (
                source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                duration, width, height, probe_status, is_missing,
                thumbnail_rel, still_path, sheet_path, sheet_meta_json,
                face_scanned_sig, primary_actress_id, primary_actress_locked,
                added_at, updated_at
            ) VALUES (?, ?, ?, ?, 'mp4', ?, ?, ?, ?, 1280, 720, 'ok', 0, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source_id, path, fn, Path(path).stem, size_bytes, mtime_ns, quick_hash,
                duration, thumbnail_rel, still_path, sheet_path, sheet_meta_json,
                face_scanned_sig, primary_actress_id, primary_actress_locked, now, now,
            ),
        )
        return int(cur.lastrowid)


def _seed_actress(
    db: ProfileDatabase,
    *,
    name: str | None = None,
    is_named: int = 0,
    is_favorite: int = 0,
    cover_rel: str | None = None,
    cover_source: str = "scan",
    cover_locked: int = 0,
    female_prob: float | None = None,
) -> int:
    now = time.time()
    with db.tx() as conn:
        cur = conn.execute(
            """
            INSERT INTO actresses (
                name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked,
                female_prob, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (name, is_named, is_favorite, cover_rel, cover_source, cover_locked, female_prob, now, now),
        )
        return int(cur.lastrowid)


def _seed_obs(
    db: ProfileDatabase,
    video_id: int,
    actress_id: int,
    emb: np.ndarray,
    *,
    source_kind: str = "frame",
    frame_key: str = "v1:f0",
    det_score: float = 0.90,
    sharpness: float = 50.0,
    occlusion_score: float | None = 0.92,
    female_prob: float | None = 0.90,
    detector_kind: str = "scrfd",
    eligible_cross_video: int = 1,
    w600k: np.ndarray | None = None,
    adaface: np.ndarray | None = None,
    crop_asset_rel: str | None = None,
) -> int:
    now = time.time()
    with db.tx() as conn:
        cur = conn.execute(
            """
            INSERT INTO face_observations (
                video_id, actress_id, source_kind, source_ref, frame_key,
                crop_asset_rel, bbox_json, det_score, sharpness, pose_yaw, pose_pitch,
                embedding, emb_w600k, emb_adaface, occlusion_score, female_prob,
                detector_kind, within_video_margin, eligible_cross_video, created_at
            ) VALUES (?, ?, ?, 'ref', ?, ?, '[0,0,100,100]', ?, ?, 0.0, 0.0, ?, ?, ?, ?, ?, ?, 1.0, ?, ?)
            """,
            (
                video_id, actress_id, source_kind, frame_key, crop_asset_rel,
                det_score, sharpness,
                emb.astype(np.float32).tobytes(),
                w600k.astype(np.float32).tobytes() if w600k is not None else None,
                adaface.astype(np.float32).tobytes() if adaface is not None else None,
                occlusion_score, female_prob, detector_kind, eligible_cross_video, now,
            ),
        )
        return int(cur.lastrowid)


# 1. Schema v11 migration & multi-video actress_exclusions
def test_schema_v11_migration_and_multivideo_exclusions(tmp_path: Path):
    assert APP_VERSION == "1.0.8"
    assert SCHEMA_VERSION == 17

    # Create a real v10 database by opening ProfileDatabase, rolling back migration 11 to v10 layout, then re-opening
    db_path = tmp_path / "legacy_v10.db"
    pdb_init = ProfileDatabase("default", db_path, encrypted=False)
    pdb_init.close()

    raw = sqlite3.connect(str(db_path))
    raw.execute("INSERT INTO actresses (id, name, is_named, created_at, updated_at) VALUES (1, 'A', 0, 100.0, 100.0)")
    raw.execute("INSERT INTO actresses (id, name, is_named, created_at, updated_at) VALUES (2, 'B', 0, 100.0, 100.0)")
    raw.execute("DELETE FROM schema_migrations WHERE version >= 11")
    video_cols = {str(r[1]) for r in raw.execute("PRAGMA table_info(videos)").fetchall()}
    if "playback_position_sec" in video_cols:
        raw.execute("DROP INDEX IF EXISTS idx_videos_continue_watching")
        raw.execute("ALTER TABLE videos DROP COLUMN playback_position_sec")
    if "playback_updated_at" in video_cols:
        raw.execute("ALTER TABLE videos DROP COLUMN playback_updated_at")
    raw.execute("DROP TABLE actress_exclusions")
    raw.execute(
        """
        CREATE TABLE actress_exclusions (
            actress_a INTEGER NOT NULL,
            actress_b INTEGER NOT NULL,
            reason TEXT NOT NULL,
            video_id INTEGER,
            created_at REAL NOT NULL,
            PRIMARY KEY (actress_a, actress_b, reason)
        )
        """
    )
    raw.execute("CREATE INDEX IF NOT EXISTS idx_face_obs_video ON face_observations(video_id)")
    raw.execute("DROP INDEX IF EXISTS idx_appearances_actress")
    raw.execute("DROP INDEX IF EXISTS idx_exclusions_b")
    raw.execute("DROP INDEX IF EXISTS idx_exclusions_reason_video")
    raw.execute("INSERT INTO actress_exclusions VALUES (1, 2, 'same_frame', 10, 100.0)")
    raw.execute("INSERT INTO actress_exclusions VALUES (1, 2, 'manual_separation', NULL, 101.0)")
    raw.commit()
    raw.close()

    pdb = ProfileDatabase("default", db_path, encrypted=False)
    try:
        with pdb.tx() as conn:
            ver = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
            assert ver == 17
            conn.execute("INSERT INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (1, 2, 'same_frame', 20, 102.0)")
            # Rescanning video 10 clears only video 10's same_frame row, keeping video 20 and manual_separation
            conn.execute("DELETE FROM actress_exclusions WHERE reason = 'same_frame' AND video_id = 10")
            rows = conn.execute(
                "SELECT actress_a, actress_b, reason, video_id FROM actress_exclusions ORDER BY reason, video_id"
            ).fetchall()
            assert [(r["reason"], r["video_id"]) for r in rows] == [
                ("manual_separation", 0),
                ("same_frame", 20),
            ]
            idx_names = {
                str(r["name"])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
            }
            assert "idx_face_obs_video" not in idx_names
            assert "idx_appearances_actress" in idx_names
            assert "idx_exclusions_b" in idx_names
            assert "idx_exclusions_reason_video" in idx_names
    finally:
        pdb.close()


# 2. ORT SFace parity vs OpenCV FaceRecognizerSF & CPU-only genderage + batched role/occlusion
def test_ort_sface_parity_and_cpu_genderage(tmp_path: Path):
    bundled = Path(__file__).resolve().parents[2] / "models_bundled"
    sface_onnx = bundled / "yunet-sface" / "face_recognition_sface_2021dec.onnx"
    if not sface_onnx.is_file():
        pytest.skip("Bundled SFace ONNX not present")

    cs = ConfigStore(tmp_path / "cfg")
    reg = ModelRegistry(cs)
    fe = FaceEngine(reg)
    ort_sess = fe._ensure_sface_ort()
    assert ort_sess is not None

    rng = np.random.default_rng(7)
    crop = rng.integers(0, 255, size=(112, 112, 3), dtype=np.uint8)
    # Compare ORT SFace vs OpenCV FaceRecognizerSF directly
    cv_rec = cv2.FaceRecognizerSF.create(str(sface_onnx), "")
    cv_feat = np.asarray(cv_rec.feature(crop), dtype=np.float32).reshape(-1)
    cv_feat = cv_feat / (float(np.linalg.norm(cv_feat)) + 1e-8)

    in_name = ort_sess.get_inputs()[0].name
    blob = np.transpose(crop[:, :, ::-1].astype(np.float32), (2, 0, 1))[None, :, :, :]
    ort_feat = np.asarray(ort_sess.run(None, {in_name: blob})[0], dtype=np.float32).reshape(-1)
    ort_feat = ort_feat / (float(np.linalg.norm(ort_feat)) + 1e-8)
    assert float(np.dot(cv_feat, ort_feat)) > 0.9999

    role_sess = fe._ensure_role()
    if role_sess is not None:
        assert "CPUExecutionProvider" in role_sess.get_providers()
        assert role_sess.get_providers()[0] == "CPUExecutionProvider"
        probs = fe.estimate_female_prob_batch([crop, crop])
        assert len(probs) == 2
        assert all(p is None or (0.0 <= p <= 1.0) for p in probs)


# 3. Rotated face detection helpers & pose estimation
def test_rotated_pose_and_counter_rotation_helpers():
    # True +90° clockwise rotated face in image coordinates (eyes stacked vertically, nose/mouth to -X)
    lm_90 = [
        (50.0, 30.0),  # left eye
        (50.0, 70.0),  # right eye
        (32.5, 50.0),  # nose (halfway between eyes and mouth)
        (15.0, 38.0),  # left mouth
        (15.0, 62.0),  # right mouth
    ]
    yaw, pitch, roll = _estimate_roll_aligned_pose(lm_90)
    assert abs(roll) > 80.0
    assert abs(yaw) < 0.25
    assert abs(pitch) < 0.25
    snap = _snap_counter_rotation_angle(roll)
    assert abs(snap) in (90, 40, 180)

    img = np.zeros((100, 200, 3), dtype=np.uint8)
    rot, _M = _rotate_image_expanded(img, 90.0)
    assert rot.shape[0] >= 200 and rot.shape[1] >= 100


# 4. Elliptical oval mask + 1.56x XSeg context warp & occluder batch
def test_xseg_oval_mask_and_context_warp(tmp_path: Path):
    m1 = _get_xseg_oval_mask(256, 256)
    m2 = _get_xseg_oval_mask(256, 256)
    assert m1 is m2  # cached
    assert m1[128, 128] > 0.5
    assert m1[0, 0] == 0.0

    frame = np.full((300, 300, 3), 120, dtype=np.uint8)
    lm = [(120.0, 120.0), (180.0, 120.0), (150.0, 150.0), (128.0, 182.0), (172.0, 182.0)]
    face = DetectedFace(x=100, y=90, w=100, h=120, score=0.95, landmarks=lm, sharpness=80.0, yaw_est=0.0, pitch_est=0.0, raw_row=np.zeros(15, dtype=np.float32))
    ctx = _warp_xseg_context_crop(frame, face.landmarks, out_size=256)
    assert ctx is not None and ctx.shape == (256, 256, 3)
    rctx = _crop_role_context(frame, face, out_size=96)
    assert rctx is not None and rctx.shape == (96, 96, 3)


# 5. CLIP scene AI cover + stale sheet_meta_json clearing on replace/removal
def test_ai_cover_uses_clip_scene_and_sidecar_clears_stale_sheet_meta(tmp_path: Path):
    cs = ConfigStore(tmp_path / "cfg")
    db = ProfileDatabase("default", cs.profile_dir("default") / "catalogue.db", encrypted=False)
    try:
        vdir = tmp_path / "videos"
        vdir.mkdir()
        vp = vdir / "clip01.mp4"
        vp.write_bytes(b"fake")
        sheet_p = vdir / "clip01_sheet.jpg"
        cv2.imwrite(str(sheet_p), np.full((120, 160, 3), 80, dtype=np.uint8))

        sid = _seed_source(db, str(vdir))
        vid = _seed_video(
            db, sid, str(vp),
            sheet_path=str(sheet_p),
            sheet_meta_json=json.dumps({"cols": 3, "rows": 2}),
        )
        aid = _seed_actress(db)
        _seed_obs(db, vid, aid, _unit(1), source_kind="sheet_tile", frame_key=f"v{vid}:sheet:r0c0")

        # Remove sheet file and sync sidecars -> clears sheet_meta_json & sheet_tile obs
        sheet_p.unlink()
        with db.tx() as conn:
            sync_video_sidecars(conn, vid, vp, profile_dir=cs.profile_dir("default"))
            after = conn.execute("SELECT sheet_path, sheet_meta_json FROM videos WHERE id = ?", (vid,)).fetchone()
            assert after["sheet_path"] is None
            assert after["sheet_meta_json"] is None
            cnt = conn.execute("SELECT COUNT(*) FROM face_observations WHERE video_id = ? AND source_kind = 'sheet_tile'", (vid,)).fetchone()[0]
            assert cnt == 0

        # Verify generate_ai_cover_for_video calls embed_clip_scene (NOT ArcFace face encoder)
        fake_fe = MagicMock()
        fake_fe.detect_faces.return_value = []
        fake_fe.embed_clip_scene.return_value = (_unit(9, 512), "clip-vit-b32")
        fake_frame = np.full((240, 320, 3), 140, dtype=np.uint8)
        with db.read() as conn:
            vrow_cover = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())
        with pytest.MonkeyPatch.context() as mp:
            import framekeep.thumbnails as th_mod
            mp.setattr(th_mod, "extract_frames_batch", lambda vp, ts_list: [fake_frame for _ in ts_list])
            res = generate_ai_cover_for_video(
                db=db, config_store=cs, profile="default", preview_key=None,
                video_row=vrow_cover, face_engine=fake_fe,
            )
            assert fake_fe.embed_clip_scene.call_count >= 1
            assert res.get("still_path") or res.get("cover_rel")
    finally:
        db.close()


# 6. _recompute_primary_actresses thumbnail INSTR('_b') fix, scoped recompute, eligible filter & API checks
def test_recompute_primary_instr_bugfix_and_api_checks(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        vdir = tmp_path / "vids"
        vdir.mkdir()
        sid = _seed_source(db, str(vdir))
        vid = _seed_video(db, sid, str(vdir / "v1.mp4"))
        aid_thumb = _seed_actress(db, female_prob=0.9)
        aid_frame = _seed_actress(db, female_prob=0.9)
        aid_unelig = _seed_actress(db, female_prob=0.9)

        # Thumbnail frame_key "v1:thumb" contains "mb" which previously triggered LIKE '%_b%' (0.525x instead of 1.5x)!
        _seed_obs(db, vid, aid_thumb, _unit(1), source_kind="thumbnail", frame_key=f"v{vid}:thumb", det_score=0.90)
        # Single burst frame "_b1" gets 0.35x, normal frame gets 1.0x -> 1.35 * 0.90 = 1.215 < 1.5 * 0.90 = 1.35
        _seed_obs(db, vid, aid_frame, _unit(2), source_kind="frame", frame_key=f"v{vid}:f0", det_score=0.90)
        _seed_obs(db, vid, aid_frame, _unit(2), source_kind="frame", frame_key=f"v{vid}:f0_b1", det_score=0.90)
        # High-weight ineligible sheet observation must not beat eligible observations
        for k in range(5):
            _seed_obs(db, vid, aid_unelig, _unit(3), source_kind="sheet_tile", frame_key=f"v{vid}:s{k}", eligible_cross_video=0)

        with db.tx() as conn:
            cnt = _recompute_primary_actresses(conn, filter_male_costars=True, video_ids={vid}, actress_ids={aid_thumb, aid_frame, aid_unelig})
            assert cnt == 1
            p_aid = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (vid,)).fetchone()[0]
            assert p_aid == aid_thumb

        client = TestClient(rt.app)
        # Invalid source_id returns 404
        r404 = client.post("/api/faces/scan-folder", json={"source_id": 99999, "blocking": True})
        assert r404.status_code == 404

        # Toggling filter_male_costars recomputes primary actresses
        aid_male = _seed_actress(db, female_prob=0.10)
        vid2 = _seed_video(db, sid, str(vdir / "v2.mp4"))
        for k in range(4):
            _seed_obs(db, vid2, aid_male, _unit(4), source_kind="frame", frame_key=f"v{vid2}:f{k}", female_prob=0.10, det_score=0.95)
        _seed_obs(db, vid2, aid_thumb, _unit(1), source_kind="frame", frame_key=f"v{vid2}:f9", female_prob=0.92, det_score=0.95)
        r_on = client.put("/api/ai/settings", json={"filter_male_costars": True})
        assert r_on.status_code == 200
        with db.read() as conn:
            assert conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (vid2,)).fetchone()[0] == aid_thumb
        r_off = client.put("/api/ai/settings", json={"filter_male_costars": False})
        assert r_off.status_code == 200
        with db.read() as conn:
            assert conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (vid2,)).fetchone()[0] == aid_male
    finally:
        rt.shutdown()


# 7. scan_video_faces offline online_sig preservation, centroid-matched locked rescan & sheet_only
def test_scan_video_faces_offline_sig_and_sheet_only(tmp_path: Path):
    cs = ConfigStore(tmp_path / "cfg")
    db = ProfileDatabase("default", cs.profile_dir("default") / "catalogue.db", encrypted=False)
    try:
        vdir = tmp_path / "offline_vids"
        vdir.mkdir()
        fake_path = vdir / "missing.mp4"
        sid = _seed_source(db, str(vdir))
        det_mode = "yunet"
        allow_rot = int(bool(getattr(cs.config.ai, "enable_rotated_face_detection", True)))
        use_trk = int(bool(getattr(cs.config.ai, "enable_temporal_tracklets", True)))
        online_sig = f"10000:100:qh:m={det_mode}:r={allow_rot}:tr={use_trk}:{FACE_DETECTOR_SCAN_REV}"
        vid = _seed_video(db, sid, str(fake_path), face_scanned_sig=online_sig)

        stub_fe = SimpleNamespace(detector_kind="yunet", detect_faces=lambda *a, **kw: [])
        res = scan_video_faces(
            db=db, config_store=cs, face_engine=stub_fe,
            profile="default", preview_key=None,
            video_row=dict(db.read().__enter__().execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone()),
        )
        assert res["skipped"] is True
        with db.read() as conn:
            assert conn.execute("SELECT face_scanned_sig FROM videos WHERE id = ?", (vid,)).fetchone()[0] == online_sig

        # Sheet-only fast path preserves core actress_id & persists same_frame exclusion
        sheet_p = vdir / "missing_sheet.jpg"
        rng_sh = np.random.default_rng(77)
        sheet_img = rng_sh.integers(40, 220, size=(240, 320, 3), dtype=np.uint8)
        cv2.imwrite(str(sheet_p), sheet_img)
        sheet_meta = json.dumps({"cols": 2, "tile_w": 160, "tile_h": 240, "panel_count": 2, "header_h": 0, "caption_h": 0, "padding": 0})
        with db.tx() as conn:
            conn.execute("UPDATE videos SET sheet_path = ?, sheet_meta_json = ? WHERE id = ?", (str(sheet_p), sheet_meta, vid))
        aid_core = _seed_actress(db, name="Alice", is_named=1, female_prob=0.9)
        emb_a = _unit(11)
        emb_b = _orth(emb_a, _unit(12))
        _seed_obs(db, vid, aid_core, emb_a, source_kind="frame", frame_key=f"v{vid}:f0")
        # The shared video frame was dropped by the exemplar cap. A sheet
        # refresh must keep its exclusion while retiring the old sheet pair.
        retained = _seed_actress(db)
        replaced = _seed_actress(db, is_named=1, name="Old sheet")
        _seed_obs(db, vid, retained, _unit(13), frame_key=f"v{vid}:f1")
        _seed_obs(db, vid, replaced, _unit(14), source_kind="sheet_tile", frame_key=f"v{vid}:sheet:old")
        with db.tx() as conn:
            conn.executemany("INSERT INTO actress_exclusions VALUES (?, ?, 'same_frame', ?, ?)",
                             [(aid_core, other, vid, time.time()) for other in (retained, replaced)])

        lm = [(20.0, 20.0), (50.0, 20.0), (35.0, 38.0), (24.0, 52.0), (46.0, 52.0)]
        f1 = DetectedFace(x=10, y=10, w=50, h=55, score=0.95, landmarks=lm, sharpness=80.0, yaw_est=0.0, pitch_est=0.0, raw_row=np.zeros(15, dtype=np.float32))
        f2 = DetectedFace(x=90, y=10, w=50, h=55, score=0.95, landmarks=lm, sharpness=80.0, yaw_est=0.0, pitch_est=0.0, raw_row=np.zeros(15, dtype=np.float32))
        calls = {"idx": 0}

        def _fake_align(_bgr, face):
            calls["idx"] += 1
            crop = np.full((112, 112, 3), 120, dtype=np.uint8)
            return crop, (emb_a if face.x < 50 else emb_b)

        sheet_fe = SimpleNamespace(
            detector_kind="yunet",
            detect_faces=lambda *a, **kw: [f1, f2],
            align_and_embed=_fake_align,
        )
        with db.read() as conn:
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())
        res_so = scan_video_faces(
            db=db, config_store=cs, face_engine=sheet_fe,
            profile="default", preview_key=None, video_row=vrow,
        )
        assert res_so.get("sheet_only") is True
        with db.read() as conn:
            # Core obs still belongs to Alice
            core_ids = {r[0] for r in conn.execute("SELECT actress_id FROM face_observations WHERE video_id = ? AND source_kind = 'frame'", (vid,))}
            assert core_ids == {aid_core, retained}
            pairs = {tuple(r) for r in conn.execute("SELECT actress_a, actress_b FROM actress_exclusions WHERE reason = 'same_frame' AND video_id = ?", (vid,))}
            assert (aid_core, retained) in pairs
            assert (aid_core, replaced) not in pairs
            assert any(a == aid_core and b not in (retained, replaced) for a, b in pairs)
    finally:
        db.close()


# 8. 16-exemplar self-owner masking in exact & contiguous BLAS-3 IVF retrieval
def test_self_exemplar_masking_exact_and_ivf():
    rng = np.random.default_rng(123)
    base_a = _unit(101)
    base_b = _unit(102)
    # 16 nearly identical self-exemplars for group 0 and 16 for group 1 (plus a pair of close cross-group views)
    embs_0 = np.stack([_near(base_a, 1000 + i, 0.01) for i in range(16)], axis=0)
    embs_1 = np.stack([_near(base_a, 2000 + i, 0.05) for i in range(16)], axis=0)
    groups = [
        GroupProfile(group_id=1, embeddings=embs_0, qualities=np.ones(16, dtype=np.float32)),
        GroupProfile(group_id=2, embeddings=embs_1, qualities=np.ones(16, dtype=np.float32)),
        GroupProfile(group_id=3, embeddings=np.stack([base_b], axis=0), qualities=np.ones(1, dtype=np.float32)),
    ]
    cands = _retrieve_candidates_0153(groups, alt_pose_topk=4, cand_floor=0.30)
    assert 1 in cands.get(0, {})
    assert 0 in cands.get(1, {})

    # IVF path (m > 2500): 200 groups * 14 exemplars = 2800 exemplars; planted close pair (0, 1)
    ivf_groups: list[GroupProfile] = []
    for g in range(200):
        b = base_a if g in (0, 1) else _unit(5000 + g)
        noise = 0.01 if g in (0, 1) else 0.02
        e_mat = np.stack([_near(b, 10000 + g * 20 + k, noise) for k in range(14)], axis=0)
        ivf_groups.append(GroupProfile(group_id=g + 1, embeddings=e_mat, qualities=np.ones(14, dtype=np.float32)))
    cands_ivf = _retrieve_candidates_0153(ivf_groups, alt_pose_topk=4, cand_floor=0.35)
    assert 1 in cands_ivf.get(0, {})
    assert 0 in cands_ivf.get(1, {})


# 9. Multi-actress studio folder rejection & single-video unknown studio cross_folder_label block
def test_multi_actress_studio_folder_rejected_and_cross_folder_label_blocked():
    va = _unit(301)
    vb = _orth(va, _unit(302))
    studio_dir = r"c:\media\unknownstudio"
    groups = [
        GroupProfile(1, np.stack([va]), np.ones(1, np.float32), video_entries=((studio_dir, "vid_a1.mp4"),)),
        GroupProfile(2, np.stack([_near(va, 303, 0.03)]), np.ones(1, np.float32), video_entries=((studio_dir, "vid_a2.mp4"),)),
        GroupProfile(3, np.stack([vb]), np.ones(1, np.float32), video_entries=((studio_dir, "vid_b1.mp4"),)),
        GroupProfile(4, np.stack([_near(vb, 304, 0.03)]), np.ones(1, np.float32), video_entries=((studio_dir, "vid_b2.mp4"),)),
    ]
    buckets = _compute_coherent_buckets(groups, lambda a, b: False, source_roots={r"c:\media"})
    assert studio_dir in buckets["rejected_folders"]
    assert studio_dir not in buckets["coherent_folders"]

    # Single-video unknown studio single-token folder cannot trigger cross_folder_label
    g_single = GroupProfile(10, np.stack([va]), np.ones(1, np.float32), video_entries=((r"c:\media\brazzersx", "scene1.mp4"),))
    g_other = GroupProfile(11, np.stack([_near(va, 305, 0.1)]), np.ones(1, np.float32), video_entries=((r"c:\media\other", "brazzersx_scene2.mp4"),))
    clue = compute_filename_pair_clue(g_single, g_other, source_roots={r"c:\media"}, coherent_folders=set(), rejected_folders=set())
    assert clue["cross_folder_label"] is False


# 10. _consolidate_per_video_saved_evidence safety & Step C non-cloning manual_separation
def test_consolidate_safety_and_step_c_no_manual_sep_clone(tmp_path: Path):
    cs = ConfigStore(tmp_path / "cfg")
    db = ProfileDatabase("default", cs.profile_dir("default") / "catalogue.db", encrypted=False)
    try:
        sid = _seed_source(db, str(tmp_path / "v"))
        v1 = _seed_video(db, sid, str(tmp_path / "v" / "v1.mp4"))
        v2 = _seed_video(db, sid, str(tmp_path / "v" / "v2.mp4"))
        v3 = _seed_video(db, sid, str(tmp_path / "v" / "v3.mp4"))
        ea = _unit(401)
        eb = _orth(ea, _unit(402))
        ec = _orth(ea, _orth(eb, _unit(403)))

        # Named actress has v1 (matching ea) and wrongly attached v2 (eb), plus manual_separation against rival
        named_id = _seed_actress(db, name="Clara", is_named=1)
        rival_id = _seed_actress(db, name="Diana", is_named=1)
        _seed_obs(db, v1, named_id, ea, frame_key=f"v{v1}:f0")
        _seed_obs(db, v2, named_id, eb, frame_key=f"v{v2}:f0")
        _seed_obs(db, v3, rival_id, ec, frame_key=f"v{v3}:f0")
        _seed_obs(db, v1, rival_id, _near(ea, 404, 0.02), frame_key=f"v{v1}:f1")
        with db.tx() as conn:
            conn.execute("UPDATE videos SET primary_actress_id = ?, primary_actress_locked = 1 WHERE id = ?", (named_id, v1))
            pa, pb = min(named_id, rival_id), max(named_id, rival_id)
            conn.execute("INSERT INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', 0, ?)", (pa, pb, time.time()))
            # _consolidate_per_video_saved_evidence must NOT merge named actresses sharing a video
            actress_map = {int(r["id"]): dict(r) for r in conn.execute("SELECT * FROM actresses").fetchall()}
            excl = set()
            _consolidate_per_video_saved_evidence(conn, actress_map, excl)
            assert conn.execute("SELECT COUNT(*) FROM actresses").fetchone()[0] == 2

            # Step C ejects v2 into a new unnamed actress WITHOUT cloning manual_separation from named_id
            res = _audit_and_separate_misgrouped_videos(conn)
            assert res["named_ejected"] >= 1
            ejected_aid = conn.execute("SELECT actress_id FROM face_observations WHERE video_id = ?", (v2,)).fetchone()[0]
            assert ejected_aid != named_id
            cloned = conn.execute(
                "SELECT COUNT(*) FROM actress_exclusions WHERE reason = 'manual_separation' AND (actress_a = ? OR actress_b = ?)",
                (ejected_aid, ejected_aid),
            ).fetchone()[0]
            assert cloned == 0
    finally:
        db.close()


# 11. Step B vectorized purity check & outlier-only ejection
def test_step_b_outlier_only_ejection(tmp_path: Path):
    cs = ConfigStore(tmp_path / "cfg")
    db = ProfileDatabase("default", cs.profile_dir("default") / "catalogue.db", encrypted=False)
    try:
        sid = _seed_source(db, str(tmp_path / "v"))
        v1 = _seed_video(db, sid, str(tmp_path / "v" / "a1.mp4"))
        v2 = _seed_video(db, sid, str(tmp_path / "v" / "a2.mp4"))
        v3 = _seed_video(db, sid, str(tmp_path / "v" / "a3.mp4"))
        v4 = _seed_video(db, sid, str(tmp_path / "v" / "bad.mp4"))
        ea = _unit(501)
        eb = _orth(ea, _unit(502))
        aid = _seed_actress(db, cover_rel=f"media/face_crops/crop_v{v4}_g0_1.jpg")
        _seed_obs(db, v1, aid, ea, frame_key=f"v{v1}:f0")
        _seed_obs(db, v2, aid, _near(ea, 503, 0.03), frame_key=f"v{v2}:f0")
        _seed_obs(db, v3, aid, _near(ea, 504, 0.03), frame_key=f"v{v3}:f0")
        _seed_obs(db, v4, aid, eb, frame_key=f"v{v4}:f0")

        with db.tx() as conn:
            res = _audit_and_separate_misgrouped_videos(conn)
            assert res["groups_split"] == 1
            # v1, v2, v3 stay together even though cover pointed to outlier v4!
            kept_aids = {
                conn.execute("SELECT actress_id FROM face_observations WHERE video_id = ?", (v,)).fetchone()[0]
                for v in (v1, v2, v3)
            }
            bad_aid = conn.execute("SELECT actress_id FROM face_observations WHERE video_id = ?", (v4,)).fetchone()[0]
            assert len(kept_aids) == 1
            assert aid in kept_aids
            assert bad_aid != aid
    finally:
        db.close()


# 12. _STUDIO_CODE_RE strips dates and requires >= 3 digits
def test_studio_code_regex_dates_and_min_digits():
    s_date = extract_filename_sequence_signature(r"c:\v", "Scene 2024-05-12 pt-01.mp4")
    assert s_date["release_id"] is None
    s_ep = extract_filename_sequence_signature(r"c:\v", "MyShow ep-12.mp4")
    assert s_ep["release_id"] is None
    s_ok = extract_filename_sequence_signature(r"c:\v", "SSIS-456 uncensored.mp4")
    assert s_ok["release_id"] == "ssis-456"


# 13. Breadth-first VLM batch review, Stage-3 veto, _parse_face_verdict & montage layout
def test_breadth_first_vlm_batch_parse_veto_and_montage(tmp_path: Path):
    assert _parse_face_verdict({"verdict": "SAME PERSON", "confidence": "85%"}) == ("match", 0.85)
    assert _parse_face_verdict({"verdict": "different", "confidence": 92}) == ("no_match", 0.92)
    assert _parse_face_verdict({"verdict": "bogus", "confidence": "nan"}) == ("uncertain", 0.5)
    assert _parse_face_verdict("not a dict") == ("uncertain", 0.5)

    single = np.full((112, 112, 3), 100, dtype=np.uint8)
    m_single = build_face_montage_bgr([single], tile_size=144, label="Person A")
    # Must NOT upscale single 112x112 crop to 384px!
    assert m_single.shape[1] < 200
    assert m_single.shape[0] < 200
    m_2x2 = build_face_montage_bgr([single, single, single, single], tile_size=144, label="Person B")
    assert m_2x2.shape == (144 * 2 + 6 + 22, 144 * 2 + 6, 3)

    cs = ConfigStore(tmp_path / "cfg")
    reg = ModelRegistry(cs)
    stage_order: list[int] = []
    unloaded = {"called": False}

    class FakeBackend:
        def is_runtime_available(self, _d=None):
            return True

        def unload(self):
            unloaded["called"] = True

    reviewer = MultiModelVisionReviewer(reg, backend=FakeBackend())
    reviewer._require_ready_files = lambda _mode: {"f": "p"}  # type: ignore[method-assign]

    def _fake_stage(stage_idx, _files, _prompt, _imgs, _task):
        stage_order.append(stage_idx)
        if stage_idx == 0:
            return {"verdict": "match", "confidence": 0.65}
        if stage_idx == 1:
            return {"verdict": "uncertain", "confidence": 0.55}
        return {"verdict": "no_match", "confidence": 0.90}

    reviewer._call_stage = _fake_stage  # type: ignore[method-assign]
    out = reviewer.review_face_pairs_batch([
        {"crop_a_bgr": single, "crop_b_bgr": single, "sface_cosine": 0.48},
        {"crop_a_bgr": single, "crop_b_bgr": single, "sface_cosine": 0.50},
    ], review_mode="selective")
    assert stage_order == [0, 0, 1, 1, 2, 2]  # Strict breadth-first!
    assert unloaded["called"] is True
    # Stage-3 strong no_match (0.90) vetoes weak earlier votes (max 0.65 < 0.80)
    assert all(r["verdict"] == "no_match" for r in out)


# 14. merge_actress_records preserves absorbed cover_locked when winner is unlocked
def test_merge_actress_records_preserves_absorbed_cover_locked(tmp_path: Path):
    cs = ConfigStore(tmp_path / "cfg")
    db = ProfileDatabase("default", cs.profile_dir("default") / "catalogue.db", encrypted=False)
    try:
        w = _seed_actress(db, cover_rel="media/face_crops/auto.jpg", cover_source="scan", cover_locked=0)
        a = _seed_actress(db, cover_rel="media/face_crops/manual.jpg", cover_source="manual", cover_locked=1)
        with db.tx() as conn:
            res = merge_actress_records(conn, w, a, is_manual=False)
            assert res["merged"] is True
            row = conn.execute("SELECT cover_asset_rel, cover_source, cover_locked FROM actresses WHERE id = ?", (w,)).fetchone()
            assert row["cover_asset_rel"] == "media/face_crops/manual.jpg"
            assert row["cover_source"] == "manual"
            assert row["cover_locked"] == 1
    finally:
        db.close()
