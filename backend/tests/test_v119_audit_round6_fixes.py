"""Regression tests for v1.19 full-stack bug-fix & optimization audit."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from vhotpot.api import VHotpotRuntime
from vhotpot.config import ConfigStore
from vhotpot.crypto import derive_superuser_keys, write_profile_asset
from vhotpot.db import ProfileDatabase
from vhotpot.file_actions import delete_video
from vhotpot.grouping import list_borderline_suggestions, resolve_borderline_suggestion
from vhotpot.grouping_calibration import run_threshold_sweep, save_calibration_label
from vhotpot.thumbnails import FaceEngine


def _unit(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / (float(np.linalg.norm(v)) + 1e-8)


def _with_cos(base: np.ndarray, target_cos: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    orth = rng.standard_normal(base.shape[0]).astype(np.float32)
    orth -= float(np.dot(orth, base)) * base
    orth /= float(np.linalg.norm(orth)) + 1e-8
    v = target_cos * base + float(np.sqrt(max(0.0, 1.0 - target_cos * target_cos))) * orth
    return (v / (float(np.linalg.norm(v)) + 1e-8)).astype(np.float32)


def _insert_source_and_video(conn: Any, vid: int, path: str, *, primary_aid: int | None = None) -> None:
    now = time.time()
    conn.execute(
        "INSERT OR IGNORE INTO sources (id, path, name, status, created_at) VALUES (1, 'C:/media', 'src', 'online', ?)",
        (now,),
    )
    conn.execute(
        """
        INSERT INTO videos (id, source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                            duration, probe_status, is_missing, primary_actress_id, primary_actress_locked,
                            added_at, updated_at)
        VALUES (?, 1, ?, ?, ?, '.mp4', 1000, 1000, ?, 180.0, 'ok', 0, ?, 0, ?, ?)
        """,
        (vid, path, Path(path).name, f"v{vid}", f"qh{vid}", primary_aid, now, now),
    )


def _insert_actress(conn: Any, aid: int, *, female_prob: float | None = 0.9) -> None:
    now = time.time()
    conn.execute(
        """
        INSERT INTO actresses (id, name, is_named, is_favorite, cover_source, cover_locked, female_prob, created_at, updated_at)
        VALUES (?, NULL, 0, 0, 'scan', 0, ?, ?, ?)
        """,
        (aid, female_prob, now, now),
    )


def _insert_obs(
    conn: Any,
    vid: int,
    aid: int,
    emb: np.ndarray,
    *,
    crop_rel: str = "face_crops/c.jpg",
    det_score: float = 0.90,
    female_prob: float | None = 0.9,
) -> None:
    now = time.time()
    conn.execute(
        """
        INSERT INTO face_observations (
            video_id, actress_id, source_kind, source_ref, frame_key,
            crop_asset_rel, bbox_json, det_score, sharpness, pose_yaw, pose_pitch,
            embedding, female_prob, detector_kind, eligible_cross_video, created_at
        ) VALUES (?, ?, 'frame', '10s', ?, ?, '[10,10,80,80]', ?, 40.0, 0.0, 0.0, ?, ?, 'yunet', 1, ?)
        """,
        (vid, aid, f"v{vid}:f0", crop_rel, det_score, emb.astype(np.float32).tobytes(), female_prob, now),
    )


def test_delete_video_unlinks_encrypted_superuser_cache_assets(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path / "data")
    keys = derive_superuser_keys("strong-passphrase-123", bytes(range(16)))
    thumb_rel = "thumbnails/v1_test.jpg"
    crop_rel = "face_crops/v1_crop.jpg"
    written_thumb = write_profile_asset(
        cfg.profile_dir("superuser") / thumb_rel,
        b"fake-jpg",
        profile="superuser",
        preview_key=keys.preview_key,
        aad_label="thumb:1:v1_test.jpg",
    )
    written_crop = write_profile_asset(
        cfg.profile_dir("superuser") / crop_rel,
        b"fake-crop",
        profile="superuser",
        preview_key=keys.preview_key,
        aad_label="crop:v1_crop.jpg",
    )
    assert written_thumb.is_file()
    assert written_crop.is_file()

    db = ProfileDatabase("superuser", tmp_path / "su.db", encrypted=False)
    try:
        with db.tx() as conn:
            _insert_actress(conn, 1)
            _insert_source_and_video(conn, 1, "C:/media/v1.mp4", primary_aid=1)
            conn.execute(
                "UPDATE videos SET thumbnail_rel = ? WHERE id = 1",
                (written_thumb.relative_to(cfg.profile_dir("superuser")).as_posix(),),
            )
            _insert_obs(
                conn,
                1,
                1,
                _unit(1),
                crop_rel=written_crop.relative_to(cfg.profile_dir("superuser")).as_posix(),
            )
        delete_video(db=db, config_store=cfg, video_id=1, delete_original_file=False, profile="superuser")
        assert not written_thumb.exists()
        assert not written_crop.exists()
    finally:
        db.close()


def test_superuser_calibration_sweep_with_incremental_grouping(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path / "cfg")
    cfg.update_ai(enable_incremental_grouping=True, use_vision_for_faces=False)
    base = _unit(10)
    other = _unit(11)
    db = ProfileDatabase("superuser", tmp_path / "su_inc_cal.db", encrypted=False)
    try:
        with db.tx() as conn:
            for vid, vec in ((1, base), (2, _with_cos(base, 0.80, 12)), (3, other)):
                _insert_actress(conn, vid)
                _insert_source_and_video(conn, vid, f"C:/media/v{vid}.mp4", primary_aid=vid)
                _insert_obs(conn, vid, vid, vec, crop_rel=f"face_crops/v{vid}.jpg")
            save_calibration_label(conn, video_a=1, video_b=2, label="same")
            save_calibration_label(conn, video_a=1, video_b=3, label="different")
        res = run_threshold_sweep(db=db, config_store=cfg, profile="superuser")
        assert res["evaluated_mode"] == "incremental"
        assert len(res["candidates"]) == 4
    finally:
        db.close()


def test_runtime_shutdown_calls_stream_cache_cleanup_all(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    called = {"all": 0}
    orig = rt.stream_cache.cleanup_all

    def _wrap() -> None:
        called["all"] += 1
        orig()

    rt.stream_cache.cleanup_all = _wrap  # type: ignore[method-assign]
    rt.shutdown()
    assert called["all"] == 1


def test_batched_borderline_suggestions_and_filter_male_costars(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "bs.db", encrypted=False)
    try:
        with db.tx() as conn:
            _insert_actress(conn, 1, female_prob=0.10)  # male
            _insert_actress(conn, 2, female_prob=0.90)  # female
            _insert_actress(conn, 3, female_prob=0.90)
            _insert_source_and_video(conn, 1, "C:/media/v1.mp4", primary_aid=1)
            _insert_source_and_video(conn, 2, "C:/media/v2.mp4", primary_aid=2)
            _insert_obs(conn, 1, 1, _unit(20), crop_rel="face_crops/a1.jpg", det_score=0.95, female_prob=0.10)
            _insert_obs(conn, 1, 2, _unit(21), crop_rel="face_crops/a2.jpg", det_score=0.80, female_prob=0.90)
            _insert_obs(conn, 2, 3, _unit(22), crop_rel="face_crops/a3.jpg", det_score=0.88, female_prob=0.90)
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at) VALUES (2, 3, 0.55, 'near', 'pending', 1.0)"
            )
            sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

            items = list_borderline_suggestions(conn)
            assert len(items) == 1
            assert items[0]["crops_a"] == ["face_crops/a2.jpg"]
            assert items[0]["crops_b"] == ["face_crops/a3.jpg"]
            assert items[0]["video_a"]["id"] == 2
            assert items[0]["video_b"] is None

            # Resolving with filter_male_costars=False must keep higher-weight male actress 1 as primary on video 1.
            resolve_borderline_suggestion(conn, sid, "same_person", filter_male_costars=False)
            prim = conn.execute("SELECT primary_actress_id FROM videos WHERE id = 1").fetchone()[0]
            assert int(prim) == 1
    finally:
        db.close()


def test_batched_occlusion_and_role_guard_non_finite_outputs(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path / "cfg")

    class _FakeReg:
        config_store = cfg

    class _FakeInput:
        name = "input"

    class _NanOccSess:
        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput()]

        def run(self, *_a: Any, **_kw: Any) -> list[np.ndarray]:
            arr = np.full((2, 32, 32), 0.75, dtype=np.float32)
            arr[1, 16, 16] = np.nan
            return [arr]

    class _NanRoleSess:
        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput()]

        def run(self, *_a: Any, **_kw: Any) -> list[np.ndarray]:
            return [np.array([[1.0, 0.0, 25.0], [np.nan, 0.0, 25.0]], dtype=np.float32)]

    fe = FaceEngine(_FakeReg())  # type: ignore[arg-type]
    fe._ensure_occluder = lambda: _NanOccSess()  # type: ignore[method-assign]
    fe._ensure_role = lambda: _NanRoleSess()  # type: ignore[method-assign]
    crops = [np.full((96, 96, 3), 120, dtype=np.uint8), np.full((96, 96, 3), 120, dtype=np.uint8)]
    occ = fe.estimate_occlusion_batch(crops)
    assert occ[0] is not None and np.isfinite(occ[0])
    assert occ[1] is None

    roles = fe.estimate_female_prob_batch(crops)
    assert roles[0] is not None and np.isfinite(roles[0])
    assert roles[1] is None


def test_online_lookup_status_exposes_enable_incremental_grouping(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        rt.config_store.update_ai(enable_incremental_grouping=True)
        client = TestClient(rt.app)
        resp = client.get("/api/actresses/online-lookup/status")
        assert resp.status_code == 200
        assert resp.json().get("enable_incremental_grouping") is True
    finally:
        rt.shutdown()
