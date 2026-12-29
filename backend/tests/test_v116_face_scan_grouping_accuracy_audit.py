"""Regression tests for the v1.16 Face Scanning & Auto Grouping accuracy audit."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from framekeep.actress_cleanup import _invalidate_actress_derived_state
from framekeep.config import ConfigStore
from framekeep.crypto import derive_superuser_keys
from framekeep.db import ProfileDatabase
from framekeep.face_quality import face_quality_score
from framekeep.face_sampling import plan_costar_sample_times, plan_scene_sample_times
from framekeep.graph_cluster import cluster_groups_global_graph
from framekeep.grouping import (
    GroupProfile,
    _assign_within_video_groups,
    _recompute_primary_actresses,
    remap_borderline_after_merges,
    resolve_borderline_suggestion,
    scan_video_faces,
)
from framekeep.grouping_adapter import collect_training_pairs
from framekeep.grouping_calibration import (
    remap_calibration_after_merges,
    run_threshold_sweep,
    save_calibration_label,
)
from framekeep.incremental_grouping import incremental_group_saved_faces
from framekeep.prototypes import build_prototypes
from framekeep.thumbnails import DetectedFace, FaceEngine, align_face_5pt
from framekeep.vector_index import VectorIndex, index_path_for, rebuild_index_from_db
from framekeep.vision_ai import MultiModelVisionReviewer, _parse_vlm_json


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


def _insert_video(conn: Any, vid: int, source_id: int = 1, *, primary_aid: int | None = None, path: str | None = None) -> None:
    now = time.time()
    conn.execute(
        "INSERT OR IGNORE INTO sources (id, path, name, status, created_at) VALUES (?, ?, 'src', 'online', ?)",
        (source_id, f"C:/media/src{source_id}", now),
    )
    conn.execute(
        """
        INSERT INTO videos (id, source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                            duration, probe_status, is_missing, primary_actress_id, primary_actress_locked,
                            added_at, updated_at)
        VALUES (?, ?, ?, ?, ?, '.mp4', 1000, 1000, ?, 180.0, 'ok', 0, ?, 0, ?, ?)
        """,
        (vid, source_id, path or f"C:/media/src{source_id}/v{vid}.mp4", f"v{vid}.mp4", f"v{vid}", f"qh{vid}", primary_aid, now, now),
    )


def _insert_actress(conn: Any, aid: int, *, name: str | None = None, is_named: bool = False, female_prob: float | None = 0.9) -> None:
    now = time.time()
    conn.execute(
        """
        INSERT INTO actresses (id, name, is_named, is_favorite, cover_source, cover_locked, female_prob, created_at, updated_at)
        VALUES (?, ?, ?, 0, 'scan', 0, ?, ?, ?)
        """,
        (aid, name, 1 if is_named else 0, female_prob, now, now),
    )


def _insert_obs(
    conn: Any,
    vid: int,
    aid: int,
    emb: np.ndarray,
    *,
    w600k: np.ndarray | None = None,
    adaface: np.ndarray | None = None,
    source_kind: str = "frame",
    frame_key: str | None = None,
    det_score: float = 0.90,
    sharpness: float = 40.0,
    female_prob: float | None = 0.9,
    eligible: int = 1,
    detector_kind: str = "yunet",
) -> int:
    now = time.time()
    cur = conn.execute(
        """
        INSERT INTO face_observations (
            video_id, actress_id, source_kind, source_ref, frame_key,
            crop_asset_rel, bbox_json, det_score, sharpness, pose_yaw, pose_pitch,
            embedding, emb_w600k, emb_adaface, female_prob, detector_kind,
            eligible_cross_video, created_at
        ) VALUES (?, ?, ?, '10s', ?, ?, '[10,10,80,80]', ?, ?, 0.0, 0.0, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            vid, aid, source_kind, frame_key or f"v{vid}:f0", f"face_crops/v{vid}_{aid}.jpg",
            det_score, sharpness,
            emb.astype(np.float32).tobytes(),
            w600k.astype(np.float32).tobytes() if w600k is not None else None,
            adaface.astype(np.float32).tobytes() if adaface is not None else None,
            female_prob, detector_kind, eligible, now,
        ),
    )
    return int(cur.lastrowid)


def test_deterministic_detector_mode_and_fs_thumb_sig_ignored(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path / "cfg")

    class _FakeReg:
        config_store = cfg

        def inspect_pack(self, pack_id: str, verify_hash: bool = False) -> dict[str, Any]:
            if pack_id == "scrfd-10g":
                dummy = tmp_path / "det_10g.onnx"
                dummy.write_bytes(b"ok")
                return {"ready": True, "files": {"det_10g.onnx": {"path": str(dummy)}}}
            return {"ready": False, "files": {}}

    fe = FaceEngine(_FakeReg())  # type: ignore[arg-type]
    assert fe._scrfd_path is None
    assert fe.active_detector_mode() == "scrfd"
    assert fe.active_detector_mode() == "scrfd"

    # Scanning a video with an auto-generated v{id}_fs* thumbnail must stay idempotent with the same sig.
    db = ProfileDatabase("default", tmp_path / "d.db", encrypted=False)
    try:
        with db.tx() as conn:
            _insert_video(conn, 7, path=str(tmp_path / "offline.mp4"))
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = 7").fetchone())
        vrow["thumbnail_rel"] = "thumbnails/v7_fs1200_12345_0.jpg"
        r1 = scan_video_faces(db=db, config_store=cfg, face_engine=fe, profile="default", preview_key=None, video_row=vrow)
        assert not r1["skipped"]
        with db.read() as conn:
            sig1 = conn.execute("SELECT face_scanned_sig FROM videos WHERE id = 7").fetchone()[0]
        assert ":m=scrfd:" in sig1
        assert "v7_fs" not in sig1
        vrow["face_scanned_sig"] = sig1
        vrow["thumbnail_rel"] = "thumbnails/v7_fs9999_99999_1.jpg"
        r2 = scan_video_faces(db=db, config_store=cfg, face_engine=fe, profile="default", preview_key=None, video_row=vrow)
        assert r2["skipped"] is True
    finally:
        db.close()


def test_align_face_5pt_bbox_fallback_and_sampling_bounds() -> None:
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    img[100:220, 200:320] = (0, 255, 0)
    # Degenerate collinear landmarks must fall back to the provided bbox instead of resizing the whole frame.
    degen = [(10.0, 10.0)] * 5
    aligned = align_face_5pt(img, degen, out_size=112, bbox=(200, 100, 120, 120))
    assert aligned.shape == (112, 112, 3)
    assert float(aligned.mean()) > 80.0

    # Sampling clamps timestamps >= 0.5 and tolerates mismatched frame dimensions in read_gray.
    frames = [np.zeros((72, 128), dtype=np.uint8), np.full((180, 320), 220, dtype=np.uint8)]
    idx = {"i": 0}

    def _read_gray(_ts: float) -> np.ndarray:
        f = frames[idx["i"] % len(frames)]
        idx["i"] += 1
        return f

    sc_times = plan_scene_sample_times(1.5, set(), read_gray=_read_gray)
    assert all(t >= 0.5 for t in sc_times)
    cs_times = plan_costar_sample_times(120.0, [0.2], set())
    assert all(t >= 0.5 for t in cs_times)

    # FIQA scaling keeps mediocre crops separated from strong crops.
    low = face_quality_score({"det_score": 0.7, "sharpness": 12.0, "fiqa_quality": 0.6})
    high = face_quality_score({"det_score": 0.95, "sharpness": 80.0, "fiqa_quality": 5.0})
    assert high - low > 0.25


def test_medoid_first_cohesion_gated_prototypes_and_encrypted_superuser_index(tmp_path: Path) -> None:
    base = _unit(1, 128)
    cluster = [_with_cos(base, 0.92, 10 + i) for i in range(6)]
    outlier = _unit(999, 128)  # orthogonal outlier must NOT become Prototype #2
    mat = np.stack(cluster + [outlier], axis=0)
    protos, idxs = build_prototypes(mat, return_indices=True)
    assert len(protos) >= 1
    assert idxs[0] != 6
    assert 6 not in idxs

    # Super User VectorIndex must encrypt to .npz.fkenc with no plaintext .npz or .json sidecar.
    db_path = tmp_path / "su.db"
    keys = derive_superuser_keys("strong-passphrase-123", bytes(range(16)))
    db = ProfileDatabase("superuser", db_path, encrypted=False)
    try:
        with db.tx() as conn:
            _insert_actress(conn, 1)
            _insert_video(conn, 1, primary_aid=1)
            _insert_obs(conn, 1, 1, base)
            dest = index_path_for(tmp_path / "su_profile")
            rebuild_index_from_db(conn, dest, profile="superuser", preview_key=keys.preview_key)
        assert Path(str(dest) + ".fkenc").is_file()
        assert not dest.exists()
        assert not dest.with_suffix(".json").exists()
        idx_loaded = VectorIndex()
        assert idx_loaded.load(dest, profile="superuser", preview_key=keys.preview_key)
        hits = idx_loaded.search(base, k=3, space="sface")
        assert hits and hits[0][0] == 1
        # Wrong key fails cleanly.
        bad_idx = VectorIndex()
        assert not bad_idx.load(dest, profile="superuser", preview_key=b"\x01" * 32)
    finally:
        db.close()


def test_graph_cluster_role_contradiction_and_mixed_space_margin() -> None:
    base_sf = _unit(5, 128)
    base_ada = _unit(6, 512)
    g1 = GroupProfile(1, embeddings=base_sf[None], qualities=np.ones(1, dtype=np.float32), female_prob=0.95)
    g2 = GroupProfile(2, embeddings=_with_cos(base_sf, 0.68, 7)[None], qualities=np.ones(1, dtype=np.float32), female_prob=0.10)
    res_role = cluster_groups_global_graph([g1, g2])
    assert res_role["groups_merged"] == 0

    # Mixed 512-D + SFace community: A-B share AdaFace >= 0.52, B-C share only weak SFace 0.55 (< 0.62 floor).
    # Anti-chaining must reject C joining {A, B}.
    sf_a = _unit(20, 128)
    sf_b = _with_cos(sf_a, 0.63, 21)
    sf_c = _with_cos(sf_b, 0.55, 22)
    ga = GroupProfile(10, embeddings=sf_a[None], qualities=np.ones(1, dtype=np.float32), adaface_embeddings=base_ada[None])
    gb = GroupProfile(11, embeddings=sf_b[None], qualities=np.ones(1, dtype=np.float32), adaface_embeddings=_with_cos(base_ada, 0.65, 23)[None])
    gc = GroupProfile(12, embeddings=sf_c[None], qualities=np.ones(1, dtype=np.float32))
    res_mix = cluster_groups_global_graph([ga, gb, gc])
    for cluster_members in res_mix["final_clusters"].values():
        assert not (10 in cluster_members and 12 in cluster_members)


def test_incremental_grouping_transfers_singleton_members_and_recomputes_appearances(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path / "cfg")
    cfg.update_ai(enable_incremental_grouping=True, use_vision_for_faces=False)
    base = _unit(30, 128)
    db = ProfileDatabase("default", tmp_path / "inc.db", encrypted=False)
    try:
        with db.tx() as conn:
            _insert_actress(conn, 1)
            _insert_actress(conn, 2)
            _insert_video(conn, 1, primary_aid=1)
            _insert_video(conn, 2, primary_aid=2)
            _insert_obs(conn, 1, 1, base)
            _insert_obs(conn, 2, 2, _with_cos(base, 0.85, 31))
        res = incremental_group_saved_faces(db=db, config_store=cfg, profile="default")
        assert res["groups_merged"] == 1
        with db.read() as conn:
            app_aids = {int(r[0]) for r in conn.execute("SELECT actress_id FROM video_actress_appearances").fetchall()}
            assert app_aids == {1}
    finally:
        db.close()


def test_borderline_resolve_preserves_training_pair_and_transitive_remap(tmp_path: Path) -> None:
    base = _unit(40, 128)
    db = ProfileDatabase("default", tmp_path / "br.db", encrypted=False)
    try:
        with db.tx() as conn:
            _insert_actress(conn, 1)
            _insert_actress(conn, 2)
            _insert_actress(conn, 3)
            _insert_video(conn, 10, primary_aid=1)
            _insert_video(conn, 20, primary_aid=2)
            _insert_video(conn, 30, primary_aid=3)
            _insert_obs(conn, 10, 1, base)
            _insert_obs(conn, 20, 2, _with_cos(base, 0.56, 41))
            _insert_obs(conn, 30, 3, _with_cos(base, 0.30, 42))
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at) VALUES (1, 2, 0.56, 'near', 'pending', 1.0)"
            )
            sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at) VALUES (3, 99, 0.55, 'chain', 'pending', 1.0)"
            )
            resolve_borderline_suggestion(conn, sid, "same_person")
            # Pair must still be recoverable for adapter training even after actress 2 is absorbed!
            pairs = collect_training_pairs(conn)
            assert any(p["same"] and p["source"] == "review" for p in pairs)
            # Primary actress appearances must point at surviving winner 1.
            app_row = conn.execute("SELECT actress_id FROM video_actress_appearances WHERE video_id = 20 AND is_primary = 1").fetchone()
            assert app_row is not None and int(app_row[0]) == 1

            # Transitive multi-hop chain remap (30 -> 20 -> 10) for both borderline & calibration labels.
            _insert_actress(conn, 10)
            _insert_actress(conn, 20)
            _insert_actress(conn, 30)
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at) VALUES (1, 30, 0.51, 'hop', 'pending', 1.0)"
            )
            save_calibration_label(conn, video_a=10, video_b=30, actress_a=1, actress_b=30, label="same")
            merges = [(20, 30, 0.7), (10, 20, 0.7)]
            remap_borderline_after_merges(conn, merges, {20, 30})
            remap_calibration_after_merges(conn, merges, {20, 30})
            hop_row = conn.execute("SELECT actress_a, actress_b FROM borderline_suggestions WHERE reason = 'hop'").fetchone()
            assert (int(hop_row[0]), int(hop_row[1])) == (1, 10)
            cal_row = conn.execute("SELECT actress_b FROM grouping_calibration_labels WHERE video_a = 10 AND video_b = 30").fetchone()
            assert int(cal_row[0]) == 10
    finally:
        db.close()


def test_superuser_calibration_sweep_evaluates_all_scales(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path / "cfg")
    base = _unit(60, 128)
    other = _unit(61, 128)
    db = ProfileDatabase("superuser", tmp_path / "su_cal.db", encrypted=False)
    try:
        with db.tx() as conn:
            for i, (aid, vec) in enumerate(((1, base), (2, _with_cos(base, 0.61, 62)), (3, other)), start=1):
                _insert_actress(conn, aid)
                _insert_video(conn, i, primary_aid=aid)
                _insert_obs(conn, i, aid, vec)
            save_calibration_label(conn, video_a=1, video_b=2, label="same")
            save_calibration_label(conn, video_a=1, video_b=3, label="different")
        res = run_threshold_sweep(db=db, config_store=cfg, profile="superuser")
        assert len(res["candidates"]) == 4
        assert res["holdout_count"] == 2
        # Scale 0.94 lowers SFace floor below 0.61 so it merges (1, 2), while scale 1.12 keeps them separate.
        by_scale = {float(c["scale"]): int(c["true_pairs"]) for c in res["candidates"]}
        assert by_scale[0.94] == 1
        assert by_scale[1.12] == 0
    finally:
        db.close()


def test_vlm_json_balanced_decode_and_stage2_failure_uncertain() -> None:
    text = 'Here is the answer: {"verdict": "match", "confidence": 0.91} note: {ignore me}'
    parsed = _parse_vlm_json(text)
    assert parsed["verdict"] == "match"

    class _FakeReg:
        def check_active_readiness(self, **_kw: Any) -> dict[str, Any]:
            return {"ready": True, "missing": [], "reasons": [], "files": {}}

        def inspect_pack(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"ready": True, "files": {}}

    class _FakeBackend:
        def unload(self) -> None:
            pass

    rev = MultiModelVisionReviewer(_FakeReg(), backend=_FakeBackend())  # type: ignore[arg-type]
    rev.is_runtime_available = lambda: True  # type: ignore[method-assign]
    calls = {"n": 0}

    def _fake_stage(stage_idx: int, *_a: Any, **_kw: Any) -> str:
        calls["n"] += 1
        if stage_idx == 0:
            # Low-confidence Stage-1 "match" (0.75) MUST escalate to Stage 2.
            return '{"verdict": "match", "confidence": 0.75}'
        raise RuntimeError("Stage 2 failed")

    rev._call_stage = _fake_stage  # type: ignore[method-assign]
    rev._resolve_stage_files = lambda: {}  # type: ignore[method-assign]
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    out = rev.review_face_pairs_batch([{"crop_a_bgr": img, "crop_b_bgr": img, "sface_cosine": 0.50}], review_mode="selective")
    assert out[0]["verdict"] == "uncertain"


def test_invalidate_actress_derived_state_preserves_resolved_borderline(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "inv.db", encrypted=False)
    try:
        with db.tx() as conn:
            _insert_actress(conn, 1)
            _insert_actress(conn, 2)
            _insert_actress(conn, 3)
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at) VALUES (1, 2, 0.55, 'p', 'pending', 1.0)"
            )
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at) VALUES (1, 3, 0.55, 'd', 'different', 1.0)"
            )
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at) VALUES (2, 3, 0.55, 's', 'skipped', 1.0)"
            )
            _invalidate_actress_derived_state(conn, {1})
            rows = conn.execute("SELECT actress_a, actress_b, status FROM borderline_suggestions ORDER BY actress_a, actress_b").fetchall()
            assert [(int(r[0]), int(r[1]), str(r[2])) for r in rows] == [
                (1, 3, "different"),
                (2, 3, "skipped"),
            ]
    finally:
        db.close()


def test_incremental_grouping_transfers_members_to_block_abc_chain(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path / "cfg")
    cfg.update_ai(enable_incremental_grouping=True, use_vision_for_faces=False)
    # Build A-B (cos ~0.68), B-C (cos ~0.68), with A-C strictly < 0.45 so C must NOT chain onto {A, B}.
    vec_a = _unit(70, 128)
    vec_b = _with_cos(vec_a, 0.68, 71)
    # Build vec_c in the plane orthogonal to vec_a component of vec_b so dot(a, c) < 0.45 while dot(b, c) >= 0.68.
    b_orth = vec_b - float(np.dot(vec_b, vec_a)) * vec_a
    b_orth /= float(np.linalg.norm(b_orth)) + 1e-8
    cos_ab = float(np.dot(vec_a, vec_b))
    sin_ab = float(np.sqrt(max(0.0, 1.0 - cos_ab * cos_ab)))
    # Target dot(a, c) = 0.20, dot(b, c) = 0.68 -> c_orth = (0.68 - cos_ab * 0.20) / sin_ab
    c_a = 0.20
    c_b = (0.68 - cos_ab * c_a) / sin_ab
    c_rem = float(np.sqrt(max(0.0, 1.0 - c_a * c_a - c_b * c_b)))
    vec_c = (c_a * vec_a + c_b * b_orth + c_rem * _with_cos(vec_a, 0.0, 72))
    # Re-orthogonalize remainder cleanly against both vec_a and b_orth
    rem = _unit(73, 128)
    rem -= float(np.dot(rem, vec_a)) * vec_a
    rem -= float(np.dot(rem, b_orth)) * b_orth
    rem /= float(np.linalg.norm(rem)) + 1e-8
    vec_c = (c_a * vec_a + c_b * b_orth + c_rem * rem).astype(np.float32)
    vec_c /= float(np.linalg.norm(vec_c)) + 1e-8
    assert float(np.dot(vec_a, vec_b)) >= 0.65
    assert float(np.dot(vec_b, vec_c)) >= 0.65
    assert float(np.dot(vec_a, vec_c)) < 0.45

    db = ProfileDatabase("default", tmp_path / "chain.db", encrypted=False)
    try:
        with db.tx() as conn:
            for aid, vec in ((1, vec_a), (2, vec_b), (3, vec_c)):
                _insert_actress(conn, aid)
                _insert_video(conn, aid, primary_aid=aid)
                _insert_obs(conn, aid, aid, vec)
        incremental_group_saved_faces(db=db, config_store=cfg, profile="default")
        with db.read() as conn:
            assign = {
                int(r[0]): int(r[1])
                for r in conn.execute("SELECT id, primary_actress_id FROM videos").fetchall()
            }
        # Video 1 and 2 merge under winner=1; video 3 MUST remain separate (anti-chaining).
        assert assign[1] == assign[2]
        assert assign[3] != assign[1]
    finally:
        db.close()


def test_legacy_sheet_global_nms_uses_full_sheet_coordinates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ConfigStore(tmp_path / "cfg")
    sheet_path = tmp_path / "legacy_sheet.jpg"
    # Wide blank-free legacy sheet (1600x720) with no FRAMEKEEP_SHEET comment -> triggers legacy_win_* tiles.
    rng = np.random.default_rng(123)
    img = rng.integers(30, 220, size=(720, 1600, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    sheet_path.write_bytes(buf.tobytes())

    emb = _unit(88, 128)
    lm = [(20.0, 20.0), (50.0, 20.0), (35.0, 35.0), (25.0, 50.0), (45.0, 50.0)]

    class _StubFE:
        def active_detector_mode(self) -> str:
            return "yunet"

        def _ensemble_enabled(self) -> bool:
            return False

        def detect_faces(self, _bgr: np.ndarray, **_kw: Any) -> list[DetectedFace]:
            return [
                DetectedFace(
                    x=10.0, y=10.0, w=80.0, h=80.0, score=0.92,
                    landmarks=lm, sharpness=50.0, yaw_est=0.0, pitch_est=0.0,
                    raw_row=np.zeros(15, dtype=np.float32), detector_kind="yunet",
                )
            ]

        def align_and_embed(self, bgr: np.ndarray, _face: DetectedFace) -> tuple[np.ndarray, np.ndarray]:
            return np.full((112, 112, 3), 128, dtype=np.uint8), emb

    # Case 1: two non-overlapping legacy windows returning the same window-local bbox [10,10,80,80]
    # must BOTH be kept because their full-sheet coordinates differ.
    def _fake_disjoint(_bgr: np.ndarray, _meta: Any):
        yield "legacy_win_0_0_0", img[:, :640]
        yield "legacy_win_1_700_0", img[:, 700:1340]

    monkeypatch.setattr("framekeep.grouping.iter_sheet_fullres_tiles", _fake_disjoint)
    db1 = ProfileDatabase("default", tmp_path / "nms1.db", encrypted=False)
    try:
        with db1.tx() as conn:
            _insert_video(conn, 1, path=str(tmp_path / "offline1.mp4"))
            conn.execute("UPDATE videos SET sheet_path = ? WHERE id = 1", (str(sheet_path),))
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = 1").fetchone())
        res1 = scan_video_faces(db=db1, config_store=cfg, face_engine=_StubFE(), profile="default", preview_key=None, video_row=vrow)  # type: ignore[arg-type]
        assert res1["sheet_faces"] == 2
    finally:
        db1.close()

    # Case 2: two overlapping legacy windows detecting the exact same face in full-sheet coords
    # (win0 at x0=0, local x=210 -> global x=210; win1 at x0=200, local x=10 -> global x=210)
    # must deduplicate to 1 observation.
    class _OverlapFE(_StubFE):
        def __init__(self) -> None:
            self.n = 0

        def detect_faces(self, _bgr: np.ndarray, **_kw: Any) -> list[DetectedFace]:
            self.n += 1
            lx = 210.0 if self.n == 1 else 10.0
            return [
                DetectedFace(
                    x=lx, y=10.0, w=80.0, h=80.0, score=0.92,
                    landmarks=lm, sharpness=50.0, yaw_est=0.0, pitch_est=0.0,
                    raw_row=np.zeros(15, dtype=np.float32), detector_kind="yunet",
                )
            ]

    def _fake_overlap(_bgr: np.ndarray, _meta: Any):
        yield "legacy_win_0_0_0", img[:, :640]
        yield "legacy_win_1_200_0", img[:, 200:840]

    monkeypatch.setattr("framekeep.grouping.iter_sheet_fullres_tiles", _fake_overlap)
    db2 = ProfileDatabase("default", tmp_path / "nms2.db", encrypted=False)
    try:
        with db2.tx() as conn:
            _insert_video(conn, 2, path=str(tmp_path / "offline2.mp4"))
            conn.execute("UPDATE videos SET sheet_path = ? WHERE id = 2", (str(sheet_path),))
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = 2").fetchone())
        res2 = scan_video_faces(db=db2, config_store=cfg, face_engine=_OverlapFE(), profile="default", preview_key=None, video_row=vrow)  # type: ignore[arg-type]
        assert res2["sheet_faces"] == 1
    finally:
        db2.close()
