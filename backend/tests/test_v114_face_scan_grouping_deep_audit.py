"""Regression tests for the deep Face Scanning & Auto Grouping audit fixes."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from framekeep import hwaccel
from framekeep.actress_cleanup import _dominant_space, _video_anchor
from framekeep.appearance import body_cue_can_link
from framekeep.config import ConfigStore
from framekeep.db import ProfileDatabase
from framekeep.face_quality import face_quality_score
from framekeep.face_scan_queue import enqueue_scan, is_paused, set_queue_control
from framekeep.graph_cluster import cluster_groups_global_graph
from framekeep.grouping import (
    FOLDER_COHERENT_MAX_MIN,
    SEQ_EXACT_MAX_MIN,
    STRONG_SINGLE_MERGE_COS,
    GroupProfile,
    _apply_body_cue_within_video_links,
    _emb_to_bytes,
    _rebuild_all_prototypes,
    cluster_face_groups_0153,
)
from framekeep.grouping_adapter import (
    apply_adapter_for_vec,
    load_adapter,
    save_adapter,
    train_adapter,
)
from framekeep.grouping_calibration import (
    run_threshold_sweep,
    save_calibration_label,
)
from framekeep.incremental_grouping import _pair_allowed, _profile_from_rows
from framekeep.jobs import JobManager
from framekeep.prototypes import build_prototypes
from framekeep.thumbnails import FaceEngine
from framekeep.vector_index import VectorIndex


def _unit(seed: int, dim: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / (float(np.linalg.norm(v)) + 1e-8)


def _with_cos(base: np.ndarray, target_cos: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=base.shape).astype(np.float32)
    noise -= float(np.dot(noise, base)) * base
    noise /= float(np.linalg.norm(noise)) + 1e-8
    out = target_cos * base + np.sqrt(max(0.0, 1.0 - target_cos * target_cos)) * noise
    return out / (float(np.linalg.norm(out)) + 1e-8)


def _seed_source(conn, path: str) -> int:
    return int(
        conn.execute(
            "INSERT INTO sources (path, name, status, created_at) VALUES (?, 'src', 'online', ?)",
            (path, time.time()),
        ).lastrowid
    )


def _seed_actress(conn, name: str | None = None) -> int:
    now = time.time()
    return int(
        conn.execute(
            "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (?, ?, 0, 'scan', ?, ?)",
            (name, 1 if name else 0, now, now),
        ).lastrowid
    )


def _seed_video(conn, sid: int, path: str, filename: str, aid: int | None = None) -> int:
    now = time.time()
    return int(
        conn.execute(
            """
            INSERT INTO videos (source_id, path, filename, ext, title, size_bytes, mtime_ns, quick_hash,
                duration, probe_status, is_missing, added_at, updated_at, primary_actress_id)
            VALUES (?, ?, ?, '.mp4', ?, 100, 1, 'qh', 240, 'ok', 0, ?, ?, ?)
            """,
            (sid, path, filename, filename, now, now, aid),
        ).lastrowid
    )


def _seed_obs(
    conn,
    vid: int,
    aid: int,
    sface: np.ndarray,
    *,
    w600k: np.ndarray | None = None,
    adaface: np.ndarray | None = None,
    crop: str = "c.jpg",
) -> int:
    now = time.time()
    return int(
        conn.execute(
            """
            INSERT INTO face_observations (
                video_id, actress_id, source_kind, source_ref, frame_key, crop_asset_rel, bbox_json,
                det_score, sharpness, pose_yaw, pose_pitch, embedding, emb_w600k, emb_adaface,
                detector_kind, eligible_cross_video, created_at
            ) VALUES (?, ?, 'frame', '10.0s', ?, ?, '[0,0,90,90]', 0.92, 40.0, 0.05, 0.02, ?, ?, ?, 'scrfd', 1, ?)
            """,
            (
                vid,
                aid,
                f"v{vid}:f1_{crop}",
                crop,
                _emb_to_bytes(sface),
                _emb_to_bytes(w600k) if w600k is not None else None,
                _emb_to_bytes(adaface) if adaface is not None else None,
                now,
            ),
        ).lastrowid
    )


def test_face_quality_fiqa_does_not_saturate() -> None:
    base = {
        "det_score": 0.9,
        "sharpness": 35.0,
        "pose_yaw": 0.05,
        "pose_pitch": 0.05,
        "bbox_json": "[0,0,96,96]",
        "detector_kind": "scrfd",
    }
    s_low = face_quality_score({**base, "fiqa_quality": 1.5})
    s_mid = face_quality_score({**base, "fiqa_quality": 3.5})
    s_high = face_quality_score({**base, "fiqa_quality": 5.5})
    assert s_low < s_mid < s_high <= 1.0


def test_body_cue_requires_timestamps_face_floor_and_remaps_same_frame() -> None:
    app_vec = _unit(1, 144)
    face_a = _unit(2, 128)
    face_diff = _with_cos(face_a, 0.05, 3)
    face_close = _with_cos(face_a, 0.40, 4)

    # Missing timestamp (sheet/thumb/still) must NOT bypass scene window.
    assert not body_cue_can_link(
        {"video_id": 1, "source_ref": "thumb", "pose_yaw": 0.5, "appearance": app_vec, "embedding": face_a},
        {"video_id": 1, "source_ref": "10.0s", "pose_yaw": 0.05, "appearance": app_vec, "embedding": face_close},
    )
    # Clearly different faces must NOT link via similar outfit.
    assert not body_cue_can_link(
        {"video_id": 1, "source_ref": "10.0s", "pose_yaw": 0.5, "appearance": app_vec, "embedding": face_a},
        {"video_id": 1, "source_ref": "12.0s", "pose_yaw": 0.05, "appearance": app_vec, "embedding": face_diff},
    )
    # Same-scene compatible weak face links and remaps same_frame pairs cleanly.
    obs = [
        {"video_id": 1, "local_group": 0, "frame_key": "f1", "source_ref": "10.0s", "pose_yaw": 0.5, "appearance": app_vec, "embedding": face_a},
        {"video_id": 1, "local_group": 1, "frame_key": "f2", "source_ref": "12.0s", "pose_yaw": 0.05, "appearance": app_vec, "embedding": face_close},
        {"video_id": 1, "local_group": 2, "frame_key": "f1", "source_ref": "10.0s", "pose_yaw": 0.05, "appearance": _unit(9, 144), "embedding": _unit(10, 128)},
    ]
    sf = {(0, 2)}
    _apply_body_cue_within_video_links(obs, sf)
    assert obs[0]["local_group"] == obs[1]["local_group"]
    assert obs[0]["local_group"] != obs[2]["local_group"]
    assert (min(obs[0]["local_group"], obs[2]["local_group"]), max(obs[0]["local_group"], obs[2]["local_group"])) in sf


def test_prototypes_medoid_diversity_and_indices() -> None:
    a = _unit(11, 128)
    a_dup = _with_cos(a, 0.99, 12)
    b = _with_cos(a, 0.2, 13)
    # len == 3 <= max_k=5, but a and a_dup are near-duplicates -> diversity filter must drop duplicate.
    protos, idxs = build_prototypes(np.stack([a, a_dup, b], axis=0), max_k=5, return_indices=True)
    assert len(protos) == 2
    assert len(idxs) == 2
    assert 2 in idxs


def test_adapter_isolates_adaface_and_w600k_spaces(tmp_path: Path) -> None:
    pairs = []
    for i in range(12):
        base_a = _unit(100 + i, 512)
        base_w = _unit(400 + i, 512)
        pairs.append({"a": base_a, "b": _with_cos(base_a, 0.85, 200 + i), "same": True, "space": "adaface"})
        pairs.append({"a": base_a, "b": _unit(300 + i, 512), "same": False, "space": "adaface"})
        pairs.append({"a": base_w, "b": _with_cos(base_w, 0.85, 500 + i), "same": True, "space": "w600k"})
        pairs.append({"a": base_w, "b": _unit(600 + i, 512), "same": False, "space": "w600k"})
    # Single-space isolation: adaface-only adapter must not touch w600k.
    ada_only = train_adapter([p for p in pairs if p["space"] == "adaface"])
    db = ProfileDatabase("default", tmp_path / "ad.db", encrypted=False)
    try:
        with db.tx() as conn:
            save_adapter(conn, ada_only)
        with db.read() as conn:
            loaded = load_adapter(conn)
        assert loaded["active"]
        v = _unit(999, 512)
        w_out = apply_adapter_for_vec(v, loaded, space="w600k")
        assert np.allclose(w_out, v, atol=1e-5)

        # Dual 512-D round-trip: both adaface and w600k survive save/load separately.
        dual = train_adapter(pairs)
        with db.tx() as conn:
            save_adapter(conn, dual)
        with db.read() as conn:
            loaded_dual = load_adapter(conn)
        assert loaded_dual["active"]
        assert "adaface" in loaded_dual["weights_by_space"]
        assert "w600k" in loaded_dual["weights_by_space"]
        assert not np.allclose(
            loaded_dual["weights_by_space"]["adaface"],
            loaded_dual["weights_by_space"]["w600k"],
        )
    finally:
        db.close()


def test_vector_index_mixed_spaces_and_removal_alignment() -> None:
    idx = VectorIndex()
    assert idx.backend == "numpy"
    a1, a2, a3 = _unit(1, 512), _unit(2, 512), _unit(3, 512)
    w1 = _unit(4, 512)
    s1 = _unit(5, 128)
    idx.add_or_replace(10, a1, space="adaface")
    idx.add_or_replace(20, a2, space="adaface")
    idx.add_or_replace(30, a3, space="adaface")
    idx.add_or_replace(10, w1, space="w600k")
    idx.add_or_replace(40, s1, space="sface")
    idx.remove(20)

    ada_hits = idx.search(a3, k=5, space="adaface")
    assert ada_hits[0][0] == 30
    assert all(hid not in (20, 40) for hid, _ in ada_hits)
    w_hits = idx.search(w1, k=5, space="w600k")
    assert w_hits == [(10, pytest.approx(1.0, abs=1e-5))]
    s_hits = idx.search(s1, k=5, space="sface")
    assert s_hits == [(40, pytest.approx(1.0, abs=1e-5))]


def test_incremental_does_not_mix_adaface_and_w600k() -> None:
    ada_only = _unit(10, 512)
    w_only = _with_cos(ada_only, 0.99, 11)  # High raw dot product, incompatible spaces!
    left = _profile_from_rows(
        [{"id": 1, "embedding": _emb_to_bytes(_unit(12, 128)), "emb_w600k": None, "emb_adaface": _emb_to_bytes(ada_only),
          "det_score": 0.9, "sharpness": 30.0, "pose_yaw": 0.0, "pose_pitch": 0.0, "bbox_json": "[0,0,80,80]", "detector_kind": "scrfd"}],
        adapter=None,
    )
    right = _profile_from_rows(
        [{"id": 2, "embedding": _emb_to_bytes(_unit(13, 128)), "emb_w600k": _emb_to_bytes(w_only), "emb_adaface": None,
          "det_score": 0.9, "sharpness": 30.0, "pose_yaw": 0.0, "pose_pitch": 0.0, "bbox_json": "[0,0,80,80]", "detector_kind": "scrfd"}],
        adapter=None,
    )
    assert left is not None and right is not None
    ok, _score = _pair_allowed(left, right, sface_floor=0.62, floor_512=0.54, enable_multi_prototypes=True)
    assert not ok


def test_graph_cluster_named_repair_and_no_1group_512_collapse() -> None:
    base_a = _unit(50, 512)
    base_b = _unit(51, 512)
    sf_weak = _unit(60, 128)
    sf_weak2 = _with_cos(sf_weak, 0.45, 61)
    # 2 groups have matching adaface (cos ~0.82), 1 unrelated group lacks adaface.
    g1 = GroupProfile(group_id=1, embeddings=sf_weak[None], qualities=np.ones(1, np.float32), adaface_embeddings=base_a[None], is_named=True, canonical_name="Alice")
    g2 = GroupProfile(group_id=2, embeddings=sf_weak2[None], qualities=np.ones(1, np.float32), adaface_embeddings=_with_cos(base_a, 0.82, 52)[None])
    g3 = GroupProfile(group_id=3, embeddings=_unit(62, 128)[None], qualities=np.ones(1, np.float32), adaface_embeddings=None)
    # Even with g3 lacking 512-D, g1 and g2 must still match via adaface (no collapse to SFace)!
    res = cluster_groups_global_graph([g1, g2, g3], sface_floor=0.62, floor_512=0.50)
    assert any({w, a} == {1, 2} for w, a, _ in res["merges"])
    # Borderline pairs must be strictly below floor.
    for bp in res["borderline_pairs"]:
        assert bp["score"] < 0.62

    # Two distinct named actresses close to different unnamed groups never dump onto named[0].
    nb = _with_cos(base_b, 0.85, 55)
    gn1 = GroupProfile(group_id=10, embeddings=base_a[:128][None], qualities=np.ones(1, np.float32), adaface_embeddings=base_a[None], is_named=True, canonical_name="Alice")
    gn2 = GroupProfile(group_id=20, embeddings=base_b[:128][None], qualities=np.ones(1, np.float32), adaface_embeddings=base_b[None], is_named=True, canonical_name="Beth")
    gu_far = GroupProfile(group_id=30, embeddings=_unit(99, 128)[None], qualities=np.ones(1, np.float32), adaface_embeddings=nb[None])
    res2 = cluster_groups_global_graph([gn1, gn2, gu_far], sface_floor=0.62, floor_512=0.50)
    clusters = list(res2["final_clusters"].values())
    for c in clusters:
        assert not (10 in c and 20 in c)


def test_cached_vision_veto_blocks_supported_edge() -> None:
    sf = _unit(70, 128)
    # Use filename sequence corroboration at cos=0.56 so the edge enters the borderline veto queue (< 0.60 / via_filename).
    g1 = GroupProfile(group_id=1, embeddings=sf[None], qualities=np.ones(1, np.float32), video_entries=(("d:/src", "series_01.mp4"),))
    g2 = GroupProfile(group_id=2, embeddings=_with_cos(sf, 0.56, 71)[None], qualities=np.ones(1, np.float32), video_entries=(("d:/src", "series_02.mp4"),))
    calls = 0

    def _veto(_a, _b, _sim):
        nonlocal calls
        calls += 1
        return {"verdict": "no_match", "confidence": 0.92, "vision_calls": 1}

    res = cluster_face_groups_0153([g1, g2], vision_pair_reviewer=_veto, max_vision_pairs=5)
    assert calls >= 1
    assert res["groups_merged"] == 0
    assert res["vision_vetoes"]

    # Second scenario: third group triggers a budget-filling veto OR cached veto on repeated pass.
    g3 = GroupProfile(group_id=3, embeddings=_with_cos(sf, 0.55, 72)[None], qualities=np.ones(1, np.float32), video_entries=(("d:/src", "series_03.mp4"),))
    res2 = cluster_face_groups_0153([g1, g2, g3], vision_pair_reviewer=_veto, max_vision_pairs=2)
    assert res2["groups_merged"] == 0
    assert len(res2["vision_vetoes"]) >= 1


def test_face_scan_queue_readonly_paused_cancel_clears_and_scoped_cancel(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "q.db", encrypted=False)
    try:
        # Must NOT raise OperationalError on PRAGMA query_only = ON connection.
        with db.read() as rconn:
            assert is_paused(rconn) is False
        with db.tx() as conn:
            it1 = enqueue_scan(conn, scope="new", priority=0)
            it2 = enqueue_scan(conn, scope="new", priority=0)
            assert it1["id"] == it2["id"]  # Deduplicated!
            set_queue_control(conn, "pause")
        with db.read() as rconn:
            assert is_paused(rconn) is True
        with db.tx() as conn:
            set_queue_control(conn, "cancel")
        with db.read() as rconn:
            assert is_paused(rconn) is False

        jm = JobManager()
        import threading
        stop = threading.Event()
        jm.submit(
            profile="default", job_type="scan", db=db, exclusive_group="library_scan",
            fn=lambda _cb, c: (stop.wait(2.0), {"cancelled": c()})[1],
        )
        jm.cancel_profile_jobs("default", wait_timeout=0.05, exclusive_group="face_scan")
        # library_scan job must NOT have been cancelled by face_scan queue cancel.
        assert jm.has_exclusive_group_job("default", "library_scan")
        stop.set()
        jm.shutdown_all(MagicMock(_dbs={"default": db}))
    finally:
        db.close()


def test_hwaccel_probe_does_not_raise_value_error() -> None:
    # Must never crash with ValueError: stdout and stderr arguments may not be used with capture_output.
    res = hwaccel.probe_hwaccels(force=True)
    assert isinstance(res, list)


def test_embed_512_batch_respects_static_batch1_and_caches_failure() -> None:
    eng = FaceEngine(MagicMock())
    sess = MagicMock()
    sess.get_outputs.return_value = [MagicMock(shape=[1, 512])]
    sess.get_inputs.return_value = [MagicMock(name="input", shape=[1, 3, 112, 112])]
    sess.run.return_value = [np.ones((1, 512), dtype=np.float32)]
    crops = [np.zeros((112, 112, 3), dtype=np.uint8), np.zeros((112, 112, 3), dtype=np.uint8)]
    out = eng._embed_512_batch(sess, crops, is_bgr=True)
    assert len(out) == 2
    assert eng._sess_batch2_ok.get(id(sess)) is False
    # Every sess.run call used batch size 1 (never > 1).
    for call in sess.run.call_args_list:
        arr = next(iter(call.args[1].values()))
        assert arr.shape[0] == 1


def test_calibration_no_exclusion_leakage_swap_and_no_global_mutation(tmp_path: Path) -> None:
    orig_globals = (FOLDER_COHERENT_MAX_MIN, SEQ_EXACT_MAX_MIN, STRONG_SINGLE_MERGE_COS)
    cfg = ConfigStore(tmp_path / "cfg")
    db = ProfileDatabase("default", tmp_path / "cal.db", encrypted=False)
    try:
        sf = _unit(80, 128)
        with db.tx() as conn:
            sid = _seed_source(conn, str(tmp_path))
            a1 = _seed_actress(conn)
            a2 = _seed_actress(conn)
            v1 = _seed_video(conn, sid, str(tmp_path / "a.mp4"), "a.mp4", a1)
            v2 = _seed_video(conn, sid, str(tmp_path / "b.mp4"), "b.mp4", a2)
            _seed_obs(conn, v1, a1, sf, crop="crop_1.jpg")
            _seed_obs(conn, v2, a2, _with_cos(sf, 0.70, 81), crop="crop_2.jpg")
            saved = save_calibration_label(
                conn,
                video_a=v2,
                video_b=v1,
                actress_a=a2,
                actress_b=a1,
                crop_a="crop_2.jpg",
                crop_b="crop_1.jpg",
                label="different",
                score=0.70,
            )
            assert saved["video_a"] == v1 and saved["video_b"] == v2
            assert saved["actress_a"] == a1 and saved["actress_b"] == a2
            assert saved["crop_a"] == "crop_1.jpg" and saved["crop_b"] == "crop_2.jpg"
            excl_count = conn.execute("SELECT COUNT(*) FROM actress_exclusions").fetchone()[0]
            assert excl_count == 0  # No exclusion leakage!
            # Add a second label so sweep runs.
            a3 = _seed_actress(conn)
            v3 = _seed_video(conn, sid, str(tmp_path / "c.mp4"), "c.mp4", a3)
            _seed_obs(conn, v3, a3, _with_cos(sf, 0.85, 82), crop="crop_3.jpg")
            save_calibration_label(conn, video_a=v1, video_b=v3, actress_a=a1, actress_b=a3, label="same", score=0.85)

        res = run_threshold_sweep(db=db, config_store=cfg, profile="default")
        assert len(res["candidates"]) == 4
        # Module globals must be untouched after sweep!
        assert (FOLDER_COHERENT_MAX_MIN, SEQ_EXACT_MAX_MIN, STRONG_SINGLE_MERGE_COS) == orig_globals
    finally:
        db.close()


def test_actress_cleanup_dominant_space_never_mixes_512d() -> None:
    ada = _unit(1, 512)
    w = _unit(2, 512)
    # Partial 512-D coverage (2/3 videos) falls back to SFace so video 3 is never silently dropped.
    by_video_partial = {
        1: [{"adaface": ada, "w600k": None, "embedding": _unit(3, 128)}],
        2: [{"adaface": ada, "w600k": None, "embedding": _unit(4, 128)}],
        3: [{"adaface": None, "w600k": w, "embedding": _unit(5, 128)}],
    }
    assert _dominant_space(by_video_partial) == "embedding"
    assert _video_anchor(by_video_partial[3], preferred_space="adaface") is None
    # Full 512-D coverage (all comparable videos have adaface) selects adaface cleanly.
    by_video_full = {
        1: [{"adaface": ada, "w600k": None, "embedding": _unit(3, 128)}],
        2: [{"adaface": ada, "w600k": None, "embedding": _unit(4, 128)}],
    }
    assert _dominant_space(by_video_full) == "adaface"


def test_rebuild_all_prototypes_uses_single_backbone_and_matching_crops(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "proto.db", encrypted=False)
    try:
        with db.tx() as conn:
            sid = _seed_source(conn, str(tmp_path))
            aid = _seed_actress(conn)
            v1 = _seed_video(conn, sid, str(tmp_path / "1.mp4"), "1.mp4", aid)
            v2 = _seed_video(conn, sid, str(tmp_path / "2.mp4"), "2.mp4", aid)
            v3 = _seed_video(conn, sid, str(tmp_path / "3.mp4"), "3.mp4", aid)
            _seed_obs(conn, v1, aid, _unit(1, 128), adaface=_unit(10, 512), crop="ada_crop1.jpg")
            _seed_obs(conn, v2, aid, _unit(2, 128), adaface=_with_cos(_unit(10, 512), 0.1, 12), crop="ada_crop2.jpg")
            _seed_obs(conn, v3, aid, _unit(3, 128), w600k=_unit(11, 512), crop="w_crop.jpg")
        _rebuild_all_prototypes(db)
        with db.read() as conn:
            rows = conn.execute("SELECT crop_asset_rel FROM actress_prototypes WHERE actress_id = ?", (aid,)).fetchall()
        # Coverage picks adaface (2 obs > 1 w600k obs); w600k row is never mixed in.
        rels = {r["crop_asset_rel"] for r in rows}
        assert "w_crop.jpg" not in rels
        assert rels and rels <= {"ada_crop1.jpg", "ada_crop2.jpg"}
    finally:
        db.close()


# ---- Round-2 Audit Regression Tests ----

def test_body_cue_accepts_list_same_frame_pairs_without_crash() -> None:
    app_vec = _unit(1, 144)
    face_a = _unit(2, 128)
    face_close = _with_cos(face_a, 0.40, 4)
    obs = [
        {"video_id": 1, "local_group": 0, "frame_key": "f1", "source_ref": "10.0s", "pose_yaw": 0.5, "appearance": app_vec, "embedding": face_a},
        {"video_id": 1, "local_group": 1, "frame_key": "f2", "source_ref": "12.0s", "pose_yaw": 0.05, "appearance": app_vec, "embedding": face_close},
        {"video_id": 1, "local_group": 2, "frame_key": "f1", "source_ref": "10.0s", "pose_yaw": 0.05, "appearance": _unit(9, 144), "embedding": _unit(10, 128)},
    ]
    sf_list = [(0, 2)]
    _apply_body_cue_within_video_links(obs, sf_list)
    assert isinstance(sf_list, list)
    assert obs[0]["local_group"] == obs[1]["local_group"]
    assert len(sf_list) == 1


def test_face_quality_score_is_smooth_across_one() -> None:
    base = {
        "det_score": 0.9,
        "sharpness": 35.0,
        "pose_yaw": 0.05,
        "pose_pitch": 0.05,
        "bbox_json": "[0,0,96,96]",
        "detector_kind": "scrfd",
    }
    vals = [0.81, 0.99, 1.0, 1.01, 1.5, 3.5, 5.5]
    scores = [face_quality_score({**base, "fiqa_quality": v}) for v in vals]
    assert all(scores[i] < scores[i + 1] for i in range(len(scores) - 1)), scores
    assert abs(scores[3] - scores[2]) < 0.02


def test_observation_is_weak_face_parses_bbox_json_string() -> None:
    from framekeep.appearance import observation_is_weak_face
    assert observation_is_weak_face({"pose_yaw": 0.0, "sharpness": 40.0, "bbox_json": "[10, 20, 32, 32]"})
    assert not observation_is_weak_face({"pose_yaw": 0.0, "sharpness": 40.0, "bbox_json": "[10, 20, 80, 80]"})


def test_embed_512_batch_rejects_nan_and_skips_bad_batch_on_next_chunk() -> None:
    eng = FaceEngine(MagicMock())
    sess = MagicMock()
    sess.get_outputs.return_value = [MagicMock(shape=["batch", 512])]
    sess.get_inputs.return_value = [MagicMock(name="input", shape=["batch", 3, 112, 112])]
    batch_calls: list[int] = []

    def _run(_out, feed):
        arr = next(iter(feed.values()))
        batch_calls.append(int(arr.shape[0]))
        if arr.shape[0] > 1:
            return [np.full((arr.shape[0], 512), np.nan, dtype=np.float32)]
        return [np.ones((1, 512), dtype=np.float32)]

    sess.run.side_effect = _run
    crops = [np.zeros((112, 112, 3), dtype=np.uint8) for _ in range(4)]
    out = eng._embed_512_batch(sess, crops, is_bgr=True, max_chunk=2)
    assert len(out) == 4
    assert all(v is not None and np.all(np.isfinite(v)) for v, _ in out)
    # Chunk 1 tried batch=4 once, failed on NaN, and chunk 2 must NOT retry batch > 1.
    assert batch_calls.count(4) == 1
    assert eng._sess_batch2_ok.get(id(sess)) is False


def test_hwaccel_does_not_blacklist_when_software_fallback_also_fails(monkeypatch) -> None:
    hwaccel._reset_failed_accels()
    monkeypatch.setattr(hwaccel, "probe_hwaccels", lambda force=False: ["cuda"])
    monkeypatch.setattr("framekeep.media.find_ffmpeg_binary", lambda _name: "ffmpeg")
    monkeypatch.setattr("framekeep.thumbnails._extract_frame_ffmpeg", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        hwaccel.subprocess,
        "run",
        lambda *_a, **_kw: MagicMock(returncode=1, stdout=b"", stderr=b"Invalid data found when processing input"),
    )
    for _ in range(5):
        img, method = hwaccel.extract_frame_hwaccel(Path("corrupt.mp4"), 1.0, prefer_hwaccel=True)
        assert img is None and method == "none"
    assert "cuda" not in hwaccel._FAILED_ACCELS
    hwaccel._reset_failed_accels()


def test_graph_cluster_padded_zero_mask_must_link_and_borderline_crops() -> None:
    base = _unit(901, 128)
    # Create negative-similarity pair with mismatched prototype counts (1 vs 3) so padding zeros would corrupt!
    neg1 = _with_cos(base, -0.3, 902)
    neg2 = _with_cos(base, -0.5, 903)
    g1 = GroupProfile(group_id=1, embeddings=base[None], qualities=np.ones(1, np.float32), best_crop_ref="c1.jpg")
    g2 = GroupProfile(group_id=2, embeddings=np.stack([neg1, neg2, _with_cos(base, -0.7, 904)]), qualities=np.ones(3, np.float32), best_crop_ref="c2.jpg")
    g3 = GroupProfile(group_id=3, embeddings=_with_cos(base, 0.59, 905)[None], qualities=np.ones(1, np.float32), best_crop_ref="c3.jpg")
    res = cluster_groups_global_graph([g1, g2, g3], must_links={(1, 2)}, sface_floor=0.62)
    # Explicit must_link (1, 2) must survive anti-chaining / community repair.
    assert any(1 in c and 2 in c for c in res["final_clusters"].values())
    # Borderline pair (1, 3) at cos=0.59 carries crop_a / crop_b.
    bp = [p for p in res["borderline_pairs"] if (p["actress_a"], p["actress_b"]) == (1, 3)]
    assert bp and bp[0]["crop_a"] == "c1.jpg" and bp[0]["crop_b"] == "c3.jpg"


def test_adapter_deduplicates_borderline_and_exclusions(tmp_path: Path) -> None:
    from framekeep.grouping_adapter import collect_training_pairs
    db = ProfileDatabase("default", tmp_path / "dedup.db", encrypted=False)
    try:
        with db.tx() as conn:
            sid = _seed_source(conn, str(tmp_path))
            a1 = _seed_actress(conn)
            a2 = _seed_actress(conn)
            v1 = _seed_video(conn, sid, str(tmp_path / "1.mp4"), "1.mp4", a1)
            v2 = _seed_video(conn, sid, str(tmp_path / "2.mp4"), "2.mp4", a2)
            _seed_obs(conn, v1, a1, _unit(1, 128), crop="1.jpg")
            _seed_obs(conn, v2, a2, _unit(2, 128), crop="2.jpg")
            now = time.time()
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at) VALUES (?, ?, 0.55, 'borderline', 'different', ?)",
                (a1, a2, now),
            )
            conn.execute(
                "INSERT INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', ?, ?)",
                (a1, a2, v1, now),
            )
            conn.execute(
                "INSERT INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'vision_veto', ?, ?)",
                (a1, a2, v2, now),
            )
            pairs = collect_training_pairs(conn)
        assert len(pairs) == 1
    finally:
        db.close()


def test_config_rejects_invalid_grouping_thresholds(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path / "cfg")
    with pytest.raises(ValueError):
        cfg.update_ai(grouping_thresholds_json='{"strong_single_merge_cos": 0.0}')
    with pytest.raises(ValueError):
        cfg.update_ai(grouping_thresholds_json='{"strong_single_merge_cos": NaN}')
    cfg.update_ai(grouping_thresholds_json='{"strong_single_merge_cos": 0.65}')


def test_face_scan_queue_paused_dedup_and_cancel_protection(tmp_path: Path) -> None:
    from framekeep.face_scan_queue import finish_item, restore_interrupted
    db = ProfileDatabase("default", tmp_path / "qp.db", encrypted=False)
    try:
        with db.tx() as conn:
            set_queue_control(conn, "pause")
            it1 = enqueue_scan(conn, scope="new", priority=0)
            assert it1["status"] == "paused"
            it2 = enqueue_scan(conn, scope="new", priority=10)
            assert it2["id"] == it1["id"] and it2["priority"] == 10
            # restore_interrupted must keep paused invariant.
            conn.execute("UPDATE face_scan_queue SET status = 'running' WHERE id = ?", (it1["id"],))
            restore_interrupted(conn)
            st = conn.execute("SELECT status FROM face_scan_queue WHERE id = ?", (it1["id"],)).fetchone()[0]
            assert st == "paused"
            # finish_item must never overwrite an explicit 'cancelled' row.
            set_queue_control(conn, "cancel")
            finish_item(conn, it1["id"], "completed")
            st2 = conn.execute("SELECT status FROM face_scan_queue WHERE id = ?", (it1["id"],)).fetchone()[0]
            assert st2 == "cancelled"
    finally:
        db.close()


# ---- Round-3 Audit Regression Tests ----

def test_config_rejects_null_threshold_with_value_error(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path / "cfg_r3")
    with pytest.raises(ValueError):
        cfg.update_ai(grouping_thresholds_json='{"strong_single_merge_cos": null}')
    with pytest.raises(ValueError):
        cfg.update_ai(grouping_thresholds_json='{"strong_single_merge_cos": []}')


def test_revert_clears_legacy_config_and_superuser_never_falls_back(tmp_path: Path) -> None:
    from framekeep.grouping_calibration import (
        DEFAULT_THRESHOLDS,
        active_thresholds,
        apply_recommended_thresholds,
        revert_thresholds,
    )
    cfg = ConfigStore(tmp_path / "cfg_iso")
    cfg.update_ai(grouping_thresholds_json='{"strong_single_merge_cos": 0.77}')
    su_db = ProfileDatabase("superuser", tmp_path / "su.db", encrypted=False)
    def_db = ProfileDatabase("default", tmp_path / "def.db", encrypted=False)
    try:
        # Super User must NOT fall back to plaintext config.json.
        assert active_thresholds(cfg, db=su_db)["strong_single_merge_cos"] == DEFAULT_THRESHOLDS["strong_single_merge_cos"]
        # Reverting Default must clear legacy config.json fallback too.
        apply_recommended_thresholds(cfg, {"strong_single_merge_cos": 0.71}, db=def_db)
        assert active_thresholds(cfg, db=def_db)["strong_single_merge_cos"] == 0.71
        revert_thresholds(cfg, db=def_db)
        assert active_thresholds(cfg, db=def_db)["strong_single_merge_cos"] == DEFAULT_THRESHOLDS["strong_single_merge_cos"]
    finally:
        su_db.close()
        def_db.close()


def test_incremental_blocks_bidirectional_singleton_chaining(tmp_path: Path) -> None:
    from framekeep.incremental_grouping import incremental_group_saved_faces
    cfg = ConfigStore(tmp_path / "cfg_chain")
    cfg.update_ai(enable_incremental_grouping=True)
    db = ProfileDatabase("default", tmp_path / "chain.db", encrypted=False)
    try:
        base = _unit(700, 128)
        b_vec = _with_cos(base, 0.72, 701)
        c_vec = _with_cos(base, 0.70, 702)
        with db.tx() as conn:
            sid = _seed_source(conn, str(tmp_path))
            a1 = _seed_actress(conn)
            a2 = _seed_actress(conn)
            a3 = _seed_actress(conn)
            v1 = _seed_video(conn, sid, str(tmp_path / "1.mp4"), "1.mp4", a1)
            v2 = _seed_video(conn, sid, str(tmp_path / "2.mp4"), "2.mp4", a2)
            v3 = _seed_video(conn, sid, str(tmp_path / "3.mp4"), "3.mp4", a3)
            _seed_obs(conn, v1, a1, base, crop="1.jpg")
            _seed_obs(conn, v2, a2, b_vec, crop="2.jpg")
            _seed_obs(conn, v3, a3, c_vec, crop="3.jpg")
        res = incremental_group_saved_faces(db=db, config_store=cfg, profile="default", full_regroup=False)
        # Only one singleton pair merges; third singleton must NOT chain onto the merged singleton winner.
        assert res["groups_merged"] == 1
    finally:
        db.close()


def test_graph_cluster_filters_merged_and_non_authoritative_borderline_pairs() -> None:
    ada1 = _unit(810, 512)
    ada2 = _with_cos(ada1, 0.85, 811)  # Strong AdaFace match -> merges!
    sf1 = _unit(812, 128)
    sf2 = _with_cos(sf1, 0.59, 813)  # Borderline in SFace, but 512-D is authoritative!
    g1 = GroupProfile(group_id=1, embeddings=sf1[None], qualities=np.ones(1, np.float32), adaface_embeddings=ada1[None])
    g2 = GroupProfile(group_id=2, embeddings=sf2[None], qualities=np.ones(1, np.float32), adaface_embeddings=ada2[None])
    res = cluster_groups_global_graph([g1, g2], sface_floor=0.62, floor_512=0.50)
    assert res["groups_merged"] == 1
    assert not any({bp["actress_a"], bp["actress_b"]} == {1, 2} for bp in res["borderline_pairs"])


def test_actress_cleanup_dominant_space_uses_clean_pool() -> None:
    ada = _unit(820, 512)
    by_video = {
        1: [{"adaface": ada, "w600k": None, "embedding": _unit(821, 128), "det_score": 0.92, "sharpness": 40.0, "pose_yaw": 0.0, "pose_pitch": 0.0, "bbox_json": "[0,0,90,90]", "detector_kind": "scrfd"}],
        # Video 2 has a clean SFace-only obs and a DIRTY AdaFace obs -> must pick SFace, not AdaFace!
        2: [
            {"adaface": None, "w600k": None, "embedding": _unit(822, 128), "det_score": 0.92, "sharpness": 40.0, "pose_yaw": 0.0, "pose_pitch": 0.0, "bbox_json": "[0,0,90,90]", "detector_kind": "scrfd"},
            {"adaface": ada, "w600k": None, "embedding": _unit(823, 128), "det_score": 0.20, "sharpness": 1.0, "pose_yaw": 0.9, "pose_pitch": 0.9, "bbox_json": "[0,0,20,20]", "detector_kind": "scrfd"},
        ],
    }
    assert _dominant_space(by_video) == "embedding"


def test_list_actresses_supports_named_filter_and_sort_by(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from framekeep.api import FramekeepRuntime

    rt = FramekeepRuntime(data_dir=tmp_path / "data_list_actresses")
    try:
        db = rt.db_for("default")
        with db.tx() as conn:
            sid = _seed_source(conn, str(tmp_path))
            a_zeta = _seed_actress(conn, name="Zeta")
            a_alpha = _seed_actress(conn, name="Alpha")
            a_anon = _seed_actress(conn, name=None)
            # Update timestamps explicitly for deterministic recent sorting
            conn.execute("UPDATE actresses SET updated_at = 100 WHERE id = ?", (a_zeta,))
            conn.execute("UPDATE actresses SET updated_at = 300 WHERE id = ?", (a_alpha,))
            conn.execute("UPDATE actresses SET updated_at = 200 WHERE id = ?", (a_anon,))
            _seed_video(conn, sid, str(tmp_path / "v1.mp4"), "v1.mp4", a_zeta)
            _seed_video(conn, sid, str(tmp_path / "v2.mp4"), "v2.mp4", a_zeta)
            _seed_video(conn, sid, str(tmp_path / "v3.mp4"), "v3.mp4", a_alpha)
            _seed_video(conn, sid, str(tmp_path / "v4.mp4"), "v4.mp4", a_anon)

        client = TestClient(rt.app)
        r_unnamed = client.get("/api/actresses?named_filter=unnamed")
        assert r_unnamed.status_code == 200
        assert [it["id"] for it in r_unnamed.json()["items"]] == [a_anon]

        r_named_alpha = client.get("/api/actresses?named_filter=named&sort_by=name")
        assert r_named_alpha.status_code == 200
        assert [it["name"] for it in r_named_alpha.json()["items"]] == ["Alpha", "Zeta"]

        r_recent = client.get("/api/actresses?sort_by=recent")
        assert r_recent.status_code == 200
        assert [it["id"] for it in r_recent.json()["items"]] == [a_alpha, a_anon, a_zeta]

        # ETag must differ between different sort_by / named_filter queries
        assert r_named_alpha.headers.get("etag") != r_recent.headers.get("etag")
    finally:
        rt.shutdown()
