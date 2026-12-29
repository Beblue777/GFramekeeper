"""Quality tiers, sampling plans, 512-D primary scoring, graph clustering, calibration, schema 15."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from framekeep import SCHEMA_VERSION
from framekeep.api import FramekeepRuntime
from framekeep.config import ConfigStore
from framekeep.db import ProfileDatabase
from framekeep.face_quality import face_quality_score, observation_is_exemplar_quality
from framekeep.face_sampling import plan_costar_sample_times, plan_scene_sample_times
from framekeep.graph_cluster import cluster_groups_global_graph
from framekeep.grouping import (
    GroupProfile,
    _emb_to_bytes,
    _primary_backbone_sim,
    auto_group_saved_faces,
)
from framekeep.grouping_calibration import (
    apply_recommended_thresholds,
    revert_thresholds,
    run_threshold_sweep,
    sample_calibration_pairs,
    save_calibration_label,
)


def _unit(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def _with_cos(base: np.ndarray, target_cos: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ortho = rng.normal(size=base.shape[0]).astype(np.float32)
    ortho = ortho - float(np.dot(ortho, base)) * base
    n = float(np.linalg.norm(ortho))
    ortho = ortho / n if n > 1e-8 else ortho
    out = target_cos * base + float(np.sqrt(max(0.0, 1.0 - target_cos * target_cos))) * ortho
    return out / float(np.linalg.norm(out))


def _group(gid: int, emb: np.ndarray, *, w600k: np.ndarray | None = None, name: str | None = None) -> GroupProfile:
    return GroupProfile(
        group_id=gid,
        embeddings=np.stack([emb]),
        qualities=np.array([20.0], dtype=np.float32),
        sources=("frame",),
        crop_refs=("c.jpg",),
        is_named=bool(name),
        canonical_name=name,
        w600k_embeddings=np.stack([w600k]) if w600k is not None else None,
    )


def _seed_source(conn: Any, root: str) -> int:
    cur = conn.execute(
        "INSERT INTO sources (path, name, status, created_at) VALUES (?, 'src', 'online', ?)",
        (root, time.time()),
    )
    return int(cur.lastrowid)


def _seed_actress(conn: Any, name: str | None = None) -> int:
    now = time.time()
    cur = conn.execute(
        "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (?, ?, 0, 'scan', ?, ?)",
        (name, 1 if name else 0, now, now),
    )
    return int(cur.lastrowid)


def _seed_video(conn: Any, source_id: int, path: str, filename: str) -> int:
    now = time.time()
    cur = conn.execute(
        """
        INSERT INTO videos (
            source_id, path, filename, ext, title, size_bytes, mtime_ns, quick_hash,
            duration, probe_status, is_missing, added_at, updated_at
        ) VALUES (?, ?, ?, '.mp4', ?, 100, 1, 'q', 300.0, 'ok', 0, ?, ?)
        """,
        (source_id, path, filename, Path(filename).stem, now, now),
    )
    return int(cur.lastrowid)


def _seed_obs(conn: Any, video_id: int, actress_id: int, emb: np.ndarray, *, w600k: np.ndarray | None = None) -> None:
    conn.execute(
        """
        INSERT INTO face_observations (
            video_id, actress_id, source_kind, source_ref, frame_key, crop_asset_rel,
            bbox_json, det_score, sharpness, pose_yaw, pose_pitch, embedding, emb_w600k,
            detector_kind, occlusion_score, eligible_cross_video, created_at
        ) VALUES (?, ?, 'frame', '1.0s', ?, ?, '[0,0,80,80]', 0.92, 40.0, 0.0, 0.0, ?, ?, 'scrfd', 0.9, 1, ?)
        """,
        (
            video_id,
            actress_id,
            f"v{video_id}:f1",
            f"crops/v{video_id}.jpg",
            _emb_to_bytes(emb),
            _emb_to_bytes(w600k) if w600k is not None else None,
            time.time(),
        ),
    )
    conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (actress_id, video_id))


def test_schema_fresh_init_and_14_to_15(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 17
    db = ProfileDatabase("default", tmp_path / "fresh.db", encrypted=False)
    try:
        assert db.schema_version == 17
        with db.read() as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "grouping_calibration_labels" in names
    finally:
        db.close()

    db_path = tmp_path / "from14.db"
    db = ProfileDatabase("default", db_path, encrypted=False)
    db.close()
    raw = __import__("sqlite3").connect(str(db_path))
    raw.execute("DROP TABLE IF EXISTS grouping_calibration_labels")
    raw.execute("DELETE FROM schema_migrations WHERE version >= 15")
    raw.commit()
    raw.close()
    migrated = ProfileDatabase("default", db_path, encrypted=False)
    try:
        assert migrated.schema_version == 17
        with migrated.read() as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "grouping_calibration_labels" in names
        assert "grouping_merge_events" in names
    finally:
        migrated.close()


def test_quality_tiers_keep_loose_detection_but_gate_exemplars() -> None:
    clean = {
        "det_score": 0.92,
        "sharpness": 40.0,
        "pose_yaw": 0.05,
        "pose_pitch": 0.04,
        "occlusion_score": 0.88,
        "bbox_json": "[0,0,80,80]",
        "detector_kind": "scrfd",
        "fiqa_quality": 0.81,
    }
    dirty = {
        "det_score": 0.60,
        "sharpness": 8.0,
        "pose_yaw": 0.70,
        "pose_pitch": 0.55,
        "occlusion_score": 0.20,
        "bbox_json": "[0,0,30,30]",
        "detector_kind": "scrfd",
    }
    assert observation_is_exemplar_quality(clean)
    assert not observation_is_exemplar_quality(dirty)
    assert face_quality_score(clean) > face_quality_score(dirty)


def test_scene_and_costar_sampling_plans() -> None:
    frames = {
        1.0: np.zeros((8, 8), dtype=np.uint8),
        2.0: np.zeros((8, 8), dtype=np.uint8),
        3.0: np.full((8, 8), 80, dtype=np.uint8),
        4.0: np.full((8, 8), 80, dtype=np.uint8),
    }

    def read_gray(ts: float):
        key = min(frames, key=lambda t: abs(t - ts))
        return frames[key]

    cuts = plan_scene_sample_times(12.0, {1.0}, read_gray=read_gray, probe_count=4)
    assert cuts
    extra = plan_costar_sample_times(30.0, [6.0], {6.0})
    assert extra
    assert all(abs(t - 6.0) >= 0.7 for t in extra)


def test_512d_primary_scoring_and_sface_fallback() -> None:
    ev_512 = {
        "max_sim": 0.40,
        "consensus_sim": 0.40,
        "adaface_max_sim": 0.56,
        "adaface_anchor_sim": 0.54,
        "adaface_second_disjoint": 0.52,
        "w600k_max_sim": None,
        "w600k_anchor_sim": None,
    }
    score, backbone = _primary_backbone_sim(ev_512, False, prefer_512d=True)
    assert backbone == "sface"
    ev_512["max_sim"] = 0.50
    ev_512["consensus_sim"] = 0.50
    ev_512["adaface_max_sim"] = 0.62
    ev_512["adaface_anchor_sim"] = 0.60
    score, backbone = _primary_backbone_sim(ev_512, False, prefer_512d=True)
    assert backbone == "adaface"
    assert score >= 0.54
    ev_sface = {"max_sim": 0.66, "consensus_sim": 0.66}
    score2, backbone2 = _primary_backbone_sim(ev_sface, False, prefer_512d=True)
    assert backbone2 == "sface"
    assert score2 == 0.66


def test_global_graph_must_link_cannot_link_and_anti_bridge() -> None:
    a = _unit(1)
    b = _with_cos(a, 0.78, 2)
    c = _with_cos(a, 0.20, 3)
    groups = [_group(1, a), _group(2, b), _group(3, c)]
    linked = cluster_groups_global_graph(groups, must_links={(1, 2)})
    assert any(set(mem) >= {1, 2} for mem in linked["final_clusters"].values())
    blocked = cluster_groups_global_graph(groups, exclusions={(1, 2)})
    assert not any(set(mem) >= {1, 2} for mem in blocked["final_clusters"].values())
    assert all(ev["rule"] == "global_graph" for ev in linked["merge_provenance"])


def test_auto_group_global_graph_writes_provenance(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "g.db", encrypted=False)
    cfg = ConfigStore(tmp_path / "cfg")
    cfg.update_ai(clustering_mode="global_graph")
    try:
        base = _unit(11)
        with db.tx() as conn:
            sid = _seed_source(conn, str(tmp_path / "lib"))
            a1 = _seed_actress(conn)
            a2 = _seed_actress(conn)
            v1 = _seed_video(conn, sid, str(tmp_path / "lib" / "a.mp4"), "a.mp4")
            v2 = _seed_video(conn, sid, str(tmp_path / "lib" / "b.mp4"), "b.mp4")
            _seed_obs(conn, v1, a1, base)
            _seed_obs(conn, v2, a2, _with_cos(base, 0.80, 12))
        summary = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
        assert summary["clustering_mode"] == "global_graph"
        with db.read() as conn:
            n = conn.execute("SELECT COUNT(*) FROM grouping_merge_events WHERE rule = 'global_graph'").fetchone()[0]
        assert int(n) >= 1
    finally:
        db.close()


def test_embedding_backfill_fills_missing_512d_from_saved_crops(tmp_path: Path) -> None:
    import cv2
    from framekeep.grouping import _backfill_ensemble_embeddings

    cfg = ConfigStore(tmp_path / "data")
    db = ProfileDatabase("default", tmp_path / "data" / "default.db", encrypted=False)
    crop_dir = cfg.profile_media_dir("default", "face_crops")
    crop_dir.mkdir(parents=True, exist_ok=True)
    crop_path = crop_dir / "c1.jpg"
    cv2.imwrite(str(crop_path), np.full((112, 112, 3), 140, dtype=np.uint8))
    rel = crop_path.relative_to(cfg.profile_dir("default")).as_posix()
    w = _unit(77, 512)

    class _FakeFaceEngine:
        def active_secondary_model_info(self):
            return "arcface-w600k", "w600k.onnx"

        def active_face_stack_info(self):
            return {
                "ensemble_enabled": True,
                "w600k_ready": True,
                "adaface_ready": False,
                "occluder_ready": False,
                "role_filter_ready": False,
            }

        def embed_ensemble_from_crop(self, _bgr, **_kwargs):
            return {"w600k": w, "adaface": None, "aux_embedding": None, "aux_model_id": None}

    try:
        with db.tx() as conn:
            sid = _seed_source(conn, str(tmp_path / "lib"))
            vid = _seed_video(conn, sid, str(tmp_path / "lib" / "v.mp4"), "v.mp4")
            aid = _seed_actress(conn)
            conn.execute(
                """
                INSERT INTO face_observations (
                    video_id, actress_id, source_kind, source_ref, frame_key, crop_asset_rel,
                    bbox_json, det_score, sharpness, pose_yaw, pose_pitch, embedding,
                    detector_kind, occlusion_score, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '1.0s', 'v1:f1', ?, '[0,0,80,80]', 0.92, 40.0, 0.0, 0.0, ?, 'scrfd', 0.9, 1, ?)
                """,
                (vid, aid, rel, _emb_to_bytes(_unit(78)), time.time()),
            )
        out = _backfill_ensemble_embeddings(
            db=db,
            config_store=cfg,
            face_engine=_FakeFaceEngine(),  # type: ignore[arg-type]
            profile="default",
            preview_key=None,
        )
        assert int(out["w600k_backfilled"]) >= 1
        with db.read() as conn:
            blob = conn.execute("SELECT emb_w600k FROM face_observations").fetchone()[0]
        assert blob is not None
    finally:
        db.close()


def test_calibration_labels_sweep_apply_revert(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "c.db", encrypted=False)
    cfg = ConfigStore(tmp_path / "cfg")
    try:
        base = _unit(21)
        other = _unit(22)
        with db.tx() as conn:
            sid = _seed_source(conn, str(tmp_path / "lib"))
            a1 = _seed_actress(conn)
            a2 = _seed_actress(conn)
            a3 = _seed_actress(conn)
            v1 = _seed_video(conn, sid, str(tmp_path / "lib" / "a.mp4"), "a.mp4")
            v2 = _seed_video(conn, sid, str(tmp_path / "lib" / "b.mp4"), "b.mp4")
            v3 = _seed_video(conn, sid, str(tmp_path / "lib" / "c.mp4"), "c.mp4")
            _seed_obs(conn, v1, a1, base)
            _seed_obs(conn, v2, a2, _with_cos(base, 0.82, 23))
            _seed_obs(conn, v3, a3, other)
            pairs = sample_calibration_pairs(conn, limit=6)
            assert pairs
            save_calibration_label(conn, video_a=v1, video_b=v2, label="same", actress_a=a1, actress_b=a2, score=0.82)
            save_calibration_label(conn, video_a=v1, video_b=v3, label="different", actress_a=a1, actress_b=a3, score=0.10)
        sweep = run_threshold_sweep(db=db, config_store=cfg, profile="default")
        assert sweep["recommended"]["false_merges"] >= 0
        applied = apply_recommended_thresholds(cfg, sweep["recommended"]["thresholds"])
        assert "strong_single_merge_cos" in applied
        assert cfg.config.ai.grouping_thresholds_json
        defaults = revert_thresholds(cfg)
        assert cfg.config.ai.grouping_thresholds_json == ""
        assert defaults["strong_single_merge_cos"] == 0.62
    finally:
        db.close()


def test_calibration_api_and_settings(tmp_path: Path) -> None:
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    client = TestClient(rt.app)
    try:
        settings = client.get("/api/ai/settings").json()["settings"]
        assert settings["clustering_mode"] == "legacy_pairwise"
        put = client.put("/api/ai/settings", json={"clustering_mode": "global_graph", "prefer_512d_backbone": True})
        assert put.status_code == 200
        assert put.json()["settings"]["clustering_mode"] == "global_graph"
        pairs = client.get("/api/grouping/calibration/pairs")
        assert pairs.status_code == 200
        revert = client.post("/api/grouping/calibration/revert")
        assert revert.status_code == 200
        apply = client.post("/api/grouping/calibration/apply", json={"thresholds": {"strong_single_merge_cos": 0.64}})
        assert apply.status_code == 200
        assert json.loads(client.get("/api/ai/settings").json()["settings"]["grouping_thresholds_json"])["strong_single_merge_cos"] == 0.64
    finally:
        rt.shutdown()
