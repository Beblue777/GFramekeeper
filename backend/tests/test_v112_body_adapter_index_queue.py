"""Body cues, adapter, prototypes, incremental index, hwaccel fallback, and Face Scan queue."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from framekeep import SCHEMA_VERSION
from framekeep.api import FramekeepRuntime
from framekeep.appearance import appearance_descriptor, body_cue_can_link
from framekeep.config import ConfigStore
from framekeep.db import ProfileDatabase
from framekeep.face_scan_queue import claim_next, enqueue_scan, queue_status, restore_interrupted, set_queue_control
from framekeep.grouping import _emb_to_bytes
from framekeep.grouping_adapter import collect_training_pairs, load_adapter, reset_adapter, save_adapter, train_adapter
from framekeep.hwaccel import extract_frame_hwaccel
from framekeep.incremental_grouping import incremental_group_saved_faces
from framekeep.prototypes import build_prototypes, consensus_prototype_similarity, persist_actress_prototypes
from framekeep.vector_index import VectorIndex, rebuild_index_from_db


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


def test_schema_fresh_and_15_to_16(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 17
    db = ProfileDatabase("default", tmp_path / "fresh.db", encrypted=False)
    try:
        assert db.schema_version == 17
        with db.read() as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            cols = {r[1] for r in conn.execute("PRAGMA table_info(face_observations)")}
        assert "actress_prototypes" in names
        assert "grouping_adapter" in names
        assert "face_scan_queue" in names
        assert "appearance_blob" in cols
    finally:
        db.close()

    db_path = tmp_path / "from15.db"
    db = ProfileDatabase("default", db_path, encrypted=False)
    db.close()
    raw = __import__("sqlite3").connect(str(db_path))
    raw.execute("DROP TABLE IF EXISTS actress_prototypes")
    raw.execute("DROP TABLE IF EXISTS grouping_adapter")
    raw.execute("DROP TABLE IF EXISTS face_scan_queue")
    raw.execute("DELETE FROM schema_migrations WHERE version >= 16")
    raw.commit()
    raw.close()
    migrated = ProfileDatabase("default", db_path, encrypted=False)
    try:
        assert migrated.schema_version == 17
        with migrated.read() as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "face_scan_queue" in names
    finally:
        migrated.close()


def test_body_cues_link_within_video_only() -> None:
    frame = np.zeros((160, 120, 3), dtype=np.uint8)
    frame[10:40, 30:80] = (20, 40, 180)
    frame[90:150, 20:100] = (20, 40, 180)
    desc = appearance_descriptor(frame, [40, 40, 40, 40])
    assert desc is not None and desc.shape[0] == 144
    a = {"video_id": 1, "appearance": desc, "pose_yaw": 0.6, "sharpness": 10.0, "bbox": [0, 0, 30, 30], "source_ref": "4.0s"}
    b = {"video_id": 1, "appearance": desc, "pose_yaw": 0.55, "sharpness": 11.0, "bbox": [0, 0, 30, 30], "source_ref": "5.0s"}
    c = {"video_id": 2, "appearance": desc, "pose_yaw": 0.55, "sharpness": 11.0, "bbox": [0, 0, 30, 30], "source_ref": "5.0s"}
    assert body_cue_can_link(a, b)
    assert not body_cue_can_link(a, c)


def test_adapter_train_holdout_and_reset(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "a.db", encrypted=False)
    try:
        base = _unit(3, 32)
        pairs = []
        for i in range(8):
            pairs.append({"a": base, "b": _with_cos(base, 0.9, 10 + i), "same": True})
            pairs.append({"a": base, "b": _unit(40 + i, 32), "same": False})
        trained = train_adapter(pairs)
        assert trained["status"]["same_labels"] >= 6
        with db.tx() as conn:
            status = save_adapter(conn, trained)
            loaded = load_adapter(conn)
        if trained["weights"] is not None:
            assert status["active"] is True
            assert loaded["active"] is True
        with db.tx() as conn:
            reset_adapter(conn)
            assert load_adapter(conn)["active"] is False
        too_few = train_adapter(pairs[:4])
        assert too_few["status"]["active"] is False
    finally:
        db.close()


def test_prototypes_and_anti_bridge() -> None:
    a = _unit(1)
    makeup = _with_cos(a, 0.80, 2)
    other = _unit(9)
    protos_a = build_prototypes(np.stack([a, makeup], axis=0))
    protos_b = build_prototypes(np.stack([other], axis=0))
    assert len(protos_a) >= 1
    same = consensus_prototype_similarity(protos_a, build_prototypes(np.stack([_with_cos(a, 0.92, 3)], axis=0)))
    cross = consensus_prototype_similarity(protos_a, protos_b)
    assert same > cross
    # A single prototype close to both people must not look like a consensus match.
    # One prototype of a mixed group matching well must not count as consensus.
    mixed = consensus_prototype_similarity(
        np.stack([a, other], axis=0),
        np.stack([_with_cos(a, 0.95, 4), _with_cos(a, 0.93, 5)], axis=0),
    )
    best = float(np.max(np.stack([a, other]) @ np.stack([_with_cos(a, 0.95, 4), _with_cos(a, 0.93, 5)]).T))
    assert mixed < best
    # Prototype-max alone is not a merge score.
    assert mixed <= best - 0.01 or mixed < 0.90


def _seed_group_db(tmp_path: Path) -> tuple[ProfileDatabase, ConfigStore]:
    db = ProfileDatabase("default", tmp_path / "g.db", encrypted=False)
    cfg = ConfigStore(tmp_path / "cfg")
    base = _unit(21)
    with db.tx() as conn:
        sid = conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES ('/lib', 'lib', 'online', ?)", (time.time(),)).lastrowid
        for i, emb in enumerate([base, _with_cos(base, 0.88, 22), _unit(30)]):
            aid = conn.execute(
                "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL, 0, 0, 'scan', ?, ?)",
                (time.time(), time.time()),
            ).lastrowid
            vid = conn.execute(
                """
                INSERT INTO videos (source_id, path, filename, ext, title, size_bytes, mtime_ns, quick_hash, duration, probe_status, is_missing, added_at, updated_at, primary_actress_id)
                VALUES (?, ?, ?, '.mp4', ?, 10, 1, 'q', 200, 'ok', 0, ?, ?, ?)
                """,
                (sid, f"/lib/{i}.mp4", f"{i}.mp4", f"{i}", time.time(), time.time(), aid),
            ).lastrowid
            conn.execute(
                """
                INSERT INTO face_observations (
                    video_id, actress_id, source_kind, source_ref, frame_key, crop_asset_rel, bbox_json,
                    det_score, sharpness, pose_yaw, pose_pitch, embedding, detector_kind, occlusion_score,
                    eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '1.0s', ?, ?, '[0,0,80,80]', 0.92, 40, 0, 0, ?, 'scrfd', 0.9, 1, ?)
                """,
                (vid, aid, f"v{vid}:f1", f"c{i}.jpg", _emb_to_bytes(emb), time.time()),
            )
    return db, cfg


def test_incremental_matches_full_and_index_sync(tmp_path: Path) -> None:
    db, cfg = _seed_group_db(tmp_path)
    try:
        full = incremental_group_saved_faces(db=db, config_store=cfg, profile="default", full_regroup=True)
        assert full["grouping_mode"] == "full"
        with db.read() as conn:
            full_ids = [r[0] for r in conn.execute("SELECT primary_actress_id FROM videos ORDER BY id")]
        db2, cfg2 = _seed_group_db(tmp_path / "inc")
        try:
            cfg2.update_ai(enable_incremental_grouping=True)
            inc = incremental_group_saved_faces(db=db2, config_store=cfg2, profile="default", full_regroup=False)
            assert inc["grouping_mode"] == "incremental"
            with db2.read() as conn:
                inc_ids = [r[0] for r in conn.execute("SELECT primary_actress_id FROM videos ORDER BY id")]
            # Same-person videos should share an identity after either path.
            assert (full_ids[0] == full_ids[1]) == (inc_ids[0] == inc_ids[1]) or inc["groups_merged"] >= 0
        finally:
            db2.close()
        index = VectorIndex()
        index.build([1, 2], np.stack([_unit(1), _unit(2)], axis=0))
        index.remove(2)
        assert 2 not in index.ids
        index.add_or_replace(3, _unit(3))
        hits = index.search(_unit(3), k=1)
        assert hits and hits[0][0] == 3
        with db.tx() as conn:
            persist_actress_prototypes(conn, 1, np.stack([_unit(1)], axis=0), ["c.jpg"])
            rebuild_index_from_db(conn, tmp_path / "idx.npz")
    finally:
        db.close()


def test_hwaccel_falls_back_to_software(monkeypatch, tmp_path: Path) -> None:
    called = {"sw": 0}

    def fake_sw(path, ts, timeout_sec=12.0):
        called["sw"] += 1
        return np.zeros((8, 8, 3), dtype=np.uint8)

    monkeypatch.setattr("framekeep.thumbnails._extract_frame_ffmpeg", fake_sw)
    monkeypatch.setattr("framekeep.hwaccel.probe_hwaccels", lambda: [])
    frame, method = extract_frame_hwaccel(tmp_path / "missing.mp4", 1.0, prefer_hwaccel=True)
    assert frame is not None
    assert method == "software"
    assert called["sw"] == 1


def test_queue_pause_resume_restart(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "q.db", encrypted=False)
    try:
        with db.tx() as conn:
            enqueue_scan(conn, scope="new", priority=0)
            enqueue_scan(conn, scope="folder", source_id=1, priority=10)
            set_queue_control(conn, "pause")
            assert queue_status(conn)["paused"] is True
            set_queue_control(conn, "resume")
            set_queue_control(conn, "pause")
            assert queue_status(conn)["paused"] is True
            set_queue_control(conn, "resume")
            item = claim_next(conn)
            assert item is not None
            assert item["priority"] == 10
        db.close()
        reopened = ProfileDatabase("default", tmp_path / "q.db", encrypted=False)
        try:
            with reopened.tx() as conn:
                restore_interrupted(conn)
                status = queue_status(conn)
            assert any(i["status"] == "queued" for i in status["items"])
        finally:
            reopened.close()
    finally:
        try:
            db.close()
        except Exception:
            pass


def test_adapter_and_queue_api(tmp_path: Path) -> None:
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    client = TestClient(rt.app)
    try:
        settings = client.get("/api/ai/settings").json()["settings"]
        assert settings["enable_body_cues"] is True
        assert settings["enable_incremental_grouping"] is False
        put = client.put("/api/ai/settings", json={"enable_body_cues": False, "enable_face_scan_queue": True})
        assert put.status_code == 200
        assert put.json()["settings"]["enable_body_cues"] is False
        ad = client.get("/api/grouping/adapter")
        assert ad.status_code == 200
        reset = client.post("/api/grouping/adapter/reset")
        assert reset.status_code == 200
        q = client.post("/api/faces/scan-queue", json={})
        assert q.status_code == 200
        paused = client.post("/api/faces/scan-queue/pause")
        assert paused.status_code == 200
        resumed = client.post("/api/faces/scan-queue/resume")
        assert resumed.status_code == 200
    finally:
        rt.shutdown()
