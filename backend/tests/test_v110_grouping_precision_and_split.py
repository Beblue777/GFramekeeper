"""Stricter grouping, Vision veto, split actress, outliers, provenance, and schema 14."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from framekeep import SCHEMA_VERSION
from framekeep.actress_cleanup import (
    actress_centroid_and_video_scores,
    apply_actress_split,
    preview_actress_split,
    separate_video_from_actress,
)
from framekeep.api import FramekeepRuntime
from framekeep.config import ConfigStore
from framekeep.db import ProfileDatabase
from framekeep.grouping import (
    FOLDER_COHERENT_MAX_MIN,
    SEQ_EXACT_MAX_MIN,
    GroupProfile,
    _emb_to_bytes,
    _model_conflict,
    auto_group_saved_faces,
    cluster_face_groups_0153,
    persist_vision_vetoes,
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


def _seed_source(conn: Any, root: str) -> int:
    cur = conn.execute(
        "INSERT INTO sources (path, name, status, created_at) VALUES (?, 'src', 'online', ?)",
        (root, time.time()),
    )
    return int(cur.lastrowid)


def _seed_actress(conn: Any) -> int:
    now = time.time()
    cur = conn.execute(
        "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL, 0, 0, 'scan', ?, ?)",
        (now, now),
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


def _seed_obs(
    conn: Any,
    video_id: int,
    actress_id: int,
    emb: np.ndarray,
    *,
    det_score: float = 0.92,
    sharpness: float = 40.0,
    occlusion: float | None = 0.9,
    crop: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO face_observations (
            video_id, actress_id, source_kind, source_ref, frame_key, crop_asset_rel,
            bbox_json, det_score, sharpness, pose_yaw, pose_pitch, embedding,
            detector_kind, occlusion_score, eligible_cross_video, created_at
        ) VALUES (?, ?, 'frame', '1.0s', ?, ?, '[0,0,80,80]', ?, ?, 0.0, 0.0, ?, 'scrfd', ?, 1, ?)
        """,
        (
            video_id,
            actress_id,
            f"v{video_id}:f1",
            crop or f"crops/v{video_id}.jpg",
            det_score,
            sharpness,
            _emb_to_bytes(emb),
            occlusion,
            time.time(),
        ),
    )
    conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (actress_id, video_id))


def test_schema_fresh_init_is_14(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 16
    db = ProfileDatabase("default", tmp_path / "fresh.db", encrypted=False)
    try:
        assert db.schema_version == 16
        with db.read() as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "grouping_merge_events" in names
    finally:
        db.close()


def test_schema_13_migrates_to_14(tmp_path: Path) -> None:
    db_path = tmp_path / "from13.db"
    db = ProfileDatabase("default", db_path, encrypted=False)
    db.close()
    raw = __import__("sqlite3").connect(str(db_path))
    raw.execute("DROP TABLE IF EXISTS grouping_merge_events")
    raw.execute("DELETE FROM schema_migrations WHERE version >= 14")
    raw.commit()
    raw.close()
    migrated = ProfileDatabase("default", db_path, encrypted=False)
    try:
        assert migrated.schema_version == 16
        with migrated.read() as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "grouping_merge_events" in names
    finally:
        migrated.close()


def test_folder_floors_raised_and_toggle_disables_folder_merge() -> None:
    assert FOLDER_COHERENT_MAX_MIN >= 0.55
    assert SEQ_EXACT_MAX_MIN >= 0.52
    rng = np.random.default_rng(11)
    base = _unit(21)
    weak = _with_cos(base, 0.46, 22)
    q = np.array([1.0], dtype=np.float32)
    groups = [
        GroupProfile(1, base[None, :], q, video_entries=((r"d:\lib\jane doe", "a.mp4"),)),
        GroupProfile(2, weak[None, :], q, video_entries=((r"d:\lib\jane doe", "b.mp4"),)),
    ]
    merged = cluster_face_groups_0153(groups, source_roots={r"d:\lib"})
    c_of = {m: cid for cid, mems in merged["final_clusters"].items() for m in mems}
    assert c_of[1] != c_of[2]

    strong = _with_cos(base, 0.72, 23)
    groups_ok = [
        GroupProfile(1, base[None, :], q, video_entries=((r"d:\lib\jane doe", "a.mp4"),)),
        GroupProfile(2, strong[None, :], q, video_entries=((r"d:\lib\jane doe", "b.mp4"),)),
    ]
    allowed = cluster_face_groups_0153(groups_ok, source_roots={r"d:\lib"}, enable_folder_assisted_grouping=True)
    blocked = cluster_face_groups_0153(groups_ok, source_roots={r"d:\lib"}, enable_folder_assisted_grouping=False)
    c_ok = {m: cid for cid, mems in allowed["final_clusters"].items() for m in mems}
    c_block = {m: cid for cid, mems in blocked["final_clusters"].items() for m in mems}
    assert c_ok[1] == c_ok[2]
    # Strong visual pairs may still merge without folder help; the toggle only removes folder corroboration.
    assert "folder_assisted_merges" in blocked
    if c_block[1] == c_block[2]:
        assert blocked["folder_assisted_merges"] == 0


def test_512d_conflict_vetoes_lookalike_disagreement() -> None:
    ev = {
        "max_sim": 0.58,
        "adaface_anchor_sim": 0.30,
        "adaface_max_sim": 0.36,
        "w600k_anchor_sim": 0.31,
        "w600k_max_sim": 0.37,
        "aux_mode": None,
        "aux_anchor_sim": 0.0,
        "aux_max_sim": 0.0,
    }
    assert _model_conflict(ev) is True
    ev_ok = dict(ev)
    ev_ok["adaface_anchor_sim"] = 0.50
    ev_ok["adaface_max_sim"] = 0.56
    ev_ok["w600k_anchor_sim"] = 0.50
    ev_ok["w600k_max_sim"] = 0.55
    assert _model_conflict(ev_ok) is False


def test_dirty_crops_do_not_enter_grouping(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path / "data")
    db = ProfileDatabase("default", tmp_path / "data" / "default.db", encrypted=False)
    base = _unit(31)
    near = _with_cos(base, 0.80, 32)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path / "lib"))
        a1 = _seed_actress(conn)
        a2 = _seed_actress(conn)
        v1 = _seed_video(conn, sid, str(tmp_path / "lib" / "a.mp4"), "a.mp4")
        v2 = _seed_video(conn, sid, str(tmp_path / "lib" / "b.mp4"), "b.mp4")
        _seed_obs(conn, v1, a1, base, det_score=0.20, sharpness=2.0, occlusion=0.05)
        _seed_obs(conn, v2, a2, near, det_score=0.20, sharpness=2.0, occlusion=0.05)
    summary = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
    assert summary["groups_merged"] == 0
    db.close()


def test_vision_veto_persists_exclusion(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "veto.db", encrypted=False)
    now = time.time()
    with db.tx() as conn:
        conn.execute("INSERT INTO actresses (id, name, is_named, created_at, updated_at) VALUES (1, NULL, 0, ?, ?)", (now, now))
        conn.execute("INSERT INTO actresses (id, name, is_named, created_at, updated_at) VALUES (2, NULL, 0, ?, ?)", (now, now))
        persist_vision_vetoes(conn, [{"actress_a": 1, "actress_b": 2, "confidence": 0.91, "reason": "vision_veto"}])
        row = conn.execute(
            "SELECT reason FROM actress_exclusions WHERE actress_a = 1 AND actress_b = 2"
        ).fetchone()
    assert row is not None and row["reason"] == "vision_veto"
    db.close()


def test_split_preview_apply_and_separate(tmp_path: Path) -> None:
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    db = rt.db_for("default")
    jane = _unit(41)
    ann = _unit(42)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path / "lib"))
        aid = _seed_actress(conn)
        v1 = _seed_video(conn, sid, str(tmp_path / "lib" / "j1.mp4"), "j1.mp4")
        v2 = _seed_video(conn, sid, str(tmp_path / "lib" / "j2.mp4"), "j2.mp4")
        v3 = _seed_video(conn, sid, str(tmp_path / "lib" / "a1.mp4"), "a1.mp4")
        _seed_obs(conn, v1, aid, jane)
        _seed_obs(conn, v2, aid, _with_cos(jane, 0.88, 43))
        _seed_obs(conn, v3, aid, ann)
        preview = preview_actress_split(conn, aid)
        assert preview["can_split"] is True
        assert len(preview["clusters"]) >= 2
        result = apply_actress_split(conn, aid, preview["clusters"], write_exclusions=True)
        assert result["created"]
        owners = {
            int(r["id"]): r["primary_actress_id"]
            for r in conn.execute("SELECT id, primary_actress_id FROM videos").fetchall()
        }
        assert owners[v3] != owners[v1]
        excl = conn.execute("SELECT COUNT(*) FROM actress_exclusions WHERE reason = 'manual_separation'").fetchone()[0]
        assert int(excl) >= 1
        scored = actress_centroid_and_video_scores(conn, int(owners[v1]))
        assert v1 in scored["videos"]
        sep = separate_video_from_actress(conn, int(owners[v1]), v2)
        assert sep["new_actress_id"] != owners[v1]
    client = TestClient(rt.app)
    detail = client.get(f"/api/actresses/{aid}").json()
    assert "videos" in detail
    preview_api = client.get(f"/api/actresses/{aid}/split-preview")
    assert preview_api.status_code == 200
    rt.shutdown()


def test_folder_toggle_persists_in_ai_settings(tmp_path: Path) -> None:
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    client = TestClient(rt.app)
    got = client.get("/api/ai/settings").json()
    assert got["settings"]["enable_folder_assisted_grouping"] is True
    put = client.put("/api/ai/settings", json={"enable_folder_assisted_grouping": False})
    assert put.status_code == 200
    assert client.get("/api/ai/settings").json()["settings"]["enable_folder_assisted_grouping"] is False
    rt.shutdown()


def test_merge_provenance_recorded_after_auto_group(tmp_path: Path) -> None:
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    db = rt.db_for("default")
    base = _unit(51)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path / "lib"))
        a1 = _seed_actress(conn)
        a2 = _seed_actress(conn)
        v1 = _seed_video(conn, sid, str(tmp_path / "lib" / "p1.mp4"), "p1.mp4")
        v2 = _seed_video(conn, sid, str(tmp_path / "lib" / "p2.mp4"), "p2.mp4")
        _seed_obs(conn, v1, a1, base)
        _seed_obs(conn, v2, a2, _with_cos(base, 0.90, 52))
    summary = auto_group_saved_faces(db=db, config_store=rt.config_store, profile="default", preview_key=None)
    assert summary["groups_merged"] >= 1
    with db.read() as conn:
        n = int(conn.execute("SELECT COUNT(*) FROM grouping_merge_events").fetchone()[0])
        winner = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v1,)).fetchone()[0]
    assert n >= 1
    client = TestClient(rt.app)
    detail = client.get(f"/api/actresses/{int(winner)}").json()
    assert detail["merge_provenance"]
    assert detail["videos"][0]["centroid_sim"] is not None
    rt.shutdown()
