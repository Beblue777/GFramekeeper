"""Borderline review, pinned anchors, face-first sampling, golden eval, and bulk catalogue actions."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from vhotpot import SCHEMA_VERSION
from vhotpot.api import VHotpotRuntime
from vhotpot.db import ProfileDatabase
from vhotpot.grouping import (
    GroupProfile,
    _borderline_hold_reason,
    _emb_to_bytes,
    _prune_noise_and_orphan_actresses,
    cleanup_orphaned_borderline_suggestions,
    frame_is_dark_or_blurry,
    merge_actress_records,
    observation_is_clear_frontal,
    persist_borderline_suggestions,
    plan_face_first_sample_times,
)

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from eval_grouping_golden import evaluate_catalogue, pairwise_metrics  # noqa: E402


def _unit(rng: np.random.Generator, dim: int = 128) -> np.ndarray:
    v = rng.normal(size=dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def _seed_library(rt: VHotpotRuntime, tmp_path: Path) -> dict[str, int]:
    db = rt.db_for("default")
    now = time.time()
    rng = np.random.default_rng(7)
    jane = _unit(rng)
    ann = _unit(rng)
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO sources(path, name, status, created_at) VALUES (?, 'src', 'online', ?)",
            (str(tmp_path / "lib"), now),
        )
        sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        jane_id = int(conn.execute(
            "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES ('Jane', 1, ?, ?)",
            (now, now),
        ).lastrowid)
        ann_id = int(conn.execute(
            "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES ('Ann', 1, ?, ?)",
            (now, now),
        ).lastrowid)

        def add_video(name: str, actress_id: int, emb: np.ndarray) -> tuple[int, int]:
            path = tmp_path / "lib" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fake")
            vid = int(conn.execute(
                """
                INSERT INTO videos(
                    source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                    duration, probe_status, is_missing, res_bucket, primary_actress_id, added_at, updated_at
                ) VALUES (?, ?, ?, ?, 'mp4', 4, 1, 'q', 180, 'ok', 0, '720p', ?, ?, ?)
                """,
                (sid, str(path), name, name, actress_id, now, now),
            ).lastrowid)
            oid = int(conn.execute(
                """
                INSERT INTO face_observations(
                    video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                    det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '12.0s', ?, ?, 0.95, 40, 0.05, 0.02, 1, ?)
                """,
                (vid, actress_id, f"crops/{name}.jpg", _emb_to_bytes(emb), now),
            ).lastrowid)
            return vid, oid

        v1, o1 = add_video("jane_a.mp4", jane_id, jane)
        v2, o2 = add_video("jane_b.mp4", jane_id, jane)
        v3, o3 = add_video("ann.mp4", ann_id, ann)
        conn.execute(
            "INSERT INTO thumbnail_candidates(video_id, timestamp_sec, asset_rel, score, created_at) VALUES (?, 4.0, 'thumbs/a.jpg', 1.0, ?)",
            (v1, now),
        )
        conn.execute("UPDATE videos SET thumbnail_rel = 'thumbs/main.jpg' WHERE id = ?", (v1,))
    return {"jane": jane_id, "ann": ann_id, "v1": v1, "v2": v2, "v3": v3, "o1": o1, "o2": o2, "o3": o3}


def test_schema_13_tables_exist(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 18
    db = ProfileDatabase("default", tmp_path / "cat.db", encrypted=False)
    try:
        assert db.schema_version == 18
        with db.read() as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "borderline_suggestions" in names
        assert "actress_anchor_faces" in names
    finally:
        db.close()


def test_borderline_reason_and_sampling_helpers() -> None:
    near = _borderline_hold_reason(
        {"max_sim": 0.58, "anchor_sim": 0.54, "second_disjoint": 0.50},
        lead=0.01,
        suppressed=False,
        both_multi=True,
    )
    assert near and "near_strong_merge" in near
    far = _borderline_hold_reason(
        {"max_sim": 0.20, "anchor_sim": 0.18, "second_disjoint": 0.10},
        lead=0.2,
        suppressed=False,
        both_multi=False,
    )
    assert far is None
    planned = plan_face_first_sample_times(120.0, [20.0], {20.0}, max_extra=8)
    assert planned
    assert 20.0 not in planned
    assert len(planned) <= 8
    assert observation_is_clear_frontal({"sharpness": 30, "det_score": 0.9, "pose_yaw": 0.1, "pose_pitch": 0.05})
    assert not observation_is_clear_frontal({"sharpness": 4, "det_score": 0.9, "pose_yaw": 0.1, "pose_pitch": 0.0})
    dark = np.zeros((32, 32, 3), dtype=np.uint8)
    assert frame_is_dark_or_blurry(dark)


def test_pinned_anchor_dominates_centroid() -> None:
    weak = np.array([1.0, 0.0], dtype=np.float32)
    pin = np.array([0.0, 1.0], dtype=np.float32)
    group = GroupProfile(
        1,
        np.stack([weak, pin]),
        np.array([1.0, 48.0], dtype=np.float32),
    )
    assert float(group.anchor[1]) > float(group.anchor[0])


def test_review_queue_pin_and_bulk_actions(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        client = TestClient(rt.app)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [{
                "actress_a": ids["jane"],
                "actress_b": ids["ann"],
                "score": 0.57,
                "reason": "near_strong_merge",
                "crop_a": "crops/jane_a.mp4.jpg",
                "crop_b": "crops/ann.mp4.jpg",
            }])

        listed = client.get("/api/actresses/suggested-merges")
        assert listed.status_code == 200
        items = listed.json()["items"]
        assert len(items) == 1
        assert items[0]["name_a"] == "Jane"
        assert items[0]["videos_a"] == 2
        suggestion_id = items[0]["id"]

        skipped = client.post(f"/api/actresses/suggested-merges/{suggestion_id}/resolve", json={"action": "skip"})
        assert skipped.status_code == 200
        assert client.get("/api/actresses/suggested-merges").json()["count"] == 0

        with db.tx() as conn:
            conn.execute("UPDATE borderline_suggestions SET status = 'pending' WHERE id = ?", (suggestion_id,))
        different = client.post(f"/api/actresses/suggested-merges/{suggestion_id}/resolve", json={"action": "different"})
        assert different.status_code == 200
        with db.read() as conn:
            excl = conn.execute(
                "SELECT reason FROM actress_exclusions WHERE actress_a = ? AND actress_b = ?",
                (min(ids["jane"], ids["ann"]), max(ids["jane"], ids["ann"])),
            ).fetchone()
        assert excl and excl["reason"] == "manual_separation"

        pin = client.post(f"/api/actresses/{ids['jane']}/anchors", json={"observation_id": ids["o1"]})
        assert pin.status_code == 200
        detail = client.get(f"/api/actresses/{ids['jane']}").json()
        assert len(detail["anchor_faces"]) == 1
        assert any(p.get("pinned") for p in detail["portrait_candidates"])

        for oid in (ids["o2"],):
            assert client.post(f"/api/actresses/{ids['jane']}/anchors", json={"observation_id": oid}).status_code == 200
        # Cap is 5; two pins are fine. A sixth distinct crop is rejected after filling the cap.
        now = time.time()
        extra_ids = []
        with db.tx() as conn:
            for i in range(4):
                extra_ids.append(int(conn.execute(
                    """
                    INSERT INTO face_observations(
                        video_id, actress_id, source_kind, crop_asset_rel, embedding,
                        det_score, sharpness, eligible_cross_video, created_at
                    ) VALUES (?, ?, 'frame', ?, ?, 0.9, 20, 1, ?)
                    """,
                    (ids["v1"], ids["jane"], f"crops/extra{i}.jpg", _emb_to_bytes(np.eye(128, dtype=np.float32)[i]), now),
                ).lastrowid))
        assert client.post(f"/api/actresses/{ids['jane']}/anchors", json={"observation_id": extra_ids[0]}).status_code == 200
        assert client.post(f"/api/actresses/{ids['jane']}/anchors", json={"observation_id": extra_ids[1]}).status_code == 200
        assert client.post(f"/api/actresses/{ids['jane']}/anchors", json={"observation_id": extra_ids[2]}).status_code == 200
        capped = client.post(f"/api/actresses/{ids['jane']}/anchors", json={"observation_id": extra_ids[3]})
        assert capped.status_code == 409

        anchor_id = detail["anchor_faces"][0]["id"]
        assert client.delete(f"/api/actresses/{ids['jane']}/anchors/{anchor_id}").status_code == 200

        watched = client.post("/api/videos/bulk", json={"video_ids": [ids["v1"], ids["v3"]], "action": "mark_watched"})
        assert watched.status_code == 200 and watched.json()["updated"] == 2
        tagged = client.post("/api/videos/bulk", json={"video_ids": [ids["v1"]], "action": "add_tags", "tags": ["Studio"]})
        assert tagged.status_code == 200
        assigned = client.post("/api/videos/bulk", json={"video_ids": [ids["v3"]], "action": "assign_actress", "actress_id": ids["jane"]})
        assert assigned.status_code == 200
        frames = client.get(f"/api/videos/{ids['v1']}/scrub-frames")
        assert frames.status_code == 200
        rels = [f["asset_rel"] for f in frames.json()["frames"]]
        assert "thumbs/main.jpg" in rels
        assert "thumbs/a.jpg" in rels
    finally:
        rt.shutdown()


def test_same_person_resolve_merges_groups(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [{
                "actress_a": ids["jane"],
                "actress_b": ids["ann"],
                "score": 0.61,
                "reason": "near_centroid",
                "crop_a": None,
                "crop_b": None,
            }])
            sid = int(conn.execute("SELECT id FROM borderline_suggestions").fetchone()[0])
        client = TestClient(rt.app)
        unnamed = client.post(f"/api/actresses/suggested-merges/{sid}/resolve", json={"action": "same_person"})
        assert unnamed.status_code == 400  # Two different names need an explicit choice.
        res = client.post(
            f"/api/actresses/suggested-merges/{sid}/resolve",
            json={"action": "same_person", "winner_id": ids["jane"]},
        )
        assert res.status_code == 200
        assert res.json()["merge"]["merged"] is True
        with db.read() as conn:
            assert conn.execute("SELECT COUNT(*) FROM actresses").fetchone()[0] == 1
            closed = conn.execute(
                "SELECT status FROM borderline_suggestions WHERE id = ?",
                (sid,),
            ).fetchone()
            assert closed is not None and closed["status"] == "same"
    finally:
        rt.shutdown()


def test_golden_eval_uses_disposable_copy(tmp_path: Path) -> None:
    metrics = pairwise_metrics(
        {("a.mp4", "b.mp4"), ("a.mp4", "c.mp4")},
        {("a.mp4", "b.mp4")},
        {("a.mp4", "c.mp4"), ("b.mp4", "c.mp4")},
    )
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["false_merges"] == 1
    assert metrics["missed_pairs"] == 0

    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        _seed_library(rt, tmp_path)
        src = rt.db_for("default").db_path
        before = src.read_bytes()
        golden = tmp_path / "golden.json"
        golden.write_text(json.dumps({
            "labels": [
                {"video": "jane_a.mp4", "actress": "Jane"},
                {"video": "jane_b.mp4", "actress": "Jane"},
                {"video": "ann.mp4", "actress": "Ann"},
            ],
            "pairs": [{"video_a": "jane_a.mp4", "video_b": "ann.mp4", "same_person": False}],
        }), encoding="utf-8")
        report = evaluate_catalogue(src, golden, run_grouping=True, config_dir=tmp_path / "cfg")
        assert report["mutated_source"] is False
        assert src.read_bytes() == before
        assert report["recall"] == 1.0
        assert report["false_merges"] == 0
        assert report["precision"] == 1.0
    finally:
        rt.shutdown()


def test_schema_12_migrates_to_13(tmp_path: Path) -> None:
    db_path = tmp_path / "from12.db"
    db = ProfileDatabase("default", db_path, encrypted=False)
    db.close()
    raw = __import__("sqlite3").connect(str(db_path))
    raw.execute("DROP TABLE IF EXISTS borderline_suggestions")
    raw.execute("DROP TABLE IF EXISTS actress_anchor_faces")
    raw.execute("DELETE FROM schema_migrations WHERE version >= 13")
    raw.commit()
    raw.close()

    migrated = ProfileDatabase("default", db_path, encrypted=False)
    try:
        assert migrated.schema_version == 18
        with migrated.read() as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "borderline_suggestions" in names
        assert "actress_anchor_faces" in names
    finally:
        migrated.close()


def test_manual_merge_remaps_other_pending_suggestions(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            conn.execute(
                "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES ('Cara', 1, ?, ?)",
                (now, now),
            )
            cara = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
            persist_borderline_suggestions(conn, [
                {"actress_a": ids["jane"], "actress_b": ids["ann"], "score": 0.60, "reason": "near"},
                {"actress_a": ids["ann"], "actress_b": cara, "score": 0.58, "reason": "near"},
            ])
            merge_actress_records(conn, ids["jane"], ids["ann"], is_manual=True)
        client = TestClient(rt.app)
        listed = client.get("/api/actresses/suggested-merges").json()
        assert listed["count"] == 1
        pair = listed["items"][0]
        assert {pair["actress_a"], pair["actress_b"]} == {ids["jane"], cara}
    finally:
        rt.shutdown()


def test_orphan_pending_suggestions_are_pruned(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [{
                "actress_a": ids["jane"],
                "actress_b": ids["ann"],
                "score": 0.57,
                "reason": "near",
            }])
            conn.execute(
                "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)",
                (now, now),
            )
            orphan = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
            persist_borderline_suggestions(conn, [{
                "actress_a": ids["jane"],
                "actress_b": orphan,
                "score": 0.55,
                "reason": "near",
            }])
            conn.execute("DELETE FROM actresses WHERE id = ?", (ids["ann"],))
            cleanup_orphaned_borderline_suggestions(conn)
            pending = conn.execute(
                "SELECT actress_a, actress_b, status FROM borderline_suggestions WHERE status = 'pending'"
            ).fetchall()
            assert all(ids["ann"] not in (int(r["actress_a"]), int(r["actress_b"])) for r in pending)
            _prune_noise_and_orphan_actresses(conn)
            leftover = conn.execute(
                "SELECT 1 FROM borderline_suggestions WHERE status = 'pending' AND (actress_a = ? OR actress_b = ?)",
                (orphan, orphan),
            ).fetchone()
            assert leftover is None
    finally:
        rt.shutdown()


def test_repin_at_cap_is_idempotent(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        client = TestClient(rt.app)
        db = rt.db_for("default")
        now = time.time()
        extra_ids = []
        with db.tx() as conn:
            for i in range(4):
                extra_ids.append(int(conn.execute(
                    """
                    INSERT INTO face_observations(
                        video_id, actress_id, source_kind, crop_asset_rel, embedding,
                        det_score, sharpness, eligible_cross_video, created_at
                    ) VALUES (?, ?, 'frame', ?, ?, 0.9, 20, 1, ?)
                    """,
                    (ids["v1"], ids["jane"], f"crops/cap{i}.jpg", _emb_to_bytes(np.eye(128, dtype=np.float32)[i]), now),
                ).lastrowid))
        pinned = [ids["o1"], ids["o2"], extra_ids[0], extra_ids[1], extra_ids[2]]
        for oid in pinned:
            assert client.post(f"/api/actresses/{ids['jane']}/anchors", json={"observation_id": oid}).status_code == 200
        again = client.post(f"/api/actresses/{ids['jane']}/anchors", json={"observation_id": ids["o1"]})
        assert again.status_code == 200
        assert again.json()["observation_id"] == ids["o1"]
        capped = client.post(f"/api/actresses/{ids['jane']}/anchors", json={"observation_id": extra_ids[3]})
        assert capped.status_code == 409
    finally:
        rt.shutdown()
