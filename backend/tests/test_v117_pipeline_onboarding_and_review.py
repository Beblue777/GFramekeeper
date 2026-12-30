"""Library pipeline status, close-match review context, and named teach pairs."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from vhotpot.api import VHotpotRuntime
from vhotpot.grouping import _emb_to_bytes, persist_borderline_suggestions
from vhotpot.grouping_calibration import sample_calibration_pairs


def _unit(rng: np.random.Generator, dim: int = 128) -> np.ndarray:
    v = rng.normal(size=dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def _seed(rt: VHotpotRuntime, tmp_path: Path) -> dict[str, int]:
    db = rt.db_for("default")
    now = time.time()
    rng = np.random.default_rng(11)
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

        def add_video(name: str, actress_id: int, emb: np.ndarray, scanned: bool) -> int:
            path = tmp_path / "lib" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fake")
            vid = int(conn.execute(
                """
                INSERT INTO videos(
                    source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                    duration, probe_status, is_missing, res_bucket, primary_actress_id,
                    face_scanned_sig, added_at, updated_at
                ) VALUES (?, ?, ?, ?, 'mp4', 4, 1, 'q', 180, 'ok', 0, '720p', ?, ?, ?, ?)
                """,
                (sid, str(path), name, name, actress_id, "sig" if scanned else None, now, now),
            ).lastrowid)
            conn.execute(
                """
                INSERT INTO face_observations(
                    video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                    det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '12.0s', ?, ?, 0.95, 40, 0.05, 0.02, 1, ?)
                """,
                (vid, actress_id, f"crops/{name}.jpg", _emb_to_bytes(emb), now),
            )
            return vid

        v1 = add_video("jane_a.mp4", jane_id, jane, True)
        v2 = add_video("jane_b.mp4", jane_id, jane, True)
        v3 = add_video("ann.mp4", ann_id, ann, False)
    return {"jane": jane_id, "ann": ann_id, "v1": v1, "v2": v2, "v3": v3}


def test_pipeline_status_and_review_context(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed(rt, tmp_path)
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

        pipeline = client.get("/api/library/pipeline")
        assert pipeline.status_code == 200
        body = pipeline.json()
        assert body["videos"] == 3
        assert body["unscanned_faces"] == 1
        assert body["pending_reviews"] == 1
        assert body["next_step"] == "face_scan"

        listed = client.get("/api/actresses/suggested-merges").json()["items"]
        assert listed[0]["reason_label"] == "Close to the automatic merge line"
        assert listed[0]["named_a"] is True
        assert listed[0]["crops_a"]
        assert listed[0]["video_a"]["filename"] == "jane_a.mp4"

        suggestion_id = listed[0]["id"]
        different = client.post(
            f"/api/actresses/suggested-merges/{suggestion_id}/resolve",
            json={"action": "different"},
        )
        assert different.status_code == 200
        with db.read() as conn:
            reason = conn.execute(
                "SELECT reason FROM borderline_suggestions WHERE id = ?",
                (suggestion_id,),
            ).fetchone()[0]
        assert "|vids=" in str(reason)
    finally:
        rt.shutdown()


def test_named_teach_pairs_are_optional(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        _seed(rt, tmp_path)
        db = rt.db_for("default")
        with db.read() as conn:
            unnamed_only = sample_calibration_pairs(conn, include_named=False)
            named_ok = sample_calibration_pairs(conn, include_named=True)
        assert unnamed_only == []
        assert named_ok
        assert named_ok[0]["name_a"]
        client = TestClient(rt.app)
        hidden = client.get("/api/grouping/calibration/pairs")
        shown = client.get("/api/grouping/calibration/pairs?include_named=true")
        assert hidden.status_code == 200
        assert shown.status_code == 200
        assert hidden.json()["pairs"] == []
        assert shown.json()["pairs"]
    finally:
        rt.shutdown()
