"""Regression tests for remaining PC review/undo and companion catalogue bugs."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from vhotpot.actress_cleanup import separate_video_from_actress
from vhotpot.api import VHotpotRuntime
from vhotpot.grouping import _emb_to_bytes, persist_borderline_suggestions
from vhotpot.review_ops import rank_move_targets, resolve_review_with_history, undo_review_history
from test_v120_actress_batch_remove_and_review import _seed_library


def test_undo_keeps_later_rename_and_favorite(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.55)])
            pair = conn.execute(
                "SELECT id FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (min(ids["u1"], ids["u2"]), max(ids["u1"], ids["u2"])),
            ).fetchone()
            resolved = resolve_review_with_history(conn, int(pair["id"]), "skip")
            conn.execute(
                "UPDATE actresses SET name = 'KeepThisName', is_named = 1, is_favorite = 1 WHERE id = ?",
                (ids["u1"],),
            )
            undo_review_history(conn, int(resolved["history_id"]))
            row = conn.execute("SELECT name, is_named, is_favorite FROM actresses WHERE id = ?", (ids["u1"],)).fetchone()
            assert row["name"] == "KeepThisName"
            assert int(row["is_named"]) == 1
            assert int(row["is_favorite"]) == 1
    finally:
        rt.shutdown()


def test_undo_keeps_later_notes_cover_and_alias(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.55)])
            pair = conn.execute(
                "SELECT id FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (min(ids["u1"], ids["u2"]), max(ids["u1"], ids["u2"])),
            ).fetchone()
            resolved = resolve_review_with_history(conn, int(pair["id"]), "skip")
            conn.execute(
                """
                UPDATE actresses
                SET notes = 'Keep these notes', cover_asset_rel = 'crops/keep.jpg',
                    cover_source = 'manual', cover_locked = 1, reference_asset_rel = 'refs/keep.jpg'
                WHERE id = ?
                """,
                (ids["u1"],),
            )
            conn.execute(
                "INSERT INTO actress_aliases (actress_id, alias) VALUES (?, ?)",
                (ids["u1"], "KeepAlias"),
            )
            undo_review_history(conn, int(resolved["history_id"]))
            row = conn.execute(
                "SELECT notes, cover_asset_rel, cover_locked, reference_asset_rel FROM actresses WHERE id = ?",
                (ids["u1"],),
            ).fetchone()
            alias = conn.execute(
                "SELECT alias FROM actress_aliases WHERE actress_id = ? AND alias = ?",
                (ids["u1"], "KeepAlias"),
            ).fetchone()
            assert row["notes"] == "Keep these notes"
            assert row["cover_asset_rel"] == "crops/keep.jpg"
            assert int(row["cover_locked"]) == 1
            assert row["reference_asset_rel"] == "refs/keep.jpg"
            assert alias is not None
    finally:
        rt.shutdown()


def test_undo_refuses_after_later_manual_separation(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.55)])
            pair = conn.execute(
                "SELECT id FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (min(ids["u1"], ids["u2"]), max(ids["u1"], ids["u2"])),
            ).fetchone()
            resolved = resolve_review_with_history(conn, int(pair["id"]), "same_person")
            separate_video_from_actress(conn, ids["u1"], ids["vu1"])
        client = TestClient(rt.app)
        refused = client.post("/api/grouping/review/undo", json={"history_id": resolved["history_id"]})
        assert refused.status_code == 400
        with db.read() as conn:
            owner = conn.execute(
                "SELECT primary_actress_id FROM videos WHERE id = ?",
                (ids["vu1"],),
            ).fetchone()
            assert int(owner["primary_actress_id"]) != ids["u1"]
    finally:
        rt.shutdown()


def test_history_reverse_refuses_older_decision_when_later_cards_overlap(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            now = time.time()
            u3 = int(conn.execute(
                "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)",
                (now, now),
            ).lastrowid)
            conn.execute(
                """
                INSERT INTO face_observations(
                    video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                    det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '9.0s', 'crops/u3.jpg', ?, 0.95, 40, 0.05, 0.02, 1, ?)
                """,
                (ids["vu1"], u3, _emb_to_bytes(_unit(np.random.default_rng(3).normal(size=128))), now),
            )
            persist_borderline_suggestions(conn, [
                dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.55),
                dict(actress_a=ids["u1"], actress_b=u3, score=0.40),
            ])
            skip_id = conn.execute(
                "SELECT id FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (min(ids["u1"], ids["u2"]), max(ids["u1"], ids["u2"])),
            ).fetchone()["id"]
            diff_id = conn.execute(
                "SELECT id FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (min(ids["u1"], u3), max(ids["u1"], u3)),
            ).fetchone()["id"]
            skip = resolve_review_with_history(conn, int(skip_id), "skip")
            resolve_review_with_history(conn, int(diff_id), "different")
        client = TestClient(rt.app)
        refused = client.post("/api/grouping/review/undo", json={"history_id": skip["history_id"]})
        assert refused.status_code == 400
        with db.read() as conn:
            status = conn.execute(
                "SELECT status FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (min(ids["u1"], u3), max(ids["u1"], u3)),
            ).fetchone()
            assert status["status"] == "different"
    finally:
        rt.shutdown()


def test_bulk_same_applies_overlapping_pairs(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            now = time.time()
            u3 = int(conn.execute(
                "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)",
                (now, now),
            ).lastrowid)
            conn.execute(
                """
                INSERT INTO face_observations(
                    video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                    det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '9.0s', 'crops/u3.jpg', ?, 0.95, 40, 0.05, 0.02, 1, ?)
                """,
                (ids["vu1"], u3, _emb_to_bytes(_unit(np.random.default_rng(4).normal(size=128))), now),
            )
            persist_borderline_suggestions(conn, [
                dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.71),
                dict(actress_a=ids["u1"], actress_b=u3, score=0.70),
            ])
        client = TestClient(rt.app)
        items = client.get("/api/actresses/suggested-merges").json()["items"]
        payload = {
            "confirm": True,
            "items": [
                {
                    "id": pair["id"],
                    "action": "same_person",
                    "expected_pair": [pair["actress_a"], pair["actress_b"]],
                    "expected_revision": pair["revision"],
                }
                for pair in items
                if {pair["actress_a"], pair["actress_b"]} <= {ids["u1"], ids["u2"], u3}
            ],
        }
        assert len(payload["items"]) == 2
        res = client.post("/api/actresses/suggested-merges/bulk-resolve", json=payload)
        assert res.is_success, res.text
        with db.read() as conn:
            remaining = conn.execute(
                "SELECT COUNT(*) FROM actresses WHERE id IN (?, ?, ?)",
                (ids["u1"], ids["u2"], u3),
            ).fetchone()[0]
            assert remaining == 1
    finally:
        rt.shutdown()


def test_bulk_same_requires_winner_for_two_named_cards(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=ids["alice"], actress_b=ids["bella"], score=0.71)])
        client = TestClient(rt.app)
        pair = client.get("/api/actresses/suggested-merges").json()["items"][0]
        refused = client.post("/api/actresses/suggested-merges/bulk-resolve", json={
            "confirm": True,
            "items": [{
                "id": pair["id"],
                "action": "same_person",
                "expected_pair": [pair["actress_a"], pair["actress_b"]],
                "expected_revision": pair["revision"],
            }],
        })
        assert refused.status_code == 400
        ok = client.post("/api/actresses/suggested-merges/bulk-resolve", json={
            "confirm": True,
            "items": [{
                "id": pair["id"],
                "action": "same_person",
                "expected_pair": [pair["actress_a"], pair["actress_b"]],
                "expected_revision": pair["revision"],
                "winner_id": pair["actress_a"],
            }],
        })
        assert ok.is_success, ok.text
    finally:
        rt.shutdown()


def test_undo_after_observation_ids_are_replaced(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.71)])
            pair = conn.execute(
                "SELECT id FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (min(ids["u1"], ids["u2"]), max(ids["u1"], ids["u2"])),
            ).fetchone()
            resolved = resolve_review_with_history(conn, int(pair["id"]), "same_person")
            winner = int((resolved.get("merge") or {}).get("winner_id") or ids["u1"])
            rows = conn.execute(
                "SELECT id, video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding FROM face_observations WHERE actress_id = ?",
                (winner,),
            ).fetchall()
            conn.execute("DELETE FROM face_observations WHERE actress_id = ?", (winner,))
            now = time.time()
            for row in rows:
                conn.execute(
                    """
                    INSERT INTO face_observations(
                        video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                        det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 0.95, 40, 0.05, 0.02, 1, ?)
                    """,
                    (row["video_id"], winner, row["source_kind"], row["source_ref"], row["crop_asset_rel"], row["embedding"], now),
                )
            undo_review_history(conn, int(resolved["history_id"]))
            restored_ids = {
                int(r["id"])
                for r in conn.execute("SELECT id FROM actresses WHERE id IN (?, ?)", (ids["u1"], ids["u2"]))
            }
            assert restored_ids == {ids["u1"], ids["u2"]}
            vu1_owner = conn.execute(
                "SELECT actress_id FROM face_observations WHERE video_id = ?",
                (ids["vu1"],),
            ).fetchone()
            vu2_owner = conn.execute(
                "SELECT actress_id FROM face_observations WHERE video_id = ?",
                (ids["vu2"],),
            ).fetchone()
            assert int(vu1_owner["actress_id"]) == ids["u1"]
            assert int(vu2_owner["actress_id"]) == ids["u2"]
    finally:
        rt.shutdown()


def test_undo_remap_does_not_steal_costar_faces(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.71)])
            pair = conn.execute(
                "SELECT id FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (min(ids["u1"], ids["u2"]), max(ids["u1"], ids["u2"])),
            ).fetchone()
            resolved = resolve_review_with_history(conn, int(pair["id"]), "same_person")
            winner = int((resolved.get("merge") or {}).get("winner_id") or ids["u1"])
            conn.execute("DELETE FROM face_observations WHERE video_id = ?", (ids["vu1"],))
            now = time.time()
            conn.execute(
                """
                INSERT INTO face_observations(
                    video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                    det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '21.0s', 'crops/u1-rescan.jpg', ?, 0.95, 40, 0.05, 0.02, 1, ?)
                """,
                (ids["vu1"], winner, _emb_to_bytes(_unit(np.random.default_rng(9).normal(size=128))), now),
            )
            conn.execute(
                """
                INSERT INTO face_observations(
                    video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                    det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '22.0s', 'crops/alice-costar.jpg', ?, 0.94, 38, 0.04, 0.01, 1, ?)
                """,
                (ids["vu1"], ids["alice"], _emb_to_bytes(_unit(np.random.default_rng(10).normal(size=128))), now),
            )
            undo_review_history(conn, int(resolved["history_id"]))
            owners = {
                str(r["crop_asset_rel"]): int(r["actress_id"])
                for r in conn.execute(
                    "SELECT crop_asset_rel, actress_id FROM face_observations WHERE video_id = ?",
                    (ids["vu1"],),
                )
            }
            assert owners["crops/alice-costar.jpg"] == ids["alice"]
    finally:
        rt.shutdown()


def test_rank_move_targets_scores_cards_beyond_first_400(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        now = time.time()
        rng = np.random.default_rng(122)
        match = _unit_from_video(db, ids["v1"])
        with db.tx() as conn:
            last_id = None
            for i in range(410):
                last_id = int(conn.execute(
                    "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (?, 1, ?, ?)",
                    (f"Extra {i}", now, now),
                ).lastrowid)
                conn.execute(
                    """
                    INSERT INTO face_observations(
                        video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                        det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                    ) VALUES (?, ?, 'frame', '1.0s', ?, ?, 0.9, 40, 0, 0, 1, ?)
                    """,
                    (ids["v1"], last_id, f"crops/extra_{i}.jpg", _emb_to_bytes(_unit(rng.normal(size=128))), now),
                )
            conn.execute(
                "UPDATE face_observations SET embedding = ? WHERE actress_id = ?",
                (_emb_to_bytes(match), last_id),
            )
            ranked = rank_move_targets(conn, ids["alice"], ids["v1"], limit=8)
            assert any(item["actress_id"] == last_id for item in ranked)
    finally:
        rt.shutdown()


def _unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / float(np.linalg.norm(arr))


def _unit_from_video(db, video_id: int) -> np.ndarray:
    from vhotpot.grouping import _bytes_to_emb
    with db.read() as conn:
        row = conn.execute(
            "SELECT embedding FROM face_observations WHERE video_id = ? AND embedding IS NOT NULL LIMIT 1",
            (video_id,),
        ).fetchone()
    return _bytes_to_emb(row["embedding"])
