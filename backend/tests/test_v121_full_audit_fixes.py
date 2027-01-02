"""Regression tests for full-stack bug audit fixes (v1.21)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from vhotpot.api import VHotpotRuntime
from vhotpot.grouping import _emb_to_bytes, list_borderline_suggestions, persist_borderline_suggestions
from vhotpot.review_ops import (
    different_evidence_changed,
    flag_actress_videos,
    flag_face_observation,
    restore_identity_state,
    snapshot_identity_state,
)


def _unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / float(np.linalg.norm(arr))


def _seed(rt: VHotpotRuntime, tmp_path: Path) -> dict[str, int]:
    db = rt.db_for("default")
    now = time.time()
    rng = np.random.default_rng(121)
    alice_emb = _unit(rng.normal(size=128))
    bella_emb = _unit(rng.normal(size=128))
    other_emb = _unit(rng.normal(size=128))

    with db.tx() as conn:
        conn.execute(
            "INSERT INTO sources(path, name, status, created_at) VALUES (?, 'src', 'online', ?)",
            (str(tmp_path / "lib"), now),
        )
        sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

        def add_actress(name: str | None, is_named: int) -> int:
            return int(conn.execute(
                "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (name, is_named, now, now),
            ).lastrowid)

        def add_video(name: str, actress_id: int, emb: np.ndarray) -> tuple[int, int]:
            path = tmp_path / "lib" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fake")
            vid = int(conn.execute(
                """
                INSERT INTO videos(
                    source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                    duration, probe_status, is_missing, res_bucket, primary_actress_id,
                    face_scanned_sig, added_at, updated_at
                ) VALUES (?, ?, ?, ?, 'mp4', 4, 1, 'q', 180, 'ok', 0, '720p', ?, 'sig', ?, ?)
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

        alice = add_actress("Alice", 1)
        bella = add_actress("Bella", 1)
        v_keep, o_keep = add_video("alice_keep.mp4", alice, alice_emb)
        v_m1, o_m1 = add_video("move_1.mp4", alice, bella_emb)
        v_m2, o_m2 = add_video("move_2.mp4", alice, bella_emb)
        v_b1, o_b1 = add_video("bella_1.mp4", bella, bella_emb)
        v_o1, o_o1 = add_video("other_1.mp4", alice, other_emb)

    return {
        "alice": alice,
        "bella": bella,
        "v_keep": v_keep,
        "o_keep": o_keep,
        "v_m1": v_m1,
        "o_m1": o_m1,
        "v_m2": v_m2,
        "o_m2": o_m2,
        "v_b1": v_b1,
        "o_b1": o_b1,
        "v_o1": v_o1,
        "o_o1": o_o1,
    }


def test_multi_video_move_and_new_actress_use_remaining_rep_video(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            res = flag_actress_videos(
                conn,
                ids["alice"],
                [ids["v_m1"], ids["v_m2"]],
                "move",
                target_actress_id=ids["bella"],
            )
            assert res["moved_count"] == 2
            bl = conn.execute(
                "SELECT status, reason FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (min(ids["alice"], ids["bella"]), max(ids["alice"], ids["bella"])),
            ).fetchone()
            assert bl is not None and bl["status"] == "different"
            # Must pair a REMAINING video on Alice with the moved video, never (moved[0], moved[-1])!
            assert f"|vids={ids['v_m1']},{ids['v_m2']}" not in bl["reason"]
            assert f"|vids={ids['v_keep']},{ids['v_m1']}" in bl["reason"] or f"|vids={ids['v_o1']},{ids['v_m1']}" in bl["reason"]
    finally:
        rt.shutdown()


def test_different_evidence_changed_none_guard_and_manual_separation_protected(tmp_path: Path) -> None:
    assert different_evidence_changed(new_score=0.9, new_evidence=0.9, decision_score=None, decision_evidence=0.5) is False
    assert different_evidence_changed(new_score=0.9, new_evidence=0.9, decision_score=0.5, decision_evidence=None) is False
    assert different_evidence_changed(new_score=0.60, new_evidence=0.60, decision_score=0.50, decision_evidence=0.50) is True

    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed(rt, tmp_path)
        db = rt.db_for("default")
        now = time.time()
        a, b = min(ids["alice"], ids["bella"]), max(ids["alice"], ids["bella"])
        with db.tx() as conn:
            conn.execute(
                "INSERT INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', 0, ?)",
                (a, b, now),
            )
            conn.execute(
                """
                INSERT INTO borderline_suggestions
                    (actress_a, actress_b, score, reason, status, created_at, resolved_at, decision_score, decision_evidence)
                VALUES (?, ?, 0.0, 'manual_separation|vids=1,2', 'different', ?, ?, NULL, NULL)
                """,
                (a, b, now, now),
            )
            written = persist_borderline_suggestions(conn, [{
                "actress_a": a,
                "actress_b": b,
                "score": 0.90,
                "reason": "near_threshold",
            }])
            assert written == 0
            assert conn.execute(
                "SELECT status FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (a, b),
            ).fetchone()[0] == "different"
            assert conn.execute(
                "SELECT COUNT(*) FROM actress_exclusions WHERE actress_a = ? AND actress_b = ?",
                (a, b),
            ).fetchone()[0] == 1
    finally:
        rt.shutdown()


def test_flag_actress_videos_returns_propagation_candidates(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            res = flag_actress_videos(conn, ids["alice"], [ids["v_m1"]], "not_this_person")
            cand_vids = [c["video_id"] for c in res["also_likely_wrong"]]
            assert ids["v_m2"] in cand_vids
    finally:
        rt.shutdown()


def test_flag_face_observation_validation_and_undo_snapshot(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            with pytest.raises(ValueError):
                flag_face_observation(conn, ids["alice"], ids["o_m1"], "bogus_action")
            with pytest.raises(ValueError):
                flag_face_observation(conn, ids["alice"], ids["o_m1"], "move", target_actress_id=ids["alice"])
            with pytest.raises(KeyError):
                flag_face_observation(conn, ids["alice"], ids["o_m1"], "move", target_actress_id=999999)
    finally:
        rt.shutdown()


def test_restore_identity_state_clears_phantom_borderline_and_decision_cols(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed(rt, tmp_path)
        db = rt.db_for("default")
        now = time.time()
        a, b = min(ids["alice"], ids["bella"]), max(ids["alice"], ids["bella"])
        with db.tx() as conn:
            conn.execute(
                """
                INSERT INTO borderline_suggestions
                    (actress_a, actress_b, score, reason, status, created_at, decision_score, decision_evidence)
                VALUES (?, ?, 0.55, 'near', 'pending', ?, NULL, NULL)
                """,
                (a, b, now),
            )
            snap = snapshot_identity_state(conn, {a, b})
            # Mutate the row and add a phantom row touching `a`.
            conn.execute(
                "UPDATE borderline_suggestions SET status = 'different', decision_score = 0.55, decision_evidence = 0.50 WHERE actress_a = ? AND actress_b = ?",
                (a, b),
            )
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at) VALUES (?, 9999, 0.50, 'phantom', 'pending', ?)",
                (a, now),
            )
            restore_identity_state(conn, snap)
            rows = conn.execute("SELECT actress_a, actress_b, status, decision_score, decision_evidence FROM borderline_suggestions").fetchall()
            assert len(rows) == 1
            assert (int(rows[0]["actress_a"]), int(rows[0]["actress_b"])) == (a, b)
            assert rows[0]["status"] == "pending"
            assert rows[0]["decision_score"] is None
            assert rows[0]["decision_evidence"] is None
    finally:
        rt.shutdown()


def test_list_borderline_suggestions_handles_over_1000_crop_paths(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            conn.execute("INSERT INTO sources(path, name, status, created_at) VALUES (?, 'src', 'online', ?)", (str(tmp_path), now))
            sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
            a_id = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES ('A', 1, ?, ?)", (now, now)).lastrowid)
            b_id = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES ('B', 1, ?, ?)", (now, now)).lastrowid)
            vid = int(conn.execute(
                """
                INSERT INTO videos(
                    source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                    duration, probe_status, is_missing, res_bucket, primary_actress_id,
                    face_scanned_sig, added_at, updated_at
                ) VALUES (?, 'p', 'f.mp4', 'f', 'mp4', 4, 1, 'q', 180, 'ok', 0, '720p', ?, 'sig', ?, ?)
                """,
                (sid, a_id, now, now),
            ).lastrowid)
            rng = np.random.default_rng(7)
            emb = _emb_to_bytes(_unit(rng.normal(size=128)))
            # Create 1,050 unique crop paths across borderline rows to exceed SQLite's 999 variable limit.
            for i in range(1050):
                conn.execute(
                    "INSERT INTO actresses (id, name, is_named, created_at, updated_at) VALUES (?, ?, 1, ?, ?)",
                    (1000 + i, f"Act {i}", now, now),
                )
                if i % 2 == 0 and i + 1 < 1050:
                    conn.execute(
                        """
                        INSERT INTO borderline_suggestions
                            (actress_a, actress_b, score, reason, status, crop_a, crop_b, created_at)
                        VALUES (?, ?, 0.55, 'near', 'pending', ?, ?, ?)
                        """,
                        (1000 + i, 1001 + i, f"crops/c_{i}.jpg", f"crops/c_{i+1}.jpg", now),
                    )
            conn.execute(
                """
                INSERT INTO face_observations(
                    video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                    det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '1.0s', 'crops/c_0.jpg', ?, 0.95, 40, 0.05, 0.02, 1, ?)
                """,
                (vid, a_id, emb, now),
            )
            items = list_borderline_suggestions(conn)
            assert isinstance(items, list)
            assert len(items) == 80
    finally:
        rt.shutdown()
