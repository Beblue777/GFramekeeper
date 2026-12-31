"""Close-match compare, undo, bulk review, flagging, and learning-loop coverage."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from vhotpot import SCHEMA_VERSION
from vhotpot.api import VHotpotRuntime
from vhotpot.db import ProfileDatabase
from vhotpot.grouping import (
    list_borderline_suggestions,
    persist_borderline_suggestions,
    resolve_borderline_suggestion,
)
from vhotpot.review_ops import (
    DIFFERENT_RESUGGEST_PROTO_DELTA,
    DIFFERENT_RESUGGEST_SCORE_DELTA,
    cluster_review_pairs,
    different_evidence_changed,
    match_crops_by_pose,
    review_uncertainty,
)
from test_v120_actress_batch_remove_and_review import _seed_library


def test_schema_18_fresh_and_from_17(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 18
    fresh = ProfileDatabase("default", tmp_path / "fresh.db", encrypted=False)
    try:
        assert fresh.schema_version == 18
        with fresh.read() as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            cols = {r[1] for r in conn.execute("PRAGMA table_info(borderline_suggestions)")}
        assert "grouping_review_history" in names
        assert "decision_score" in cols
        assert "decision_evidence" in cols
    finally:
        fresh.close()

    path = tmp_path / "from17.db"
    db = ProfileDatabase("default", path, encrypted=False)
    db.close()
    raw = sqlite3.connect(str(path))
    raw.execute("DROP TABLE IF EXISTS grouping_review_history")
    raw.execute("DELETE FROM schema_migrations WHERE version >= 18")
    raw.commit()
    raw.close()
    migrated = ProfileDatabase("default", path, encrypted=False)
    try:
        assert migrated.schema_version == 18
        with migrated.read() as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "grouping_review_history" in names
    finally:
        migrated.close()


def test_pose_match_and_uncertainty_cluster_order() -> None:
    pairs = match_crops_by_pose(
        [{"crop": "a-front.jpg", "yaw": 0.0, "pitch": 0.0}, {"crop": "a-left.jpg", "yaw": 0.6, "pitch": 0.0}],
        [{"crop": "b-left.jpg", "yaw": 0.55, "pitch": 0.02}, {"crop": "b-front.jpg", "yaw": 0.02, "pitch": 0.01}],
    )
    assert pairs[0]["crop_a"] == "a-front.jpg" and pairs[0]["crop_b"] == "b-front.jpg"
    assert pairs[1]["crop_a"] == "a-left.jpg" and pairs[1]["crop_b"] == "b-left.jpg"
    assert review_uncertainty(0.545) > review_uncertainty(0.40)
    ordered = cluster_review_pairs([
        {"id": 1, "actress_a": 1, "actress_b": 2, "uncertainty": 0.2},
        {"id": 2, "actress_a": 8, "actress_b": 9, "uncertainty": 0.9},
        {"id": 3, "actress_a": 2, "actress_b": 3, "uncertainty": 0.4},
    ])
    assert [p["id"] for p in ordered] == [2, 3, 1]


def test_compare_queue_and_revision_payload(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [
                dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.545, reason="near_centroid"),
                dict(actress_a=ids["alice"], actress_b=ids["bella"], score=0.41, reason="near_threshold"),
            ])
            items = list_borderline_suggestions(conn)
        assert items
        assert items[0]["uncertainty"] >= items[-1]["uncertainty"]
        first = items[0]
        assert "compare_pairs" in first
        assert first["reason_label"]
        assert first["revision"]
        assert len(first.get("crops_a") or []) <= 6
    finally:
        rt.shutdown()


def test_undo_history_restores_different_and_same(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        client = TestClient(rt.app)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.56)])
        pair = client.get("/api/actresses/suggested-merges").json()["items"][0]
        resolved = client.post(
            f"/api/actresses/suggested-merges/{pair['id']}/resolve",
            json={"action": "different", "expected_pair": [pair["actress_a"], pair["actress_b"]], "expected_revision": pair["revision"]},
        )
        assert resolved.is_success, resolved.text
        history_id = resolved.json()["history_id"]
        assert client.get("/api/actresses/suggested-merges").json()["pending_total"] == 0
        undone = client.post("/api/grouping/review/undo", json={"history_id": history_id})
        assert undone.is_success, undone.text
        assert client.get("/api/actresses/suggested-merges").json()["pending_total"] == 1
        pair = client.get("/api/actresses/suggested-merges").json()["items"][0]
        same = client.post(
            f"/api/actresses/suggested-merges/{pair['id']}/resolve",
            json={"action": "same_person", "expected_pair": [pair["actress_a"], pair["actress_b"]], "expected_revision": pair["revision"]},
        )
        assert same.is_success, same.text
        with db.read() as conn:
            assert conn.execute("SELECT COUNT(*) FROM actresses WHERE id IN (?, ?)", (ids["u1"], ids["u2"])).fetchone()[0] == 1
        undo_same = client.post("/api/grouping/review/undo", json={})
        assert undo_same.is_success, undo_same.text
        with db.read() as conn:
            assert conn.execute("SELECT COUNT(*) FROM actresses WHERE id IN (?, ?)", (ids["u1"], ids["u2"])).fetchone()[0] == 2
        history = client.get("/api/grouping/review/history").json()
        assert history["items"]
        assert "new_labels" in history
    finally:
        rt.shutdown()


def test_bulk_resolve_rejects_stale_revision(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.62)])
        client = TestClient(rt.app)
        pair = client.get("/api/actresses/suggested-merges").json()["items"][0]
        stale = client.post("/api/actresses/suggested-merges/bulk-resolve", json={
            "confirm": True,
            "items": [{
                "id": pair["id"],
                "action": "same_person",
                "expected_pair": [pair["actress_a"], pair["actress_b"]],
                "expected_revision": "stale",
            }],
        })
        assert stale.status_code == 400
        ok = client.post("/api/actresses/suggested-merges/bulk-resolve", json={
            "confirm": True,
            "items": [{
                "id": pair["id"],
                "action": "same_person",
                "expected_pair": [pair["actress_a"], pair["actress_b"]],
                "expected_revision": pair["revision"],
            }],
        })
        assert ok.is_success, ok.text
        assert ok.json()["count"] == 1
    finally:
        rt.shutdown()


def test_different_pair_stays_closed_until_evidence_jumps(tmp_path: Path) -> None:
    assert DIFFERENT_RESUGGEST_SCORE_DELTA == 0.08
    assert DIFFERENT_RESUGGEST_PROTO_DELTA == 0.06
    assert not different_evidence_changed(new_score=0.60, new_evidence=0.50, decision_score=0.56, decision_evidence=0.48)
    assert different_evidence_changed(new_score=0.65, new_evidence=0.55, decision_score=0.56, decision_evidence=0.48)
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.56)])
            pair, = list_borderline_suggestions(conn)
            resolve_borderline_suggestion(conn, pair["id"], "different")
            persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.57)])
            assert list_borderline_suggestions(conn) == []
            src = conn.execute(
                "SELECT embedding FROM face_observations WHERE actress_id = ? LIMIT 1",
                (ids["u1"],),
            ).fetchone()
            conn.execute("UPDATE face_observations SET embedding = ? WHERE actress_id = ?", (src["embedding"], ids["u2"]))
            conn.execute(
                "UPDATE borderline_suggestions SET decision_score = 0.40, decision_evidence = 0.10 WHERE actress_a = ? AND actress_b = ?",
                (min(ids["u1"], ids["u2"]), max(ids["u1"], ids["u2"])),
            )
            written = persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.62)])
            reopened = list_borderline_suggestions(conn)
            status = conn.execute(
                "SELECT status FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (min(ids["u1"], ids["u2"]), max(ids["u1"], ids["u2"])),
            ).fetchone()
        assert written == 1
        assert status and status["status"] == "pending"
        assert reopened and reopened[0]["score"] == 0.62
    finally:
        rt.shutdown()


def test_flag_move_face_and_propagation(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        client = TestClient(rt.app)
        db = rt.db_for("default")
        with db.read() as conn:
            alice_videos = [int(r[0]) for r in conn.execute(
                "SELECT id FROM videos WHERE primary_actress_id = ?", (ids["alice"],)
            )]
            obs = conn.execute(
                "SELECT id, video_id FROM face_observations WHERE actress_id = ? LIMIT 1",
                (ids["alice"],),
            ).fetchone()
        detail = client.get(f"/api/actresses/{ids['alice']}").json()
        assert detail["videos"]
        assert "group_rule" in detail["videos"][0]
        assert "faces" in detail["videos"][0]
        targets = client.get(f"/api/actresses/{ids['alice']}/videos/{alice_videos[0]}/move-targets").json()
        assert "items" in targets
        flagged = client.post(
            f"/api/actresses/{ids['alice']}/videos/flag",
            json={"video_ids": alice_videos[:1], "action": "not_this_person"},
        )
        assert flagged.is_success, flagged.text
        body = flagged.json()
        assert body["learning_recorded"] is True
        assert "also_likely_wrong" in body
        assert "new_labels" in body
        stats = client.get("/api/grouping/review/stats").json()
        assert "wrong_merge_corrections_this_week" in stats
        assert "videos_auto_assigned" in stats
        face = client.post(
            f"/api/actresses/{ids['alice']}/faces/{int(obs['id'])}/flag",
            json={"action": "not_this_person"},
        )
        # The observation may already have moved with the video; either outcome is a valid guard.
        assert face.status_code in (200, 400)
        moved = client.post(
            f"/api/actresses/{ids['bella']}/videos/flag",
            json={"video_ids": [], "action": "move", "target_actress_id": ids["alice"]},
        )
        assert moved.status_code == 400
        bella_detail = client.get(f"/api/actresses/{ids['bella']}").json()
        bella_vid = bella_detail["videos"][0]["id"]
        new_card = client.post(
            f"/api/actresses/{ids['bella']}/videos/flag",
            json={"video_ids": [bella_vid], "action": "new_actress", "new_name": "Split Bella"},
        )
        assert new_card.is_success, new_card.text
        assert new_card.json()["new_actress_id"]
    finally:
        rt.shutdown()
