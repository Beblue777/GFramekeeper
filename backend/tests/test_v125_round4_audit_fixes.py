"""Round 4 regressions: undo across later edits and rescans, bulk revisions, and the scan queue."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vhotpot.api import VHotpotRuntime
from vhotpot.grouping import list_borderline_suggestions, resolve_borderline_suggestion
from vhotpot.review_ops import (
    CLEARLY_SAME_SCORE,
    bulk_resolve_reviews,
    flag_actress_videos,
    refresh_pending_scores_for_actress,
    resolve_review_with_history,
    undo_review_history,
)
from test_v120_actress_batch_remove_and_review import _seed_library
from test_v124_round3_audit_fixes import _bulk_items, _card, _suggest, _third_card


@pytest.fixture()
def env(tmp_path: Path):
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        yield rt, rt.db_for("default"), ids, TestClient(rt.app)
    finally:
        rt.shutdown()


def _owner(conn, vid: int):
    return conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (vid,)).fetchone()[0]


def _face_owners(conn, vid: int) -> set:
    return {r[0] for r in conn.execute("SELECT actress_id FROM face_observations WHERE video_id = ?", (vid,))}


def _rescan(conn, vid: int, copies: int = 2) -> None:
    """Replace a video's face rows with new keys, as Face Scan does."""
    rows = [dict(r) for r in conn.execute("SELECT * FROM face_observations WHERE video_id = ?", (vid,))]
    conn.execute("DELETE FROM face_observations WHERE video_id = ?", (vid,))
    for row in rows:
        row.pop("id")
        for n in range(copies):
            new = {**row, "source_ref": f"re{n}-{row['source_ref']}", "crop_asset_rel": f"re{n}-{row['crop_asset_rel']}"}
            conn.execute(
                f"INSERT INTO face_observations ({', '.join(new)}) VALUES ({', '.join('?' for _ in new)})",
                list(new.values()),
            )


def _last_history(conn) -> int:
    return int(conn.execute("SELECT MAX(id) FROM grouping_review_history").fetchone()[0])


def test_bulk_rejects_a_stale_revision_after_an_earlier_success(env) -> None:
    _, db, ids, _ = env
    with db.tx() as conn:
        u3 = _third_card(conn, ids)
        _suggest(conn, ids["u1"], ids["u2"], 0.75)
        _suggest(conn, ids["alice"], u3, 0.72)
        items = _bulk_items(conn)
        items[1]["expected_revision"] = "stale"
    with pytest.raises(ValueError):
        with db.tx() as conn:
            bulk_resolve_reviews(conn, items, confirm=True)
    with db.read() as conn:
        assert _card(conn, ids["u2"]) is not None


def test_undo_flag_refuses_after_a_later_decision_on_a_created_card(env) -> None:
    _, db, ids, _ = env
    with db.tx() as conn:
        done = flag_actress_videos(conn, ids["alice"], [ids["v2"], ids["v3"]], "not_this_person")
        created = _owner(conn, ids["v3"])
        sid = _suggest(conn, created, ids["u1"])
        resolve_review_with_history(conn, sid, "same_person")
        with pytest.raises(ValueError, match="newer decision"):
            undo_review_history(conn, int(done["history_id"]))


def test_undo_same_survives_a_rescan_with_several_faces(env) -> None:
    _, db, ids, _ = env
    with db.tx() as conn:
        sid = _suggest(conn, ids["u1"], ids["u2"])
        done = resolve_review_with_history(conn, sid, "same_person")
        _rescan(conn, ids["vu2"])
        undo_review_history(conn, int(done["history_id"]))
        assert _owner(conn, ids["vu2"]) == ids["u2"]
        assert _face_owners(conn, ids["vu2"]) == {ids["u2"]}
        assert _face_owners(conn, ids["vu1"]) == {ids["u1"]}


def test_undo_same_refuses_when_a_rescan_mixed_both_people(env) -> None:
    _, db, ids, _ = env
    with db.tx() as conn:
        face = dict(conn.execute("SELECT * FROM face_observations WHERE actress_id = ?", (ids["u2"],)).fetchone())
        face.pop("id")
        face.update(video_id=ids["vu1"], source_ref="other", crop_asset_rel="crops/other.jpg")
        conn.execute(
            f"INSERT INTO face_observations ({', '.join(face)}) VALUES ({', '.join('?' for _ in face)})",
            list(face.values()),
        )
        sid = _suggest(conn, ids["u1"], ids["u2"])
        done = resolve_review_with_history(conn, sid, "same_person")
        _rescan(conn, ids["vu1"])
        with pytest.raises(ValueError, match="scanned again"):
            undo_review_history(conn, int(done["history_id"]))


def test_undo_leaves_a_face_that_moved_to_an_unrelated_card(env) -> None:
    _, db, ids, _ = env
    with db.tx() as conn:
        sid = _suggest(conn, ids["u1"], ids["u2"])
        done = resolve_review_with_history(conn, sid, "same_person")
        conn.execute("UPDATE face_observations SET actress_id = ? WHERE video_id = ?", (ids["bella"], ids["vu2"]))
        undo_review_history(conn, int(done["history_id"]))
        assert _face_owners(conn, ids["vu2"]) == {ids["bella"]}


def test_undo_keeps_matches_suggested_later(env) -> None:
    _, db, ids, _ = env
    with db.tx() as conn:
        u3 = _third_card(conn, ids)
        sid = _suggest(conn, ids["u1"], ids["u2"])
        done = resolve_review_with_history(conn, sid, "same_person")
        later = _suggest(conn, ids["u1"], u3, 0.55)
        undo_review_history(conn, int(done["history_id"]))
        row = conn.execute("SELECT status FROM borderline_suggestions WHERE id = ?", (later,)).fetchone()
        assert row and row["status"] == "pending"


def test_same_on_two_names_needs_a_choice(env) -> None:
    _, db, ids, _ = env
    with db.tx() as conn:
        sid = _suggest(conn, ids["alice"], ids["bella"])
        with pytest.raises(ValueError, match="which name"):
            resolve_borderline_suggestion(conn, sid, "same_person")
        assert _card(conn, ids["bella"]) is not None


def test_score_refresh_does_not_unlock_bulk_same(env) -> None:
    _, db, ids, _ = env
    with db.tx() as conn:
        u3 = _third_card(conn, ids)
        emb = conn.execute("SELECT embedding FROM face_observations WHERE actress_id = ?", (u3,)).fetchone()[0]
        conn.execute("UPDATE face_observations SET embedding = ? WHERE actress_id = ?", (emb, ids["u1"]))
        sid = _suggest(conn, ids["u1"], u3, 0.52)
        conn.execute("DELETE FROM actress_prototypes")
        refresh_pending_scores_for_actress(conn, ids["u1"])
        score = conn.execute("SELECT score FROM borderline_suggestions WHERE id = ?", (sid,)).fetchone()[0]
        assert 0.52 < score < CLEARLY_SAME_SCORE


def test_manual_edits_can_be_undone_and_block_older_undo(env) -> None:
    _, db, ids, client = env
    with db.tx() as conn:
        u3 = _third_card(conn, ids)
        sid = _suggest(conn, ids["u1"], ids["u2"])
        older = int(resolve_review_with_history(conn, sid, "same_person")["history_id"])
    res = client.post("/api/actresses/merge", json={"winner_id": ids["u1"], "absorbed_id": u3})
    assert res.status_code == 200
    assert client.post("/api/grouping/review/undo", json={"history_id": older}).status_code == 400
    assert client.post("/api/grouping/review/undo", json={}).status_code == 200
    with db.read() as conn:
        assert _card(conn, u3) is not None
    assert client.post("/api/grouping/review/undo", json={"history_id": older}).status_code == 200
    with db.read() as conn:
        assert _owner(conn, ids["vu2"]) == ids["u2"]


@pytest.mark.parametrize("how", ["separate", "batch", "move", "patch", "bulk", "uncredit"])
def test_manual_video_moves_record_undo(env, how: str) -> None:
    _, db, ids, client = env
    vid, alice, bella = ids["v2"], ids["alice"], ids["bella"]
    with db.read() as conn:
        faces = _face_owners(conn, vid)
    calls = {
        "separate": lambda: client.post(f"/api/actresses/{alice}/videos/{vid}/separate"),
        "batch": lambda: client.post(f"/api/actresses/{alice}/videos/separate-batch", json={"video_ids": [vid, ids["v3"]]}),
        "move": lambda: client.post(f"/api/videos/{vid}/move-actress", json={"target_actress_id": bella}),
        "patch": lambda: client.patch(f"/api/videos/{vid}", json={"primary_actress_id": bella}),
        "bulk": lambda: client.post("/api/videos/bulk", json={"video_ids": [vid, ids["v3"]], "action": "assign_actress", "actress_id": bella}),
        "uncredit": lambda: client.post(f"/api/videos/{vid}/move-actress", json={"target_actress_id": None}),
    }
    res = calls[how]()
    assert res.status_code == 200, res.text
    with db.read() as conn:
        assert _owner(conn, vid) != alice
    undo = client.post("/api/grouping/review/undo", json={})
    assert undo.status_code == 200, undo.text
    with db.read() as conn:
        assert _owner(conn, vid) == alice
        assert _face_owners(conn, vid) == faces


def test_move_from_uncredited_can_be_undone(env) -> None:
    _, db, ids, client = env
    vid = ids["v2"]
    with db.tx() as conn:
        conn.execute("UPDATE videos SET primary_actress_id = NULL, primary_actress_locked = 1 WHERE id = ?", (vid,))
        conn.execute("UPDATE face_observations SET actress_id = NULL WHERE video_id = ?", (vid,))
    assert client.post(f"/api/videos/{vid}/move-actress", json={"target_actress_id": ids["bella"]}).status_code == 200
    with db.read() as conn:
        assert _face_owners(conn, vid) == {ids["bella"]}
    assert client.post("/api/grouping/review/undo", json={}).status_code == 200
    with db.read() as conn:
        assert _owner(conn, vid) is None
        assert _face_owners(conn, vid) == {None}


def test_scan_queued_while_a_job_is_stopping_still_runs(env, monkeypatch) -> None:
    rt, db, _, client = env
    release, drained = threading.Event(), threading.Event()
    rt.jobs.submit(
        profile="default", job_type="face_scan_new", db=db, exclusive_group="face_scan",
        fn=lambda cb, cancel: release.wait(10) and {"cancelled": True},
    )
    monkeypatch.setattr(rt, "drain_face_scan_queue", lambda *a: drained.set() or {})
    res = client.post("/api/faces/scan-queue", json={})
    assert res.status_code == 200 and res.json()["job"] is None
    time.sleep(0.3)
    assert not drained.is_set()
    release.set()
    assert drained.wait(5)
