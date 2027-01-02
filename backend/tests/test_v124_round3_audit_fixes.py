"""Round 3 regressions: undo must revert the decision itself, and only the decision."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from vhotpot.actress_cleanup import separate_video_from_actress
from vhotpot.api import VHotpotRuntime
from vhotpot.grouping import _emb_to_bytes, list_borderline_suggestions, persist_borderline_suggestions
from vhotpot.review_ops import (
    bulk_resolve_reviews,
    flag_actress_videos,
    resolve_review_with_history,
    undo_review_history,
)
from test_v120_actress_batch_remove_and_review import _seed_library


@pytest.fixture()
def lib(tmp_path: Path):
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        yield rt.db_for("default"), ids
    finally:
        rt.shutdown()


def _suggest(conn, a: int, b: int, score: float = 0.71) -> int:
    persist_borderline_suggestions(conn, [dict(actress_a=a, actress_b=b, score=score)])
    return int(conn.execute(
        "SELECT id FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
        (min(a, b), max(a, b)),
    ).fetchone()["id"])


def _card(conn, aid: int):
    return conn.execute("SELECT * FROM actresses WHERE id = ?", (aid,)).fetchone()


@pytest.mark.parametrize("legacy", [False, True])
def test_undo_same_reverts_fields_the_merge_wrote(lib, legacy: bool) -> None:
    db, ids = lib
    with db.tx() as conn:
        conn.execute(
            """
            UPDATE actresses SET is_favorite = 1, cover_asset_rel = 'crops/u2.jpg', cover_source = 'manual',
                cover_locked = 1, reference_asset_rel = 'refs/u2.jpg', reference_embedding = ? WHERE id = ?
            """,
            (b"\x01\x02\x03\x04", ids["u2"]),
        )
        before = dict(_card(conn, ids["u1"]))
        sid = _suggest(conn, ids["u1"], ids["u2"])
        done = resolve_review_with_history(conn, sid, "same_person")
        merged = _card(conn, ids["u1"])
        assert merged["is_favorite"] and merged["cover_asset_rel"] == "crops/u2.jpg"
        assert merged["reference_asset_rel"] == "refs/u2.jpg"
        if legacy:
            _drop_after(conn, int(done["history_id"]))
        undo_review_history(conn, int(done["history_id"]))
        after = dict(_card(conn, ids["u1"]))
        before.pop("updated_at"), after.pop("updated_at")
        assert after == before
        u2 = _card(conn, ids["u2"])
        assert u2["is_favorite"] and bytes(u2["reference_embedding"]) == b"\x01\x02\x03\x04"


def _drop_after(conn, history_id: int) -> None:
    """Turn a history row into the format saved by earlier releases."""
    raw = conn.execute("SELECT snapshot_json FROM grouping_review_history WHERE id = ?", (history_id,)).fetchone()[0]
    snap = json.loads(raw)
    snap.pop("after")
    conn.execute("UPDATE grouping_review_history SET snapshot_json = ? WHERE id = ?", (json.dumps(snap), history_id))


def test_undo_same_keeps_edits_made_after_the_merge(lib) -> None:
    db, ids = lib
    with db.tx() as conn:
        sid = _suggest(conn, ids["u1"], ids["u2"])
        done = resolve_review_with_history(conn, sid, "same_person")
        conn.execute("UPDATE actresses SET name = 'Later', is_named = 1, notes = 'n' WHERE id = ?", (ids["u1"],))
        conn.execute("INSERT INTO actress_aliases (actress_id, alias) VALUES (?, 'LaterAlias')", (ids["u1"],))
        undo_review_history(conn, int(done["history_id"]))
        u1 = _card(conn, ids["u1"])
        assert (u1["name"], u1["notes"]) == ("Later", "n")
        aliases = [r[0] for r in conn.execute("SELECT alias FROM actress_aliases WHERE actress_id = ?", (ids["u1"],))]
        assert aliases == ["LaterAlias"]


def test_undo_same_removes_alias_the_merge_added(lib) -> None:
    db, ids = lib
    with db.tx() as conn:
        sid = _suggest(conn, ids["alice"], ids["bella"])
        done = resolve_review_with_history(conn, sid, "same_person", winner_id=ids["alice"])
        undo_review_history(conn, int(done["history_id"]))
        assert conn.execute("SELECT COUNT(*) FROM actress_aliases").fetchone()[0] == 0
        assert _card(conn, ids["bella"])["name"] == "Bella"


@pytest.mark.parametrize("action", ["skip", "different"])
def test_undo_skip_or_different_leaves_later_work_alone(lib, action: str) -> None:
    db, ids = lib
    with db.tx() as conn:
        sid = _suggest(conn, ids["u1"], ids["u2"], 0.55)
        done = resolve_review_with_history(conn, sid, action)
        obs = conn.execute("SELECT id, embedding FROM face_observations WHERE actress_id = ?", (ids["u2"],)).fetchone()
        cols = {r[1] for r in conn.execute("PRAGMA table_info(actress_anchor_faces)")}
        values = {"actress_id": ids["u2"], "observation_id": obs["id"], "embedding": obs["embedding"],
                  "crop_asset_rel": "crops/u2.mp4.jpg", "video_id": ids["vu2"], "created_at": time.time()}
        values = {k: v for k, v in values.items() if k in cols}
        conn.execute(
            f"INSERT INTO actress_anchor_faces ({', '.join(values)}) VALUES ({', '.join('?' for _ in values)})",
            list(values.values()),
        )
        separate_video_from_actress(conn, ids["u1"], ids["vu1"])
        owner = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (ids["vu1"],)).fetchone()[0]
        undo_review_history(conn, int(done["history_id"]))
        assert conn.execute("SELECT status FROM borderline_suggestions WHERE id = ?", (sid,)).fetchone()[0] == "pending"
        assert conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (ids["vu1"],)).fetchone()[0] == owner
        assert conn.execute("SELECT COUNT(*) FROM actress_anchor_faces WHERE actress_id = ?", (ids["u2"],)).fetchone()[0] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM actress_exclusions WHERE actress_a = ? AND actress_b = ?",
            (min(ids["u1"], ids["u2"]), max(ids["u1"], ids["u2"])),
        ).fetchone()[0] == 0


@pytest.mark.parametrize("action", ["not_this_person", "new_actress", "move"])
def test_undo_flag_returns_videos(lib, action: str) -> None:
    db, ids = lib
    with db.tx() as conn:
        done = flag_actress_videos(
            conn, ids["alice"], [ids["v2"], ids["v3"]], action,
            target_actress_id=ids["bella"] if action == "move" else None,
        )
        undo_review_history(conn, int(done["history_id"]))
        for vid in (ids["v2"], ids["v3"]):
            assert conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (vid,)).fetchone()[0] == ids["alice"]


def test_undo_move_refuses_after_later_separation(lib) -> None:
    db, ids = lib
    with db.tx() as conn:
        done = flag_actress_videos(conn, ids["alice"], [ids["v2"]], "move", target_actress_id=ids["bella"])
        separate_video_from_actress(conn, ids["bella"], ids["v2"])
        with pytest.raises(ValueError):
            undo_review_history(conn, int(done["history_id"]))


def _third_card(conn, ids, name=None) -> int:
    aid = int(conn.execute(
        "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (?, ?, 1, 1)",
        (name, int(bool(name))),
    ).lastrowid)
    emb = np.ones(128, dtype=np.float32) / np.sqrt(128)
    conn.execute(
        """
        INSERT INTO face_observations(video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
            det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at)
        VALUES (?, ?, 'frame', '9.0s', 'crops/u3.jpg', ?, 0.95, 40, 0, 0, 1, 1)
        """,
        (ids["vb"], aid, _emb_to_bytes(emb)),
    )
    return aid


def _bulk_items(conn) -> list[dict]:
    return [
        {"id": p["id"], "action": "same_person", "expected_pair": [p["actress_a"], p["actress_b"]],
         "expected_revision": p["revision"]}
        for p in list_borderline_suggestions(conn)
    ]


def test_bulk_same_follows_the_survivor_when_the_shared_card_is_absorbed(lib) -> None:
    db, ids = lib
    with db.tx() as conn:
        u3 = _third_card(conn, ids)
        _suggest(conn, ids["u1"], ids["u2"], 0.75)
        _suggest(conn, ids["u2"], u3, 0.72)
        items = _bulk_items(conn)
        assert len(items) == 2
        done = bulk_resolve_reviews(conn, items, confirm=True)
        assert done["count"] == 2
        assert _card(conn, ids["u1"]) is not None
        assert _card(conn, ids["u2"]) is None and _card(conn, u3) is None


def test_bulk_same_leaves_a_new_name_conflict_for_the_user(lib) -> None:
    db, ids = lib
    with db.tx() as conn:
        _suggest(conn, ids["alice"], ids["u1"], 0.75)
        _suggest(conn, ids["bella"], ids["u1"], 0.72)
        items = _bulk_items(conn)
        assert len(items) == 2
        done = bulk_resolve_reviews(conn, items, confirm=True)
        assert done["count"] == 1
        assert _card(conn, ids["alice"])["name"] == "Alice"
        assert _card(conn, ids["bella"])["name"] == "Bella"


def test_undo_move_leaves_an_untouched_video_the_user_moved_later(lib) -> None:
    db, ids = lib
    with db.tx() as conn:
        done = flag_actress_videos(conn, ids["alice"], [ids["v2"]], "move", target_actress_id=ids["bella"])
        separate_video_from_actress(conn, ids["alice"], ids["v3"])
        owner = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (ids["v3"],)).fetchone()[0]
        assert owner != ids["alice"]
        undo_review_history(conn, int(done["history_id"]))
        assert conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (ids["v2"],)).fetchone()[0] == ids["alice"]
        assert conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (ids["v3"],)).fetchone()[0] == owner
        faces = {r[0] for r in conn.execute("SELECT actress_id FROM face_observations WHERE video_id = ?", (ids["v3"],))}
        assert faces == {owner}
