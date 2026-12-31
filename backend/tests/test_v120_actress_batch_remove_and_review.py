"""Regression tests for batch actress video removal, auto-retrain learning loop, and borderline review fixes."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from vhotpot.actress_cleanup import separate_videos_from_actress
from vhotpot.api import VHotpotRuntime
from vhotpot.grouping import (
    _emb_to_bytes,
    list_borderline_suggestions,
    persist_borderline_suggestions,
    persist_vision_vetoes,
    remap_borderline_after_merges,
)
from vhotpot.grouping_adapter import (
    _video_embs_by_space,
    collect_training_pairs,
    maybe_retrain_adapter,
    reset_adapter,
)
from vhotpot.incremental_grouping import incremental_group_saved_faces


def _unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / float(np.linalg.norm(arr))


def _seed_library(rt: VHotpotRuntime, tmp_path: Path) -> dict[str, int]:
    db = rt.db_for("default")
    now = time.time()
    rng = np.random.default_rng(120)
    base_a = _unit(rng.normal(size=128))
    base_b = _unit(rng.normal(size=128))
    base_c = _unit(rng.normal(size=128))
    noise = lambda b, s=0.02: _unit(b + rng.normal(scale=s, size=128))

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

        def add_video(name: str, actress_id: int, emb: np.ndarray, *, crop: str | None = None) -> int:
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
            conn.execute(
                """
                INSERT INTO face_observations(
                    video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                    det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '12.0s', ?, ?, 0.95, 40, 0.05, 0.02, 1, ?)
                """,
                (vid, actress_id, crop or f"crops/{name}.jpg", _emb_to_bytes(emb), now),
            )
            return vid

        a_id = add_actress("Alice", 1)
        b_id = add_actress("Bella", 1)
        u1 = add_actress(None, 0)
        u2 = add_actress(None, 0)

        v1 = add_video("alice_1.mp4", a_id, noise(base_a, 0.01))
        v2 = add_video("wrong_bella.mp4", a_id, noise(base_b, 0.01))
        v3 = add_video("wrong_carol.mp4", a_id, noise(base_c, 0.01))
        vb = add_video("bella_1.mp4", b_id, noise(base_b, 0.01))
        vb2 = add_video("bella_2.mp4", b_id, noise(base_b, 0.01))
        vu1 = add_video("u1.mp4", u1, noise(base_a, 0.01))
        vu2 = add_video("u2.mp4", u2, noise(base_c, 0.01))

    return {
        "alice": a_id,
        "bella": b_id,
        "u1": u1,
        "u2": u2,
        "v1": v1,
        "v2": v2,
        "v3": v3,
        "vb": vb,
        "vb2": vb2,
        "vu1": vu1,
        "vu2": vu2,
    }


def test_batch_separate_creates_unlocked_singletons_and_records_learning(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        client = TestClient(rt.app)

        resp = client.post(
            f"/api/actresses/{ids['alice']}/videos/separate-batch",
            json={"video_ids": [ids["v2"], ids["v3"], ids["v2"]]},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["removed_count"] == 2
        assert body["learning_recorded"] is True

        new_ids = {item["video_id"]: item["new_actress_id"] for item in body["separated"]}
        assert set(new_ids.keys()) == {ids["v2"], ids["v3"]}
        # Never lump unrelated removed videos into the same actress group
        assert new_ids[ids["v2"]] != new_ids[ids["v3"]]

        db = rt.db_for("default")
        with db.read() as conn:
            for vid, new_aid in new_ids.items():
                vrow = conn.execute(
                    "SELECT primary_actress_id, primary_actress_locked FROM videos WHERE id = ?",
                    (vid,),
                ).fetchone()
                assert int(vrow["primary_actress_id"]) == new_aid
                # Unlocked so future Auto Grouping can re-group onto matching actresses
                assert int(vrow["primary_actress_locked"]) == 0
                excl = conn.execute(
                    "SELECT reason FROM actress_exclusions WHERE actress_a = ? AND actress_b = ?",
                    (min(ids["alice"], new_aid), max(ids["alice"], new_aid)),
                ).fetchone()
                assert excl is not None and excl["reason"] == "manual_separation"
                bl = conn.execute(
                    "SELECT status, reason FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                    (min(ids["alice"], new_aid), max(ids["alice"], new_aid)),
                ).fetchone()
                assert bl is not None and bl["status"] == "different"
                assert f"|vids={ids['v1']},{vid}" in bl["reason"]

            # Holdout calibration table must stay untouched
            cal_cnt = conn.execute("SELECT COUNT(*) FROM grouping_calibration_labels").fetchone()[0]
            assert int(cal_cnt) == 0

        # Incremental Auto Grouping should re-group v2 (Bella lookalike) onto Bella while leaving Alice separate
        rt.config_store.config.ai.enable_incremental_grouping = True
        inc = incremental_group_saved_faces(
            db=db,
            config_store=rt.config_store,
            profile="default",
            save_index=False,
        )
        assert inc["groups_merged"] >= 1
        with db.read() as conn:
            v2_aid = int(conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (ids["v2"],)).fetchone()[0])
            assert v2_aid == ids["bella"]
    finally:
        rt.shutdown()


def test_maybe_retrain_adapter_and_reset_sentinel(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")

        # No feedback yet -> up_to_date
        r0 = maybe_retrain_adapter(db)
        assert r0["retrained"] is False
        assert r0["reason"] == "up_to_date"

        # Add manual separation feedback -> triggers retrain
        with db.tx() as conn:
            separate_videos_from_actress(conn, ids["alice"], [ids["v2"]])
        r1 = maybe_retrain_adapter(db)
        assert r1["retrained"] is True

        # Immediately re-checking without new feedback -> skipped
        r2 = maybe_retrain_adapter(db)
        assert r2["retrained"] is False
        assert r2["reason"] == "up_to_date"

        # Explicit reset writes sentinel row so subsequent check respects reset
        with db.tx() as conn:
            reset_adapter(conn)
        r3 = maybe_retrain_adapter(db)
        assert r3["retrained"] is False
        assert r3["reason"] == "up_to_date"

        # Newer feedback after reset triggers retrain again
        with db.tx() as conn:
            future = time.time() + 10.0
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at, resolved_at) VALUES (?, ?, 0.55, 'near_strong_merge', 'same', ?, ?)",
                (min(ids["u1"], ids["u2"]), max(ids["u1"], ids["u2"]), future, future),
            )
        r4 = maybe_retrain_adapter(db)
        assert r4["retrained"] is True
    finally:
        rt.shutdown()


def test_video_embs_primary_filter_and_pair_dedup(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        rng = np.random.default_rng(77)
        costar_emb = _unit(rng.normal(size=128))
        now = time.time()
        with db.tx() as conn:
            # Add a higher det_score co-star observation on v1 belonging to u2 (NOT v1's primary Alice)
            conn.execute(
                """
                INSERT INTO face_observations(
                    video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                    det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '25.0s', 'crops/costar.jpg', ?, 0.999, 50, 0.01, 0.01, 1, ?)
                """,
                (ids["v1"], ids["u2"], _emb_to_bytes(costar_emb), now),
            )
            primary_emb_row = conn.execute(
                "SELECT embedding FROM face_observations WHERE video_id = ? AND actress_id = ?",
                (ids["v1"], ids["alice"]),
            ).fetchone()
            primary_emb = _unit(np.frombuffer(primary_emb_row[0], dtype=np.float32))

            embs = _video_embs_by_space(conn, ids["v1"])
            assert "sface" in embs
            assert float(np.dot(embs["sface"], primary_emb)) > 0.999
            assert float(np.dot(embs["sface"], costar_emb)) < 0.5

            # Duplicate video pair across two different actress pairs must be deduplicated
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at, resolved_at) VALUES (?, ?, 0.5, ?, 'different', ?, ?)",
                (min(ids["alice"], ids["u1"]), max(ids["alice"], ids["u1"]), f"r1|vids={ids['v1']},{ids['v2']}", now, now),
            )
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at, resolved_at) VALUES (?, ?, 0.5, ?, 'different', ?, ?)",
                (min(ids["bella"], ids["u2"]), max(ids["bella"], ids["u2"]), f"r2|vids={ids['v2']},{ids['v1']}", now, now),
            )
            pairs = collect_training_pairs(conn)
            sface_reviews = [p for p in pairs if p["source"] == "review" and p["space"] == "sface"]
            assert len(sface_reviews) == 1
    finally:
        rt.shutdown()


def test_remap_borderline_swaps_crops_and_drops_excluded_or_distinct_named(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            u3 = int(conn.execute(
                "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)",
                (now, now),
            ).lastrowid)
            # Pair (u1, u2) where u1 gets merged into u3 (u3 > u2), so canonical order flips -> crops MUST swap!
            conn.execute(
                """
                INSERT INTO borderline_suggestions
                    (actress_a, actress_b, score, reason, status, crop_a, crop_b, created_at)
                VALUES (?, ?, 0.6, 'near_strong_merge', 'pending', 'crops/a_orig.jpg', 'crops/b_orig.jpg', ?)
                """,
                (ids["u1"], ids["u2"], now),
            )
            remap_borderline_after_merges(conn, [(u3, ids["u1"], 0.8)], {ids["u1"]})
            row = conn.execute("SELECT actress_a, actress_b, crop_a, crop_b FROM borderline_suggestions").fetchone()
            assert row is not None
            assert (int(row["actress_a"]), int(row["actress_b"])) == (ids["u2"], u3)
            assert row["crop_a"] == "crops/b_orig.jpg"
            assert row["crop_b"] == "crops/a_orig.jpg"

            # Vision veto deletes matching pending borderline row
            persist_vision_vetoes(conn, [{"actress_a": ids["u2"], "actress_b": u3, "confidence": 0.9}])
            assert conn.execute("SELECT COUNT(*) FROM borderline_suggestions WHERE status = 'pending'").fetchone()[0] == 0

            # list_borderline_suggestions excludes 0-video unnamed groups, excluded pairs, and distinct named pairs
            u_empty = int(conn.execute(
                "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)",
                (now, now),
            ).lastrowid)
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, created_at) VALUES (?, ?, 0.59, 'near_strong_merge', 'pending', ?)",
                (min(ids["u2"], u_empty), max(ids["u2"], u_empty), now),
            )
            items = list_borderline_suggestions(conn)
            assert items == []

            # persist_borderline_suggestions filters out excluded pairs before capping / writing
            written = persist_borderline_suggestions(conn, [{
                "actress_a": ids["u2"],
                "actress_b": u3,
                "score": 0.60,
                "reason": "near_strong_merge",
            }])
            assert written == 0
    finally:
        rt.shutdown()


def test_incremental_grouping_persists_near_miss_borderline(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        now = time.time()
        rng = np.random.default_rng(321)
        base = _unit(rng.normal(size=128))
        orth = _unit(rng.normal(size=128))
        orth = _unit(orth - float(np.dot(orth, base)) * base)
        sim_target = 0.59
        near = _unit(sim_target * base + float(np.sqrt(1.0 - sim_target ** 2)) * orth)

        with db.tx() as conn:
            conn.execute(
                "INSERT INTO sources(path, name, status, created_at) VALUES (?, 'src', 'online', ?)",
                (str(tmp_path / "lib"), now),
            )
            sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
            a_id = int(conn.execute(
                "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES ('Target', 1, ?, ?)",
                (now, now),
            ).lastrowid)
            s_id = int(conn.execute(
                "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)",
                (now, now),
            ).lastrowid)

            def add_v(name: str, aid: int, emb: np.ndarray) -> int:
                p = tmp_path / "lib" / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"fake")
                vid = int(conn.execute(
                    """
                    INSERT INTO videos(
                        source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                        duration, probe_status, is_missing, res_bucket, primary_actress_id,
                        face_scanned_sig, added_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'mp4', 4, 1, 'q', 180, 'ok', 0, '720p', ?, 'sig', ?, ?)
                    """,
                    (sid, str(p), name, name, aid, now, now),
                ).lastrowid)
                conn.execute(
                    """
                    INSERT INTO face_observations(
                        video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                        det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at
                    ) VALUES (?, ?, 'frame', '12.0s', ?, ?, 0.95, 40, 0.05, 0.02, 1, ?)
                    """,
                    (vid, aid, f"crops/{name}.jpg", _emb_to_bytes(emb), now),
                )
                return vid

            add_v("t1.mp4", a_id, base)
            add_v("t2.mp4", a_id, base)
            add_v("s1.mp4", s_id, near)

        rt.config_store.config.ai.enable_incremental_grouping = True
        incremental_group_saved_faces(
            db=db,
            config_store=rt.config_store,
            profile="default",
            save_index=False,
        )
        with db.read() as conn:
            row = conn.execute(
                "SELECT status, reason FROM borderline_suggestions WHERE actress_a = ? AND actress_b = ?",
                (min(a_id, s_id), max(a_id, s_id)),
            ).fetchone()
            assert row is not None
            assert row["status"] == "pending"
            assert "incremental_borderline" in str(row["reason"])
    finally:
        rt.shutdown()


def test_last_video_removal_keeps_trainable_separation_evidence(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            emb = conn.execute("SELECT embedding FROM face_observations WHERE video_id=?", (ids["v1"],)).fetchone()[0]
            conn.execute(
                """
                INSERT INTO face_observations(
                    video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                    det_score, eligible_cross_video, created_at
                ) VALUES (?, ?, 'reference', 'ref', 'crops/alice_ref.jpg', ?, 0.99, 1, ?)
                """,
                (ids["v1"], ids["alice"], emb, now),
            )
            separate_videos_from_actress(conn, ids["alice"], [ids["v1"], ids["v2"], ids["v3"]])
            reasons = [str(r[0]) for r in conn.execute("SELECT reason FROM borderline_suggestions WHERE status='different'")]
            assert reasons and all("|vid=" in reason for reason in reasons)
            leftover = conn.execute(
                "SELECT COUNT(*) FROM face_observations WHERE actress_id=? AND source_kind='reference'",
                (ids["alice"],),
            ).fetchone()[0]
            assert int(leftover) == 1
            assert collect_training_pairs(conn)
    finally:
        rt.shutdown()


def test_batch_separate_skips_costar_only_videos(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            emb = conn.execute("SELECT embedding FROM face_observations WHERE video_id=?", (ids["v1"],)).fetchone()[0]
            conn.execute(
                """
                INSERT INTO face_observations(
                    video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                    det_score, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '9', 'crops/alice_on_bella.jpg', ?, 0.9, 1, ?)
                """,
                (ids["vb"], ids["alice"], emb, now),
            )
            result = separate_videos_from_actress(conn, ids["alice"], [ids["vb"]])
            assert result["removed_count"] == 0
            assert ids["vb"] in result["skipped_video_ids"]
            owner = conn.execute("SELECT primary_actress_id FROM videos WHERE id=?", (ids["vb"],)).fetchone()[0]
            assert int(owner) == ids["bella"]
    finally:
        rt.shutdown()


def test_persist_skips_unreviewable_pairs_before_cap(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            pairs = []
            for _ in range(80):
                aid = int(conn.execute(
                    "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)",
                    (now, now),
                ).lastrowid)
                pairs.append({"actress_a": ids["alice"], "actress_b": aid, "score": 0.90})
            pairs.append({"actress_a": ids["u1"], "actress_b": ids["u2"], "score": 0.50})
            persist_borderline_suggestions(conn, pairs)
            stored = conn.execute(
                "SELECT id FROM borderline_suggestions WHERE actress_a=? AND actress_b=?",
                (min(ids["u1"], ids["u2"]), max(ids["u1"], ids["u2"])),
            ).fetchone()
            assert stored is not None
            assert list_borderline_suggestions(conn)
    finally:
        rt.shutdown()


def test_calibration_holdout_filters_before_observation_cap(tmp_path: Path) -> None:
    from vhotpot.grouping import persist_borderline_suggestions, list_borderline_suggestions, resolve_borderline_suggestion
    from vhotpot.grouping_calibration import save_calibration_label

    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        ids = _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=ids["alice"], actress_b=ids["bella"], score=0.56)])
            pair, = list_borderline_suggestions(conn)
            resolve_borderline_suggestion(conn, pair["id"], "different")
            conn.execute("UPDATE borderline_suggestions SET reason='near' WHERE status='different'")
            emb = conn.execute("SELECT embedding FROM face_observations WHERE video_id=?", (ids["v1"],)).fetchone()[0]
            for i in range(32):
                conn.execute(
                    """
                    INSERT INTO face_observations(
                        video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                        det_score, eligible_cross_video, created_at
                    ) VALUES (?, ?, 'frame', ?, ?, ?, 0.999, 1, ?)
                    """,
                    (ids["v1"], ids["alice"], f"c{i}", f"crops/cal{i}.jpg", emb, now),
                )
            conn.execute("UPDATE face_observations SET det_score=0.10 WHERE video_id IN (?, ?)", (ids["v2"], ids["v3"]))
            save_calibration_label(conn, video_a=ids["v1"], video_b=ids["vb"], label="same")
            assert collect_training_pairs(conn)
    finally:
        rt.shutdown()


def test_incremental_fallback_honors_save_index_false(tmp_path: Path) -> None:
    from vhotpot.incremental_grouping import index_path_for

    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        _seed_library(rt, tmp_path)
        db = rt.db_for("default")
        rt.config_store.config.ai.enable_incremental_grouping = False
        dest = index_path_for(rt.config_store.profile_dir("default"))
        incremental_group_saved_faces(db=db, config_store=rt.config_store, profile="default", save_index=False)
        assert not dest.exists()
    finally:
        rt.shutdown()


def test_incremental_near_miss_survives_same_run_merge(tmp_path: Path) -> None:
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        now = time.time()
        base = _unit(np.random.default_rng(321).normal(size=128))

        def with_cos(target: float, seed: int) -> np.ndarray:
            rng = np.random.default_rng(seed)
            orth = _unit(rng.normal(size=128))
            orth = _unit(orth - float(np.dot(orth, base)) * base)
            return _unit(target * base + float(np.sqrt(max(0.0, 1.0 - target * target))) * orth)

        near = with_cos(0.59, 7)
        twin = _unit(0.81 * near + float(np.sqrt(max(0.0, 1.0 - 0.81 ** 2))) * _unit(
            np.random.default_rng(11).normal(size=128) - float(np.dot(_unit(np.random.default_rng(11).normal(size=128)), near)) * near
        ))
        with db.tx() as conn:
            conn.execute(
                "INSERT INTO sources(path, name, status, created_at) VALUES (?, 'src', 'online', ?)",
                (str(tmp_path / "lib"), now),
            )
            sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])

            def add_actress(name, named):
                return int(conn.execute(
                    "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (name, named, now, now),
                ).lastrowid)

            def add_v(name, aid, emb):
                path = tmp_path / "lib" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fake")
                vid = int(conn.execute(
                    """
                    INSERT INTO videos(source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                        duration, probe_status, is_missing, res_bucket, primary_actress_id, face_scanned_sig, added_at, updated_at)
                    VALUES (?, ?, ?, ?, 'mp4', 4, 1, 'q', 180, 'ok', 0, '720p', ?, 'sig', ?, ?)
                    """,
                    (sid, str(path), name, name, aid, now, now),
                ).lastrowid)
                conn.execute(
                    """
                    INSERT INTO face_observations(video_id, actress_id, source_kind, source_ref, crop_asset_rel, embedding,
                        det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at)
                    VALUES (?, ?, 'frame', '12', ?, ?, 0.95, 40, 0.05, 0.02, 1, ?)
                    """,
                    (vid, aid, f"crops/{name}.jpg", _emb_to_bytes(emb), now),
                )

            named = add_actress("Target", 1)
            add_v("t1.mp4", named, base)
            add_v("t2.mp4", named, base)
            twin_id = add_actress(None, 0)
            close_id = add_actress(None, 0)
            add_v("close.mp4", close_id, near)
            add_v("twin.mp4", twin_id, twin)

        rt.config_store.config.ai.enable_incremental_grouping = True
        summary = incremental_group_saved_faces(db=db, config_store=rt.config_store, profile="default", save_index=False)
        assert summary["grouping_mode"] == "incremental"
        with db.read() as conn:
            owners = {r["filename"]: r["primary_actress_id"] for r in conn.execute("SELECT filename, primary_actress_id FROM videos")}
            rows = list_borderline_suggestions(conn)
        assert owners["close.mp4"] == owners["twin.mp4"]
        assert owners["close.mp4"] != named
        assert any({row["actress_a"], row["actress_b"]} == {named, owners["close.mp4"]} for row in rows)
    finally:
        rt.shutdown()
