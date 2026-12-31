"""Regression coverage for review identity, learning data and concurrent training."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vhotpot import grouping_adapter as adapter
from vhotpot.api import VHotpotRuntime
from vhotpot.grouping import (
    _pins_before_rescan, _restore_rescanned_pins,
    count_borderline_suggestions, list_borderline_suggestions,
    merge_actress_records, persist_borderline_suggestions, pin_anchor_face,
    resolve_borderline_suggestion, unpin_anchor_face,
)
from vhotpot.grouping_calibration import save_calibration_label
from test_v120_actress_batch_remove_and_review import _seed_library


@pytest.fixture
def library(tmp_path):
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        yield rt.db_for("default"), _seed_library(rt, tmp_path)
    finally:
        rt.shutdown()


def test_strongest_candidate_keeps_its_crops_and_stale_decisions_are_refused(library):
    db, ids = library
    a, b = ids["u1"], ids["u2"]
    with db.tx() as conn:
        assert persist_borderline_suggestions(conn, [
            dict(actress_a=a, actress_b=b, score=0.4),
            dict(actress_a=b, actress_b=a, score=0.6, crop_a="b.jpg", crop_b="a.jpg"),
        ]) == 1
        pair, = list_borderline_suggestions(conn)
        assert (pair["score"], pair["crop_a"], pair["crop_b"]) == (0.6, "a.jpg", "b.jpg")
        with pytest.raises(ValueError, match="changed"):
            resolve_borderline_suggestion(conn, pair["id"], "different", expected_pair=(ids["alice"], b))
        conn.execute("INSERT INTO actress_exclusions VALUES (?, ?, 'manual_separation', 0, ?)", (a, b, time.time()))
        assert count_borderline_suggestions(conn) == 0
        with pytest.raises(ValueError, match="no longer"):
            resolve_borderline_suggestion(conn, pair["id"], "same_person")
        assert conn.execute("SELECT COUNT(*) FROM actresses WHERE id IN (?, ?)", (a, b)).fetchone()[0] == 2


def test_no_costar_fallback_or_corrupt_embeddings(library):
    db, ids = library
    with db.tx() as conn:
        conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (ids["bella"], ids["v1"]))
        assert not adapter._video_embs_by_space(conn, ids["v1"])
        conn.execute("UPDATE face_observations SET embedding = ? WHERE video_id = ?", (b"bad", ids["v2"]))
        assert not adapter._video_embs_by_space(conn, ids["v2"])
        conn.execute("UPDATE face_observations SET embedding = ? WHERE video_id = ?",
                     (np.full(128, np.nan, dtype=np.float32).tobytes(), ids["v3"]))
        assert not adapter._video_embs_by_space(conn, ids["v3"])


def test_machine_veto_and_calibration_videos_do_not_train(library):
    db, ids = library
    with db.tx() as conn:
        conn.execute("INSERT INTO actress_exclusions VALUES (?, ?, 'vision_veto', 0, ?)",
                     (ids["alice"], ids["bella"], time.time()))
        assert not adapter.collect_training_pairs(conn)
        persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.56)])
        pair, = list_borderline_suggestions(conn)
        resolve_borderline_suggestion(conn, pair["id"], "different")
        assert len(adapter.collect_training_pairs(conn)) == 1
        save_calibration_label(conn, video_a=ids["vu1"], video_b=ids["vu2"], label="different")
        assert not adapter.collect_training_pairs(conn)


def test_reset_during_training_wins(library, monkeypatch):
    db, ids = library
    with db.tx() as conn:
        conn.execute("INSERT INTO actress_exclusions VALUES (?, ?, 'manual_separation', 0, ?)",
                     (ids["u1"], ids["u2"], time.time()))
    train = adapter.train_adapter

    def concurrent_reset(pairs):
        with db.tx() as conn:
            adapter.reset_adapter(conn)
        return train(pairs)

    monkeypatch.setattr(adapter, "train_adapter", concurrent_reset)
    assert adapter.retrain_adapter(db)["reason"] == "feedback_changed"
    with db.read() as conn:
        assert adapter.load_adapter(conn)["status"]["reset"]
    assert adapter.retrain_adapter(db)["reason"] == "up_to_date"


def test_validation_never_reuses_training_groups():
    pairs = [dict(a=np.eye(3)[0], b=np.eye(3)[1], same=same, entity_key=str(same))
             for same in (True, False) for _ in range(8)]
    status = adapter.train_adapter(pairs)["status"]
    assert not status["active"]
    assert "independent" in status["reason"]


def test_unpinning_older_feedback_invalidates_training_once(library):
    db, ids = library
    with db.tx() as conn:
        pins = []
        for video in (ids["v1"], ids["v2"]):
            obs = conn.execute("SELECT id FROM face_observations WHERE video_id = ?", (video,)).fetchone()
            pins.append(pin_anchor_face(conn, ids["alice"], observation_id=obs[0])["id"])
    assert adapter.retrain_adapter(db)["status"]["same_labels"] == 1
    with db.tx() as conn:
        unpin_anchor_face(conn, ids["alice"], pins[0])
    assert adapter.retrain_adapter(db)["status"]["same_labels"] == 0
    assert adapter.retrain_adapter(db)["reason"] == "up_to_date"


def test_review_queue_count_is_not_limited_to_visible_page(library):
    db, ids = library
    with db.tx() as conn:
        for index in range(85):
            other = conn.execute(
                "INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (?, 1, 1, 1)",
                (f"Named {index}",),
            ).lastrowid
            conn.execute(
                "INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, created_at)"
                " VALUES (?, ?, 0.5, 'near', 1)", (ids["alice"], other),
            )
        assert count_borderline_suggestions(conn) == 85
        assert len(list_borderline_suggestions(conn)) == 80
        first = list_borderline_suggestions(conn)
        second = list_borderline_suggestions(conn, page=2)
        assert len(second) == 5
        assert {p["id"] for p in first}.isdisjoint(p["id"] for p in second)


def test_skip_restore_and_revisit_require_correct_queue(tmp_path):
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        ids = _seed_library(rt, tmp_path)
        a, b = ids["u1"], ids["u2"]
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=a, actress_b=b, score=0.59)])
        client = TestClient(rt.app)
        path = "/api/actresses/suggested-merges"
        counts = client.get(path, params={"counts_only": True}).json()
        assert counts["pending_total"] == 1 and counts["items"] == []
        pair, = client.get(path).json()["items"]
        resolve = f"{path}/{pair['id']}/resolve"
        payload = {"expected_pair": [a, b], "from_skipped": True}
        assert client.post(resolve, json={"action": "skip"}).is_success
        skipped = client.get(path, params={"skipped": True, "page": 2}).json()
        assert skipped["pending_total"] == 0 and skipped["skipped_total"] == 1
        assert skipped["page"] == 1 and skipped["items"][0]["id"] == pair["id"]
        assert client.post(resolve, json={"action": "different"}).status_code == 400
        assert client.post(resolve, json={**payload, "action": "restore"}).is_success
        assert client.post(resolve, json={
            "action": "different", "expected_pair": [a, b], "expected_revision": pair["revision"],
        }).status_code == 400
        assert client.post(resolve, json={**payload, "action": "same_person"}).status_code == 400
        assert client.post(resolve, json={"action": "skip"}).is_success
        with db.read() as conn:
            assert not adapter.collect_training_pairs(conn)
        assert client.post(resolve, json={**payload, "action": "different"}).is_success
        assert client.get(path).json()["skipped_total"] == 0
        with db.read() as conn:
            pair, = adapter.collect_training_pairs(conn)
            assert not pair["same"]
    finally:
        rt.shutdown()


def test_manual_merge_supersedes_earlier_negative_and_split_retires_positive(library):
    db, ids = library
    a, b = ids["u1"], ids["u2"]
    with db.tx() as conn:
        persist_borderline_suggestions(conn, [dict(actress_a=a, actress_b=b, score=0.6)])
        pair, = list_borderline_suggestions(conn)
        resolve_borderline_suggestion(conn, pair["id"], "different")
        assert not adapter.collect_training_pairs(conn)[0]["same"]
        merge_actress_records(conn, b, a, is_manual=True)
        label, = adapter.collect_training_pairs(conn)
        assert label["same"] and set(label["video_ids"]) == {ids["vu1"], ids["vu2"]}
        # A correction can change one owner without writing another label for this exact video pair.
        conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (ids["bella"], ids["vu1"]))
        conn.execute("UPDATE face_observations SET actress_id = ? WHERE video_id = ?", (ids["bella"], ids["vu1"]))
        assert not adapter.collect_training_pairs(conn)


def test_reference_video_is_not_reused_across_validation_boundary():
    positives = [{"same": True, "video_ids": (1, n)} for n in range(2, 12)]
    negatives = [{"same": False, "video_ids": (n, n + 1)} for n in range(12, 32, 2)]
    train, hold = adapter._stratified_split(positives, negatives, 0.2)
    assert train and hold
    assert {v for p in train for v in p["video_ids"]}.isdisjoint(v for p in hold for v in p["video_ids"])


def test_calibration_does_not_reactivate_reset_adapter(library):
    db, ids = library
    with db.tx() as conn:
        adapter.reset_adapter(conn)
        save_calibration_label(conn, video_a=ids["vu1"], video_b=ids["vu2"], label="different")
    assert adapter.retrain_adapter(db)["reason"] == "up_to_date"


def test_deferred_pair_survives_merge_without_resurfacing_as_pending(library):
    db, ids = library
    a, b, winner = ids["u1"], ids["u2"], ids["bella"]
    with db.tx() as conn:
        persist_borderline_suggestions(conn, [
            dict(actress_a=a, actress_b=b, score=0.60),
            dict(actress_a=winner, actress_b=b, score=0.55),
        ])
        resolve_borderline_suggestion(conn, list_borderline_suggestions(conn)[0]["id"], "skip")
        merge_actress_records(conn, winner, a, is_manual=True)
        assert not list_borderline_suggestions(conn)
        deferred, = list_borderline_suggestions(conn, skipped=True)
        assert (deferred["actress_a"], deferred["actress_b"]) == (winner, b)


def test_review_tracks_source_clips_and_refuses_changed_evidence(library):
    db, ids = library
    a, b = ids["alice"], ids["bella"]
    with db.tx() as conn:
        for n in range(5):
            conn.execute("""
                INSERT INTO face_observations(video_id, actress_id, source_kind, source_ref,
                    crop_asset_rel, embedding, det_score, eligible_cross_video, created_at)
                SELECT video_id, actress_id, source_kind, ?, ?, embedding, 0.99, 1, created_at
                FROM face_observations WHERE video_id = ? LIMIT 1
            """, (str(n), f"extra{n}.jpg", ids["v1"]))
        persist_borderline_suggestions(conn, [dict(
            actress_a=a, actress_b=b, score=0.56,
            crop_a="crops/wrong_carol.mp4.jpg", crop_b="crops/alice_1.mp4.jpg",
        )])
        pair, = list_borderline_suggestions(conn)
        assert pair["crop_videos_a"][pair["crop_a"]]["id"] == ids["v3"]
        assert pair["video_a"]["id"] == ids["v3"]
        assert {pair["crop_videos_a"][rel]["id"] for rel in pair["crops_a"][:3]} == {
            ids["v1"], ids["v2"], ids["v3"],
        }
        assert pair["crop_b"] == "crops/bella_1.mp4.jpg"
        conn.execute("UPDATE actresses SET name = 'New name' WHERE id = ?", (a,))
        with pytest.raises(ValueError, match="changed"):
            resolve_borderline_suggestion(conn, pair["id"], "different", expected_revision=pair["revision"])
        current, = list_borderline_suggestions(conn)
        with pytest.raises(ValueError, match="Choose"):
            resolve_borderline_suggestion(conn, pair["id"], "same_person", winner_id=ids["u2"])
        result = resolve_borderline_suggestion(
            conn, pair["id"], "same_person", winner_id=b, expected_revision=current["revision"],
        )
        assert result["merge"]["winner_id"] == b
        assert conn.execute("SELECT alias FROM actress_aliases WHERE actress_id = ?", (b,)).fetchone()[0] == "New name"
        assert adapter.collect_training_pairs(conn)[0]["same"]


def test_shared_reference_batch_stays_in_training_when_independent_pairs_exist():
    positives = [dict(same=True, video_ids=(i, i + 1)) for i in range(100, 124, 2)]
    batch = [dict(same=False, video_ids=(1, n)) for n in range(2, 12)]
    other = [dict(same=False, video_ids=(20, 21)), dict(same=False, video_ids=(22, 23))]
    train, hold = adapter._stratified_split(positives, batch + other, 0.2)
    assert all(p in train for p in batch)
    assert all(p in hold for p in other)
    assert len(train) + len(hold) == 24
    assert (train, hold) == adapter._stratified_split(positives, batch + other, 0.2)


def test_correction_to_video_ownership_invalidates_training_without_new_label(library):
    db, ids = library
    with db.tx() as conn:
        merge_actress_records(conn, ids["u1"], ids["u2"], is_manual=True)
    assert adapter.retrain_adapter(db)["status"]["same_labels"] == 1
    with db.tx() as conn:
        conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (ids["bella"], ids["vu1"]))
    assert adapter.retrain_adapter(db)["status"]["same_labels"] == 0
    assert adapter.retrain_adapter(db)["reason"] == "up_to_date"


def test_training_refuses_a_class_depleted_by_shared_videos():
    # Three clusters of two pairs. Choosing any validation pair invalidates
    # another training pair, leaving fewer than the six required negatives.
    x, y = np.eye(2)
    pairs = [dict(same=True, a=x, b=x, video_ids=(n, n + 1)) for n in range(20, 32, 2)]
    pairs += [dict(same=False, a=x, b=y, video_ids=(n // 2 + 1, n + 10)) for n in range(6)]
    status = adapter.train_adapter(pairs)["status"]["spaces"]["dim2"]
    assert status["training_diff"] == 4 and status["validation_diff"] == 1
    assert status["overlapping_pairs_excluded"] == 1
    assert not status["active"] and "independent" in status["reason"]


def test_in_place_feedback_correction_invalidates_cached_adapter(library):
    db, ids = library
    with db.tx() as conn:
        persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.56)])
        pair, = list_borderline_suggestions(conn)
        resolve_borderline_suggestion(conn, pair["id"], "different", expected_revision=pair["revision"])
    assert adapter.retrain_adapter(db)["status"]["diff_labels"] == 1
    with db.tx() as conn:
        conn.execute("UPDATE borderline_suggestions SET status = 'same' WHERE id = ?", (pair["id"],))
    assert adapter.retrain_adapter(db)["retrained"]
    assert adapter.retrain_adapter(db)["reason"] == "up_to_date"


def test_rescan_preserves_only_verified_pin(library):
    db, ids = library
    with db.tx() as conn:
        vid = ids["v1"]
        obs = conn.execute("SELECT id FROM face_observations WHERE video_id = ?", (vid,)).fetchone()[0]
        pin_anchor_face(conn, ids["alice"], observation_id=obs)
        pins = _pins_before_rescan(conn, vid)
        assert len(pins) == 1
        conn.execute("DELETE FROM face_observations WHERE id = ?", (obs,))
        def replace(embedding):
            conn.execute("""
                INSERT INTO face_observations(video_id, actress_id, source_kind, source_ref, embedding,
                                               crop_asset_rel, eligible_cross_video, created_at)
                VALUES (?, ?, 'frame', '12.0s', ?, 'new.jpg', 1, ?)
            """, (vid, ids["alice"], embedding, time.time()))
            _restore_rescanned_pins(conn, vid, pins)
        replace(np.zeros(128, dtype=np.float32).tobytes())
        assert not _pins_before_rescan(conn, vid)
        replace(pins[0]["embedding"])
        pin, = _pins_before_rescan(conn, vid)
        assert pin["id"] == pins[0]["id"]
        assert conn.execute("SELECT crop_asset_rel FROM actress_anchor_faces").fetchone()[0] == "new.jpg"


def test_rescan_same_file_rechecks_review_training(library):
    db, ids = library
    with db.tx() as conn:
        merge_actress_records(conn, ids["u1"], ids["u2"], is_manual=True)
    assert adapter.retrain_adapter(db)["status"]["same_labels"] == 1
    with db.tx() as conn:
        conn.execute("DELETE FROM face_observations WHERE video_id = ?", (ids["vu1"],))
    assert adapter.retrain_adapter(db)["status"]["same_labels"] == 0
    assert adapter.retrain_adapter(db)["reason"] == "up_to_date"


def test_tagging_rejects_unknown_scope_and_cancelled_job_stays_cancelled(tmp_path):
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        client = TestClient(rt.app)
        for action in ("preview", "run"):
            response = client.post("/api/ai/analysis/" + action, json={"scope": "typo"})
            assert response.status_code == 400
        result = rt.jobs.submit(profile="default", db=rt.db_for("default"), job_type="face_scan_new",
                                fn=lambda cb, cancel: {"cancelled": True}, blocking=True)
        assert result["status"] == "cancelled"
    finally:
        rt.shutdown()


def test_face_job_carries_review_into_full_grouping_and_reports_learning(tmp_path, monkeypatch):
    from vhotpot import grouping

    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        ids = _seed_library(rt, tmp_path)
        with db.tx() as conn:
            persist_borderline_suggestions(conn, [dict(actress_a=ids["u1"], actress_b=ids["u2"], score=0.56)])
            pair, = list_borderline_suggestions(conn)
            resolve_borderline_suggestion(conn, pair["id"], "different", expected_revision=pair["revision"])
        # Existing synthetic observations stand in for the decoder and detector.
        monkeypatch.setattr(grouping, "scan_video_faces", lambda **kwargs: {"face_detections": 1})
        summary = grouping.run_face_scan_job(
            db=db, config_store=rt.config_store, face_engine=None, profile="default", preview_key=None,
        )
        assert summary["grouping_mode"] == "full" and summary["videos_scanned"] == 7
        assert summary["adapter_retrained"] and not summary["adapter_active"]
        with db.read() as conn:
            assert summary["pending_reviews"] == count_borderline_suggestions(conn)
            assert adapter.load_adapter(conn)["status"]["diff_labels"] >= 1
            owners = conn.execute("SELECT primary_actress_id FROM videos WHERE id IN (?, ?)",
                                  (ids["vu1"], ids["vu2"])).fetchall()
            assert owners[0][0] and owners[1][0] and owners[0][0] != owners[1][0]
    finally:
        rt.shutdown()


def test_full_scan_and_catalogue_tagging_cannot_overlap(tmp_path):
    rt = VHotpotRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        def during_full_scan(progress, cancel):
            with pytest.raises(RuntimeError, match="already running"):
                rt.jobs.submit(profile="default", db=db, job_type="catalogue_analysis",
                               exclusive_group="catalogue_analysis", fn=lambda *_: {}, blocking=True)
            return {"verified": True}
        job = rt.jobs.submit(profile="default", db=db, job_type="scan_full", exclusive_group="folder_scan",
                             fn=during_full_scan, blocking=True)
        assert job["summary"]["verified"]
    finally:
        rt.shutdown()
