"""Failure recovery and identity isolation across scan and grouping modes."""
from types import SimpleNamespace

import numpy as np
import pytest

from framekeep import grouping
from framekeep.config import ConfigStore
from framekeep.db import ProfileDatabase
from framekeep.graph_cluster import cluster_groups_global_graph
from framekeep.incremental_grouping import incremental_group_saved_faces
from test_v0301_grouping_audit_fixes import (
    _seed_actress, _seed_obs, _seed_source, _seed_video, _unit, _with_cos,
)


@pytest.fixture
def catalogue(tmp_path):
    db = ProfileDatabase("default", tmp_path / "catalogue.db", encrypted=False)
    cfg = ConfigStore(tmp_path / "cfg")
    cfg.update_ai(enable_incremental_grouping=True, use_vision_for_faces=False)
    try:
        with db.tx() as conn:
            sid = _seed_source(conn, str(tmp_path))
        yield db, cfg, sid
    finally:
        db.close()


def _video(conn, root, sid, name, vector, kind="frame"):
    path = root / name
    path.touch()
    vid = _seed_video(conn, sid, str(path), name)
    aid = _seed_actress(conn)
    _seed_obs(conn, vid, aid, vector, source_kind=kind)
    conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (aid, vid))
    return aid


@pytest.mark.parametrize("failure", ["decode", "embedding", "sheet", "partial_sheet", "no_faces"])
def test_failed_sources_keep_saved_faces_but_valid_empty_scan_replaces_them(
    catalogue, tmp_path, monkeypatch, failure,
):
    db, cfg, sid = catalogue
    sheet = "sheet" in failure
    with db.tx() as conn:
        owner = _video(conn, tmp_path, sid, "test.mp4", _unit(2, 128), "sheet_tile" if sheet else "frame")
        video = dict(conn.execute("SELECT * FROM videos").fetchone())
    frame = np.random.default_rng(7).integers(0, 255, (160, 160, 3), dtype=np.uint8)
    decoded = None if failure == "decode" else frame
    cap = SimpleNamespace(isOpened=lambda: False, release=lambda: None)
    monkeypatch.setattr(grouping.cv2, "VideoCapture", lambda *_: cap)
    monkeypatch.setattr(grouping, "extract_frame_hwaccel", lambda *_: (decoded, "none"))
    monkeypatch.setattr(grouping, "_extract_frame_ffmpeg", lambda *_: decoded)
    monkeypatch.setattr(grouping, "refresh_thumbnails_from_face_scan", lambda **_: None)
    face = SimpleNamespace(x=20, y=20, w=70, h=80, score=.95, sharpness=60., yaw_est=0., pitch_est=0.)
    engine = SimpleNamespace(detect_faces=lambda *a, **kw: [face] if failure == "embedding" else [])
    if sheet:
        path = tmp_path / "sheet.jpg"
        path.write_bytes(b"corrupt")
        video["sheet_path"] = str(path)
        if failure == "partial_sheet":
            grouping.cv2.imwrite(str(path), frame)
            tile = frame.copy()

            def broken_tiles(*args):
                yield "tile_1", tile
                raise OSError("tile read failed")

            monkeypatch.setattr(grouping, "iter_sheet_fullres_tiles", broken_tiles)
            engine.detect_faces = lambda image, **kw: [face] if image is tile else []
            engine.align_and_embed = lambda *_: (tile, _unit(3, 128))
    kwargs = dict(db=db, config_store=cfg, face_engine=engine, profile="default",
                  preview_key=None, video_row=video, force=True)
    if failure in ("decode", "embedding"):
        with pytest.raises((OSError, RuntimeError), match="Saved faces were retained"):
            grouping.scan_video_faces(**kwargs)
    else:
        result = grouping.scan_video_faces(**kwargs)
        assert bool(result["sheet_error"]) == sheet
    with db.read() as conn:
        owners = [r[0] for r in conn.execute("SELECT actress_id FROM face_observations")]
        assert owners == ([] if failure == "no_faces" else [owner])
        if sheet:
            assert conn.execute("SELECT status FROM sheet_scan_cache").fetchone()[0] == "unreadable"
        if failure in ("decode", "embedding"):
            assert conn.execute("SELECT face_scanned_sig FROM videos").fetchone()[0] == video["face_scanned_sig"]


@pytest.mark.parametrize("reason", ["role", "vision"])
def test_graph_rejected_pair_cannot_reconnect_through_third_face(reason):
    base = _unit(11, 128)
    other = _with_cos(base, .65, 12)
    groups = [
        grouping.GroupProfile(i, vector[None], np.ones(1), female_prob=role if reason == "role" else None)
        for i, vector, role in [(1, base, .9), (2, other, .1), (3, other, None)]
    ]

    def review(a, b, score):
        return {"verdict": "no_match" if {a.group_id, b.group_id} == {1, 2} else "match", "confidence": .95}

    result = cluster_groups_global_graph(groups, vision_pair_reviewer=review if reason == "vision" else None)
    assert sorted(result["final_clusters"].values()) == [[1], [2, 3]]
    assert len(result["vision_vetoes"]) == int(reason == "vision")


def test_incremental_uses_new_observations_after_index_warmup(catalogue, tmp_path):
    db, cfg, sid = catalogue
    with db.tx() as conn:
        _video(conn, tmp_path, sid, "old.mp4", _unit(1, 128))
    args = dict(db=db, config_store=cfg, profile="default")
    assert incremental_group_saved_faces(**args)["groups_merged"] == 0
    with db.tx() as conn:
        for name in ("second.mp4", "third.mp4"):
            _video(conn, tmp_path, sid, name, _unit(22, 128))
    assert incremental_group_saved_faces(**args)["groups_merged"] == 1
    assert incremental_group_saved_faces(**args)["groups_merged"] == 0


def test_incremental_finds_reference_without_primary_video(catalogue, tmp_path):
    db, cfg, sid = catalogue
    with db.tx() as conn:
        vec = _unit(42, 128)
        _video(conn, tmp_path, sid, "first.mp4", vec)
        ref = _seed_actress(conn, name="Reference", is_named=True)
        conn.execute("UPDATE actresses SET reference_embedding = ? WHERE id = ?", (vec.tobytes(), ref))
    result = incremental_group_saved_faces(db=db, config_store=cfg, profile="default")
    assert result["groups_merged"] == result["videos_reassigned"] == 1
    with db.read() as conn:
        assert conn.execute("SELECT primary_actress_id FROM videos").fetchone()[0] == ref


def test_incremental_preserves_shared_frame_even_if_exclusion_row_missing(catalogue, tmp_path):
    db, cfg, sid = catalogue
    with db.tx() as conn:
        vec = _unit(8, 128)
        first = _video(conn, tmp_path, sid, "one.mp4", vec)
        second = _video(conn, tmp_path, sid, "two.mp4", vec)
        vid, frame = conn.execute(
            "SELECT video_id, frame_key FROM face_observations WHERE actress_id = ?", (first,)
        ).fetchone()
        _seed_obs(conn, vid, second, vec, frame_key=frame)
    result = incremental_group_saved_faces(db=db, config_store=cfg, profile="default")
    assert result["groups_merged"] == 0
    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM actresses").fetchone()[0] == 2


def test_incremental_cancellation_does_not_report_success(catalogue, tmp_path):
    db, cfg, sid = catalogue
    with db.tx() as conn:
        for name in ("one.mp4", "two.mp4"):
            _video(conn, tmp_path, sid, name, _unit(10, 128))
    progress = []
    result = incremental_group_saved_faces(
        db=db, config_store=cfg, profile="default", cancel_check=lambda: True,
        progress_cb=lambda stage, fraction, data: progress.append(fraction),
    )
    assert result["cancelled"] and result["groups_merged"] == 0
    assert 1.0 not in progress


def test_graph_excluded_neighbors_do_not_hide_next_valid_match():
    base = _unit(34, 128)
    groups = [grouping.GroupProfile(i, base[None], np.ones(1)) for i in range(1, 15)]
    groups.append(grouping.GroupProfile(15, _with_cos(base, .8, 35)[None], np.ones(1)))
    exclusions = {(1, i) for i in range(2, 15)} | {(i, 15) for i in range(2, 15)}
    result = cluster_groups_global_graph(groups, exclusions=exclusions)
    assert result["final_clusters"][1] == [1, 15]


@pytest.mark.parametrize("width", [2, 3, 7])
def test_graph_padded_tile_matches_individual_comparisons(width):
    from framekeep.graph_cluster import _tile_proto_sims
    from framekeep.prototypes import consensus_prototype_similarity

    # Two slots per identity. Vary the number of identities independently,
    # including the silent broadcasting case where width equals slot count.
    def batch(counts, sign):
        mat = np.zeros((len(counts), 2, 4), dtype=np.float32)
        mat[:, 0, 0] = sign
        mat[counts == 2, 1, :2] = [0.8 * sign, 0.6]
        centers = mat.sum(axis=1)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        return mat, centers

    lc = np.array([2, 1, 2])
    rc = 1 + np.arange(width) % 2
    left, la = batch(lc, 1)
    right, ra = batch(rc, -1)
    result = _tile_proto_sims(left, right, lc, rc, la, ra)
    expected = [[consensus_prototype_similarity(a[:n], b[:m]) for b, m in zip(right, rc)]
                for a, n in zip(left, lc)]
    np.testing.assert_allclose(result, expected, atol=1e-6)
