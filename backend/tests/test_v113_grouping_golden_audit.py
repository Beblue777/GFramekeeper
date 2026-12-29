"""Golden Auto Grouping audit: no false merges, recall floor, schema upgrades."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from framekeep import SCHEMA_VERSION
from framekeep.config import ConfigStore
from framekeep.db import ProfileDatabase
from framekeep.grouping import _emb_to_bytes, auto_group_saved_faces
from framekeep.grouping_adapter import collect_training_pairs, train_adapter
from framekeep.incremental_grouping import incremental_group_saved_faces
from framekeep.vector_index import VectorIndex, rebuild_index_from_db

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path("/tmp/gfk-audit-out/olivetti_emb.npz")


def _unit(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def _with_cos(base: np.ndarray, target: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ortho = rng.normal(size=base.shape[0]).astype(np.float32)
    ortho = ortho - float(np.dot(ortho, base)) * base
    n = float(np.linalg.norm(ortho))
    ortho = ortho / n if n > 1e-8 else ortho
    out = target * base + float(np.sqrt(max(0.0, 1.0 - target * target))) * ortho
    return (out / float(np.linalg.norm(out))).astype(np.float32)


def _seed_video(conn, sid, path, filename, aid, now):
    return conn.execute(
        """
        INSERT INTO videos (source_id, path, filename, ext, title, size_bytes, mtime_ns, quick_hash,
            duration, probe_status, is_missing, added_at, updated_at, primary_actress_id)
        VALUES (?, ?, ?, '.mp4', ?, 10, 1, 'q', 180, 'ok', 0, ?, ?, ?)
        """,
        (sid, path, filename, filename, now, now, aid),
    ).lastrowid


def _seed_obs(conn, vid, aid, sface, w600k=None, kind="frame", eligible=1, now=None):
    now = now or time.time()
    conn.execute(
        """
        INSERT INTO face_observations (
            video_id, actress_id, source_kind, source_ref, frame_key, crop_asset_rel, bbox_json,
            det_score, sharpness, pose_yaw, pose_pitch, embedding, emb_w600k, detector_kind,
            occlusion_score, eligible_cross_video, created_at
        ) VALUES (?, ?, ?, '1.0s', ?, ?, '[0,0,80,80]', 0.92, 40, 0.05, 0.04, ?, ?, 'scrfd', 0.9, ?, ?)
        """,
        (
            vid, aid, kind, f"v{vid}:{kind}", f"c{vid}.jpg",
            _emb_to_bytes(sface),
            _emb_to_bytes(w600k) if w600k is not None else None,
            eligible, now,
        ),
    )


def _assignments(db: ProfileDatabase) -> dict[str, int | None]:
    with db.read() as conn:
        return {
            str(r["filename"]): (int(r["primary_actress_id"]) if r["primary_actress_id"] is not None else None)
            for r in conn.execute("SELECT filename, primary_actress_id FROM videos")
        }


def _pair_counts(assign: dict[str, int | None], labels: dict[str, str]) -> tuple[int, int, int]:
    by = defaultdict(list)
    for fn, lab in labels.items():
        by[lab].append(fn)
    tp = fp = fn = 0
    names = list(labels)
    for a, b in combinations(names, 2):
        same_pred = assign.get(a) is not None and assign.get(a) == assign.get(b)
        same_true = labels[a] == labels[b]
        if same_true and same_pred:
            tp += 1
        elif (not same_true) and same_pred:
            fp += 1
        elif same_true and not same_pred:
            fn += 1
    return tp, fp, fn


def _build_hard_db(tmp_path: Path, *, sface_only: bool, sheet_only: bool) -> tuple[ProfileDatabase, dict[str, str]]:
    db = ProfileDatabase("default", tmp_path / "hard.db", encrypted=False)
    labels: dict[str, str] = {}
    now = time.time()
    people = {
        "ann": _unit(1, 128),
        "bea": _unit(2, 128),
        "cal": _unit(3, 128),
    }
    look_a = people["ann"]
    look_b = _with_cos(look_a, 0.58, 9)
    with db.tx() as conn:
        sid = conn.execute(
            "INSERT INTO sources (path, name, status, created_at) VALUES ('/lib', 'lib', 'online', ?)",
            (now,),
        ).lastrowid
        shots = []
        for name, base in people.items():
            for j in range(3):
                shots.append((name, _with_cos(base, 0.90, 20 + j + 10 * ord(name[0])), f"/lib/studio_mixed/{name}_{j}.mp4", f"{name}_{j}.mp4"))
        shots.append(("ann", look_a, "/lib/studio_mixed/look_a.mp4", "look_a.mp4"))
        shots.append(("bea_look", look_b, "/lib/studio_mixed/look_b.mp4", "look_b.mp4"))
        for name, sface, path, filename in shots:
            aid = conn.execute(
                "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL, 0, 0, 'scan', ?, ?)",
                (now, now),
            ).lastrowid
            vid = _seed_video(conn, sid, path, filename, aid, now)
            w = None if sface_only else _with_cos(_unit(100 + ord(name[0]), 512), 0.92, 50 + ord(filename[0]))
            # Keep 512-D identity aligned with the person label.
            if not sface_only:
                base512 = _unit(200 + (0 if name.startswith("ann") else 1 if name.startswith("bea") else 2), 512)
                w = _with_cos(base512, 0.88, 70 + ord(filename[-5]))
            _seed_obs(conn, vid, aid, sface, w, kind="sheet_tile" if sheet_only else "frame", now=now)
            labels[filename] = "bea" if name == "bea_look" else ("ann" if name.startswith("ann") else name)
        # Co-star video: ann + cal share a frame.
        aid_a = conn.execute(
            "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL, 0, 0, 'scan', ?, ?)",
            (now, now),
        ).lastrowid
        aid_c = conn.execute(
            "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL, 0, 0, 'scan', ?, ?)",
            (now, now),
        ).lastrowid
        vid = _seed_video(conn, sid, "/lib/studio_mixed/costar.mp4", "costar.mp4", aid_a, now)
        _seed_obs(conn, vid, aid_a, people["ann"], None if sface_only else _unit(200, 512), now=now)
        _seed_obs(conn, vid, aid_c, people["cal"], None if sface_only else _unit(202, 512), eligible=0, now=now)
        pa, pb = (aid_a, aid_c) if aid_a < aid_c else (aid_c, aid_a)
        conn.execute(
            "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'same_frame', ?, ?)",
            (pa, pb, vid, now),
        )
        labels["costar.mp4"] = "ann"
        # Mixed dims: one actress missing 512-D.
        if not sface_only:
            aid = conn.execute(
                "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL, 0, 0, 'scan', ?, ?)",
                (now, now),
            ).lastrowid
            vid = _seed_video(conn, sid, "/lib/studio_mixed/ann_sface_only.mp4", "ann_sface_only.mp4", aid, now)
            _seed_obs(conn, vid, aid, _with_cos(people["ann"], 0.91, 77), None, now=now)
            labels["ann_sface_only.mp4"] = "ann"
    return db, labels


def _run_mode(db: ProfileDatabase, cfg: ConfigStore, mode: str) -> None:
    if mode == "incremental":
        cfg.update_ai(enable_incremental_grouping=True, clustering_mode="legacy_pairwise")
        incremental_group_saved_faces(db=db, config_store=cfg, profile="default", full_regroup=False)
    elif mode == "graph":
        cfg.update_ai(enable_incremental_grouping=False, clustering_mode="global_graph")
        auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
    else:
        cfg.update_ai(enable_incremental_grouping=False, clustering_mode="legacy_pairwise")
        auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)


@pytest.mark.parametrize("mode", ["legacy", "graph", "incremental"])
@pytest.mark.parametrize("sface_only", [True, False])
@pytest.mark.parametrize("adapter_on", [False, True])
@pytest.mark.parametrize("sheet_only", [False, True])
def test_golden_hard_cases_no_false_merges(tmp_path: Path, mode: str, sface_only: bool, adapter_on: bool, sheet_only: bool) -> None:
    db, labels = _build_hard_db(tmp_path, sface_only=sface_only, sheet_only=sheet_only)
    cfg = ConfigStore(tmp_path / "cfg")
    cfg.update_ai(
        use_vision_for_faces=False,
        enable_folder_assisted_grouping=False,
        enable_grouping_adapter=adapter_on,
        prefer_512d_backbone=not sface_only,
    )
    try:
        _run_mode(db, cfg, mode)
        tp, fp, fn = _pair_counts(_assignments(db), labels)
        assert fp == 0, f"{mode} sface_only={sface_only} adapter={adapter_on} sheet={sheet_only} false merges={fp}"
        recall = tp / float(tp + fn) if (tp + fn) else 1.0
        # Incremental mixed-dim / sheet cases may miss more; still require a floor.
        floor = 0.35 if mode == "incremental" else 0.45
        assert recall >= floor, f"recall {recall:.3f} < {floor} tp={tp} fn={fn}"
    finally:
        db.close()


def test_adapter_mixed_dims_do_not_crash() -> None:
    pairs = []
    a128 = _unit(3, 128)
    a512 = _unit(4, 512)
    for i in range(6):
        pairs.append({"a": a128, "b": _with_cos(a128, 0.9, 10 + i), "same": True})
        pairs.append({"a": a512, "b": _unit(40 + i, 512), "same": False})
    trained = train_adapter(pairs)
    assert "error" not in trained["status"]
    assert trained["status"]["same_labels"] >= 6


def test_calibration_labels_held_out_of_adapter_training(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "cal.db", encrypted=False)
    try:
        with db.tx() as conn:
            conn.execute(
                "INSERT INTO grouping_calibration_labels (video_a, video_b, label, created_at) VALUES (1, 2, 'same', ?)",
                (time.time(),),
            )
            pairs = collect_training_pairs(conn)
        assert all(p.get("source") != "calibration" for p in pairs)
    finally:
        db.close()


def test_index_search_survives_mixed_dims(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "idx.db", encrypted=False)
    now = time.time()
    try:
        with db.tx() as conn:
            sid = conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES ('/i','i','online',?)", (now,)).lastrowid
            for i, (sface, w) in enumerate(((_unit(1), _unit(11, 512)), (_unit(2), None))):
                aid = conn.execute(
                    "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL,0,0,'scan',?,?)",
                    (now, now),
                ).lastrowid
                vid = _seed_video(conn, sid, f"/i/{i}.mp4", f"{i}.mp4", aid, now)
                _seed_obs(conn, vid, aid, sface, w, now=now)
            index = rebuild_index_from_db(conn, tmp_path / "idx.npz")
        hits_512 = index.search(_unit(11, 512), k=2)
        hits_128 = index.search(_unit(2), k=2)
        assert hits_512
        assert hits_128
    finally:
        db.close()


def test_schema_upgrades_from_13_15_16(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 17
    for start, drops in (
        (13, ["grouping_merge_events", "grouping_calibration_labels", "actress_prototypes", "grouping_adapter", "face_scan_queue"]),
        (15, ["actress_prototypes", "grouping_adapter", "face_scan_queue"]),
        (16, []),
    ):
        db_path = tmp_path / f"from{start}.db"
        db = ProfileDatabase("default", db_path, encrypted=False)
        db.close()
        raw = __import__("sqlite3").connect(str(db_path))
        for table in drops:
            raw.execute(f"DROP TABLE IF EXISTS {table}")
        raw.execute("DELETE FROM schema_migrations WHERE version > ?", (start,))
        raw.commit()
        raw.close()
        migrated = ProfileDatabase("default", db_path, encrypted=False)
        try:
            assert migrated.schema_version == 17
            with migrated.read() as conn:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(grouping_adapter)")}
            assert "dim" in cols
        finally:
            migrated.close()


@pytest.mark.skipif(not CACHE.is_file(), reason="Olivetti embedding cache from the audit VM is optional")
def test_olivetti_cached_512d_legacy_no_false_merges(tmp_path: Path) -> None:
    packed = np.load(CACHE, allow_pickle=True)
    rows = [r for r in list(packed["rows"]) if r.get("sface") is not None][:80]
    db = ProfileDatabase("default", tmp_path / "oli.db", encrypted=False)
    labels = {}
    now = time.time()
    try:
        with db.tx() as conn:
            sid = conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES ('/o','o','online',?)", (now,)).lastrowid
            by = defaultdict(list)
            for r in rows:
                by[int(r["person"])].append(r)
            for person, shots in by.items():
                for j, shot in enumerate(shots[:2]):
                    aid = conn.execute(
                        "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL,0,0,'scan',?,?)",
                        (now, now),
                    ).lastrowid
                    filename = f"p{person}_{j}.mp4"
                    vid = _seed_video(conn, sid, f"/o/{filename}", filename, aid, now)
                    conn.execute(
                        """
                        INSERT INTO face_observations (
                            video_id, actress_id, source_kind, source_ref, frame_key, crop_asset_rel, bbox_json,
                            det_score, sharpness, pose_yaw, pose_pitch, embedding, emb_w600k, emb_adaface,
                            detector_kind, occlusion_score, eligible_cross_video, created_at
                        ) VALUES (?, ?, 'frame', '1.0s', ?, ?, ?, 0.92, 40, 0, 0, ?, ?, ?, 'scrfd', 0.9, 1, ?)
                        """,
                        (
                            vid, aid, f"v{vid}:f1", f"c{vid}.jpg", json.dumps(shot["bbox"]),
                            _emb_to_bytes(shot["sface"]),
                            _emb_to_bytes(shot["w600k"]) if shot.get("w600k") is not None else None,
                            _emb_to_bytes(shot["adaface"]) if shot.get("adaface") is not None else None,
                            now,
                        ),
                    )
                    labels[filename] = f"p{person}"
        cfg = ConfigStore(tmp_path / "cfg")
        cfg.update_ai(use_vision_for_faces=False, enable_folder_assisted_grouping=False)
        auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
        _tp, fp, _fn = _pair_counts(_assignments(db), labels)
        assert fp == 0
    finally:
        db.close()
