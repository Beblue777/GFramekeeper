"""Regression tests for saved-face grouping, rescans and manual identity corrections."""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime, create_fastapi_app
from framekeep.config import ConfigStore
from framekeep.db import ProfileDatabase
from framekeep.grouping import (
    GroupProfile,
    _assign_within_video_groups,
    _backfill_ensemble_embeddings,
    _is_clean_saved_obs,
    _recompute_primary_actresses,
    _retrieve_candidates_0153,
    auto_group_saved_faces,
    cluster_face_groups_0153,
    scan_video_faces,
)
from framekeep.thumbnails import DetectedFace, FaceEngine


def _unit(seed: int, dim: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def _with_cos(base: np.ndarray, target_cos: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ortho = rng.normal(size=base.shape[0]).astype(np.float32)
    ortho = ortho - float(np.dot(ortho, base)) * base
    ortho = ortho / float(np.linalg.norm(ortho))
    out = target_cos * base + float(np.sqrt(max(0.0, 1.0 - target_cos * target_cos))) * ortho
    return out / float(np.linalg.norm(out))


def _make_pair_with_cos(base_sf: np.ndarray, sf_cos: float, base_w: np.ndarray, w_cos: float, seed: int):
    return _with_cos(base_sf, sf_cos, seed), _with_cos(base_w, w_cos, seed + 1000)


def _seed_video(conn: Any, source_id: int, path: str, filename: str, *, thumb: str | None = None, sig: str = "100:1:q:det0292") -> int:
    now = time.time()
    cur = conn.execute(
        """
        INSERT INTO videos (
            source_id, path, filename, ext, title, size_bytes, mtime_ns, quick_hash,
            duration, probe_status, is_missing, thumbnail_rel, face_scanned_sig, face_scanned_review_mode,
            added_at, updated_at
        ) VALUES (?, ?, ?, '.mp4', ?, 100, 1, 'q', 300.0, 'ok', 0, ?, ?, 'sface', ?, ?)
        """,
        (source_id, path, filename, Path(filename).stem, thumb, sig, now, now),
    )
    return int(cur.lastrowid)


def _seed_source(conn: Any, root: str) -> int:
    cur = conn.execute(
        "INSERT INTO sources (path, name, status, created_at) VALUES (?, 'src', 'online', ?)",
        (root, time.time()),
    )
    return int(cur.lastrowid)


_OBS_SEQ = 0


def _seed_obs(
    conn: Any,
    video_id: int,
    actress_id: int,
    emb_sf: np.ndarray,
    *,
    emb_w: np.ndarray | None = None,
    emb_ada: np.ndarray | None = None,
    source_kind: str = "frame",
    frame_key: str | None = None,
    det_score: float = 0.85,
    sharpness: float = 40.0,
    occlusion_score: float | None = None,
    fiqa_quality: float | None = None,
    detector_kind: str = "scrfd",
    crop_rel: str | None = None,
) -> int:
    global _OBS_SEQ
    _OBS_SEQ += 1
    fk = frame_key or f"v{video_id}:f{_OBS_SEQ}"
    cur = conn.execute(
        """
        INSERT INTO face_observations (
            video_id, actress_id, source_kind, source_ref, frame_key, crop_asset_rel,
            bbox_json, det_score, sharpness, pose_yaw, pose_pitch,
            embedding, emb_w600k, emb_adaface, occlusion_score, fiqa_quality,
            detector_kind, within_video_margin, eligible_cross_video, created_at
        ) VALUES (?, ?, ?, 'ref', ?, ?, '[0,0,80,80]', ?, ?, 0.0, 0.0, ?, ?, ?, ?, ?, ?, 1.0, 1, ?)
        """,
        (
            video_id,
            actress_id,
            source_kind,
            fk,
            crop_rel,
            det_score,
            sharpness,
            emb_sf.astype(np.float32).tobytes(),
            emb_w.astype(np.float32).tobytes() if emb_w is not None else None,
            emb_ada.astype(np.float32).tobytes() if emb_ada is not None else None,
            occlusion_score,
            fiqa_quality,
            detector_kind,
            time.time(),
        ),
    )
    return int(cur.lastrowid)


def _seed_actress(conn: Any, *, name: str | None = None, is_named: bool = False, cover_rel: str | None = None) -> int:
    now = time.time()
    cur = conn.execute(
        "INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, created_at, updated_at) VALUES (?, ?, 0, ?, 'scan', 0, ?, ?)",
        (name, int(is_named), cover_rel, now, now),
    )
    return int(cur.lastrowid)


def _final_cluster_count(groups: list[GroupProfile], merges: list[tuple[int, int, float]]) -> int:
    parent = {g.group_id: g.group_id for g in groups}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for w, a, _ in merges:
        rw, ra = find(w), find(a)
        if rw != ra:
            parent[ra] = rw
    return len({find(g.group_id) for g in groups})


def test_0301_01_512d_self_rivalry_deadlock_resolved() -> None:
    """5 videos of the same actress with strong W600K (~0.62) and moderate SFace (~0.28..0.35) must merge."""
    base_sf = _unit(1, 128)
    base_w = _unit(2, 512)
    groups = []
    for i in range(5):
        sf = _with_cos(base_sf, 0.54, 10 + i)   # pairwise SFace ~0.29
        w = _with_cos(base_w, 0.78, 100 + i)    # pairwise W600K ~0.61
        groups.append(
            GroupProfile(
                group_id=i + 1,
                embeddings=sf[None, :],
                qualities=np.array([1.0], dtype=np.float32),
                sources=("thumbnail",),
                w600k_embeddings=w[None, :],
            )
        )
    res = cluster_face_groups_0153(groups)
    assert res["groups_merged"] >= 3
    assert _final_cluster_count(groups, res["merges"]) == 1


def test_0301_02_legacy_window_sheet_never_creates_same_frame_exclusions() -> None:
    """Faces inside one unsuffixed legacy_win_* sheet window must cluster without bogus same_frame exclusions."""
    base_sf = _unit(21, 128)
    obs = [
        {
            "source_kind": "sheet_tile",
            "frame_key": "v1:sheet:legacy_win_0_0_0",
            "embedding": _with_cos(base_sf, 0.85, 30 + i),
            "det_score": 0.90,
            "sharpness": 35.0,
        }
        for i in range(4)
    ]
    assigned, same_frame = _assign_within_video_groups(obs)
    assert len({o["local_group"] for o in assigned}) == 1
    assert same_frame == []


def test_0301_03_retrieve_512d_includes_single_view_groups() -> None:
    """A single-view group must be retrieved via its 512-D W600K pose match against a multi-view group."""
    sf_a = _unit(41, 128)
    sf_b = _unit(42, 128)  # orthogonal SFace (<0.10)
    w_pose = _unit(43, 512)
    w_other = _unit(44, 512)
    g_single = GroupProfile(
        group_id=1,
        embeddings=sf_a[None, :],
        qualities=np.array([1.0], dtype=np.float32),
        sources=("thumbnail",),
        w600k_embeddings=w_pose[None, :],
    )
    g_multi = GroupProfile(
        group_id=2,
        embeddings=np.stack([sf_b, _with_cos(sf_b, 0.7, 45)], axis=0),
        qualities=np.array([1.0, 0.9], dtype=np.float32),
        sources=("thumbnail", "frame"),
        w600k_embeddings=np.stack([w_other, _with_cos(w_pose, 0.88, 46)], axis=0),
    )
    # Add two unrelated groups so mb > len(idxs) and mb >= 4
    g3 = GroupProfile(
        group_id=3,
        embeddings=_unit(47, 128)[None, :],
        qualities=np.array([1.0], dtype=np.float32),
        w600k_embeddings=_unit(48, 512)[None, :],
    )
    cands = _retrieve_candidates_0153([g_single, g_multi, g3], cand_floor=0.42)
    assert 1 in cands.get(0, {})
    assert cands[0][1] >= 0.85


def test_0301_04_antichaining_512d_cohesion_merges_across_sface_lighting_shift() -> None:
    """Two lighting clusters of the same actress with strong W600K (~0.62) merge even when cross-domain SFace < 0.28."""
    sf_light1 = _unit(51, 128)
    sf_light2 = _with_cos(sf_light1, 0.20, 52)
    w_base = _unit(53, 512)
    groups = []
    for i in range(6):
        sf_c = sf_light1 if i < 3 else sf_light2
        sf = _with_cos(sf_c, 0.92, 60 + i)
        w = _with_cos(w_base, 0.79, 80 + i)  # cross-cluster W600K ~0.62
        groups.append(
            GroupProfile(
                group_id=i + 1,
                embeddings=sf[None, :],
                qualities=np.array([1.0], dtype=np.float32),
                sources=("thumbnail",),
                w600k_embeddings=w[None, :],
            )
        )
    res = cluster_face_groups_0153(groups)
    assert _final_cluster_count(groups, res["merges"]) == 1


def test_0301_05_offline_rescan_preserves_frame_obs_and_thumb_change_invalidates_sig(tmp_path: Path) -> None:
    """Toggling review mode on an offline video must preserve saved 'frame' observations; thumb change updates video_sig."""
    cfg = ConfigStore(tmp_path / "data")
    db = ProfileDatabase("default", tmp_path / "data" / "default.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path / "offline_drive"))
        vid = _seed_video(conn, sid, str(tmp_path / "offline_drive" / "v1.mp4"), "v1.mp4", thumb="thumbs/t1.jpg")
        aid = _seed_actress(conn)
        for i in range(5):
            _seed_obs(conn, vid, aid, _unit(200 + i, 128), source_kind="frame", frame_key=f"v{vid}:f{i}")
        conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (aid, vid))
        vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())

    class _NoFaceEngine:
        def detect_faces(self, *_a, **_kw):
            return []

    cfg.config.ai.use_vision_for_faces = True
    scan_video_faces(
        db=db, config_store=cfg, face_engine=_NoFaceEngine(),  # type: ignore[arg-type]
        profile="default", preview_key=None, video_row=vrow, force=False,
    )
    with db.read() as conn:
        frame_cnt = int(conn.execute("SELECT COUNT(*) FROM face_observations WHERE video_id = ? AND source_kind = 'frame'", (vid,)).fetchone()[0])
        sig1 = str(conn.execute("SELECT face_scanned_sig FROM videos WHERE id = ?", (vid,)).fetchone()[0])
    with db.tx() as conn:
        conn.execute("UPDATE videos SET thumbnail_rel = 'thumbs/t2.jpg' WHERE id = ?", (vid,))
        vrow2 = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())
    assert frame_cnt == 5
    assert "t=t1.jpg" in sig1

    scan_video_faces(
        db=db, config_store=cfg, face_engine=_NoFaceEngine(),  # type: ignore[arg-type]
        profile="default", preview_key=None, video_row=vrow2, force=False,
    )
    with db.read() as conn:
        sig2 = str(conn.execute("SELECT face_scanned_sig FROM videos WHERE id = ?", (vid,)).fetchone()[0])
    assert sig2 != sig1
    assert "t=t2.jpg" in sig2


def test_0301_06_partial_512d_obs_retained_in_auto_group_and_per_backbone_asnorm(tmp_path: Path) -> None:
    """One observation missing W600K must NOT drop the other valid W600K vectors on that group."""
    cfg = ConfigStore(tmp_path / "data")
    db = ProfileDatabase("default", tmp_path / "data" / "default.db", encrypted=False)
    base_sf = _unit(301, 128)
    base_w = _unit(302, 512)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path / "lib"))
        v1 = _seed_video(conn, sid, str(tmp_path / "lib" / "a.mp4"), "a.mp4")
        v2 = _seed_video(conn, sid, str(tmp_path / "lib" / "b.mp4"), "b.mp4")
        a1 = _seed_actress(conn)
        a2 = _seed_actress(conn)
        # a1 has 3 obs WITH W600K + 1 obs WITHOUT W600K
        for i in range(3):
            _seed_obs(conn, v1, a1, _with_cos(base_sf, 0.56, 310 + i), emb_w=_with_cos(base_w, 0.85, 320 + i))
        _seed_obs(conn, v1, a1, _with_cos(base_sf, 0.55, 319), emb_w=None)
        # a2 has W600K matching a1 strongly (~0.72), weak SFace
        _seed_obs(conn, v2, a2, _with_cos(base_sf, 0.50, 330), emb_w=_with_cos(base_w, 0.85, 331))
        conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (a1, v1))
        conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (a2, v2))

    summary = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
    assert summary["groups_merged"] == 1


def test_0301_07_folder_and_filename_clues_use_512d_backbones() -> None:
    """Weak SFace/W600K folder pairs must stay separate; strong unboosted agreement can still merge."""
    sf_base = _unit(401, 128)
    w_base = _unit(402, 512)
    groups = []
    for i in range(3):
        sf = _with_cos(sf_base, 0.57, 410 + i)  # pairwise ~0.325
        w = _with_cos(w_base, 0.68, 420 + i)    # pairwise ~0.46
        groups.append(
            GroupProfile(
                group_id=i + 1,
                embeddings=sf[None, :],
                qualities=np.array([1.0], dtype=np.float32),
                sources=("thumbnail",),
                w600k_embeddings=w[None, :],
                video_entries=((str(Path("d:/media/Maya Lin")).lower(), f"scene_{i+1}.mp4"),),
            )
        )
    res = cluster_face_groups_0153(groups, source_roots={str(Path("d:/media")).lower()})
    assert _final_cluster_count(groups, res["merges"]) == 3
    assert res["folder_assisted_merges"] == 0


def test_0301_08_step_b_skips_splitting_already_pure_unnamed_group(tmp_path: Path) -> None:
    """Rerunning auto_group_saved_faces on an already-pure 10-video unnamed group must not split or churn changelog."""
    cfg = ConfigStore(tmp_path / "data")
    db = ProfileDatabase("default", tmp_path / "data" / "default.db", encrypted=False)
    base_sf = _unit(501, 128)
    base_w = _unit(502, 512)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path / "lib"))
        aid = _seed_actress(conn)
        for i in range(10):
            vid = _seed_video(conn, sid, str(tmp_path / "lib" / f"p{i}.mp4"), f"p{i}.mp4")
            _seed_obs(conn, vid, aid, _with_cos(base_sf, 0.94, 510 + i), emb_w=_with_cos(base_w, 0.96, 530 + i))
            conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (aid, vid))
        before_cl = int(conn.execute("SELECT COUNT(*) FROM sync_changelog").fetchone()[0])

    summary = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
    with db.read() as conn:
        after_cl = int(conn.execute("SELECT COUNT(*) FROM sync_changelog").fetchone()[0])
    assert summary["groups_split"] == 0
    assert summary["groups_merged"] == 0
    assert after_cl == before_cl


def test_0301_08b_step_b_keeps_folder_corroborated_unnamed_group(tmp_path: Path) -> None:
    """Folder-assisted unnamed merges must survive a second auto-group without split/merge churn."""
    cfg = ConfigStore(tmp_path / "data")
    db = ProfileDatabase("default", tmp_path / "data" / "default.db", encrypted=False)
    sf_base = _unit(401, 128)
    w_base = _unit(402, 512)
    lib = tmp_path / "lib" / "Maya Lin"
    lib.mkdir(parents=True)
    vids: list[int] = []
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path / "lib"))
        for i in range(3):
            aid = _seed_actress(conn)
            fn = f"scene_{i+1}.mp4"
            vid = _seed_video(conn, sid, str(lib / fn), fn)
            _seed_obs(conn, vid, aid, _with_cos(sf_base, 0.88, 410 + i), emb_w=_with_cos(w_base, 0.90, 420 + i))
            conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (aid, vid))
            vids.append(vid)

    s1 = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
    assert s1["groups_merged"] >= 2
    assert s1["folder_assisted_merges"] >= 0
    with db.read() as conn:
        prim1 = {conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v,)).fetchone()[0] for v in vids}
        before_ids = {
            int(r["id"]): r["primary_actress_id"]
            for r in conn.execute("SELECT id, primary_actress_id FROM videos").fetchall()
        }
    assert len(prim1) == 1

    s2 = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
    with db.read() as conn:
        prim2 = {conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v,)).fetchone()[0] for v in vids}
        after_ids = {
            int(r["id"]): r["primary_actress_id"]
            for r in conn.execute("SELECT id, primary_actress_id FROM videos").fetchall()
        }
    actual_changes = sum(1 for vid, aid in before_ids.items() if aid != after_ids.get(vid))
    assert s2["groups_split"] == 0
    assert s2["groups_merged"] == 0
    assert prim2 == prim1
    assert s2["videos_reassigned"] == actual_changes


def test_0301_08c_videos_reassigned_counts_primary_changes_only(tmp_path: Path) -> None:
    """videos_reassigned must count videos whose primary actress changed, not every member of a changed group."""
    cfg = ConfigStore(tmp_path / "data")
    db = ProfileDatabase("default", tmp_path / "data" / "default.db", encrypted=False)
    base = _unit(9, 128)
    vids: list[int] = []
    before: list[int] = []
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path / "lib"))
        for i in range(3):
            aid = _seed_actress(conn)
            fn = f"p{i}.mp4"
            vid = _seed_video(conn, sid, str(tmp_path / "lib" / fn), fn)
            _seed_obs(conn, vid, aid, _with_cos(base, 0.95, 20 + i), source_kind="thumbnail")
            conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (aid, vid))
            vids.append(vid)
            before.append(aid)

    summary = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
    with db.read() as conn:
        after = [conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v,)).fetchone()[0] for v in vids]
    actual_changes = sum(1 for b, a in zip(before, after) if b != a)
    assert summary["groups_merged"] >= 2
    assert actual_changes == 2
    assert summary["videos_reassigned"] == actual_changes


def test_0301_09_gates_occluder_pad_and_locked_uncredited(tmp_path: Path) -> None:
    """Sharpness/SCRFD/occlusion gates reflect calibrated floors; locked-uncredited stays None; occluder pads input."""
    assert _is_clean_saved_obs({"detector_kind": "scrfd", "det_score": 0.58, "sharpness": 7.0, "occlusion_score": 0.28}) is True
    assert _is_clean_saved_obs({"detector_kind": "scrfd", "det_score": 0.58, "sharpness": 5.0, "occlusion_score": 0.28}) is False
    assert _is_clean_saved_obs({"detector_kind": "scrfd", "det_score": 0.58, "sharpness": 12.0, "occlusion_score": 0.20}) is False

    # Locked-uncredited must stay None even with strong observations
    db = ProfileDatabase("default", tmp_path / "data" / "lock.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path / "lib"))
        vid = _seed_video(conn, sid, str(tmp_path / "lib" / "locked.mp4"), "locked.mp4")
        aid = _seed_actress(conn)
        _seed_obs(conn, vid, aid, _unit(601, 128), det_score=0.95)
        conn.execute("UPDATE videos SET primary_actress_id = NULL, primary_actress_locked = 1 WHERE id = ?", (vid,))
        _recompute_primary_actresses(conn)
        row = conn.execute("SELECT primary_actress_id, primary_actress_locked FROM videos WHERE id = ?", (vid,)).fetchone()
    assert row["primary_actress_id"] is None
    assert int(row["primary_actress_locked"]) == 1

    # Verify FaceEngine.estimate_occlusion pads the aligned 112x112 crop and scores center ROI
    captured_inputs: list[np.ndarray] = []

    class _FakeSess:
        def get_inputs(self):
            return [SimpleNamespace(name="in")]

        def run(self, _out, feed):
            arr = feed["in"]
            captured_inputs.append(arr)
            # 1.0 in center ROI, 0.0 on borders -> padded ROI mean must be close to 1.0
            m = np.zeros((1, 256, 256, 1), dtype=np.float32)
            m[0, 62:195, 62:195, 0] = 1.0
            return [m]

    eng = FaceEngine(SimpleNamespace(config_store=SimpleNamespace(config=SimpleNamespace(ai=SimpleNamespace(face_ensemble_enabled=True)))))  # type: ignore[arg-type]
    eng._ensure_occluder = lambda: _FakeSess()  # type: ignore[method-assign]
    crop = np.zeros((112, 112, 3), dtype=np.uint8)
    crop[:, :] = (10, 20, 30)
    score = eng.estimate_occlusion(crop)
    assert score is not None and score > 0.98
    assert captured_inputs and captured_inputs[0].shape == (1, 256, 256, 3)


def test_0301_10_partial_backfill_preserves_occlusion_in_fiqa(tmp_path: Path) -> None:
    """Partial backfill (need_occlusion=False) must pass existing_occlusion into embed_ensemble_from_crop."""
    cfg = ConfigStore(tmp_path / "data")
    db = ProfileDatabase("default", tmp_path / "data" / "default.db", encrypted=False)
    crop_dir = cfg.profile_media_dir("default", "face_crops")
    crop_dir.mkdir(parents=True, exist_ok=True)
    crop_path = crop_dir / "c1.jpg"
    cv2.imwrite(str(crop_path), np.full((112, 112, 3), 128, dtype=np.uint8))
    rel = crop_path.relative_to(cfg.profile_dir("default")).as_posix()

    seen_existing_occ: list[float | None] = []

    class _FakeFaceEngine:
        def active_secondary_model_info(self):
            return "arcface-w600k", "w600k.onnx"

        def active_face_stack_info(self):
            return {"ensemble_enabled": True, "w600k_ready": True, "adaface_ready": False, "occluder_ready": True, "role_filter_ready": True}

        def embed_ensemble_from_crop(self, _bgr, **kwargs):
            seen_existing_occ.append(kwargs.get("existing_occlusion"))
            occ = kwargs.get("existing_occlusion")
            fiqa = 1.94 if occ is not None else 3.10
            return {
                "w600k": _unit(701, 512),
                "adaface": None,
                "aux_embedding": _unit(701, 512),
                "aux_model_id": "arcface-w600k",
                "occlusion_score": None,
                "fiqa_quality": fiqa,
                "female_prob": 0.9,
            }

    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path / "lib"))
        vid = _seed_video(conn, sid, str(tmp_path / "lib" / "v.mp4"), "v.mp4")
        aid = _seed_actress(conn)
        oid = _seed_obs(conn, vid, aid, _unit(702, 128), occlusion_score=0.42, fiqa_quality=1.94, crop_rel=rel)

    auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None, face_engine=_FakeFaceEngine())  # type: ignore[arg-type]
    with db.read() as conn:
        row = conn.execute("SELECT fiqa_quality, occlusion_score FROM face_observations WHERE id = ?", (oid,)).fetchone()
    assert seen_existing_occ == [0.42]
    assert abs(float(row["fiqa_quality"]) - 1.94) < 0.01
    assert abs(float(row["occlusion_score"]) - 0.42) < 0.01


def test_0301_11_manual_move_from_uncredited_and_patch_sync_observations(tmp_path: Path) -> None:
    """Moving an Uncredited video or PATCHing primary_actress_id must sync face_observations and appearances."""
    rt = FramekeepRuntime(tmp_path / "data")
    app = create_fastapi_app(rt)
    client = TestClient(app)
    db = rt.db_for("default")
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path / "lib"))
        v1 = _seed_video(conn, sid, str(tmp_path / "lib" / "u1.mp4"), "u1.mp4")
        v2 = _seed_video(conn, sid, str(tmp_path / "lib" / "u2.mp4"), "u2.mp4")
        old_g = _seed_actress(conn)
        target_a = _seed_actress(conn, name="Target Star", is_named=True)
        _seed_obs(conn, v1, old_g, _unit(801, 128))
        _seed_obs(conn, v2, old_g, _unit(802, 128))
        # v1 & v2 start as Uncredited (primary_actress_id = NULL)
        conn.execute("UPDATE videos SET primary_actress_id = NULL WHERE id IN (?, ?)", (v1, v2))

    # Move v1 from Uncredited via POST /move-actress
    r1 = client.post(f"/api/videos/{v1}/move-actress", json={"target_actress_id": target_a})
    assert r1.status_code == 200
    # Move v2 from Uncredited via PATCH /api/videos/{id}
    r2 = client.patch(f"/api/videos/{v2}", json={"primary_actress_id": target_a})
    assert r2.status_code == 200

    with db.read() as conn:
        aids_v1 = [int(r[0]) for r in conn.execute("SELECT actress_id FROM face_observations WHERE video_id = ?", (v1,)).fetchall()]
        aids_v2 = [int(r[0]) for r in conn.execute("SELECT actress_id FROM face_observations WHERE video_id = ?", (v2,)).fetchall()]
        app_v1 = conn.execute("SELECT actress_id, is_primary FROM video_actress_appearances WHERE video_id = ?", (v1,)).fetchall()
        app_v2 = conn.execute("SELECT actress_id, is_primary FROM video_actress_appearances WHERE video_id = ?", (v2,)).fetchall()
    assert aids_v1 == [target_a]
    assert aids_v2 == [target_a]
    assert any(int(r["actress_id"]) == target_a and int(r["is_primary"]) == 1 for r in app_v1)
    assert any(int(r["actress_id"]) == target_a and int(r["is_primary"]) == 1 for r in app_v2)


def test_0301_12_wiring_ensemble_flag_cancel_and_vlm_cap_cache(tmp_path: Path) -> None:
    """face_ensemble_enabled=False skips 512-D; auto_group honors cancel_check; VLM review respects pair cap & cache."""
    cfg = ConfigStore(tmp_path / "data")
    cfg.config.ai.face_ensemble_enabled = False
    reg = SimpleNamespace(config_store=cfg)
    eng = FaceEngine(reg)  # type: ignore[arg-type]
    called = []
    eng.embed_w600k = lambda _bgr: (called.append("w600k") or None, 0.0)  # type: ignore[method-assign]
    eng.embed_adaface = lambda _bgr: (called.append("adaface") or None, 0.0)  # type: ignore[method-assign]
    eng.estimate_occlusion = lambda _bgr: called.append("occ")  # type: ignore[method-assign]
    eng.estimate_female_prob = lambda _bgr: called.append("role")  # type: ignore[method-assign]
    eng.embed_secondary = lambda _bgr: (called.append("sec") or None, None)  # type: ignore[method-assign]
    out = eng.embed_ensemble_from_crop(np.zeros((112, 112, 3), dtype=np.uint8))
    assert called == []
    assert out["w600k"] is None and out["adaface"] is None

    # Cancel check stops cluster_face_groups_0153 cleanly
    g1 = GroupProfile(group_id=1, embeddings=_unit(901, 128)[None, :], qualities=np.array([1.0], dtype=np.float32))
    g2 = GroupProfile(group_id=2, embeddings=_unit(901, 128)[None, :], qualities=np.array([1.0], dtype=np.float32))
    res_cancel = cluster_face_groups_0153([g1, g2], cancel_check=lambda: True)
    assert res_cancel["groups_merged"] == 0
    assert res_cancel["passes"] == 0

    # VLM pair cap & cache
    base_sf = _unit(910, 128)
    borderline_groups = [
        GroupProfile(group_id=i + 1, embeddings=_with_cos(base_sf, 0.72, 920 + i)[None, :], qualities=np.array([1.0], dtype=np.float32))
        for i in range(6)
    ]
    vlm_calls = 0

    def _reviewer(_ga, _gb, _cos):
        nonlocal vlm_calls
        vlm_calls += 1
        return {"verdict": "uncertain", "confidence": 0.5, "vision_calls": 1}

    cluster_face_groups_0153(borderline_groups, max_passes=3, max_vision_pairs=2, vision_pair_reviewer=_reviewer)
    assert vlm_calls <= 2


def test_shared_video_cannot_corroborate_two_different_faces() -> None:
    base = _unit(1000, 128)
    folder = str(Path("d:/media/Maya Lin"))
    entry = (folder, "FC2-PPV-1234567_1.mp4")
    a = GroupProfile(1, base[None], np.ones(1), video_entries=(entry,))
    b = GroupProfile(2, _with_cos(base, 0.58, 1001)[None], np.ones(1), video_entries=(entry,))
    assert cluster_face_groups_0153([a, b])["groups_merged"] == 0
    b.video_entries = ((folder, "FC2-PPV-1234567_2.mp4"),)
    merged = cluster_face_groups_0153([a, b])
    assert merged["groups_merged"] == 1
    a.female_prob, b.female_prob = 0.94, 0.07
    assert cluster_face_groups_0153([a, b])["groups_merged"] == 0
    # A noisy role prediction alone should not suppress strong visual agreement.
    c = GroupProfile(3, _with_cos(base, 0.87, 1002)[None], np.ones(1), female_prob=0.07)
    assert cluster_face_groups_0153([a, c])["groups_merged"] == 1
    assert cluster_face_groups_0153([a, c], exclusions={(1, 3)})["groups_merged"] == 0


def test_manual_move_transfers_only_this_videos_same_frame_constraints(tmp_path: Path) -> None:
    rt = FramekeepRuntime(tmp_path / "data")
    client = TestClient(create_fastapi_app(rt))
    db = rt.db_for("default")
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        old, costar = _seed_actress(conn), _seed_actress(conn)
        target = _seed_actress(conn, name="Target", is_named=True)
        v1, v2 = [_seed_video(conn, sid, str(tmp_path / fn), fn) for fn in ("a.mp4", "b.mp4")]
        for vid in (v1, v2):
            conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (old, vid))
            for aid in (old, costar):
                _seed_obs(conn, vid, aid, _unit(1020, 128), frame_key=f"v{vid}:f0")
            conn.execute("INSERT INTO actress_exclusions VALUES (?, ?, 'same_frame', ?, 1)", (old, costar, vid))
    response = client.post(f"/api/videos/{v1}/move-actress", json={"target_actress_id": target, "separate_from_current": True})
    assert response.status_code == 200
    with db.read() as conn:
        pairs = {tuple(r) for r in conn.execute("SELECT actress_a, actress_b, reason, video_id FROM actress_exclusions")}
    assert pairs == {(costar, target, "same_frame", v1), (old, costar, "same_frame", v2), (old, target, "manual_separation", v1)}
    summary = auto_group_saved_faces(db=db, config_store=rt.config_store, profile="default", preview_key=None)
    assert summary["groups_merged"] == 0
    rt.shutdown()


def test_selecting_existing_costar_changes_credit_without_relabeling_faces(tmp_path: Path) -> None:
    rt = FramekeepRuntime(tmp_path / "data")
    client = TestClient(create_fastapi_app(rt))
    db = rt.db_for("default")
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(tmp_path / "a.mp4"), "a.mp4")
        a, b = _seed_actress(conn), _seed_actress(conn)
        conn.execute("UPDATE videos SET primary_actress_id = ? WHERE id = ?", (a, vid))
        _seed_obs(conn, vid, a, _unit(1060, 128), frame_key="v1:f0")
        _seed_obs(conn, vid, b, _unit(1061, 128), frame_key="v1:f0")
    assert client.patch(f"/api/videos/{vid}", json={"primary_actress_id": b}).status_code == 200
    auto_group_saved_faces(db=db, config_store=rt.config_store, profile="default", preview_key=None)
    with db.read() as conn:
        assert [r[0] for r in conn.execute("SELECT actress_id FROM face_observations ORDER BY id")] == [a, b]
        assert tuple(conn.execute("SELECT primary_actress_id, primary_actress_locked FROM videos").fetchone()) == (b, 1)
        assert conn.execute("SELECT 1 FROM actress_exclusions WHERE reason = 'same_frame'").fetchone()
    rt.shutdown()


def test_cancel_during_saved_face_audit_rolls_back_splits(tmp_path: Path, monkeypatch: Any) -> None:
    import framekeep.grouping as grouping

    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(tmp_path / "a.mp4"), "a.mp4")
        aid = _seed_actress(conn)
        for i in range(2):
            _seed_obs(conn, vid, aid, _unit(1070 + i, 128), frame_key="v1:f1")
    audited = False
    original = grouping._audit_and_separate_misgrouped_videos

    def cancel_after_split(*args: Any) -> dict[str, int]:
        nonlocal audited
        result = original(*args)
        audited = result["groups_split"] == 1
        return result

    monkeypatch.setattr(grouping, "_audit_and_separate_misgrouped_videos", cancel_after_split)
    res = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None, cancel_check=lambda: audited)
    assert audited and res["cancelled"] and res["groups_split"] == 0
    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM actresses").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM actress_exclusions").fetchone()[0] == 0
    db.close()


def test_separation_added_during_matching_wins_before_commit(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        a, b = _seed_actress(conn), _seed_actress(conn)
        for i, aid in enumerate((a, b)):
            fn = f"FC2-PPV-1234567_{i + 1}.mp4"
            vid = _seed_video(conn, sid, str(tmp_path / fn), fn)
            _seed_obs(conn, vid, aid, _with_cos(_unit(1080, 128), 1.0 if i == 0 else 0.70, 1081))
    proposed = []

    def progress(stage: str, _fraction: float, summary: dict[str, Any]) -> None:
        if stage.startswith("Committing"):
            proposed.append(summary["groups_merged"])
            with db.tx() as conn:
                conn.execute("INSERT INTO actress_exclusions VALUES (?, ?, 'manual_separation', 0, 1)", (a, b))

    res = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None, progress_cb=progress)
    assert proposed == [1]
    assert res["groups_merged"] == res["filename_assisted_merges"] == res["folder_assisted_merges"] == 0
    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM actresses").fetchone()[0] == 2
    db.close()


def test_alternate_pose_retrieval_with_only_three_exemplars() -> None:
    a, b = _unit(1090, 128), _unit(1091, 128)
    groups = [GroupProfile(1, np.stack([a, b]), np.array([10.0, 1.0])),
              GroupProfile(2, b[None], np.ones(1))]
    assert np.dot(groups[0].anchor, groups[1].anchor) < 0.42
    assert _retrieve_candidates_0153(groups)[0][1] > 0.99


def test_split_transfers_same_frame_evidence_even_if_original_views_were_capped(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        v1, v2 = [_seed_video(conn, sid, str(tmp_path / fn), fn) for fn in ("a.mp4", "b.mp4")]
        a, b = _seed_actress(conn, name="Star", is_named=True), _seed_actress(conn)
        conn.execute("UPDATE videos SET primary_actress_id = ?, primary_actress_locked = 1 WHERE id = ?", (a, v1))
        _seed_obs(conn, v1, a, _unit(1100, 128))
        # A lookalike co-star was seen in the same frame at scan time. Only
        # different frames survived the per-group exemplar cap.
        for aid in (a, b):
            _seed_obs(conn, v2, aid, _unit(1101, 128))
        conn.execute("INSERT INTO actress_exclusions VALUES (?, ?, 'same_frame', ?, 1)", (a, b, v2))
    for expected in (1, 0):
        res = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
        assert res["groups_split"] == expected and res["groups_merged"] == 0
        with db.read() as conn:
            ids = sorted({r[0] for r in conn.execute("SELECT actress_id FROM face_observations WHERE video_id = ?", (v2,))})
            assert len(ids) == 2 and a not in ids and b in ids
            pair = conn.execute("SELECT actress_a, actress_b FROM actress_exclusions WHERE video_id = ?", (v2,)).fetchone()
            assert list(pair) == ids
    db.close()


def test_saved_sheet_cannot_bypass_manual_exclusion_or_create_same_frame_merge(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(tmp_path / "a.mp4"), "a.mp4")
        a, b, c = [_seed_actress(conn) for _ in range(3)]
        _seed_obs(conn, vid, a, _unit(1030, 128))
        _seed_obs(conn, vid, b, _unit(1031, 128))
        _seed_obs(conn, vid, c, _unit(1032, 128), frame_key="v1:sheet:1")
        blocked = _seed_obs(conn, vid, b, _unit(1030, 128), frame_key="v1:sheet:2", source_kind="sheet_tile")
        allowed = _seed_obs(conn, vid, b, _unit(1032, 128), frame_key="v1:sheet:3", source_kind="sheet_tile")
        _seed_obs(conn, vid, a, _unit(1030, 128), frame_key="v1:sheet:3")
        conn.execute("UPDATE face_observations SET eligible_cross_video = 0 WHERE id IN (?, ?)", (blocked, allowed))
        conn.execute("INSERT INTO actress_exclusions VALUES (?, ?, 'manual_separation', ?, 1)", (a, b, vid))
    auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
    with db.read() as conn:
        assert tuple(conn.execute("SELECT actress_id, eligible_cross_video FROM face_observations WHERE id = ?", (blocked,)).fetchone()) == (b, 0)
        assert tuple(conn.execute("SELECT actress_id, eligible_cross_video FROM face_observations WHERE id = ?", (allowed,)).fetchone()) == (c, 1)
        assert conn.execute("SELECT 1 FROM actress_exclusions WHERE actress_a = ? AND actress_b = ? AND reason = 'same_frame'", (a, c)).fetchone()
    db.close()


def test_same_frame_costars_all_separate_on_first_audit(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(tmp_path / "a.mp4"), "a.mp4")
        aid = _seed_actress(conn)
        for i in range(3):
            _seed_obs(conn, vid, aid, _unit(1035 + i, 128), frame_key="v1:f1")
    for expected in (2, 0):
        res = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
        assert res["groups_split"] == expected
        with db.read() as conn:
            assert conn.execute("SELECT COUNT(DISTINCT actress_id) FROM face_observations").fetchone()[0] == 3
            assert conn.execute("SELECT COUNT(*) FROM actress_exclusions WHERE reason = 'same_frame'").fetchone()[0] == 3
    db.close()


def test_two_model_match_does_not_split_and_remerge_on_next_pass(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    sf, w, ada = _unit(1040, 128), _unit(1041, 512), _unit(1042, 512)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        v1, v2 = [_seed_video(conn, sid, str(tmp_path / fn), fn) for fn in ("a.mp4", "b.mp4")]
        _seed_obs(conn, v1, _seed_actress(conn), sf, emb_w=w, emb_ada=ada)
        _seed_obs(conn, v2, _seed_actress(conn), _with_cos(sf, 0.32, 1043),
                  emb_w=_with_cos(w, 0.45, 1044), emb_ada=_with_cos(ada, 0.45, 1045))
    for expected in (0, 0):
        res = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
        assert res["groups_split"] == 0
        assert res["groups_merged"] == expected
    db.close()


def test_protected_audit_uses_each_shared_model_even_when_other_videos_lack_it(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    sf, w, ada = _unit(1050, 128), _unit(1051, 512), _unit(1052, 512)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid1, vid2, vid3 = [_seed_video(conn, sid, str(tmp_path / fn), fn) for fn in ("a.mp4", "b.mp4", "c.mp4")]
        aid = _seed_actress(conn, name="Target", is_named=True)
        conn.execute("UPDATE videos SET primary_actress_id = ?, primary_actress_locked = 1 WHERE id = ?", (aid, vid1))
        _seed_obs(conn, vid1, aid, sf, emb_w=w, emb_ada=ada)
        _seed_obs(conn, vid2, aid, _with_cos(sf, 0.29, 1053), emb_w=_with_cos(w, 0.72, 1054))
        _seed_obs(conn, vid3, aid, _with_cos(sf, 0.60, 1055), emb_ada=_with_cos(ada, 0.02, 1056))
    res = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
    with db.read() as conn:
        ids = [r[0] for r in conn.execute("SELECT actress_id FROM face_observations ORDER BY video_id")]
    assert ids[0] == ids[1] == aid and ids[2] != aid
    assert res["named_outliers_ejected"] == 1 and res["groups_merged"] == 0
    db.close()


def test_primary_picks_qualified_track_and_skips_unchanged_appearances(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(tmp_path / "a.mp4"), "a.mp4")
        other = _seed_video(conn, sid, str(tmp_path / "b.mp4"), "b.mp4")
        high, qualified, noise = [_seed_actress(conn) for _ in range(3)]
        _seed_obs(conn, vid, high, _unit(1200, 128), detector_kind="yunet", det_score=0.62)
        _seed_obs(conn, vid, qualified, _unit(1201, 128), detector_kind="scrfd", det_score=0.56)
        obs = _seed_obs(conn, vid, noise, _unit(1202, 128), source_kind="sheet_tile")
        conn.execute("UPDATE face_observations SET eligible_cross_video = 0 WHERE id = ?", (obs,))
        _seed_obs(conn, other, high, _unit(1203, 128))
        _recompute_primary_actresses(conn)
        assert conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (vid,)).fetchone()[0] == qualified
        before = conn.total_changes
        _recompute_primary_actresses(conn)
        _recompute_primary_actresses(conn, video_ids={vid})
        assert conn.total_changes == before
        conn.execute("DELETE FROM face_observations WHERE video_id = ?", (vid,))
        _recompute_primary_actresses(conn, video_ids={vid})
        assert [tuple(r) for r in conn.execute("SELECT video_id, actress_id FROM video_actress_appearances")] == [(other, high)]
    db.close()


def test_named_group_uses_independent_views_without_chaining_or_overriding_veto(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    basis = np.eye(128, dtype=np.float32)
    core = [0.8 * basis[0] + 0.6 * basis[i] for i in range(1, 6)]
    # The auto cover and its near-duplicate share a pose. Each also
    # agrees with several distinct core videos, at a lower similarity.
    alternate = 0.67 * basis[0] + np.sqrt(1 - 0.67**2) * basis[6]
    alternate_b = 0.67 * basis[0] + 0.65 * basis[6] + np.sqrt(1 - 0.67**2 - 0.65**2) * basis[9]
    bridge = 0.30 * basis[0] + 0.70 * basis[6] + np.sqrt(0.42) * basis[7]
    w = _unit(1210, 512)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        aid = _seed_actress(conn, name="Target", is_named=True, cover_rel="auto.jpg")
        vetoed = 0.67 * basis[0] + np.sqrt(1 - 0.67**2) * basis[8]
        for i, vec in enumerate([alternate, alternate_b, *core, bridge, vetoed]):
            fn = f"ABC-{1000 + i}.mp4"
            vid = _seed_video(conn, sid, str(tmp_path / fn), fn)
            _seed_obs(conn, vid, aid, vec, crop_rel="auto.jpg" if i == 0 else None,
                      emb_w=w if 2 <= i < 7 else (-w if i == 8 else None))
    for run in range(2):
        summary = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
        with db.read() as conn:
            owners = [r[0] for r in conn.execute("SELECT actress_id FROM face_observations ORDER BY video_id")]
        assert owners[:7] == [aid] * 7
        assert aid not in owners[7:]
        if run:
            assert summary["groups_split"] == summary["groups_merged"] == 0
    db.close()


def test_locked_costar_is_not_a_reference_for_another_identity(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        primary = _seed_actress(conn, name="Primary", is_named=True)
        other = _seed_actress(conn, name="Other", is_named=True, cover_rel="other.jpg")
        for i in range(3):
            fn = f"ABC-{2000 + i}.mp4"
            vid = _seed_video(conn, sid, str(tmp_path / fn), fn)
            if i == 0:
                conn.execute("UPDATE videos SET primary_actress_id = ?, primary_actress_locked = 1 WHERE id = ?", (primary, vid))
                _seed_obs(conn, vid, primary, _unit(1220, 128), frame_key="f1")
            _seed_obs(conn, vid, other, _unit(1221 if i == 0 else 1222, 128), frame_key="f1",
                      crop_rel="other.jpg" if i == 1 else None)
    auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
    with db.read() as conn:
        owners = [r[0] for r in conn.execute("SELECT actress_id FROM face_observations ORDER BY id")]
        assert owners[0] == primary and owners[1] != other and owners[2:] == [other, other]
        assert tuple(conn.execute("SELECT primary_actress_id, primary_actress_locked FROM videos ORDER BY id LIMIT 1").fetchone()) == (primary, 1)
    db.close()


def test_backfill_legacy_model_with_role_and_native_switch(tmp_path: Path, monkeypatch: Any) -> None:
    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    loaded: list[str] = []

    def load(_cfg: Any, _profile: str, _key: Any, rel: str, **kwargs: Any) -> np.ndarray:
        loaded.append(rel)
        return np.zeros((112, 112, 3), dtype=np.uint8)

    monkeypatch.setattr("framekeep.grouping._load_bgr_from_profile_or_abs", load)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(tmp_path / "a.mp4"), "a.mp4")
        aid = _seed_actress(conn)
        _seed_obs(conn, vid, aid, _unit(1230, 128), crop_rel="a.jpg", emb_w=_unit(1231, 512))
        conn.execute("UPDATE face_observations SET female_prob = 0.9")
        conn.execute("UPDATE actresses SET female_prob = 0.9, reference_asset_rel = 'ref.jpg', "
                     "reference_embedding = ?, ref_emb_w600k = ?", (_unit(1232, 128).tobytes(), _unit(1233, 512).tobytes()))

    engine = SimpleNamespace(
        active_secondary_model_info=lambda: ("arcface-w600k", "model"),
        active_face_stack_info=lambda: {"role_filter_ready": True, "w600k_ready": True},
        embed_ensemble_from_crop=lambda *_a, **_kw: {},
        embed_ensemble_batch=lambda crops, **_kw: [{} for _ in crops],
        embed_secondary=lambda _img: (_unit(1234, 512), "arcface-r100"),
    )

    def run() -> int:
        result = _backfill_ensemble_embeddings(db=db, config_store=cfg, profile="default",
                                               preview_key=None, face_engine=engine)
        return result["aux_backfilled"]

    assert run() == 0 and loaded == []
    engine.active_secondary_model_info = lambda: ("arcface-r100", "legacy")
    engine.active_face_stack_info = lambda: {"role_filter_ready": True}
    assert run() == 2 and loaded == ["a.jpg", "ref.jpg"]
    assert run() == 0 and len(loaded) == 2
    with db.read() as conn:
        assert conn.execute("SELECT aux_model_id FROM face_observations").fetchone()[0] == "arcface-r100"
        assert conn.execute("SELECT aux_reference_model_id FROM actresses").fetchone()[0] == "arcface-r100"
    db.close()


def test_saved_tracks_merge_strongest_match_without_bridging_costars(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    basis = np.eye(128, dtype=np.float32)
    # The middle track looks slightly like the first, and more like the last.
    # The two outer tracks have no visual support for a merge.
    bridge = 0.51 * basis[0] + 0.72 * basis[1] + np.sqrt(1 - 0.51**2 - 0.72**2) * basis[2]
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(tmp_path / "a.mp4"), "a.mp4")
        for vector in (basis[0], bridge, basis[1]):
            _seed_obs(conn, vid, _seed_actress(conn), vector)
    for run in range(2):
        result = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
        with db.read() as conn:
            first, middle, last = [r[0] for r in conn.execute("SELECT actress_id FROM face_observations ORDER BY id")]
        assert first != middle == last
        assert result["groups_merged"] == (1 if not run else 0)
    db.close()


def test_tracklet_and_sheet_replay_respect_existing_identities() -> None:
    base = _unit(1240, 128)
    common = dict(source_kind="frame", embedding=base, tracklet_id="burst1", det_score=0.95, sharpness=90)
    for first, second in [
        (dict(_existing_aid=10), dict(_existing_aid=11)),
        (dict(female_prob=0.97), dict(female_prob=0.02)),
        (dict(adaface=_unit(1241, 512)), dict(adaface=_unit(1242, 512), embedding=_with_cos(base, 0.54, 1243))),
    ]:
        obs, _ = _assign_within_video_groups([
            {**common, "frame_key": "v1:f1", **first}, {**common, "frame_key": "v1:f2", **second}
        ])
        assert obs[0]["local_group"] != obs[1]["local_group"]


def test_multiple_locked_videos_can_each_support_an_unlocked_pose(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path)
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        aid = _seed_actress(conn)
        for i, identity in enumerate([1, 2, 2, 3]):
            fn = f"ABC-{3000 + i}.mp4"
            vid = _seed_video(conn, sid, str(tmp_path / fn), fn)
            _seed_obs(conn, vid, aid, _unit(1250 + identity, 128))
            if i < 2:
                conn.execute("UPDATE videos SET primary_actress_id = ?, primary_actress_locked = 1 WHERE id = ?", (aid, vid))
    result = auto_group_saved_faces(db=db, config_store=cfg, profile="default", preview_key=None)
    assert result["groups_split"] == 1 and result["groups_merged"] == 0
    with db.read() as conn:
        owners = [r[0] for r in conn.execute("SELECT actress_id FROM face_observations ORDER BY id")]
        assert owners[:3] == [aid, aid, aid] and owners[3] != aid
    db.close()


def test_reference_keeps_less_sharp_subject_during_costar_split(tmp_path: Path) -> None:
    from framekeep.grouping import _audit_and_separate_misgrouped_videos

    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(tmp_path / "pair.mp4"), "pair.mp4")
        aid = _seed_actress(conn)
        ref = _unit(1411, 128)
        conn.execute("UPDATE actresses SET reference_embedding = ? WHERE id = ?", (ref.tobytes(), aid))
        _seed_obs(conn, vid, aid, ref, frame_key="same", sharpness=20)
        _seed_obs(conn, vid, aid, _unit(1412, 128), frame_key="same", sharpness=100)
        result = _audit_and_separate_misgrouped_videos(conn)
        owners = [r[0] for r in conn.execute("SELECT actress_id FROM face_observations ORDER BY id")]
        assert owners[0] == aid and owners[1] != aid
        assert result["groups_split"] == 1 and result["named_ejected"] == 0
    db.close()


def test_rescan_restores_manual_separation_and_preserves_locked_cover(tmp_path: Path) -> None:
    from framekeep.grouping import _prune_noise_and_orphan_actresses

    cfg = ConfigStore(tmp_path / "cfg")
    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    still = tmp_path / "still.jpg"
    cv2.imwrite(str(still), np.full((180, 300, 3), 100, np.uint8))
    emb = _unit(1511, 128)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        vid = _seed_video(conn, sid, str(tmp_path / "missing.mp4"), "missing.mp4")
        target = _seed_actress(conn)
        other = _seed_actress(conn, is_named=True, name="Other")
        locked = _seed_actress(conn, cover_rel="selected.jpg")
        conn.execute("UPDATE actresses SET cover_locked = 1 WHERE id = ?", (locked,))
        conn.execute("INSERT INTO actress_exclusions VALUES (?, ?, 'manual_separation', 0, ?)", (target, other, time.time()))
        _seed_obs(conn, vid, target, emb, source_kind="still")
        _seed_obs(conn, vid, locked, _unit(1512, 128), source_kind="still")
        video = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())
    face = SimpleNamespace(w=64, h=64, x=60, y=30, score=.95, sharpness=60., yaw_est=0., pitch_est=0.)
    engine = SimpleNamespace(detector_kind="yunet", detect_faces=lambda *a, **kw: [face],
                             align_and_embed=lambda *_: (np.full((112, 112, 3), 120, np.uint8), emb))
    scan_video_faces(db=db, config_store=cfg, face_engine=engine, profile="default", preview_key=None,
                     video_row={**video, "still_path": str(still)}, force=True)
    with db.tx() as conn:
        _prune_noise_and_orphan_actresses(conn)
        assert [r[0] for r in conn.execute("SELECT actress_id FROM face_observations")] == [target]
        assert conn.execute("SELECT 1 FROM actress_exclusions WHERE actress_a = ? AND actress_b = ?", (target, other)).fetchone()
        assert conn.execute("SELECT cover_asset_rel FROM actresses WHERE id = ?", (locked,)).fetchone()[0] == "selected.jpg"
    db.close()


def test_majority_cannot_override_locked_portrait_or_conflicting_identity_model(tmp_path: Path) -> None:
    from framekeep.grouping import _audit_and_separate_misgrouped_videos

    db = ProfileDatabase("default", tmp_path / "faces.db", encrypted=False)
    with db.tx() as conn:
        sid = _seed_source(conn, str(tmp_path))
        for locked in (True, False):
            portrait = f"portrait-{locked}.jpg"
            aid = _seed_actress(conn, name=None if locked else "Named", is_named=not locked, cover_rel=portrait)
            conn.execute("UPDATE actresses SET cover_locked = ? WHERE id = ?", (locked, aid))
            target = _unit(1550, 128)
            other = _with_cos(target, 0.10 if locked else 0.53, 1551)
            w = _unit(1552, 512)
            for i in range(4):
                fn = f"{locked}-{i}.mp4"
                vid = _seed_video(conn, sid, str(tmp_path / fn), fn)
                _seed_obs(conn, vid, aid, target if i == 0 else other, crop_rel=portrait if i == 0 else None,
                          emb_w=None if locked else (w if i == 0 else -w))
            _audit_and_separate_misgrouped_videos(conn)
            assert conn.execute("SELECT actress_id FROM face_observations WHERE crop_asset_rel = ?", (portrait,)).fetchone()[0] == aid
            assert conn.execute("SELECT COUNT(*) FROM face_observations WHERE actress_id = ?", (aid,)).fetchone()[0] == 1
    db.close()
