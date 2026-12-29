"""Incremental Auto-group: match new or changed videos against existing actresses.

Candidates are retrieved from the persisted index, then committed only when the
same visual gates used by full Auto-group pass. Prototype-max alone cannot merge.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .grouping import (
    BACKBONE_512_STRONG,
    BACKBONE_512_VERY_STRONG,
    SFACE_SANITY_MIN,
    STRONG_SINGLE_MERGE_COS,
    _bytes_to_emb,
    _canon_pair,
    _model_conflict,
    auto_group_saved_faces,
    merge_actress_records,
)
from .grouping_adapter import apply_adapter_for_vec, load_adapter
from .grouping_calibration import active_thresholds
from .prototypes import build_prototypes, consensus_prototype_similarity
from .vector_index import VectorIndex, index_path_for, rebuild_index_from_db


INCREMENTAL_MATCH_COS = 0.62
INCREMENTAL_MATCH_COS_512 = 0.54


def _obs_vec(row: Any) -> Optional[np.ndarray]:
    blob = row["emb_adaface"] or row["emb_w600k"] or row["embedding"]
    if not blob:
        return None
    return _bytes_to_emb(blob)


def _profile_from_rows(rows: list[Any], adapter: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    sface, w600k, ada = [], [], []
    for r in rows:
        if r["embedding"]:
            vec = _bytes_to_emb(r["embedding"])
            if adapter and adapter.get("active"):
                vec = apply_adapter_for_vec(vec, adapter)
            sface.append(vec)
        if r["emb_w600k"]:
            vec = _bytes_to_emb(r["emb_w600k"])
            if adapter and adapter.get("active"):
                vec = apply_adapter_for_vec(vec, adapter)
            w600k.append(vec)
        if r["emb_adaface"]:
            vec = _bytes_to_emb(r["emb_adaface"])
            if adapter and adapter.get("active"):
                vec = apply_adapter_for_vec(vec, adapter)
            ada.append(vec)
    if not sface and not w600k and not ada:
        return None
    primary = ada or w600k or sface
    dim = primary[0].shape[0]
    primary = [m for m in primary if m.shape[0] == dim]
    sface = [m for m in sface if m.shape[0] == (sface[0].shape[0] if sface else dim)]
    return {
        "primary": build_prototypes(np.stack(primary, axis=0)),
        "sface": build_prototypes(np.stack(sface, axis=0)) if sface else None,
        "kind": "512" if (ada or w600k) else "sface",
        "query": primary[0],
    }


def _actress_profile(conn: Any, actress_id: int, adapter: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT embedding, emb_w600k, emb_adaface FROM face_observations
        WHERE actress_id = ? AND eligible_cross_video = 1
        """,
        (actress_id,),
    ).fetchall()
    return _profile_from_rows(rows, adapter)


def _pair_allowed(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    sface_floor: float,
    floor_512: float,
    enable_multi_prototypes: bool,
) -> tuple[bool, float]:
    if left["primary"].shape[1] != right["primary"].shape[1]:
        return False, 0.0
    if enable_multi_prototypes:
        score = consensus_prototype_similarity(left["primary"], right["primary"])
    else:
        score = float(np.dot(left["primary"][0], right["primary"][0]))
    sface_score = None
    if left.get("sface") is not None and right.get("sface") is not None:
        if left["sface"].shape[1] == right["sface"].shape[1]:
            sface_score = consensus_prototype_similarity(left["sface"], right["sface"]) if enable_multi_prototypes else float(
                np.dot(left["sface"][0], right["sface"][0])
            )
    if left["kind"] == "512" and right["kind"] == "512":
        if score < floor_512:
            return False, score
        if sface_score is not None and sface_score < SFACE_SANITY_MIN and score < BACKBONE_512_VERY_STRONG:
            return False, score
        ev = {
            "max_sim": float(sface_score if sface_score is not None else score),
            "adaface_anchor_sim": score,
            "adaface_max_sim": score,
            "w600k_anchor_sim": score,
            "w600k_max_sim": score,
            "aux_mode": None,
            "aux_anchor_sim": None,
            "aux_max_sim": None,
        }
        if _model_conflict(ev):
            return False, score
        return True, score
    # SFace path uses the stricter legacy strong-merge floor, never 0.56.
    floor = max(float(sface_floor), STRONG_SINGLE_MERGE_COS)
    if score < floor:
        return False, score
    return True, score


def incremental_group_saved_faces(
    *,
    db: Any,
    config_store: Any,
    profile: str,
    preview_key: Optional[bytes] = None,
    face_engine: Any = None,
    vision_reviewer: Any = None,
    progress_cb: Any = None,
    cancel_check: Any = None,
    full_regroup: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if full_regroup or not bool(getattr(config_store.config.ai, "enable_incremental_grouping", False)):
        summary = auto_group_saved_faces(
            db=db,
            config_store=config_store,
            profile=profile,
            preview_key=preview_key,
            face_engine=face_engine,
            vision_reviewer=vision_reviewer,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        summary["grouping_mode"] = "full"
        summary["grouping_elapsed_sec"] = round(time.perf_counter() - t0, 4)
        _sync_index(db, config_store, profile)
        return summary

    dest = index_path_for(config_store.profile_dir(profile))
    index = VectorIndex()
    adapter = None
    with db.read() as conn:
        if bool(getattr(config_store.config.ai, "enable_grouping_adapter", True)):
            adapter = load_adapter(conn)
        if not index.load(dest):
            index = rebuild_index_from_db(conn, dest, adapter=adapter)

    th = active_thresholds(config_store)
    sface_floor = float(th.get("incremental_match_cos", th.get("strong_single_merge_cos", INCREMENTAL_MATCH_COS)))
    floor_512 = float(th.get("incremental_match_cos_512", INCREMENTAL_MATCH_COS_512))
    enable_multi = bool(getattr(config_store.config.ai, "enable_multi_prototypes", True))

    assigned = 0
    examined = 0
    proto_cache: dict[int, dict[str, Any]] = {}
    named: dict[int, tuple[bool, str]] = {}
    with db.read() as conn:
        excl = {_canon_pair(int(r[0]), int(r[1])) for r in conn.execute("SELECT actress_a, actress_b FROM actress_exclusions")}
        rows = conn.execute(
            """
            SELECT v.id AS video_id, v.primary_actress_id AS actress_id, a.is_named, a.cover_locked, a.name,
                   COALESCE(gs.group_size, 0) AS group_size
            FROM videos v
            LEFT JOIN actresses a ON a.id = v.primary_actress_id
            LEFT JOIN (
                SELECT primary_actress_id AS aid, COUNT(*) AS group_size
                FROM videos
                WHERE probe_status = 'ok' AND is_missing = 0 AND primary_actress_id IS NOT NULL
                GROUP BY primary_actress_id
            ) gs ON gs.aid = v.primary_actress_id
            WHERE v.probe_status = 'ok' AND v.is_missing = 0 AND v.primary_actress_id IS NOT NULL
            """
        ).fetchall()
        candidates = [
            dict(r) for r in rows
            if int(r["group_size"] or 0) <= 1 and not int(r["is_named"] or 0) and not int(r["cover_locked"] or 0)
        ]
        actress_ids = {int(r["actress_id"]) for r in rows}
        obs_rows = conn.execute(
            """
            SELECT actress_id, embedding, emb_w600k, emb_adaface
            FROM face_observations
            WHERE actress_id IS NOT NULL AND eligible_cross_video = 1
            """
        ).fetchall()
        buckets: dict[int, list[Any]] = {}
        for obs in obs_rows:
            buckets.setdefault(int(obs["actress_id"]), []).append(obs)
        for aid in actress_ids:
            proto = _profile_from_rows(buckets.get(aid) or [], adapter)
            if proto is not None:
                proto_cache[aid] = proto
        for r in conn.execute("SELECT id, is_named, name FROM actresses"):
            named[int(r["id"])] = (bool(r["is_named"]), str(r["name"] or ""))

    for item in candidates:
        if cancel_check and cancel_check():
            break
        examined += 1
        aid = int(item["actress_id"])
        left = proto_cache.get(aid)
        if left is None:
            continue
        hits = index.search(left["query"], k=8)
        best_id = None
        best_sim = -1.0
        for other_id, _sim in hits:
            if other_id == aid:
                continue
            if _canon_pair(aid, other_id) in excl:
                continue
            right = proto_cache.get(other_id)
            if right is None:
                continue
            n1 = named.get(aid, (False, ""))
            n2 = named.get(other_id, (False, ""))
            if n1[0] and n2[0] and n1[1].strip() and n2[1].strip() and n1[1].strip().lower() != n2[1].strip().lower():
                continue
            ok, score = _pair_allowed(
                left, right, sface_floor=sface_floor, floor_512=floor_512, enable_multi_prototypes=enable_multi
            )
            if not ok:
                continue
            if score > best_sim:
                best_sim = score
                best_id = other_id
        if best_id is not None:
            with db.tx() as conn:
                winner, absorbed = best_id, aid
                if merge_actress_records(conn, winner, absorbed, is_manual=False).get("merged"):
                    assigned += 1
                    index.remove(absorbed)
                    proto_cache.pop(absorbed, None)
                    with db.read() as rconn:
                        refreshed = _actress_profile(rconn, winner, adapter)
                    if refreshed is not None:
                        proto_cache[winner] = refreshed
                        index.add_or_replace(winner, refreshed["query"])

    index.save(dest)
    elapsed = round(time.perf_counter() - t0, 4)
    if progress_cb:
        progress_cb("Incremental grouping", 1.0, {"groups_merged": assigned, "grouping_elapsed_sec": elapsed})
    return {
        "groups_examined": examined,
        "groups_merged": assigned,
        "groups_split": 0,
        "videos_rechecked": 0,
        "named_outliers_ejected": 0,
        "videos_reassigned": assigned,
        "groups_pruned": 0,
        "videos_displayed": 0,
        "vision_calls": 0,
        "used_vision_review": False,
        "grouping_mode": "incremental",
        "grouping_elapsed_sec": elapsed,
        "index_backend": index.backend,
        "passes": 1,
        "filename_assisted_merges": 0,
        "folder_assisted_merges": 0,
    }


def _sync_index(db: Any, config_store: Any, profile: str) -> None:
    dest = index_path_for(config_store.profile_dir(profile))
    with db.read() as conn:
        adapter = None
        try:
            adapter = load_adapter(conn)
        except Exception:
            adapter = None
        rebuild_index_from_db(conn, dest, adapter=adapter)


def sync_index_after_identity_change(db: Any, config_store: Any, profile: str) -> None:
    _sync_index(db, config_store, profile)
