"""Incremental Auto-group: match new or changed videos against existing actresses."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .grouping import _bytes_to_emb, _canon_pair, auto_group_saved_faces, merge_actress_records
from .prototypes import build_prototypes, prototype_similarity
from .vector_index import VectorIndex, index_path_for, rebuild_index_from_db


INCREMENTAL_MATCH_COS = 0.56


def _actress_proto(conn: Any, actress_id: int) -> Optional[np.ndarray]:
    rows = conn.execute(
        """
        SELECT embedding, emb_w600k, emb_adaface FROM face_observations
        WHERE actress_id = ? AND eligible_cross_video = 1
        """,
        (actress_id,),
    ).fetchall()
    mats = []
    for r in rows:
        blob = r["emb_adaface"] or r["emb_w600k"] or r["embedding"]
        if blob:
            mats.append(_bytes_to_emb(blob))
    if not mats:
        return None
    dim = mats[0].shape[0]
    mats = [m for m in mats if m.shape[0] == dim]
    return build_prototypes(np.stack(mats, axis=0))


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
    if full_regroup or not bool(getattr(config_store.config.ai, "enable_incremental_grouping", True)):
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
    if not index.load(dest):
        with db.read() as conn:
            index = rebuild_index_from_db(conn, dest)

    assigned = 0
    examined = 0
    proto_cache: dict[int, np.ndarray] = {}
    with db.read() as conn:
        excl = {_canon_pair(int(r[0]), int(r[1])) for r in conn.execute("SELECT actress_a, actress_b FROM actress_exclusions")}
        # Videos whose primary actress is unnamed and has only that video are treated as new.
        rows = conn.execute(
            """
            SELECT v.id AS video_id, v.primary_actress_id AS actress_id, a.is_named, a.cover_locked,
                   (SELECT COUNT(*) FROM videos vx WHERE vx.primary_actress_id = v.primary_actress_id) AS group_size
            FROM videos v
            LEFT JOIN actresses a ON a.id = v.primary_actress_id
            WHERE v.probe_status = 'ok' AND v.is_missing = 0 AND v.primary_actress_id IS NOT NULL
            """
        ).fetchall()
        candidates = [dict(r) for r in rows if int(r["group_size"] or 0) <= 1 and not int(r["is_named"] or 0) and not int(r["cover_locked"] or 0)]
        for r in rows:
            aid = int(r["actress_id"])
            if aid not in proto_cache:
                proto = _actress_proto(conn, aid)
                if proto is not None:
                    proto_cache[aid] = proto

    for item in candidates:
        if cancel_check and cancel_check():
            break
        examined += 1
        aid = int(item["actress_id"])
        proto = proto_cache.get(aid)
        if proto is None:
            continue
        query = proto[0]
        hits = index.search(query, k=6)
        best_id = None
        best_sim = -1.0
        for other_id, sim in hits:
            if other_id == aid:
                continue
            if _canon_pair(aid, other_id) in excl:
                continue
            other_proto = proto_cache.get(other_id)
            if other_proto is None:
                continue
            score = max(sim, prototype_similarity(query, other_proto))
            if score > best_sim:
                best_sim = score
                best_id = other_id
        if best_id is not None and best_sim >= INCREMENTAL_MATCH_COS:
            with db.tx() as conn:
                winner, absorbed = best_id, aid
                if merge_actress_records(conn, winner, absorbed, is_manual=False).get("merged"):
                    assigned += 1
                    index.remove(absorbed)
                    proto_cache.pop(absorbed, None)
                    with db.read() as rconn:
                        refreshed = _actress_proto(rconn, winner)
                    if refreshed is not None:
                        proto_cache[winner] = refreshed
                        index.add_or_replace(winner, refreshed[0])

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
    }


def _sync_index(db: Any, config_store: Any, profile: str) -> None:
    dest = index_path_for(config_store.profile_dir(profile))
    with db.read() as conn:
        rebuild_index_from_db(conn, dest)


def sync_index_after_identity_change(db: Any, config_store: Any, profile: str) -> None:
    _sync_index(db, config_store, profile)
