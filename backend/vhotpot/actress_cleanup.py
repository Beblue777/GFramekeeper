"""Split contaminated actresses, score per-video centroid similarity, and expose merge provenance."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Optional

import numpy as np

from .grouping import (
    VIDEO_CENTROID_OUTLIER_COS,
    _bytes_to_emb,
    _canon_pair,
    _is_clean_saved_obs,
    _l2_normalize,
    _recompute_primary_actresses,
    _transfer_frame_exclusions,
)


def _decode_obs(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["embedding"] = _bytes_to_emb(d["embedding"]) if d.get("embedding") else None
    d["w600k"] = _bytes_to_emb(d["emb_w600k"]) if d.get("emb_w600k") else None
    d["adaface"] = _bytes_to_emb(d["emb_adaface"]) if d.get("emb_adaface") else None
    return d


def _video_anchor(obs_list: list[dict[str, Any]], preferred_space: Optional[str] = None) -> Optional[np.ndarray]:
    clean = [o for o in obs_list if o.get("embedding") is not None and _is_clean_saved_obs(o)]
    pool = clean or [o for o in obs_list if o.get("embedding") is not None]
    if not pool:
        return None
    if preferred_space:
        vecs = [o[preferred_space] for o in pool if o.get(preferred_space) is not None]
        if not vecs:
            return None
        return _l2_normalize(np.mean(np.stack(vecs, axis=0), axis=0))
    # Never mix AdaFace IR-101 and ArcFace W600K 512-D embeddings inside one average.
    for key in ("adaface", "w600k", "embedding"):
        vecs = [o[key] for o in pool if o.get(key) is not None]
        if vecs:
            return _l2_normalize(np.mean(np.stack(vecs, axis=0), axis=0))
    return None


def _dominant_space(by_video: dict[int, list[dict[str, Any]]]) -> str:
    counts = {"adaface": 0, "w600k": 0, "embedding": 0}
    for obs_list in by_video.values():
        # Match _video_anchor's clean-first observation pool so videos are never silently dropped.
        clean = [o for o in obs_list if o.get("embedding") is not None and _is_clean_saved_obs(o)]
        pool = clean or [o for o in obs_list if o.get("embedding") is not None]
        if any(o.get("adaface") is not None for o in pool):
            counts["adaface"] += 1
        if any(o.get("w600k") is not None for o in pool):
            counts["w600k"] += 1
        if pool:
            counts["embedding"] += 1
    total = counts["embedding"]
    # Only use a 512-D space when it covers ALL comparable videos (never drop videos silently).
    if total >= 2:
        if counts["adaface"] == total and counts["adaface"] >= counts["w600k"]:
            return "adaface"
        if counts["w600k"] == total:
            return "w600k"
    return "embedding"


def _refresh_cover_if_removed(conn: Any, actress_id: int, now: float) -> None:
    row = conn.execute(
        "SELECT cover_asset_rel, cover_locked, cover_source FROM actresses WHERE id = ?",
        (actress_id,),
    ).fetchone()
    if not row or int(row["cover_locked"] or 0) or str(row["cover_source"] or "") == "manual":
        return
    cur_cover = row["cover_asset_rel"]
    if cur_cover:
        still_here = conn.execute(
            "SELECT 1 FROM face_observations WHERE actress_id = ? AND crop_asset_rel = ? LIMIT 1",
            (actress_id, cur_cover),
        ).fetchone()
        if still_here:
            return
    replacement = conn.execute(
        """
        SELECT crop_asset_rel FROM face_observations
        WHERE actress_id = ? AND crop_asset_rel IS NOT NULL
        ORDER BY det_score DESC LIMIT 1
        """,
        (actress_id,),
    ).fetchone()
    conn.execute(
        "UPDATE actresses SET cover_asset_rel = ?, updated_at = ? WHERE id = ?",
        (replacement["crop_asset_rel"] if replacement else None, now, actress_id),
    )


def _invalidate_actress_derived_state(conn: Any, actress_ids: set[int]) -> None:
    if not actress_ids:
        return
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "actress_anchor_faces" in tables:
        conn.execute(
            """
            DELETE FROM actress_anchor_faces
            WHERE observation_id IS NOT NULL
              AND observation_id IN (
                  SELECT fo.id FROM face_observations fo
                  WHERE fo.actress_id IS NOT NULL AND fo.actress_id != actress_anchor_faces.actress_id
              )
            """
        )
    ph = ",".join("?" for _ in actress_ids)
    vals = tuple(sorted(actress_ids))
    if "actress_prototypes" in tables:
        conn.execute(f"DELETE FROM actress_prototypes WHERE actress_id IN ({ph})", vals)
    if "borderline_suggestions" in tables:
        # Preserve resolved Same / Different / Skip rows so Auto Grouping never reopens closed decisions!
        conn.execute(
            f"DELETE FROM borderline_suggestions WHERE status = 'pending' AND (actress_a IN ({ph}) OR actress_b IN ({ph}))",
            vals + vals,
        )


def actress_centroid_and_video_scores(conn: Any, actress_id: int) -> dict[str, Any]:
    rows = conn.execute(
        """
        SELECT fo.video_id, fo.embedding, fo.emb_w600k, fo.emb_adaface, fo.det_score, fo.sharpness,
               fo.pose_yaw, fo.pose_pitch, fo.bbox_json, fo.detector_kind, fo.occlusion_score,
               fo.crop_asset_rel, fo.source_kind
        FROM face_observations fo
        WHERE fo.actress_id = ? AND fo.eligible_cross_video = 1 AND fo.source_kind != 'reference'
        """,
        (actress_id,),
    ).fetchall()
    by_video: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_video[int(r["video_id"])].append(_decode_obs(r))

    dom_space = _dominant_space(by_video)
    anchors: dict[int, np.ndarray] = {}
    for vid, obs in by_video.items():
        anc = _video_anchor(obs, preferred_space=dom_space)
        if anc is None and dom_space != "embedding":
            continue
        if anc is not None:
            anchors[vid] = anc
    if not anchors:
        return {"centroid": None, "videos": {}, "outlier_threshold": VIDEO_CENTROID_OUTLIER_COS}

    # Align centroid to the dominant dimension.
    dims = [int(v.shape[0]) for v in anchors.values()]
    dim = max(set(dims), key=dims.count)
    kept = {vid: vec for vid, vec in anchors.items() if int(vec.shape[0]) == dim}

    # Use the largest coherent video cluster as the identity centroid so a lumped
    # second person cannot pull the mean and hide as a false inlier.
    vids = sorted(kept)
    join_floor = 0.48 if dom_space in ("adaface", "w600k") else 0.52
    parent = {vid: vid for vid in vids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, va in enumerate(vids):
        for vb in vids[i + 1 :]:
            if float(np.dot(kept[va], kept[vb])) >= join_floor:
                ra, rb = find(va), find(vb)
                if ra != rb:
                    parent[rb] = ra
    clusters: dict[int, list[int]] = {}
    for vid in vids:
        clusters.setdefault(find(vid), []).append(vid)
    core = max(clusters.values(), key=len)
    core_mat = np.stack([kept[v] for v in core], axis=0)
    centroid = _l2_normalize(np.mean(core_mat, axis=0))
    # Build prototypes ONCE outside the per-video loop!
    core_protos = None
    try:
        from .prototypes import build_prototypes, prototype_similarity
        core_protos = build_prototypes(core_mat)
    except Exception:
        core_protos = None
    eff_outlier_thr = 0.46 if dom_space in ("adaface", "w600k") else VIDEO_CENTROID_OUTLIER_COS
    videos: dict[int, dict[str, Any]] = {}
    for vid, vec in kept.items():
        sim = float(np.dot(centroid, vec))
        if core_protos is not None and len(core_protos) > 0:
            sim = max(sim, prototype_similarity(vec, core_protos))
        crop = next((o.get("crop_asset_rel") for o in by_video[vid] if o.get("crop_asset_rel")), None)
        videos[vid] = {
            "centroid_sim": round(sim, 4),
            "is_outlier": bool(sim < eff_outlier_thr or vid not in core),
            "crop_asset_rel": crop,
        }
    return {"centroid": centroid, "videos": videos, "outlier_threshold": eff_outlier_thr}


def latest_merge_provenance(conn: Any, actress_id: int, limit: int = 12) -> list[dict[str, Any]]:
    try:
        rows = conn.execute(
            """
            SELECT winner_id, absorbed_id, rule, score, max_sim, anchor_sim, consensus_sim, created_at
            FROM grouping_merge_events
            WHERE winner_id = ? OR absorbed_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (actress_id, actress_id, int(limit)),
        ).fetchall()
    except Exception:
        return []
    return [
        {
            "winner_id": int(r["winner_id"]),
            "absorbed_id": int(r["absorbed_id"]),
            "rule": r["rule"],
            "score": float(r["score"]),
            "max_sim": float(r["max_sim"]),
            "anchor_sim": float(r["anchor_sim"]),
            "consensus_sim": float(r["consensus_sim"]),
            "created_at": float(r["created_at"]),
        }
        for r in rows
    ]


def preview_actress_split(conn: Any, actress_id: int, *, join_cos: Optional[float] = None) -> dict[str, Any]:
    row = conn.execute("SELECT id, name, cover_asset_rel FROM actresses WHERE id = ?", (actress_id,)).fetchone()
    if not row:
        raise KeyError("Actress not found")
    scored = actress_centroid_and_video_scores(conn, actress_id)
    video_scores = scored["videos"]
    vids = sorted(video_scores)
    if len(vids) < 2:
        return {
            "actress_id": actress_id,
            "can_split": False,
            "clusters": [],
            "reason": "Need at least two videos with usable face crops to split.",
        }

    # Rebuild per-video anchors for clustering.
    obs_rows = conn.execute(
        """
        SELECT video_id, embedding, emb_w600k, emb_adaface, det_score, sharpness, pose_yaw, pose_pitch,
               bbox_json, detector_kind, occlusion_score, crop_asset_rel
        FROM face_observations
        WHERE actress_id = ? AND eligible_cross_video = 1 AND source_kind != 'reference'
        """,
        (actress_id,),
    ).fetchall()
    by_video: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in obs_rows:
        by_video[int(r["video_id"])].append(_decode_obs(r))
    dom_space = _dominant_space(by_video)
    eff_join = float(join_cos) if join_cos is not None else (0.48 if dom_space in ("adaface", "w600k") else 0.52)
    anchors = {vid: _video_anchor(by_video[vid], preferred_space=dom_space) for vid in vids}
    usable = [vid for vid in vids if anchors.get(vid) is not None]
    if len(usable) < 2:
        return {"actress_id": actress_id, "can_split": False, "clusters": [], "reason": "Not enough comparable face crops."}

    dim = int(anchors[usable[0]].shape[0])
    usable = [vid for vid in usable if int(anchors[vid].shape[0]) == dim]
    parent = {vid: vid for vid in usable}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, va in enumerate(usable):
        for vb in usable[i + 1 :]:
            if float(np.dot(anchors[va], anchors[vb])) >= eff_join:
                ra, rb = find(va), find(vb)
                if ra != rb:
                    parent[rb] = ra

    clusters_map: dict[int, list[int]] = defaultdict(list)
    for vid in usable:
        clusters_map[find(vid)].append(vid)

    locked = {
        int(r["id"])
        for r in conn.execute(
            "SELECT id FROM videos WHERE primary_actress_id = ? AND primary_actress_locked = 1",
            (actress_id,),
        ).fetchall()
    }
    cover_rel = row["cover_asset_rel"]
    clusters: list[dict[str, Any]] = []
    for members in clusters_map.values():
        members = sorted(members)
        sims = []
        for i, va in enumerate(members):
            for vb in members[i + 1 :]:
                sims.append(float(np.dot(anchors[va], anchors[vb])))
        intra = float(np.mean(sims)) if sims else 1.0
        sample_crops = []
        for vid in members[:4]:
            crop = video_scores.get(vid, {}).get("crop_asset_rel")
            if crop:
                sample_crops.append(crop)
        clusters.append({
            "video_ids": members,
            "video_count": len(members),
            "intra_similarity": round(intra, 4),
            "sample_crops": sample_crops,
            "contains_locked": any(v in locked for v in members),
            "contains_cover": bool(cover_rel and any(
                any(o.get("crop_asset_rel") == cover_rel for o in by_video.get(v, ())) for v in members
            )),
        })
    clusters.sort(key=lambda c: (c["contains_locked"], c["contains_cover"], c["video_count"], c["intra_similarity"]), reverse=True)
    for idx, cluster in enumerate(clusters):
        cluster["keep_primary"] = idx == 0
        cluster["label"] = "Keep as this actress" if idx == 0 else f"Split group {idx}"
    return {
        "actress_id": actress_id,
        "can_split": len(clusters) >= 2,
        "clusters": clusters,
        "reason": None if len(clusters) >= 2 else "All videos still look like the same person.",
    }


def apply_actress_split(
    conn: Any,
    actress_id: int,
    clusters: list[dict[str, Any]],
    *,
    write_exclusions: bool = True,
    filter_male_costars: bool = True,
) -> dict[str, Any]:
    preview = preview_actress_split(conn, actress_id)
    if not preview["can_split"] and not clusters:
        raise ValueError("This actress does not currently split into distinct groups")
    chosen = clusters or preview["clusters"]
    if len(chosen) < 2:
        raise ValueError("Select at least two groups to split")

    keep = next((c for c in chosen if c.get("keep_primary")), chosen[0])
    keep_ids = {int(v) for v in keep.get("video_ids") or []}
    if not keep_ids:
        raise ValueError("Primary cluster has no videos")

    now = time.time()
    created: list[dict[str, Any]] = []
    new_ids: list[int] = []
    moved_vids: set[int] = set()
    for cluster in chosen:
        raw_vids = [int(v) for v in cluster.get("video_ids") or []]
        # Exclude keep_ids and any already-moved video IDs so clusters never overlap.
        vids = [v for v in dict.fromkeys(raw_vids) if v not in keep_ids and v not in moved_vids]
        if not vids:
            continue
        # Only create a new actress when at least one video currently belongs to actress_id.
        owned_vids = [
            v for v in vids
            if conn.execute(
                "SELECT 1 FROM face_observations WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference' LIMIT 1",
                (v, actress_id),
            ).fetchone()
            or conn.execute(
                "SELECT 1 FROM videos WHERE id = ? AND primary_actress_id = ? LIMIT 1",
                (v, actress_id),
            ).fetchone()
        ]
        if not owned_vids:
            continue
        cover = None
        for vid in owned_vids:
            row = conn.execute(
                "SELECT crop_asset_rel FROM face_observations WHERE video_id = ? AND actress_id = ? AND crop_asset_rel IS NOT NULL LIMIT 1",
                (vid, actress_id),
            ).fetchone()
            if row and row["crop_asset_rel"]:
                cover = row["crop_asset_rel"]
                break
        cur = conn.execute(
            """
            INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, created_at, updated_at)
            VALUES (NULL, 0, 0, ?, 'scan', 0, ?, ?)
            """,
            (cover, now, now),
        )
        new_aid = int(cur.lastrowid)
        new_ids.append(new_aid)
        for vid in owned_vids:
            obs_cur = conn.execute(
                "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'",
                (new_aid, vid, actress_id),
            )
            obs_moved = int(obs_cur.rowcount or 0)
            conn.execute(
                "UPDATE videos SET primary_actress_id = ?, primary_actress_locked = ?, updated_at = ? WHERE id = ? AND primary_actress_id = ?",
                (new_aid, 0 if obs_moved > 0 else 1, now, vid, actress_id),
            )
            _transfer_frame_exclusions(conn, vid, actress_id, new_aid, now)
            moved_vids.add(vid)
        created.append({"actress_id": new_aid, "video_ids": owned_vids, "video_count": len(owned_vids)})

    if write_exclusions:
        partners = [actress_id] + new_ids
        for i, a in enumerate(partners):
            for b in partners[i + 1 :]:
                conn.execute(
                    "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', 0, ?)",
                    (*_canon_pair(a, b), now),
                )

    _refresh_cover_if_removed(conn, actress_id, now)
    _invalidate_actress_derived_state(conn, {actress_id, *new_ids})
    _recompute_primary_actresses(
        conn,
        filter_male_costars=filter_male_costars,
        video_ids=moved_vids or None,
        actress_ids={actress_id, *new_ids},
    )
    return {
        "actress_id": actress_id,
        "kept_video_ids": sorted(keep_ids),
        "created": created,
        "exclusions_written": bool(write_exclusions),
    }


def _find_representative_video_for_actress(
    conn: Any,
    actress_id: int,
    exclude_video_ids: set[int],
) -> Optional[int]:
    """Return a high-quality remaining video ID for actress_id, excluding removed videos."""
    if exclude_video_ids:
        ph = ",".join("?" for _ in exclude_video_ids)
        params: list[Any] = [int(actress_id), *sorted(exclude_video_ids)]
        row = conn.execute(
            f"""
            SELECT v.id
            FROM videos v
            LEFT JOIN face_observations fo ON fo.video_id = v.id AND fo.actress_id = v.primary_actress_id AND fo.eligible_cross_video = 1
            WHERE v.primary_actress_id = ? AND v.id NOT IN ({ph})
              AND v.probe_status = 'ok' AND v.is_missing = 0
            GROUP BY v.id
            ORDER BY COUNT(fo.id) DESC, MAX(COALESCE(fo.det_score, 0.0)) DESC, v.id ASC
            LIMIT 1
            """,
            params,
        ).fetchone()
    else:
        row = conn.execute(
            """
            SELECT v.id
            FROM videos v
            LEFT JOIN face_observations fo ON fo.video_id = v.id AND fo.actress_id = v.primary_actress_id AND fo.eligible_cross_video = 1
            WHERE v.primary_actress_id = ?
              AND v.probe_status = 'ok' AND v.is_missing = 0
            GROUP BY v.id
            ORDER BY COUNT(fo.id) DESC, MAX(COALESCE(fo.det_score, 0.0)) DESC, v.id ASC
            LIMIT 1
            """,
            (int(actress_id),),
        ).fetchone()
    return int(row[0]) if row else None


def _record_manual_separation_feedback(
    conn: Any,
    actress_id: int,
    new_aid: int,
    rep_vid: Optional[int],
    removed_vid: int,
    now: float,
) -> None:
    """Persist a closed 'different' borderline_suggestions row so video-pair learning survives pruning/merges."""
    if not _table_exists(conn, "borderline_suggestions"):
        return
    a, b = _canon_pair(int(actress_id), int(new_aid))
    if a == b:
        return
    reason = (
        f"manual_separation|vids={int(rep_vid)},{int(removed_vid)}"
        if rep_vid is not None and int(rep_vid) != int(removed_vid)
        else "manual_separation"
    )
    conn.execute(
        """
        INSERT INTO borderline_suggestions (actress_a, actress_b, score, reason, status, crop_a, crop_b, created_at, resolved_at)
        VALUES (?, ?, 0.0, ?, 'different', NULL, NULL, ?, ?)
        ON CONFLICT(actress_a, actress_b) DO UPDATE SET
            reason = excluded.reason,
            status = 'different',
            resolved_at = excluded.resolved_at
        """,
        (a, b, reason, now, now),
    )


def _table_exists(conn: Any, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
        (name,),
    ).fetchone()
    return row is not None


def separate_video_from_actress(
    conn: Any,
    actress_id: int,
    video_id: int,
    *,
    filter_male_costars: bool = True,
) -> dict[str, Any]:
    vrow = conn.execute("SELECT id, primary_actress_id FROM videos WHERE id = ?", (video_id,)).fetchone()
    if not vrow:
        raise KeyError("Video not found")
    if int(vrow["primary_actress_id"] or 0) != int(actress_id):
        raise ValueError("Video is not assigned to this actress")
    now = time.time()
    rep_vid = _find_representative_video_for_actress(conn, actress_id, {int(video_id)})
    cover = conn.execute(
        "SELECT crop_asset_rel FROM face_observations WHERE video_id = ? AND actress_id = ? AND crop_asset_rel IS NOT NULL LIMIT 1",
        (video_id, actress_id),
    ).fetchone()
    cur = conn.execute(
        """
        INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, created_at, updated_at)
        VALUES (NULL, 0, 0, ?, 'scan', 0, ?, ?)
        """,
        (cover["crop_asset_rel"] if cover else None, now, now),
    )
    new_aid = int(cur.lastrowid)
    obs_cur = conn.execute(
        "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'",
        (new_aid, video_id, actress_id),
    )
    obs_moved = int(obs_cur.rowcount or 0)
    conn.execute(
        "UPDATE videos SET primary_actress_id = ?, primary_actress_locked = ?, updated_at = ? WHERE id = ? AND primary_actress_id = ?",
        (new_aid, 0 if obs_moved > 0 else 1, now, video_id, actress_id),
    )
    conn.execute(
        "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', ?, ?)",
        (*_canon_pair(actress_id, new_aid), video_id, now),
    )
    _record_manual_separation_feedback(conn, actress_id, new_aid, rep_vid, int(video_id), now)
    _transfer_frame_exclusions(conn, video_id, actress_id, new_aid, now)
    _refresh_cover_if_removed(conn, actress_id, now)
    _invalidate_actress_derived_state(conn, {actress_id, new_aid})
    _recompute_primary_actresses(
        conn,
        filter_male_costars=filter_male_costars,
        video_ids={video_id},
        actress_ids={actress_id, new_aid},
    )
    return {
        "video_id": video_id,
        "old_actress_id": actress_id,
        "new_actress_id": new_aid,
        "obs_moved": obs_moved,
        "learning_recorded": True,
    }


def separate_videos_from_actress(
    conn: Any,
    actress_id: int,
    video_ids: list[int],
    *,
    filter_male_costars: bool = True,
) -> dict[str, Any]:
    """Detach multiple wrongly grouped videos into unlocked singleton actresses with negative feedback.

    Each removed video receives its own unlocked singleton actress so unrelated removed
    videos are never lumped together; the next Auto Grouping run retrains on the saved
    feedback and re-groups matching videos while honoring manual exclusions.
    """
    arow = conn.execute("SELECT id FROM actresses WHERE id = ?", (int(actress_id),)).fetchone()
    if not arow:
        raise KeyError("Actress not found")

    deduped: list[int] = list(dict.fromkeys(int(v) for v in (video_ids or []) if v is not None))
    valid_vids: list[int] = []
    skipped_vids: list[int] = []
    for vid in deduped:
        belongs = conn.execute(
            "SELECT 1 FROM videos WHERE id = ? AND primary_actress_id = ? LIMIT 1",
            (vid, int(actress_id)),
        ).fetchone() or conn.execute(
            "SELECT 1 FROM face_observations WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference' LIMIT 1",
            (vid, int(actress_id)),
        ).fetchone()
        if belongs:
            valid_vids.append(vid)
        else:
            skipped_vids.append(vid)

    if not valid_vids:
        return {
            "actress_id": int(actress_id),
            "removed_count": 0,
            "separated": [],
            "skipped_video_ids": skipped_vids,
            "learning_recorded": False,
        }

    now = time.time()
    rep_vid = _find_representative_video_for_actress(conn, int(actress_id), set(valid_vids))
    separated: list[dict[str, Any]] = []
    new_ids: set[int] = set()
    affected_vids: set[int] = set()

    for vid in valid_vids:
        cover = conn.execute(
            "SELECT crop_asset_rel FROM face_observations WHERE video_id = ? AND actress_id = ? AND crop_asset_rel IS NOT NULL LIMIT 1",
            (vid, int(actress_id)),
        ).fetchone()
        cur = conn.execute(
            """
            INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, created_at, updated_at)
            VALUES (NULL, 0, 0, ?, 'scan', 0, ?, ?)
            """,
            (cover["crop_asset_rel"] if cover else None, now, now),
        )
        new_aid = int(cur.lastrowid)
        new_ids.add(new_aid)
        obs_cur = conn.execute(
            "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'",
            (new_aid, vid, int(actress_id)),
        )
        obs_moved = int(obs_cur.rowcount or 0)
        conn.execute(
            "UPDATE videos SET primary_actress_id = ?, primary_actress_locked = ?, updated_at = ? WHERE id = ? AND primary_actress_id = ?",
            (new_aid, 0 if obs_moved > 0 else 1, now, vid, int(actress_id)),
        )
        conn.execute(
            "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', ?, ?)",
            (*_canon_pair(int(actress_id), new_aid), vid, now),
        )
        _record_manual_separation_feedback(conn, int(actress_id), new_aid, rep_vid, vid, now)
        _transfer_frame_exclusions(conn, vid, int(actress_id), new_aid, now)
        affected_vids.add(vid)
        separated.append({
            "video_id": vid,
            "old_actress_id": int(actress_id),
            "new_actress_id": new_aid,
            "obs_moved": obs_moved,
        })

    _refresh_cover_if_removed(conn, int(actress_id), now)
    _invalidate_actress_derived_state(conn, {int(actress_id), *new_ids})
    _recompute_primary_actresses(
        conn,
        filter_male_costars=filter_male_costars,
        video_ids=affected_vids,
        actress_ids={int(actress_id), *new_ids},
    )
    return {
        "actress_id": int(actress_id),
        "removed_count": len(separated),
        "separated": separated,
        "skipped_video_ids": skipped_vids,
        "learning_recorded": True,
    }
