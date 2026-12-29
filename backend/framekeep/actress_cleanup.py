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


def _video_anchor(obs_list: list[dict[str, Any]]) -> Optional[np.ndarray]:
    clean = [o for o in obs_list if o.get("embedding") is not None and _is_clean_saved_obs(o)]
    pool = clean or [o for o in obs_list if o.get("embedding") is not None]
    if not pool:
        return None
    mats = []
    for o in pool:
        if o.get("adaface") is not None:
            mats.append(o["adaface"])
        elif o.get("w600k") is not None:
            mats.append(o["w600k"])
        else:
            mats.append(o["embedding"])
    # Mixed dimensions cannot be stacked; prefer the most common backbone.
    dims = [int(v.shape[0]) for v in mats]
    dim = max(set(dims), key=dims.count)
    stacked = np.stack([v for v in mats if int(v.shape[0]) == dim], axis=0)
    return _l2_normalize(np.mean(stacked, axis=0))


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

    anchors: dict[int, np.ndarray] = {}
    for vid, obs in by_video.items():
        anc = _video_anchor(obs)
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
    parent = {vid: vid for vid in vids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, va in enumerate(vids):
        for vb in vids[i + 1 :]:
            if float(np.dot(kept[va], kept[vb])) >= 0.52:
                ra, rb = find(va), find(vb)
                if ra != rb:
                    parent[rb] = ra
    clusters: dict[int, list[int]] = {}
    for vid in vids:
        clusters.setdefault(find(vid), []).append(vid)
    core = max(clusters.values(), key=len)
    centroid = _l2_normalize(np.mean(np.stack([kept[v] for v in core], axis=0), axis=0))
    videos: dict[int, dict[str, Any]] = {}
    for vid, vec in kept.items():
        sim = float(np.dot(centroid, vec))
        try:
            from .prototypes import build_prototypes, prototype_similarity
            core_mat = np.stack([kept[v] for v in core], axis=0)
            sim = max(sim, prototype_similarity(vec, build_prototypes(core_mat)))
        except Exception:
            pass
        crop = next((o.get("crop_asset_rel") for o in by_video[vid] if o.get("crop_asset_rel")), None)
        videos[vid] = {
            "centroid_sim": round(sim, 4),
            "is_outlier": bool(sim < VIDEO_CENTROID_OUTLIER_COS or vid not in core),
            "crop_asset_rel": crop,
        }
    return {"centroid": centroid, "videos": videos, "outlier_threshold": VIDEO_CENTROID_OUTLIER_COS}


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


def preview_actress_split(conn: Any, actress_id: int, *, join_cos: float = 0.52) -> dict[str, Any]:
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
    anchors = {vid: _video_anchor(by_video[vid]) for vid in vids}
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
            if float(np.dot(anchors[va], anchors[vb])) >= join_cos:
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
                video_scores.get(v, {}).get("crop_asset_rel") == cover_rel for v in members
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
    for cluster in chosen:
        vids = [int(v) for v in cluster.get("video_ids") or []]
        if not vids or set(vids) <= keep_ids:
            continue
        cover = None
        for vid in vids:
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
        for vid in vids:
            conn.execute(
                "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'",
                (new_aid, vid, actress_id),
            )
            conn.execute(
                "UPDATE videos SET primary_actress_id = ?, primary_actress_locked = 1, updated_at = ? WHERE id = ?",
                (new_aid, now, vid),
            )
            _transfer_frame_exclusions(conn, vid, actress_id, new_aid, now)
        created.append({"actress_id": new_aid, "video_ids": vids, "video_count": len(vids)})

    if write_exclusions:
        partners = [actress_id] + new_ids
        for i, a in enumerate(partners):
            for b in partners[i + 1 :]:
                conn.execute(
                    "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', 0, ?)",
                    (*_canon_pair(a, b), now),
                )

    _recompute_primary_actresses(
        conn,
        filter_male_costars=filter_male_costars,
        actress_ids={actress_id, *new_ids},
    )
    return {
        "actress_id": actress_id,
        "kept_video_ids": sorted(keep_ids),
        "created": created,
        "exclusions_written": bool(write_exclusions),
    }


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
    conn.execute(
        "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'",
        (new_aid, video_id, actress_id),
    )
    conn.execute(
        "UPDATE videos SET primary_actress_id = ?, primary_actress_locked = 1, updated_at = ? WHERE id = ?",
        (new_aid, now, video_id),
    )
    conn.execute(
        "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', ?, ?)",
        (*_canon_pair(actress_id, new_aid), video_id, now),
    )
    _transfer_frame_exclusions(conn, video_id, actress_id, new_aid, now)
    _recompute_primary_actresses(
        conn,
        filter_male_costars=filter_male_costars,
        video_ids={video_id},
        actress_ids={actress_id, new_aid},
    )
    return {"video_id": video_id, "old_actress_id": actress_id, "new_actress_id": new_aid}
