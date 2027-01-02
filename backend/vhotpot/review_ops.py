"""Close-match compare, review history/undo, grouping flags, and learning stats."""

from __future__ import annotations

import base64
import json
import time
from collections import defaultdict
from typing import Any, Optional

import numpy as np

from .grouping import (
    BORDERLINE_VISION_HIGH,
    STRONG_SINGLE_MERGE_COS,
    _bytes_to_emb,
    _canon_pair,
    _recompute_primary_actresses,
    _table_exists,
    _transfer_frame_exclusions,
    list_borderline_suggestions,
    merge_actress_records,
    resolve_borderline_suggestion,
)
from .actress_cleanup import (
    _find_representative_video_for_actress,
    _invalidate_actress_derived_state,
    _record_manual_separation_feedback,
    _refresh_cover_if_removed,
    apply_actress_split,
    separate_video_from_actress,
    separate_videos_from_actress,
)
from .prototypes import load_actress_prototypes, prototype_similarity

# A Different pair stays suppressed unless BOTH of these rise by the stated amounts.
DIFFERENT_RESUGGEST_SCORE_DELTA = 0.08
DIFFERENT_RESUGGEST_PROTO_DELTA = 0.06
REVIEW_UNCERTAIN_CENTER = 0.545
CLEARLY_SAME_SCORE = 0.60
CLEARLY_DIFFERENT_SCORE = 0.47
COMPARE_CROP_LIMIT = 6
FACE_SIBLING_COS = 0.55
PROPAGATION_COS = 0.55
LABEL_RETRAIN_HINT = 6
WEEK_SECONDS = 7 * 24 * 3600


def _json_default(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__b64__": base64.b64encode(bytes(value)).decode("ascii")}
    raise TypeError(f"Cannot serialize {type(value)!r}")


def _restore_blob(value: Any) -> Any:
    if isinstance(value, dict) and "__b64__" in value:
        return base64.b64decode(value["__b64__"])
    return value


def _row_dict(row: Any) -> dict[str, Any]:
    return {k: row[k] for k in row.keys()}


def pose_distance(yaw_a: float, pitch_a: float, yaw_b: float, pitch_b: float) -> float:
    return float(((yaw_a - yaw_b) ** 2 + (pitch_a - pitch_b) ** 2) ** 0.5)


def match_crops_by_pose(
    crops_a: list[dict[str, Any]],
    crops_b: list[dict[str, Any]],
    *,
    limit: int = COMPARE_CROP_LIMIT,
) -> list[dict[str, Any]]:
    """Pair the best crops so similar yaw/pitch sit on the same compare row."""
    left = crops_a[:limit]
    unused = list(crops_b[:limit])
    pairs: list[dict[str, Any]] = []
    for crop_a in left:
        if not unused:
            pairs.append({
                "crop_a": crop_a.get("crop"),
                "crop_b": None,
                "pose_a": [crop_a.get("yaw", 0.0), crop_a.get("pitch", 0.0)],
                "pose_b": None,
                "pose_delta": None,
            })
            continue
        best_i = min(
            range(len(unused)),
            key=lambda i: pose_distance(
                float(crop_a.get("yaw") or 0.0),
                float(crop_a.get("pitch") or 0.0),
                float(unused[i].get("yaw") or 0.0),
                float(unused[i].get("pitch") or 0.0),
            ),
        )
        crop_b = unused.pop(best_i)
        delta = pose_distance(
            float(crop_a.get("yaw") or 0.0),
            float(crop_a.get("pitch") or 0.0),
            float(crop_b.get("yaw") or 0.0),
            float(crop_b.get("pitch") or 0.0),
        )
        pairs.append({
            "crop_a": crop_a.get("crop"),
            "crop_b": crop_b.get("crop"),
            "pose_a": [float(crop_a.get("yaw") or 0.0), float(crop_a.get("pitch") or 0.0)],
            "pose_b": [float(crop_b.get("yaw") or 0.0), float(crop_b.get("pitch") or 0.0)],
            "pose_delta": round(delta, 4),
        })
    for crop_b in unused:
        pairs.append({
            "crop_a": None,
            "crop_b": crop_b.get("crop"),
            "pose_a": None,
            "pose_b": [float(crop_b.get("yaw") or 0.0), float(crop_b.get("pitch") or 0.0)],
            "pose_delta": None,
        })
    return pairs[:limit]


def review_uncertainty(score: float, reason: str = "") -> float:
    """Higher means the pair sits closer to the automatic-merge boundary."""
    dist = abs(float(score) - REVIEW_UNCERTAIN_CENTER)
    value = max(0.0, 1.0 - dist / 0.12)
    raw = str(reason or "")
    if "asnorm_held" in raw:
        value += 0.05
    if "near_strong_merge" in raw:
        value += 0.03
    return round(min(1.0, value), 4)


def cluster_review_pairs(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Most uncertain first, then keep pairs that share an actress consecutive."""
    remaining = sorted(items, key=lambda p: (-float(p.get("uncertainty") or 0.0), int(p["id"])))
    ordered: list[dict[str, Any]] = []
    while remaining:
        current = remaining.pop(0)
        ordered.append(current)
        shared_ids = {int(current["actress_a"]), int(current["actress_b"])}
        cluster: list[dict[str, Any]] = []
        leftover: list[dict[str, Any]] = []
        for pair in remaining:
            if int(pair["actress_a"]) in shared_ids or int(pair["actress_b"]) in shared_ids:
                cluster.append(pair)
                shared_ids.add(int(pair["actress_a"]))
                shared_ids.add(int(pair["actress_b"]))
            else:
                leftover.append(pair)
        cluster.sort(key=lambda p: (-float(p.get("uncertainty") or 0.0), int(p["id"])))
        ordered.extend(cluster)
        remaining = leftover
    return ordered


def clearly_same(score: float) -> bool:
    return float(score) >= CLEARLY_SAME_SCORE


def clearly_different(score: float) -> bool:
    return float(score) <= CLEARLY_DIFFERENT_SCORE


def actress_prototype_matrix(conn: Any, actress_id: int) -> Optional[np.ndarray]:
    stored = load_actress_prototypes(conn, actress_id)
    vecs = []
    for item in stored:
        blob = item.get("embedding")
        if blob:
            vecs.append(_bytes_to_emb(blob))
    if vecs:
        return np.stack(vecs, axis=0)
    rows = conn.execute(
        """
        SELECT embedding FROM face_observations
        WHERE actress_id = ? AND eligible_cross_video = 1 AND embedding IS NOT NULL
        ORDER BY det_score DESC LIMIT 16
        """,
        (actress_id,),
    ).fetchall()
    decoded = [_bytes_to_emb(r["embedding"]) for r in rows if r["embedding"]]
    if not decoded:
        return None
    return np.stack(decoded, axis=0)


def pair_prototype_similarity(conn: Any, actress_a: int, actress_b: int) -> float:
    proto_a = actress_prototype_matrix(conn, actress_a)
    proto_b = actress_prototype_matrix(conn, actress_b)
    if proto_a is None or proto_b is None:
        return 0.0
    best = 0.0
    for vec in proto_a:
        best = max(best, prototype_similarity(vec, proto_b))
    return float(best)


def different_evidence_changed(
    *,
    new_score: float,
    new_evidence: float,
    decision_score: Optional[float],
    decision_evidence: Optional[float],
) -> bool:
    if decision_score is None or decision_evidence is None:
        return False
    base_score = float(decision_score)
    base_evidence = float(decision_evidence)
    return (
        float(new_score) >= base_score + DIFFERENT_RESUGGEST_SCORE_DELTA
        and float(new_evidence) >= base_evidence + DIFFERENT_RESUGGEST_PROTO_DELTA
    )


def refresh_pending_scores_for_actress(conn: Any, actress_id: int) -> int:
    """Re-rank open pairs that touch a merged card using current prototypes."""
    if not _table_exists(conn, "borderline_suggestions"):
        return 0
    rows = conn.execute(
        """
        SELECT id, actress_a, actress_b, score FROM borderline_suggestions
        WHERE status IN ('pending', 'skipped') AND (actress_a = ? OR actress_b = ?)
        """,
        (actress_id, actress_id),
    ).fetchall()
    updated = 0
    for row in rows:
        sim = pair_prototype_similarity(conn, int(row["actress_a"]), int(row["actress_b"]))
        if sim <= 0:
            continue
        old_score = float(row["score"] or 0.0)
        new_score = round(max(old_score, sim), 4)
        if old_score < CLEARLY_SAME_SCORE <= new_score:
            # Raw prototype similarity alone must not make a pair eligible for bulk Same.
            new_score = round(CLEARLY_SAME_SCORE - 0.0001, 4)
        if abs(new_score - float(row["score"] or 0.0)) < 1e-6:
            continue
        conn.execute("UPDATE borderline_suggestions SET score = ? WHERE id = ?", (new_score, int(row["id"])))
        updated += 1
    return updated


# These decisions only change the pair itself, never card ownership or card fields.
PAIR_ONLY_KINDS = ("different", "not_sure")

# Columns that must be kept or reverted together. The first tuple decides whether the group was
# edited later; the second lists everything that moves with it.
_ACTRESS_FIELD_GROUPS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("name", "is_named"), ("name", "is_named")),
    (("is_favorite",), ("is_favorite",)),
    (("notes",), ("notes",)),
    (
        ("cover_asset_rel", "cover_source", "cover_locked"),
        ("cover_asset_rel", "cover_source", "cover_locked"),
    ),
    (
        ("reference_asset_rel", "reference_embedding"),
        (
            "reference_asset_rel", "reference_embedding", "aux_reference_embedding",
            "aux_reference_model_id", "ref_emb_w600k", "ref_emb_adaface",
        ),
    ),
)


def _exclusion_key(row: Any) -> tuple[int, int, str, int]:
    return (int(row["actress_a"]), int(row["actress_b"]), str(row["reason"]), int(row["video_id"] or 0))


def _video_state(row: Any) -> tuple[Optional[int], int]:
    owner = row["primary_actress_id"]
    return (int(owner) if owner is not None else None, int(row["primary_actress_locked"] or 0))


def _snapshot_after(conn: Any, before: dict[str, Any]) -> dict[str, Any]:
    """Record what the decision produced, so undo can tell its own writes from later edits."""
    state = snapshot_identity_state(conn, {int(a) for a in before.get("actress_ids") or []})
    key_cols = ["id"] + [c for keys, _ in _ACTRESS_FIELD_GROUPS for c in keys]
    owners = []
    for video in before.get("videos") or []:
        row = conn.execute(
            "SELECT id, primary_actress_id, primary_actress_locked FROM videos WHERE id = ?",
            (int(video["id"]),),
        ).fetchone()
        if row:
            owners.append(_row_dict(row))
    faces = []
    for obs in before.get("observations") or []:
        row = conn.execute("SELECT actress_id FROM face_observations WHERE id = ?", (int(obs["id"]),)).fetchone()
        if row:
            faces.append([int(obs["id"]), row["actress_id"]])
    return {
        "actresses": [{c: row.get(c) for c in key_cols} for row in state.get("actresses") or []],
        "aliases": state.get("aliases") or [],
        "exclusions": state.get("exclusions") or [],
        "videos": owners,
        "observations": faces,
        "borderline": [[int(b["actress_a"]), int(b["actress_b"])] for b in state.get("borderline") or []],
    }


def snapshot_video_moves(conn: Any, video_ids: list[int], target_actress_id: Optional[int]) -> dict[str, Any]:
    """Snapshot everything a manual primary-actress change on these videos can rewrite."""
    ids: set[int] = {int(target_actress_id)} if target_actress_id is not None else set()
    videos: list[dict[str, Any]] = []
    uncredited_faces: list[dict[str, Any]] = []
    for vid in dict.fromkeys(int(v) for v in video_ids):
        row = conn.execute(
            "SELECT id, primary_actress_id, primary_actress_locked FROM videos WHERE id = ?", (vid,)
        ).fetchone()
        if not row:
            continue
        if row["primary_actress_id"] is not None:
            ids.add(int(row["primary_actress_id"]))
            continue
        # An uncredited video can hand over the faces of whichever card dominates it, or unassigned ones.
        videos.append({**_row_dict(row), "primary_actress_locked": int(row["primary_actress_locked"] or 0)})
        for face in conn.execute(
            "SELECT id, actress_id, video_id, source_kind, source_ref, crop_asset_rel FROM face_observations WHERE video_id = ?",
            (vid,),
        ).fetchall():
            if face["actress_id"] is None:
                uncredited_faces.append(_row_dict(face))
            else:
                ids.add(int(face["actress_id"]))
    state = snapshot_identity_state(conn, ids) or {"actress_ids": []}
    state["videos"] = (state.get("videos") or []) + videos
    state["observations"] = (state.get("observations") or []) + uncredited_faces
    return state


def record_separation_history(
    conn: Any, actress_id: int, before: dict[str, Any], result: dict[str, Any], video_ids: list[int]
) -> Optional[int]:
    created = [int(item["new_actress_id"]) for item in result.get("separated") or []]
    if result.get("new_actress_id"):
        created.append(int(result["new_actress_id"]))
    if not created:
        return None
    before["actress_ids"] = sorted({int(actress_id), *created, *(before.get("actress_ids") or [])})
    return record_review_history(
        conn, kind="flag", snapshot=before, actress_a=int(actress_id), actress_b=created[0], video_ids=video_ids,
    )


def record_review_history(
    conn: Any,
    *,
    kind: str,
    snapshot: dict[str, Any],
    suggestion_id: Optional[int] = None,
    actress_a: Optional[int] = None,
    actress_b: Optional[int] = None,
    video_ids: Optional[list[int]] = None,
    observation_ids: Optional[list[int]] = None,
) -> Optional[int]:
    if not _table_exists(conn, "grouping_review_history"):
        return None
    if kind not in PAIR_ONLY_KINDS:
        snapshot = {**snapshot, "after": _snapshot_after(conn, snapshot)}
    cur = conn.execute(
        """
        INSERT INTO grouping_review_history (
            kind, suggestion_id, actress_a, actress_b, video_ids_json, observation_ids_json,
            snapshot_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            kind,
            suggestion_id,
            actress_a,
            actress_b,
            json.dumps(video_ids or []),
            json.dumps(observation_ids or []),
            json.dumps(snapshot, default=_json_default),
            time.time(),
        ),
    )
    return int(cur.lastrowid)


def list_review_history(conn: Any, *, limit: int = 40) -> list[dict[str, Any]]:
    if not _table_exists(conn, "grouping_review_history"):
        return []
    rows = conn.execute(
        """
        SELECT id, kind, suggestion_id, actress_a, actress_b, video_ids_json,
               observation_ids_json, created_at, reversed_at
        FROM grouping_review_history
        ORDER BY id DESC
        LIMIT ?
        """,
        (int(limit),),
    ).fetchall()
    items = []
    for row in rows:
        items.append({
            "id": int(row["id"]),
            "kind": row["kind"],
            "suggestion_id": row["suggestion_id"],
            "actress_a": row["actress_a"],
            "actress_b": row["actress_b"],
            "video_ids": json.loads(row["video_ids_json"] or "[]"),
            "observation_ids": json.loads(row["observation_ids_json"] or "[]"),
            "created_at": row["created_at"],
            "reversed": row["reversed_at"] is not None,
            "reversed_at": row["reversed_at"],
        })
    return items


def _snapshot_actress(conn: Any, actress_id: int) -> Optional[dict[str, Any]]:
    row = conn.execute("SELECT * FROM actresses WHERE id = ?", (actress_id,)).fetchone()
    return _row_dict(row) if row else None


def snapshot_identity_state(conn: Any, actress_ids: set[int]) -> dict[str, Any]:
    ids = sorted(int(a) for a in actress_ids if a)
    if not ids:
        return {}
    ph = ",".join("?" for _ in ids)
    actresses = [_row_dict(r) for r in conn.execute(f"SELECT * FROM actresses WHERE id IN ({ph})", ids)]
    observations = [
        {
            "id": int(r["id"]),
            "actress_id": r["actress_id"],
            "video_id": int(r["video_id"]),
            "source_kind": r["source_kind"],
            "source_ref": r["source_ref"],
            "crop_asset_rel": r["crop_asset_rel"],
        }
        for r in conn.execute(
            f"SELECT id, actress_id, video_id, source_kind, source_ref, crop_asset_rel FROM face_observations WHERE actress_id IN ({ph})",
            ids,
        )
    ]
    videos = [
        {
            "id": int(r["id"]),
            "primary_actress_id": r["primary_actress_id"],
            "primary_actress_locked": int(r["primary_actress_locked"] or 0),
        }
        for r in conn.execute(
            f"SELECT id, primary_actress_id, primary_actress_locked FROM videos WHERE primary_actress_id IN ({ph})",
            ids,
        )
    ]
    aliases = [
        {"actress_id": int(r["actress_id"]), "alias": r["alias"]}
        for r in conn.execute(f"SELECT actress_id, alias FROM actress_aliases WHERE actress_id IN ({ph})", ids)
    ]
    exclusions = [
        _row_dict(r)
        for r in conn.execute(
            f"SELECT actress_a, actress_b, reason, video_id, created_at FROM actress_exclusions WHERE actress_a IN ({ph}) OR actress_b IN ({ph})",
            ids + ids,
        )
    ]
    appearances = [
        _row_dict(r)
        for r in conn.execute(
            f"SELECT video_id, actress_id, is_primary, confidence, observation_count FROM video_actress_appearances WHERE actress_id IN ({ph})",
            ids,
        )
    ]
    anchors = []
    if _table_exists(conn, "actress_anchor_faces"):
        anchors = [_row_dict(r) for r in conn.execute(f"SELECT * FROM actress_anchor_faces WHERE actress_id IN ({ph})", ids)]
    borderline = []
    if _table_exists(conn, "borderline_suggestions"):
        borderline = [
            _row_dict(r)
            for r in conn.execute(
                f"SELECT * FROM borderline_suggestions WHERE actress_a IN ({ph}) OR actress_b IN ({ph})",
                ids + ids,
            )
        ]
    return {
        "actresses": actresses,
        "observations": observations,
        "videos": videos,
        "aliases": aliases,
        "exclusions": exclusions,
        "appearances": appearances,
        "anchors": anchors,
        "borderline": borderline,
        "actress_ids": ids,
    }


def _group_value(row: Any, cols: tuple[str, ...]) -> tuple[Any, ...]:
    values = []
    for col in cols:
        value = _restore_blob(row[col])
        values.append(bytes(value) if isinstance(value, (bytearray, memoryview)) else value)
    return tuple(values)


def _restore_actress_row(
    conn: Any,
    row: dict[str, Any],
    after: Optional[dict[str, Any]] = None,
    all_before: Optional[list[dict[str, Any]]] = None,
) -> None:
    """Revert one card to `row`, keeping any field group the user edited after the decision."""
    live_row = conn.execute("SELECT * FROM actresses WHERE id = ?", (row["id"],)).fetchone()
    target = {c: _restore_blob(v) for c, v in row.items()}
    if not live_row:
        conn.execute(
            f"INSERT INTO actresses ({', '.join(target)}) VALUES ({', '.join('?' for _ in target)})",
            list(target.values()),
        )
        return
    live = _row_dict(live_row)
    for keys, members in _ACTRESS_FIELD_GROUPS:
        if any(c not in row or c not in live for c in keys):
            continue
        current = _group_value(live, keys)
        if after is not None:
            edited = current != _group_value(after, keys)
        elif keys[0] == "cover_asset_rel" and not live["cover_locked"]:
            edited = False  # An unlocked cover may be one the decision picked automatically.
        else:
            # Histories saved before "after" existed: a decision can only write values that one of
            # the snapshotted cards already had, so any other value came from the user.
            edited = all(current != _group_value(old, keys) for old in all_before or [row])
        if edited:
            target.update({c: live[c] for c in members if c in target and c in live})
    if "updated_at" in target:
        target["updated_at"] = time.time()
    cols = [c for c in target if c != "id"]
    conn.execute(
        f"UPDATE actresses SET {', '.join(f'{c} = ?' for c in cols)} WHERE id = ?",
        [target[c] for c in cols] + [row["id"]],
    )


def _restore_video_faces(conn: Any, video_id: int, saved: list[dict[str, Any]], involved_ids: set[int]) -> None:
    """Give one video's faces back to their earlier cards, following a rescan that replaced the rows."""
    free = {
        int(r["id"]): r
        for r in conn.execute(
            "SELECT id, actress_id, source_kind, source_ref, crop_asset_rel FROM face_observations WHERE video_id = ?",
            (video_id,),
        ).fetchall()
    }
    pairs: list[tuple[dict[str, Any], Any]] = []
    missing: list[dict[str, Any]] = []
    for obs in saved:
        row = free.pop(int(obs["id"]), None)
        if row is not None:
            pairs.append((obs, row))
        else:
            missing.append(obs)
    unmatched: list[dict[str, Any]] = []
    for obs in missing:
        keys = [k for k in ("source_kind", "source_ref", "crop_asset_rel") if obs.get(k)]
        row = None
        if obs.get("source_ref") or obs.get("crop_asset_rel"):
            row = next((r for r in free.values() if all(r[k] == obs[k] for k in keys)), None)
        if row is not None:
            pairs.append((obs, free.pop(int(row["id"]))))
        else:
            unmatched.append(obs)
    for obs, row in pairs:
        # A face that has since gone to an unrelated card stays there.
        if row["actress_id"] is None or int(row["actress_id"]) in involved_ids:
            conn.execute("UPDATE face_observations SET actress_id = ? WHERE id = ?", (obs.get("actress_id"), int(row["id"])))
    if not unmatched:
        return
    owners = {o.get("actress_id") for o in saved}
    rest = [
        r for r in free.values()
        if r["actress_id"] is not None and int(r["actress_id"]) in involved_ids and r["source_kind"] != "reference"
    ]
    if not rest and len(free) == 1:
        rest = [r for r in free.values() if r["actress_id"] is None]
    if not rest:
        return
    if len(owners) == 1:
        owner = next(iter(owners))
        for row in rest:
            conn.execute("UPDATE face_observations SET actress_id = ? WHERE id = ?", (owner, int(row["id"])))
    elif not {o.get("actress_id") for o in unmatched} <= {r["actress_id"] for r in rest}:
        raise ValueError(
            "A video with both of these people was scanned again after this decision, so undo cannot tell their faces apart."
        )


def restore_identity_state(conn: Any, snapshot: dict[str, Any]) -> None:
    ids = [int(a) for a in snapshot.get("actress_ids") or []]
    involved_ids = set(ids)
    after = snapshot.get("after")
    after_rows = {int(r["id"]): r for r in (after or {}).get("actresses") or []}
    after_videos = {int(v["id"]): v for v in (after or {}).get("videos") or []}
    before_rows = snapshot.get("actresses") or []
    later_aliases: list[tuple[int, str]] = []
    removed_aliases: set[tuple[int, str]] = set()
    later_exclusions: list[dict[str, Any]] = []
    removed_exclusions: set[tuple[int, int, str, int]] = set()
    if after is not None:
        current = snapshot_identity_state(conn, set(ids))
        live_alias_keys = {(int(r["actress_id"]), str(r["alias"])) for r in current.get("aliases") or []}
        after_alias_keys = {(int(r["actress_id"]), str(r["alias"])) for r in after.get("aliases") or []}
        later_aliases = sorted(live_alias_keys - after_alias_keys)
        removed_aliases = after_alias_keys - live_alias_keys
        live_exclusions = {_exclusion_key(r): r for r in current.get("exclusions") or []}
        after_exclusion_keys = {_exclusion_key(r) for r in after.get("exclusions") or []}
        later_exclusions = [r for k, r in live_exclusions.items() if k not in after_exclusion_keys]
        removed_exclusions = after_exclusion_keys - set(live_exclusions)
    for row in before_rows:
        _restore_actress_row(conn, row, after_rows.get(int(row["id"])), before_rows)
        involved_ids.add(int(row["id"]))
    # Videos the decision left alone but the user moved afterwards keep their current faces.
    moved_later: set[int] = set()
    for video in snapshot.get("videos") or []:
        done = after_videos.get(int(video["id"]))
        if not done or _video_state(done) != _video_state(video):
            continue
        live = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (int(video["id"]),)).fetchone()
        if live and live["primary_actress_id"] != done["primary_actress_id"]:
            moved_later.add(int(video["id"]))
    live_appearances: list[dict[str, Any]] = []
    live_anchors: list[dict[str, Any]] = []
    if after is not None:
        snapshot_videos = {int(a["video_id"]) for a in snapshot.get("appearances") or []}
        snapshot_videos |= {int(o["video_id"]) for o in snapshot.get("observations") or []}
        live_appearances = [
            r for r in current.get("appearances") or []
            if int(r["video_id"]) in moved_later or int(r["video_id"]) not in snapshot_videos
        ]
        live_anchors = current.get("anchors") or []
    faces_by_video: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for obs in snapshot.get("observations") or []:
        faces_by_video[int(obs["video_id"])].append(obs)
    after_faces = {int(i): owner for i, owner in (after or {}).get("observations") or []}
    for vid, saved in faces_by_video.items():
        if vid in moved_later:
            continue
        if after_faces and all(after_faces.get(int(o["id"]), -1) == o.get("actress_id") for o in saved):
            continue  # The decision did not move any face here.
        _restore_video_faces(conn, vid, saved, involved_ids)
    now = time.time()
    for video in snapshot.get("videos") or []:
        done = after_videos.get(int(video["id"]))
        if done and _video_state(done) == _video_state(video):
            continue  # The decision did not touch this video, so neither should undo.
        conn.execute(
            "UPDATE videos SET primary_actress_id = ?, primary_actress_locked = ?, updated_at = ? WHERE id = ?",
            (video.get("primary_actress_id"), int(video.get("primary_actress_locked") or 0), now, int(video["id"])),
        )
    if ids:
        ph = ",".join("?" for _ in ids)
        conn.execute(f"DELETE FROM actress_aliases WHERE actress_id IN ({ph})", ids)
        conn.execute(
            f"DELETE FROM actress_exclusions WHERE actress_a IN ({ph}) OR actress_b IN ({ph})",
            ids + ids,
        )
        conn.execute(f"DELETE FROM video_actress_appearances WHERE actress_id IN ({ph})", ids)
        if _table_exists(conn, "actress_anchor_faces"):
            conn.execute(f"DELETE FROM actress_anchor_faces WHERE actress_id IN ({ph})", ids)
        if _table_exists(conn, "actress_prototypes"):
            conn.execute(f"DELETE FROM actress_prototypes WHERE actress_id IN ({ph})", ids)
    for alias in snapshot.get("aliases") or []:
        if (int(alias["actress_id"]), str(alias["alias"])) in removed_aliases:
            continue
        conn.execute(
            "INSERT OR IGNORE INTO actress_aliases (actress_id, alias) VALUES (?, ?)",
            (alias["actress_id"], alias["alias"]),
        )
    for actress_id, alias_text in later_aliases:
        conn.execute(
            "INSERT OR IGNORE INTO actress_aliases (actress_id, alias) SELECT id, ? FROM actresses WHERE id = ?",
            (alias_text, actress_id),
        )
    known_ids = {int(r["id"]) for r in conn.execute("SELECT id FROM actresses")}
    for excl in (snapshot.get("exclusions") or []) + later_exclusions:
        if _exclusion_key(excl) in removed_exclusions:
            continue
        if int(excl["actress_a"]) not in known_ids or int(excl["actress_b"]) not in known_ids:
            continue
        conn.execute(
            "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, ?, ?, ?)",
            (excl["actress_a"], excl["actress_b"], excl["reason"], excl.get("video_id"), excl.get("created_at") or now),
        )
    kept_appearances = [
        a for a in snapshot.get("appearances") or [] if int(a["video_id"]) not in moved_later
    ]
    for app in kept_appearances + live_appearances:
        if int(app["actress_id"]) not in known_ids:
            continue
        conn.execute(
            """
            INSERT OR REPLACE INTO video_actress_appearances
                (video_id, actress_id, is_primary, confidence, observation_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (app["video_id"], app["actress_id"], app["is_primary"], app["confidence"], app["observation_count"]),
        )
    if _table_exists(conn, "actress_anchor_faces"):
        # Pins added after the decision stay when their face still belongs to the same card.
        later_anchors = []
        for anchor in live_anchors:
            owner = conn.execute(
                "SELECT actress_id FROM face_observations WHERE id = ?", (anchor.get("observation_id"),)
            ).fetchone()
            if owner and owner["actress_id"] == anchor["actress_id"]:
                later_anchors.append(anchor)
        for anchor in (snapshot.get("anchors") or []) + later_anchors:
            obs_id = anchor.get("observation_id")
            if obs_id is not None:
                live_obs = conn.execute("SELECT id FROM face_observations WHERE id = ?", (int(obs_id),)).fetchone()
                if not live_obs:
                    continue
            cols = [k for k in anchor.keys() if k != "id"]
            conn.execute(
                f"INSERT OR IGNORE INTO actress_anchor_faces ({', '.join(['id'] + cols)}) VALUES ({', '.join('?' for _ in range(len(cols) + 1))})",
                [anchor.get("id")] + [_restore_blob(anchor[c]) for c in cols],
            )
    if _table_exists(conn, "borderline_suggestions"):
        later_pairs: list[dict[str, Any]] = []
        if after is not None and "borderline" in after:
            after_pairs = {(int(a), int(b)) for a, b in after["borderline"]}
            later_pairs = [
                p for p in current.get("borderline") or []
                if (int(p["actress_a"]), int(p["actress_b"])) not in after_pairs
            ]
        if ids:
            ph_b = ",".join("?" for _ in ids)
            # Clear any rows remapped onto winner/involved cards so undo does not leave phantom duplicates.
            conn.execute(
                f"DELETE FROM borderline_suggestions WHERE actress_a IN ({ph_b}) OR actress_b IN ({ph_b})",
                ids + ids,
            )
        bl_cols = {r[1] for r in conn.execute("PRAGMA table_info(borderline_suggestions)").fetchall()}
        has_decision_cols = "decision_score" in bl_cols and "decision_evidence" in bl_cols
        for row in snapshot.get("borderline") or []:
            conn.execute(
                """
                INSERT INTO borderline_suggestions
                    (id, actress_a, actress_b, score, reason, status, crop_a, crop_b, created_at, resolved_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(actress_a, actress_b) DO UPDATE SET
                    score = excluded.score, reason = excluded.reason, status = excluded.status,
                    crop_a = excluded.crop_a, crop_b = excluded.crop_b, resolved_at = excluded.resolved_at
                """,
                (
                    row.get("id"), row["actress_a"], row["actress_b"], row["score"], row["reason"],
                    row["status"], row.get("crop_a"), row.get("crop_b"), row.get("created_at"), row.get("resolved_at"),
                ),
            )
            if has_decision_cols:
                conn.execute(
                    "UPDATE borderline_suggestions SET decision_score = ?, decision_evidence = ? WHERE actress_a = ? AND actress_b = ?",
                    (row.get("decision_score"), row.get("decision_evidence"), row["actress_a"], row["actress_b"]),
                )
        # Matches suggested after the decision stay while both cards exist.
        for pair in later_pairs:
            if int(pair["actress_a"]) not in known_ids or int(pair["actress_b"]) not in known_ids:
                continue
            conn.execute(
                f"INSERT OR IGNORE INTO borderline_suggestions ({', '.join(pair)}) VALUES ({', '.join('?' for _ in pair)})",
                [_restore_blob(v) for v in pair.values()],
            )
    # Drop actress cards created after the snapshot that are now empty leftovers.
    live_ids = {int(r["id"]) for r in conn.execute("SELECT id FROM actresses")}
    kept = {int(r["id"]) for r in snapshot.get("actresses") or []}
    for aid in ids:
        if aid in live_ids and aid not in kept:
            still_used = conn.execute(
                "SELECT 1 FROM videos WHERE primary_actress_id = ? UNION SELECT 1 FROM face_observations WHERE actress_id = ? LIMIT 1",
                (aid, aid),
            ).fetchone()
            if not still_used:
                conn.execute("DELETE FROM actresses WHERE id = ?", (aid,))


def snapshot_suggestion(conn: Any, suggestion_id: int) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM borderline_suggestions WHERE id = ?", (suggestion_id,)).fetchone()
    if not row:
        raise KeyError("Suggested merge not found")
    a, b = int(row["actress_a"]), int(row["actress_b"])
    state = snapshot_identity_state(conn, {a, b})
    state["suggestion"] = _row_dict(row)
    return state


def resolve_review_with_history(
    conn: Any,
    suggestion_id: int,
    action: str,
    **kwargs: Any,
) -> dict[str, Any]:
    before = snapshot_suggestion(conn, suggestion_id) if action in ("same_person", "different", "skip") else None
    if action == "different":
        row = conn.execute("SELECT actress_a, actress_b, score FROM borderline_suggestions WHERE id = ?", (suggestion_id,)).fetchone()
        evidence = pair_prototype_similarity(conn, int(row["actress_a"]), int(row["actress_b"])) if row else 0.0
    else:
        evidence = None
        row = None
    result = resolve_borderline_suggestion(conn, suggestion_id, action, **kwargs)
    if action == "different" and row is not None:
        try:
            conn.execute(
                "UPDATE borderline_suggestions SET decision_score = ?, decision_evidence = ? WHERE id = ?",
                (float(row["score"] or 0.0), float(evidence or 0.0), suggestion_id),
            )
        except Exception:
            pass
    if action == "same_person" and bool((result.get("merge") or {}).get("merged")):
        winner = int((result.get("merge") or {}).get("winner_id") or result.get("actress_a"))
        refresh_pending_scores_for_actress(conn, winner)
    if before is not None:
        history_id = record_review_history(
            conn,
            kind={"same_person": "same", "different": "different", "skip": "not_sure"}[action],
            snapshot=before,
            suggestion_id=suggestion_id,
            actress_a=int(before["suggestion"]["actress_a"]),
            actress_b=int(before["suggestion"]["actress_b"]),
        )
        result["history_id"] = history_id
        result["undo"] = True
    return result


def bulk_resolve_reviews(
    conn: Any,
    items: list[dict[str, Any]],
    *,
    confirm: bool,
    filter_male_costars: bool = True,
) -> dict[str, Any]:
    if not confirm:
        raise ValueError("Confirm the bulk review before applying it.")
    if not items:
        raise ValueError("Select at least one pair.")
    # Check what the user actually saw before the first merge changes any revision.
    for item in items:
        seen = list_borderline_suggestions(
            conn, skipped=bool(item.get("from_skipped")), suggestion_id=int(item["id"]),
        )
        if not seen:
            raise ValueError("A selected pair is no longer available. Reload before deciding.")
        if item.get("expected_revision") and seen[0].get("revision") != item["expected_revision"]:
            raise ValueError("The match changed. Check the refreshed pair before deciding.")
    results: list[dict[str, Any]] = []
    absorbed_into: dict[int, int] = {}

    def survivor(actress_id: int) -> int:
        while actress_id in absorbed_into:
            actress_id = absorbed_into[actress_id]
        return actress_id

    for item in items:
        suggestion_id = int(item["id"])
        action = str(item.get("action") or "").strip()
        current = list_borderline_suggestions(
            conn,
            skipped=bool(item.get("from_skipped")),
            suggestion_id=suggestion_id,
        )
        if not current:
            if results and action == "same_person":
                results.append({"id": suggestion_id, "skipped": True, "reason": "pair_absorbed"})
                continue
            raise ValueError("A selected pair is no longer available. Reload before deciding.")
        pair = current[0]
        live_pair = (int(pair["actress_a"]), int(pair["actress_b"]))
        expected_revision = item.get("expected_revision")
        expected_pair = tuple(int(x) for x in item.get("expected_pair") or live_pair)
        # An earlier Same in this batch may have replaced one of these cards with its survivor.
        remapped = tuple(sorted(survivor(a) for a in expected_pair)) if absorbed_into else expected_pair
        winner_id = item.get("winner_id")
        if absorbed_into and winner_id is not None:
            winner_id = survivor(int(winner_id))
        if expected_revision and pair.get("revision") != expected_revision:
            if results and remapped == live_pair:
                expected_revision = pair.get("revision")
            else:
                raise ValueError("The match changed. Check the refreshed pair before deciding.")
        score = float(pair["score"])
        if action == "same_person" and not clearly_same(score):
            raise ValueError("Bulk accept only includes clearly same pairs.")
        if action == "different" and not clearly_different(score):
            raise ValueError("Bulk accept only includes clearly different pairs.")
        if action not in ("same_person", "different"):
            raise ValueError("Bulk review only accepts Same or Different.")
        named_a = bool(pair.get("named_a") or pair.get("is_named_a"))
        named_b = bool(pair.get("named_b") or pair.get("is_named_b"))
        name_a = str(pair.get("name_a") or "")
        name_b = str(pair.get("name_b") or "")
        if action == "same_person" and named_a and named_b and name_a and name_b and name_a != name_b:
            if winner_id not in live_pair:
                if remapped != expected_pair:
                    # The name conflict only exists because of an earlier merge in this batch.
                    results.append({"id": suggestion_id, "skipped": True, "reason": "needs_name_choice"})
                    continue
                raise ValueError("Choose which name to keep before bulk-accepting two named cards.")
        elif not (named_a and named_b):
            winner_id = None
        resolved = resolve_review_with_history(
            conn,
            suggestion_id,
            action,
            expected_pair=remapped,
            expected_revision=expected_revision,
            winner_id=winner_id if action == "same_person" else None,
            from_skipped=bool(item.get("from_skipped")),
            filter_male_costars=filter_male_costars,
        )
        merge = resolved.get("merge") or {}
        if merge.get("merged"):
            absorbed_into[int(merge["absorbed_id"])] = int(merge["winner_id"])
        results.append(resolved)
    return {"resolved": results, "count": sum(1 for r in results if not r.get("skipped"))}


def _undo_pair_decision(conn: Any, snapshot: dict[str, Any]) -> None:
    """Reopen a Different or Not sure pair without touching either card."""
    suggestion = snapshot.get("suggestion") or {}
    a, b = int(suggestion.get("actress_a") or 0), int(suggestion.get("actress_b") or 0)
    live = conn.execute(
        """
        SELECT s.id FROM borderline_suggestions s
        JOIN actresses x ON x.id = s.actress_a
        JOIN actresses y ON y.id = s.actress_b
        WHERE s.id = ? AND s.actress_a = ? AND s.actress_b = ?
        """,
        (suggestion.get("id"), a, b),
    ).fetchone()
    if not live:
        raise ValueError("These cards changed after this decision. Undo later edits first.")
    pair_key = (*_canon_pair(a, b), "manual_separation", 0)
    if pair_key not in {_exclusion_key(r) for r in snapshot.get("exclusions") or []}:
        conn.execute(
            "DELETE FROM actress_exclusions WHERE actress_a = ? AND actress_b = ? AND reason = ? AND video_id = ?",
            pair_key,
        )
    cols = [c for c in ("status", "reason", "resolved_at", "decision_score", "decision_evidence") if c in suggestion]
    conn.execute(
        f"UPDATE borderline_suggestions SET {', '.join(f'{c} = ?' for c in cols)} WHERE id = ?",
        [suggestion[c] for c in cols] + [suggestion["id"]],
    )


def _history_card_ids(row: Any) -> set[int]:
    ids = {int(row["actress_a"] or 0), int(row["actress_b"] or 0)}
    if str(row["kind"] or "") not in PAIR_ONLY_KINDS:
        ids |= {int(a) for a in json.loads(row["snapshot_json"] or "{}").get("actress_ids") or []}
    return ids - {0}


def undo_review_history(conn: Any, history_id: Optional[int] = None) -> dict[str, Any]:
    if not _table_exists(conn, "grouping_review_history"):
        raise ValueError("Review history is not available.")
    if history_id is None:
        row = conn.execute(
            "SELECT * FROM grouping_review_history WHERE reversed_at IS NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
    else:
        row = conn.execute("SELECT * FROM grouping_review_history WHERE id = ?", (int(history_id),)).fetchone()
    if not row:
        raise KeyError("No review decision is available to undo.")
    if row["reversed_at"] is not None:
        raise ValueError("That decision was already reversed.")
    involved = _history_card_ids(row)
    later = conn.execute(
        """
        SELECT id, kind, actress_a, actress_b, snapshot_json FROM grouping_review_history
        WHERE reversed_at IS NULL AND id > ?
        """,
        (int(row["id"]),),
    ).fetchall()
    for later_row in later:
        if involved & _history_card_ids(later_row):
            raise ValueError("Reverse the newer decision on these cards first.")
    snapshot = json.loads(row["snapshot_json"])
    pair_only = str(row["kind"] or "") in PAIR_ONLY_KINDS
    if pair_only:
        _undo_pair_decision(conn, snapshot)
    else:
        snap_ids = {int(a) for a in snapshot.get("actress_ids") or []}
        after = snapshot.get("after")
        after_videos = {int(v["id"]): v for v in (after or {}).get("videos") or []}
        for card in (after or {}).get("actresses") or []:
            if conn.execute("SELECT 1 FROM actresses WHERE id = ?", (int(card["id"]),)).fetchone():
                continue
            if _table_exists(conn, "grouping_merge_events") and conn.execute(
                "SELECT 1 FROM grouping_merge_events WHERE absorbed_id = ? AND created_at >= ?",
                (int(card["id"]), float(row["created_at"])),
            ).fetchone():
                raise ValueError("One of these cards was merged into another card after this decision.")
        for video in snapshot.get("videos") or []:
            live = conn.execute(
                "SELECT primary_actress_id, primary_actress_locked FROM videos WHERE id = ?",
                (int(video["id"]),),
            ).fetchone()
            if not live:
                continue
            if live["primary_actress_id"] is None:
                done = after_videos.get(int(video["id"]))
                if (
                    done is not None and live["primary_actress_locked"]
                    and _video_state(done) != _video_state(video) and _video_state(done)[0] is not None
                ):
                    raise ValueError("These cards changed after this decision. Undo later edits first.")
                continue
            owner = int(live["primary_actress_id"])
            done = after_videos.get(int(video["id"]))
            if done is not None:
                moved_later = _video_state(done) != _video_state(video) and owner != _video_state(done)[0]
            else:
                moved_later = owner not in snap_ids
            if moved_later:
                raise ValueError("These cards changed after this decision. Undo later edits first.")
        restore_identity_state(conn, snapshot)
    suggestion = snapshot.get("suggestion")
    if suggestion and not pair_only:
        conn.execute(
            """
            UPDATE borderline_suggestions
            SET status = ?, reason = ?, score = ?, crop_a = ?, crop_b = ?, resolved_at = ?, created_at = ?
            WHERE id = ?
            """,
            (
                suggestion.get("status") or "pending",
                suggestion.get("reason"),
                suggestion.get("score"),
                suggestion.get("crop_a"),
                suggestion.get("crop_b"),
                suggestion.get("resolved_at"),
                suggestion.get("created_at"),
                suggestion.get("id"),
            ),
        )
    conn.execute(
        "UPDATE grouping_review_history SET reversed_at = ? WHERE id = ?",
        (time.time(), int(row["id"])),
    )
    return {
        "undone": True,
        "history_id": int(row["id"]),
        "kind": row["kind"],
        "suggestion_id": row["suggestion_id"],
    }


def video_face_crops(conn: Any, video_ids: list[int]) -> dict[int, list[dict[str, Any]]]:
    if not video_ids:
        return {}
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for start in range(0, len(video_ids), 400):
        chunk = video_ids[start:start + 400]
        ph = ",".join("?" for _ in chunk)
        for row in conn.execute(
            f"""
            SELECT id, video_id, actress_id, crop_asset_rel, pose_yaw, pose_pitch, det_score
            FROM face_observations
            WHERE video_id IN ({ph}) AND crop_asset_rel IS NOT NULL AND crop_asset_rel != ''
              AND source_kind != 'reference'
            ORDER BY video_id, det_score DESC, id
            """,
            chunk,
        ):
            out[int(row["video_id"])].append({
                "observation_id": int(row["id"]),
                "actress_id": int(row["actress_id"]) if row["actress_id"] is not None else None,
                "crop_asset_rel": row["crop_asset_rel"],
                "pose_yaw": float(row["pose_yaw"] or 0.0),
                "pose_pitch": float(row["pose_pitch"] or 0.0),
                "det_score": float(row["det_score"] or 0.0),
            })
    return out


def grouping_reason_for_video(conn: Any, actress_id: int, video: dict[str, Any]) -> dict[str, Any]:
    crop = video.get("centroid_crop_rel")
    rule = "primary_assignment"
    label = "Assigned as this actress's primary card"
    event = None
    if _table_exists(conn, "grouping_merge_events"):
        event = conn.execute(
            """
            SELECT rule, score, created_at FROM grouping_merge_events
            WHERE winner_id = ? OR absorbed_id = ?
            ORDER BY created_at DESC, id DESC LIMIT 1
            """,
            (actress_id, actress_id),
        ).fetchone()
    if event:
        rule = str(event["rule"] or rule)
        label = f"Linked by {rule.replace('_', ' ')}"
    matched = None
    if crop:
        obs = conn.execute(
            """
            SELECT id, crop_asset_rel FROM face_observations
            WHERE video_id = ? AND crop_asset_rel = ? LIMIT 1
            """,
            (int(video["id"]), crop),
        ).fetchone()
        if obs:
            matched = {"observation_id": int(obs["id"]), "crop_asset_rel": obs["crop_asset_rel"]}
    return {
        "group_rule": rule,
        "group_rule_label": label,
        "matched_crop": crop,
        "matched_face": matched,
        "match_score": video.get("centroid_sim"),
    }


def rank_move_targets(conn: Any, actress_id: int, video_id: int, *, limit: int = 8) -> list[dict[str, Any]]:
    src = conn.execute(
        """
        SELECT embedding FROM face_observations
        WHERE video_id = ? AND actress_id = ? AND embedding IS NOT NULL
        ORDER BY det_score DESC LIMIT 1
        """,
        (video_id, actress_id),
    ).fetchone()
    if not src:
        return []
    query = _bytes_to_emb(src["embedding"])
    rows = conn.execute(
        "SELECT id, name, is_named FROM actresses WHERE id != ? ORDER BY is_named DESC, id ASC",
        (actress_id,),
    ).fetchall()
    ranked = []
    for row in rows:
        proto = actress_prototype_matrix(conn, int(row["id"]))
        if proto is None:
            continue
        score = prototype_similarity(query, proto)
        ranked.append({
            "actress_id": int(row["id"]),
            "name": row["name"] or f"Unidentified #{row['id']}",
            "is_named": bool(row["is_named"]),
            "score": round(float(score), 4),
        })
    ranked.sort(key=lambda item: (-item["score"], item["actress_id"]))
    return ranked[:limit]


def _move_videos_to_actress(
    conn: Any,
    actress_id: int,
    video_ids: list[int],
    target_id: int,
    *,
    filter_male_costars: bool,
) -> dict[str, Any]:
    if int(target_id) == int(actress_id):
        raise ValueError("Choose a different actress to move these videos.")
    target = conn.execute("SELECT id FROM actresses WHERE id = ?", (int(target_id),)).fetchone()
    if not target:
        raise KeyError("Target actress not found")
    now = time.time()
    moved = []
    for vid in video_ids:
        belongs = conn.execute(
            "SELECT 1 FROM videos WHERE id = ? AND primary_actress_id = ?",
            (vid, actress_id),
        ).fetchone()
        if not belongs:
            continue
        conn.execute(
            "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'",
            (int(target_id), vid, actress_id),
        )
        conn.execute(
            "UPDATE videos SET primary_actress_id = ?, primary_actress_locked = 1, updated_at = ? WHERE id = ?",
            (int(target_id), now, vid),
        )
        _transfer_frame_exclusions(conn, vid, actress_id, int(target_id), now)
        moved.append(vid)
    if not moved:
        raise ValueError("None of the selected videos belong to this actress.")
    conn.execute(
        "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', 0, ?)",
        (*_canon_pair(actress_id, int(target_id)), now),
    )
    rep_vid = _find_representative_video_for_actress(conn, actress_id, set(moved))
    _record_manual_separation_feedback(conn, actress_id, int(target_id), rep_vid, moved[0], now)
    _refresh_cover_if_removed(conn, actress_id, now)
    _invalidate_actress_derived_state(conn, {actress_id, int(target_id)})
    _recompute_primary_actresses(
        conn,
        filter_male_costars=filter_male_costars,
        video_ids=set(moved),
        actress_ids={actress_id, int(target_id)},
    )
    return {"moved_count": len(moved), "video_ids": moved, "target_actress_id": int(target_id)}


def _make_named_actress_from_videos(
    conn: Any,
    actress_id: int,
    video_ids: list[int],
    *,
    name: Optional[str],
    filter_male_costars: bool,
) -> dict[str, Any]:
    now = time.time()
    cover = None
    owned = []
    for vid in video_ids:
        row = conn.execute(
            "SELECT crop_asset_rel FROM face_observations WHERE video_id = ? AND actress_id = ? AND crop_asset_rel IS NOT NULL LIMIT 1",
            (vid, actress_id),
        ).fetchone()
        belongs = conn.execute(
            "SELECT 1 FROM videos WHERE id = ? AND primary_actress_id = ?",
            (vid, actress_id),
        ).fetchone()
        if belongs:
            owned.append(vid)
            if cover is None and row:
                cover = row["crop_asset_rel"]
    if not owned:
        raise ValueError("None of the selected videos belong to this actress.")
    cleaned = (name or "").strip() or None
    cur = conn.execute(
        """
        INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, created_at, updated_at)
        VALUES (?, ?, 0, ?, 'scan', 0, ?, ?)
        """,
        (cleaned, int(bool(cleaned)), cover, now, now),
    )
    new_aid = int(cur.lastrowid)
    for vid in owned:
        conn.execute(
            "UPDATE face_observations SET actress_id = ? WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'",
            (new_aid, vid, actress_id),
        )
        conn.execute(
            "UPDATE videos SET primary_actress_id = ?, primary_actress_locked = 0, updated_at = ? WHERE id = ?",
            (new_aid, now, vid),
        )
        _transfer_frame_exclusions(conn, vid, actress_id, new_aid, now)
    conn.execute(
        "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', 0, ?)",
        (*_canon_pair(actress_id, new_aid), now),
    )
    rep_vid = _find_representative_video_for_actress(conn, actress_id, set(owned))
    _record_manual_separation_feedback(conn, actress_id, new_aid, rep_vid, owned[0], now)
    _refresh_cover_if_removed(conn, actress_id, now)
    _invalidate_actress_derived_state(conn, {actress_id, new_aid})
    _recompute_primary_actresses(
        conn,
        filter_male_costars=filter_male_costars,
        video_ids=set(owned),
        actress_ids={actress_id, new_aid},
    )
    return {"new_actress_id": new_aid, "video_ids": owned, "name": cleaned}


def find_propagation_candidates(
    conn: Any,
    actress_id: int,
    flagged_video_ids: list[int],
    *,
    flagged_observation_id: Optional[int] = None,
) -> list[dict[str, Any]]:
    if flagged_observation_id:
        src = conn.execute(
            "SELECT embedding, video_id FROM face_observations WHERE id = ?",
            (flagged_observation_id,),
        ).fetchone()
    else:
        src = conn.execute(
            """
            SELECT embedding, video_id FROM face_observations
            WHERE video_id = ? AND actress_id = ? AND embedding IS NOT NULL
            ORDER BY det_score DESC LIMIT 1
            """,
            (flagged_video_ids[0], actress_id),
        ).fetchone() if flagged_video_ids else None
    if not src or not src["embedding"]:
        return []
    query = _bytes_to_emb(src["embedding"])
    skip = set(int(v) for v in flagged_video_ids)
    rows = conn.execute(
        """
        SELECT fo.id, fo.video_id, fo.embedding, fo.crop_asset_rel, v.title, v.filename
        FROM face_observations fo
        JOIN videos v ON v.id = fo.video_id
        WHERE fo.actress_id = ? AND fo.embedding IS NOT NULL AND v.primary_actress_id = ?
          AND v.probe_status = 'ok' AND v.is_missing = 0
        """,
        (actress_id, actress_id),
    ).fetchall()
    best: dict[int, dict[str, Any]] = {}
    for row in rows:
        vid = int(row["video_id"])
        if vid in skip:
            continue
        sim = float(np.dot(query, _bytes_to_emb(row["embedding"])))
        prev = best.get(vid)
        if prev is None or sim > prev["score"]:
            best[vid] = {
                "video_id": vid,
                "title": row["title"] or row["filename"],
                "crop_asset_rel": row["crop_asset_rel"],
                "observation_id": int(row["id"]),
                "score": round(sim, 4),
            }
    items = [item for item in best.values() if item["score"] >= PROPAGATION_COS]
    items.sort(key=lambda item: (-item["score"], item["video_id"]))
    return items


def flag_actress_videos(
    conn: Any,
    actress_id: int,
    video_ids: list[int],
    action: str,
    *,
    target_actress_id: Optional[int] = None,
    new_name: Optional[str] = None,
    filter_male_costars: bool = True,
) -> dict[str, Any]:
    arow = conn.execute("SELECT id FROM actresses WHERE id = ?", (actress_id,)).fetchone()
    if not arow:
        raise KeyError("Actress not found")
    ids = list(dict.fromkeys(int(v) for v in video_ids if v is not None))
    if not ids:
        raise ValueError("Select at least one video.")
    before = snapshot_identity_state(conn, {actress_id} | ({int(target_actress_id)} if target_actress_id else set()))
    src_obs = conn.execute(
        "SELECT id FROM face_observations WHERE video_id = ? AND actress_id = ? AND embedding IS NOT NULL ORDER BY det_score DESC LIMIT 1",
        (ids[0], actress_id),
    ).fetchone()
    src_obs_id = int(src_obs["id"]) if src_obs else None
    if action == "not_this_person":
        if len(ids) == 1:
            result = separate_video_from_actress(conn, actress_id, ids[0], filter_male_costars=filter_male_costars)
        else:
            result = separate_videos_from_actress(conn, actress_id, ids, filter_male_costars=filter_male_costars)
        kind = "flag"
    elif action == "move":
        if not target_actress_id:
            raise ValueError("Choose an actress to move these videos to.")
        result = _move_videos_to_actress(
            conn, actress_id, ids, int(target_actress_id), filter_male_costars=filter_male_costars,
        )
        kind = "move"
    elif action == "new_actress":
        result = _make_named_actress_from_videos(
            conn, actress_id, ids, name=new_name, filter_male_costars=filter_male_costars,
        )
        kind = "new_actress"
        before["actress_ids"] = sorted(set(before.get("actress_ids") or []) | {int(result["new_actress_id"])})
    else:
        raise ValueError("Unknown flag action.")
    after_ids = set(before.get("actress_ids") or [actress_id])
    if result.get("new_actress_id"):
        after_ids.add(int(result["new_actress_id"]))
    for item in result.get("separated") or []:
        after_ids.add(int(item["new_actress_id"]))
    before["actress_ids"] = sorted(after_ids)
    history_id = record_review_history(
        conn,
        kind=kind,
        snapshot=before,
        actress_a=actress_id,
        actress_b=result.get("target_actress_id") or result.get("new_actress_id"),
        video_ids=ids,
    )
    propagation = find_propagation_candidates(conn, actress_id, ids, flagged_observation_id=src_obs_id)
    result.update({
        "history_id": history_id,
        "undo": True,
        "also_likely_wrong": propagation,
        "learning_recorded": True,
        "action": action,
    })
    return result


def flag_face_observation(
    conn: Any,
    actress_id: int,
    observation_id: int,
    action: str,
    *,
    target_actress_id: Optional[int] = None,
    new_name: Optional[str] = None,
    filter_male_costars: bool = True,
) -> dict[str, Any]:
    if action not in ("move", "not_this_person", "new_actress"):
        raise ValueError("Unknown flag action.")
    obs = conn.execute("SELECT * FROM face_observations WHERE id = ?", (observation_id,)).fetchone()
    if not obs:
        raise KeyError("Face observation not found")
    if int(obs["actress_id"] or 0) != int(actress_id):
        raise ValueError("That face is not assigned to this actress.")
    dest_target: Optional[int] = None
    if action == "move":
        if not target_actress_id:
            raise ValueError("Choose an actress to move this face to.")
        dest_target = int(target_actress_id)
        if dest_target == int(actress_id):
            raise ValueError("Choose a different actress to move this face to.")
        if not conn.execute("SELECT id FROM actresses WHERE id = ?", (dest_target,)).fetchone():
            raise KeyError("Target actress not found")
    video_id = int(obs["video_id"])
    query = _bytes_to_emb(obs["embedding"]) if obs["embedding"] else None
    siblings = conn.execute(
        """
        SELECT id, embedding FROM face_observations
        WHERE video_id = ? AND actress_id = ? AND source_kind != 'reference'
        """,
        (video_id, actress_id),
    ).fetchall()
    move_ids = [int(observation_id)]
    if query is not None:
        for sib in siblings:
            if int(sib["id"]) == int(observation_id) or not sib["embedding"]:
                continue
            if float(np.dot(query, _bytes_to_emb(sib["embedding"]))) >= FACE_SIBLING_COS:
                move_ids.append(int(sib["id"]))
    snap_ids = {actress_id} | ({dest_target} if dest_target is not None else set())
    before = snapshot_identity_state(conn, snap_ids)
    now = time.time()
    if action == "move":
        assert dest_target is not None
        dest = dest_target
    else:
        cleaned = (new_name or "").strip() or None
        cur = conn.execute(
            """
            INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, created_at, updated_at)
            VALUES (?, ?, 0, ?, 'scan', 0, ?, ?)
            """,
            (cleaned, int(bool(cleaned)), obs["crop_asset_rel"], now, now),
        )
        dest = int(cur.lastrowid)
        before["actress_ids"] = sorted(set(before.get("actress_ids") or []) | {dest})
    ph = ",".join("?" for _ in move_ids)
    conn.execute(f"UPDATE face_observations SET actress_id = ? WHERE id IN ({ph})", [dest, *move_ids])
    remaining = conn.execute(
        "SELECT COUNT(*) FROM face_observations WHERE video_id = ? AND actress_id = ?",
        (video_id, actress_id),
    ).fetchone()[0]
    video = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (video_id,)).fetchone()
    if video and int(video["primary_actress_id"] or 0) == int(actress_id) and int(remaining or 0) == 0:
        conn.execute(
            "UPDATE videos SET primary_actress_id = ?, primary_actress_locked = 0, updated_at = ? WHERE id = ?",
            (dest, now, video_id),
        )
    conn.execute(
        "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, 'manual_separation', ?, ?)",
        (*_canon_pair(actress_id, dest), video_id, now),
    )
    _record_manual_separation_feedback(conn, actress_id, dest, None, video_id, now)
    _invalidate_actress_derived_state(conn, {actress_id, dest})
    _recompute_primary_actresses(
        conn,
        filter_male_costars=filter_male_costars,
        video_ids={video_id},
        actress_ids={actress_id, dest},
    )
    history_id = record_review_history(
        conn,
        kind="face_flag",
        snapshot=before,
        actress_a=actress_id,
        actress_b=dest,
        video_ids=[video_id],
        observation_ids=move_ids,
    )
    return {
        "video_id": video_id,
        "moved_observation_ids": move_ids,
        "new_actress_id": dest,
        "video_stayed": bool(remaining),
        "history_id": history_id,
        "undo": True,
        "also_likely_wrong": find_propagation_candidates(
            conn, actress_id, [video_id], flagged_observation_id=observation_id,
        ),
        "learning_recorded": True,
        "action": action,
    }


def record_split_history(conn: Any, actress_id: int, before: dict[str, Any], result: dict[str, Any]) -> Optional[int]:
    created = [int(item["actress_id"]) for item in result.get("created") or []]
    before["actress_ids"] = sorted(set(before.get("actress_ids") or [actress_id]) | set(created))
    video_ids = []
    for item in result.get("created") or []:
        video_ids.extend(int(v) for v in item.get("video_ids") or [])
    return record_review_history(
        conn,
        kind="split",
        snapshot=before,
        actress_a=actress_id,
        video_ids=video_ids,
    )


def apply_split_with_history(
    conn: Any,
    actress_id: int,
    clusters: list[dict[str, Any]],
    *,
    write_exclusions: bool = True,
    filter_male_costars: bool = True,
) -> dict[str, Any]:
    before = snapshot_identity_state(conn, {actress_id})
    result = apply_actress_split(
        conn,
        actress_id,
        clusters,
        write_exclusions=write_exclusions,
        filter_male_costars=filter_male_costars,
    )
    result["history_id"] = record_split_history(conn, actress_id, before, result)
    result["undo"] = True
    return result


def learning_label_status(conn: Any) -> dict[str, Any]:
    adapter_at = 0.0
    if _table_exists(conn, "grouping_adapter"):
        row = conn.execute("SELECT updated_at FROM grouping_adapter ORDER BY updated_at DESC LIMIT 1").fetchone()
        adapter_at = float(row[0] or 0.0) if row else 0.0
    new_labels = 0
    if _table_exists(conn, "borderline_suggestions"):
        new_labels += int(conn.execute(
            """
            SELECT COUNT(*) FROM borderline_suggestions
            WHERE status IN ('same', 'different') AND COALESCE(resolved_at, created_at) > ?
            """,
            (adapter_at,),
        ).fetchone()[0] or 0)
    if _table_exists(conn, "actress_exclusions"):
        new_labels += int(conn.execute(
            "SELECT COUNT(*) FROM actress_exclusions WHERE reason = 'manual_separation' AND created_at > ?",
            (adapter_at,),
        ).fetchone()[0] or 0)
    if _table_exists(conn, "actress_anchor_faces"):
        new_labels += int(conn.execute(
            "SELECT COUNT(*) FROM actress_anchor_faces WHERE created_at > ?",
            (adapter_at,),
        ).fetchone()[0] or 0)
    return {
        "new_labels": new_labels,
        "retrain_recommended": new_labels >= LABEL_RETRAIN_HINT,
        "label_counter_text": (
            f"{new_labels} new label{'s' if new_labels != 1 else ''} · Retrain recommended"
            if new_labels >= LABEL_RETRAIN_HINT
            else f"{new_labels} new label{'s' if new_labels != 1 else ''}"
        ),
    }


def review_learning_stats(conn: Any) -> dict[str, Any]:
    since = time.time() - WEEK_SECONDS
    corrections = 0
    if _table_exists(conn, "grouping_review_history"):
        corrections = int(conn.execute(
            """
            SELECT COUNT(*) FROM grouping_review_history
            WHERE reversed_at IS NULL AND created_at >= ?
              AND kind IN ('different', 'flag', 'move', 'new_actress', 'face_flag', 'split')
            """,
            (since,),
        ).fetchone()[0] or 0)
    auto_assigned = int(conn.execute(
        """
        SELECT COUNT(*) FROM videos
        WHERE probe_status = 'ok' AND is_missing = 0 AND primary_actress_id IS NOT NULL
          AND COALESCE(primary_actress_locked, 0) = 0
        """
    ).fetchone()[0] or 0)
    corrected = int(conn.execute(
        """
        SELECT COUNT(*) FROM videos
        WHERE probe_status = 'ok' AND is_missing = 0 AND primary_actress_id IS NOT NULL
          AND COALESCE(primary_actress_locked, 0) = 1
        """
    ).fetchone()[0] or 0)
    labels = learning_label_status(conn)
    return {
        "wrong_merge_corrections_this_week": corrections,
        "videos_auto_assigned": auto_assigned,
        "videos_corrected": corrected,
        **labels,
        "clearly_same_score": CLEARLY_SAME_SCORE,
        "clearly_different_score": CLEARLY_DIFFERENT_SCORE,
        "different_resuggest_score_delta": DIFFERENT_RESUGGEST_SCORE_DELTA,
        "different_resuggest_proto_delta": DIFFERENT_RESUGGEST_PROTO_DELTA,
    }
