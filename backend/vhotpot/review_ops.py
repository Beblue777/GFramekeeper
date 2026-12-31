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
    base_score = float(decision_score) if decision_score is not None else 0.0
    base_evidence = float(decision_evidence) if decision_evidence is not None else 0.0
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
        new_score = round(max(float(row["score"] or 0.0), sim), 4)
        if abs(new_score - float(row["score"] or 0.0)) < 1e-6:
            continue
        conn.execute("UPDATE borderline_suggestions SET score = ? WHERE id = ?", (new_score, int(row["id"])))
        updated += 1
    return updated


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
        {"id": int(r["id"]), "actress_id": r["actress_id"], "video_id": int(r["video_id"])}
        for r in conn.execute(f"SELECT id, actress_id, video_id FROM face_observations WHERE actress_id IN ({ph})", ids)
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


def _restore_actress_row(conn: Any, row: dict[str, Any]) -> None:
    cols = [k for k in row.keys()]
    values = [_restore_blob(row[k]) for k in cols]
    existing = conn.execute("SELECT id FROM actresses WHERE id = ?", (row["id"],)).fetchone()
    if existing:
        assignments = ", ".join(f"{c} = ?" for c in cols if c != "id")
        conn.execute(
            f"UPDATE actresses SET {assignments} WHERE id = ?",
            [_restore_blob(row[c]) for c in cols if c != "id"] + [row["id"]],
        )
    else:
        placeholders = ", ".join("?" for _ in cols)
        conn.execute(
            f"INSERT INTO actresses ({', '.join(cols)}) VALUES ({placeholders})",
            values,
        )


def restore_identity_state(conn: Any, snapshot: dict[str, Any]) -> None:
    ids = [int(a) for a in snapshot.get("actress_ids") or []]
    for row in snapshot.get("actresses") or []:
        _restore_actress_row(conn, row)
    for obs in snapshot.get("observations") or []:
        conn.execute("UPDATE face_observations SET actress_id = ? WHERE id = ?", (obs.get("actress_id"), int(obs["id"])))
    now = time.time()
    for video in snapshot.get("videos") or []:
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
        conn.execute(
            "INSERT OR IGNORE INTO actress_aliases (actress_id, alias) VALUES (?, ?)",
            (alias["actress_id"], alias["alias"]),
        )
    for excl in snapshot.get("exclusions") or []:
        conn.execute(
            "INSERT OR IGNORE INTO actress_exclusions (actress_a, actress_b, reason, video_id, created_at) VALUES (?, ?, ?, ?, ?)",
            (excl["actress_a"], excl["actress_b"], excl["reason"], excl.get("video_id"), excl.get("created_at") or now),
        )
    for app in snapshot.get("appearances") or []:
        conn.execute(
            """
            INSERT OR REPLACE INTO video_actress_appearances
                (video_id, actress_id, is_primary, confidence, observation_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (app["video_id"], app["actress_id"], app["is_primary"], app["confidence"], app["observation_count"]),
        )
    if _table_exists(conn, "actress_anchor_faces"):
        for anchor in snapshot.get("anchors") or []:
            cols = [k for k in anchor.keys() if k != "id"]
            conn.execute(
                f"INSERT OR IGNORE INTO actress_anchor_faces ({', '.join(['id'] + cols)}) VALUES ({', '.join('?' for _ in range(len(cols) + 1))})",
                [anchor.get("id")] + [_restore_blob(anchor[c]) for c in cols],
            )
    if _table_exists(conn, "borderline_suggestions"):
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
            if row.get("decision_score") is not None or row.get("decision_evidence") is not None:
                try:
                    conn.execute(
                        "UPDATE borderline_suggestions SET decision_score = ?, decision_evidence = ? WHERE actress_a = ? AND actress_b = ?",
                        (row.get("decision_score"), row.get("decision_evidence"), row["actress_a"], row["actress_b"]),
                    )
                except Exception:
                    pass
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
    results = []
    for item in items:
        suggestion_id = int(item["id"])
        action = str(item.get("action") or "").strip()
        current = list_borderline_suggestions(
            conn,
            skipped=bool(item.get("from_skipped")),
            suggestion_id=suggestion_id,
        )
        if not current:
            raise ValueError("A selected pair is no longer available. Reload before deciding.")
        pair = current[0]
        expected_revision = item.get("expected_revision")
        if expected_revision and pair.get("revision") != expected_revision:
            raise ValueError("The match changed. Check the refreshed pair before deciding.")
        score = float(pair["score"])
        if action == "same_person" and not clearly_same(score):
            raise ValueError("Bulk accept only includes clearly same pairs.")
        if action == "different" and not clearly_different(score):
            raise ValueError("Bulk accept only includes clearly different pairs.")
        if action not in ("same_person", "different"):
            raise ValueError("Bulk review only accepts Same or Different.")
        expected_pair = item.get("expected_pair")
        pair_tuple = tuple(expected_pair) if expected_pair else (pair["actress_a"], pair["actress_b"])
        results.append(
            resolve_review_with_history(
                conn,
                suggestion_id,
                action,
                expected_pair=pair_tuple,
                expected_revision=expected_revision,
                winner_id=item.get("winner_id"),
                from_skipped=bool(item.get("from_skipped")),
                filter_male_costars=filter_male_costars,
            )
        )
    return {"resolved": results, "count": len(results)}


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
    snapshot = json.loads(row["snapshot_json"])
    restore_identity_state(conn, snapshot)
    suggestion = snapshot.get("suggestion")
    if suggestion:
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
        "SELECT id, name, is_named FROM actresses WHERE id != ? ORDER BY is_named DESC, id ASC LIMIT 400",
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
    _record_manual_separation_feedback(conn, actress_id, int(target_id), moved[0], moved[-1], now)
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
    _record_manual_separation_feedback(conn, actress_id, new_aid, owned[0], owned[-1], now)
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
    propagation = find_propagation_candidates(conn, actress_id, ids)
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
    obs = conn.execute("SELECT * FROM face_observations WHERE id = ?", (observation_id,)).fetchone()
    if not obs:
        raise KeyError("Face observation not found")
    if int(obs["actress_id"] or 0) != int(actress_id):
        raise ValueError("That face is not assigned to this actress.")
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
    before = snapshot_identity_state(conn, {actress_id})
    now = time.time()
    if action == "move":
        if not target_actress_id:
            raise ValueError("Choose an actress to move this face to.")
        dest = int(target_actress_id)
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
