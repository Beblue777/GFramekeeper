"""Duplicate video indexing and detection (Exact copies + Likely re-encodes).

Specification:
- Reuse fingerprints keyed to the file signature (size_bytes, mtime_ns, quick_hash).
- Detect byte-identical copies using a full-content SHA-256 hash.
- Detect likely re-encodes using duration, aspect ratio, and perceptual signatures from
  several distinct frames (multi-frame 64-bit dHash).
- List EXACT COPIES FIRST, followed by LIKELY RE-ENCODES.
- Show full paths, technical differences, and a reason for any suggested better version
  using resolution, frame rate, and bitrate. Allow ties and keep deletion a user decision.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .db import ProfileDatabase
from .media import compute_full_sha256
from .thumbnails import extract_frame_at


PERCEPTUAL_FRACTIONS = (0.15, 0.30, 0.50, 0.70, 0.85)
MAX_REENCODE_AVG_HAMMING = 10.5


def compute_dhash64(bgr: np.ndarray) -> int:
    """Compute a 64-bit horizontal gradient perceptual hash (dHash) robust to re-encoding & scaling."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for val in diff.reshape(-1):
        bits = (bits << 1) | int(bool(val))
    return bits


def compute_video_perceptual_sig(video_path: Path, duration: float) -> list[str]:
    """Sample 5 distinct frames and compute 64-bit dHash hex signatures."""
    hashes: list[str] = []
    if not video_path.is_file():
        return hashes
    dur = max(10.0, float(duration or 120.0))
    cap = cv2.VideoCapture(str(video_path))
    try:
        for frac in PERCEPTUAL_FRACTIONS:
            ts = dur * frac
            frame = None
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                ok, f = cap.read()
                if ok and f is not None and f.size > 0:
                    frame = f
            if frame is None:
                frame = extract_frame_at(video_path, ts)
            if frame is not None:
                hashes.append(f"{compute_dhash64(frame):016x}")
    finally:
        cap.release()
    return hashes


def _hamming64(a_hex: str, b_hex: str) -> int:
    return (int(a_hex, 16) ^ int(b_hex, 16)).bit_count()


def index_duplicates(
    db: ProfileDatabase,
    *,
    progress_cb: Optional[Callable[[str, float, dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Compute/reuse exact SHA-256 hashes (for size collisions) and multi-frame perceptual signatures."""
    with db.read() as conn:
        videos = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM videos WHERE probe_status = 'ok' AND is_missing = 0 ORDER BY id"
            ).fetchall()
        ]

    # Identify size buckets with >= 2 videos for exact full-content SHA-256 hashing
    by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for v in videos:
        by_size[int(v["size_bytes"])].append(v)

    size_collision_ids = {int(v["id"]) for grp in by_size.values() if len(grp) >= 2 for v in grp}

    hashed_count = 0
    perceptual_computed = 0
    reused = 0
    total = max(1, len(videos))

    for idx, v in enumerate(videos):
        if cancel_check and cancel_check():
            break
        vid = int(v["id"])
        sig = f"{v['size_bytes']}:{v['mtime_ns']}:{v['quick_hash']}"
        fpath = Path(v["path"])
        need_sha = (vid in size_collision_ids) and (not v.get("full_sha256") or v.get("fingerprint_sig") != sig)
        need_phash = (not v.get("perceptual_sig_json") or v.get("fingerprint_sig") != sig)

        if not need_sha and not need_phash:
            reused += 1
            continue
        if not fpath.is_file():
            continue

        sig_changed = v.get("fingerprint_sig") != sig
        new_sha = None if sig_changed else v.get("full_sha256")
        new_phash_json = None if sig_changed else v.get("perceptual_sig_json")
        sha_ok = not need_sha
        phash_ok = not need_phash

        if need_sha:
            try:
                new_sha = compute_full_sha256(fpath)
                hashed_count += 1
                sha_ok = True
            except OSError:
                sha_ok = False

        if need_phash:
            try:
                phs = compute_video_perceptual_sig(fpath, float(v.get("duration") or 120.0))
                if phs:
                    new_phash_json = json.dumps(phs)
                    perceptual_computed += 1
                    phash_ok = True
                else:
                    phash_ok = False
            except Exception:
                phash_ok = False

        if not sha_ok and not phash_ok and not sig_changed:
            continue
        persist_sig = sig if (sha_ok and phash_ok) else (None if sig_changed else v.get("fingerprint_sig"))

        with db.tx() as conn:
            conn.execute(
                """
                UPDATE videos
                SET full_sha256 = ?, perceptual_sig_json = ?, fingerprint_sig = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_sha, new_phash_json, persist_sig, time.time(), vid),
            )

        if progress_cb and (idx % 3 == 0 or idx == len(videos) - 1):
            progress_cb(
                f"Indexing duplicates {idx + 1}/{len(videos)}",
                (idx + 1) / float(total),
                {"hashed": hashed_count, "perceptual_computed": perceptual_computed, "reused": reused},
            )

    groups = find_duplicate_groups(db)
    return {
        "videos_examined": len(videos),
        "hashed_exact": hashed_count,
        "perceptual_computed": perceptual_computed,
        "reused_fingerprints": reused,
        "exact_groups": len(groups["exact_groups"]),
        "reencode_groups": len(groups["reencode_groups"]),
    }


def _evaluate_best_version(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare members by resolution, frame rate, and bitrate. Returns suggestion or Tie."""
    if len(items) < 2:
        return {"suggested_video_id": None, "is_tie": True, "reason": "Insufficient items to compare"}

    def _metrics(v: dict[str, Any]) -> tuple[int, float, int]:
        pixels = int(v.get("width") or 0) * int(v.get("height") or 0)
        fps = round(float(v.get("fps") or 0.0), 1)
        br = int(v.get("bitrate") or 0)
        return pixels, fps, br

    scored = [(v, _metrics(v)) for v in items]
    # Check if all items are effectively tied (identical resolution, fps within 0.5, bitrate within 5%)
    first_m = scored[0][1]
    all_tied = all(
        m[0] == first_m[0]
        and abs(m[1] - first_m[1]) <= 0.5
        and (max(m[2], first_m[2]) == 0 or abs(m[2] - first_m[2]) / float(max(1, max(m[2], first_m[2]))) <= 0.05)
        for _, m in scored[1:]
    )
    if all_tied:
        return {
            "suggested_video_id": None,
            "is_tie": True,
            "reason": "Tie: identical resolution, frame rate, and comparable bitrate.",
        }

    # Check if there is a clear winner vs a mixed trade-off tie
    # Rank primarily by resolution pixels, then fps, then bitrate
    ranked = sorted(scored, key=lambda x: (x[1][0], x[1][1], x[1][2]), reverse=True)
    best_v, best_m = ranked[0]
    second_v, second_m = ranked[1]

    # Exact top-2 tie
    if (
        best_m[0] == second_m[0]
        and abs(best_m[1] - second_m[1]) <= 0.5
        and (max(best_m[2], second_m[2]) == 0 or abs(best_m[2] - second_m[2]) / float(max(1, max(best_m[2], second_m[2]))) <= 0.05)
    ):
        return {
            "suggested_video_id": None,
            "is_tie": True,
            "reason": "Tie: top versions match in resolution, frame rate, and bitrate.",
        }

    # Trade-off tie check: if best has higher resolution but substantially lower fps AND bitrate?
    # Usually higher resolution wins, unless resolution is identical and fps vs bitrate trade off.
    if best_m[0] == second_m[0] and best_m[1] > second_m[1] + 5.0 and second_m[2] > best_m[2] * 1.4:
        return {
            "suggested_video_id": None,
            "is_tie": True,
            "reason": (
                f"Tie: trade-off between higher frame rate ({best_m[1]:.1f} fps) "
                f"and higher bitrate ({second_m[2] / 1_000_000:.2f} Mbps)."
            ),
        }

    reasons: list[str] = []
    if best_m[0] > second_m[0]:
        reasons.append(f"higher resolution ({best_v.get('width')}x{best_v.get('height')} vs {second_v.get('width')}x{second_v.get('height')})")
    if best_m[1] > second_m[1] + 0.5:
        reasons.append(f"higher frame rate ({best_m[1]:.1f} vs {second_m[1]:.1f} fps)")
    if best_m[2] > second_m[2] * 1.05:
        reasons.append(f"higher bitrate ({best_m[2] / 1_000_000:.2f} vs {second_m[2] / 1_000_000:.2f} Mbps)")
    if not reasons:
        reasons.append("higher technical stream quality")

    return {
        "suggested_video_id": int(best_v["id"]),
        "is_tie": False,
        "reason": "Suggested better version: " + ", ".join(reasons) + ".",
    }


def find_duplicate_groups(db: ProfileDatabase) -> dict[str, Any]:
    """Return duplicate groups ordered with EXACT COPIES FIRST, then LIKELY RE-ENCODES."""
    with db.read() as conn:
        videos = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, source_id, path, filename, title, ext, size_bytes, duration,
                       width, height, fps, bitrate, video_codec, audio_codec,
                       thumbnail_rel, full_sha256, perceptual_sig_json
                FROM videos
                WHERE probe_status = 'ok' AND is_missing = 0
                ORDER BY id
                """
            ).fetchall()
        ]

    # 1. Exact copies (grouped by full-content SHA-256)
    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in videos:
        if v.get("full_sha256"):
            by_sha[str(v["full_sha256"])].append(v)

    exact_groups: list[dict[str, Any]] = []
    exact_member_pairs: set[tuple[int, int]] = set()
    non_rep_exact_ids: set[int] = set()
    for sha, grp in sorted(by_sha.items(), key=lambda kv: (-len(kv[1]), -kv[1][0]["size_bytes"])):
        if len(grp) < 2:
            continue
        ids = sorted(int(v["id"]) for v in grp)
        # Keep the lowest ID as canonical representative for re-encode comparison so exact copies
        # do not duplicate themselves inside Likely Re-encodes groups!
        non_rep_exact_ids.update(ids[1:])
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                exact_member_pairs.add((ids[i], ids[j]))
        exact_groups.append({
            "group_id": f"exact_{sha[:16]}",
            "kind": "exact",
            "label": "Exact copies",
            "sha256": sha,
            "suggestion": {
                "suggested_video_id": None,
                "is_tie": True,
                "reason": "Byte-identical files (Tie — keep whichever path you prefer).",
            },
            "items": grp,
        })

    # 2. Likely re-encodes (duration + aspect ratio + multi-frame dHash Hamming distance)
    with_sig: list[tuple[dict[str, Any], list[str], float, float]] = []
    for v in videos:
        if int(v["id"]) in non_rep_exact_ids:
            continue
        raw_sig = v.get("perceptual_sig_json")
        dur = float(v.get("duration") or 0.0)
        w = int(v.get("width") or 0)
        h = int(v.get("height") or 0)
        if not raw_sig or dur <= 0 or w <= 0 or h <= 0:
            continue
        try:
            phs = json.loads(raw_sig)
        except Exception:
            continue
        if len(phs) < 3:
            continue
        with_sig.append((v, phs, dur, w / float(h)))

    # Sort by duration so we only compare compatible durations (fast sliding window!)
    with_sig.sort(key=lambda item: item[2])
    parent: dict[int, int] = {}

    def _find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    pair_hamming: dict[tuple[int, int], float] = {}
    n = len(with_sig)
    for i in range(n):
        v1, ph1, d1, ar1 = with_sig[i]
        id1 = int(v1["id"])
        max_dur_diff = max(3.5, d1 * 0.03)
        for j in range(i + 1, n):
            v2, ph2, d2, ar2 = with_sig[j]
            if d2 - d1 > max_dur_diff:
                break
            if abs(ar1 - ar2) > 0.14:
                continue
            id2 = int(v2["id"])
            pair_key = (min(id1, id2), max(id1, id2))
            if pair_key in exact_member_pairs:
                continue
            count = min(len(ph1), len(ph2))
            dists = [_hamming64(ph1[k], ph2[k]) for k in range(count)]
            avg_dist = sum(dists) / float(count)
            # Require strong agreement across the distinct frames
            if avg_dist <= MAX_REENCODE_AVG_HAMMING and max(dists) <= 18:
                _union(id1, id2)
                pair_hamming[pair_key] = round(avg_dist, 2)

    by_root: dict[int, list[dict[str, Any]]] = defaultdict(list)
    vid_lookup = {int(v["id"]): v for v in videos}
    for vid in parent:
        by_root[_find(vid)].append(vid_lookup[vid])

    reencode_groups: list[dict[str, Any]] = []
    for root_id, grp in sorted(by_root.items(), key=lambda kv: -len(kv[1])):
        if len(grp) < 2:
            continue
        grp.sort(key=lambda v: (int(v.get("width") or 0) * int(v.get("height") or 0), int(v.get("bitrate") or 0)), reverse=True)
        suggestion = _evaluate_best_version(grp)
        dists = [
            pair_hamming[(min(int(a["id"]), int(b["id"])), max(int(a["id"]), int(b["id"])))]
            for idx_a, a in enumerate(grp)
            for b in grp[idx_a + 1 :]
            if (min(int(a["id"]), int(b["id"])), max(int(a["id"]), int(b["id"]))) in pair_hamming
        ]
        reencode_groups.append({
            "group_id": f"reencode_{root_id}",
            "kind": "reencode",
            "label": "Likely re-encodes",
            "avg_hamming": round(sum(dists) / float(max(1, len(dists))), 2),
            "suggestion": suggestion,
            "items": grp,
        })

    # Ordered list: Exact copies FIRST, followed by Likely re-encodes
    ordered = exact_groups + reencode_groups
    return {
        "groups": ordered,
        "exact_groups": exact_groups,
        "reencode_groups": reencode_groups,
        "exact_count": len(exact_groups),
        "reencode_count": len(reencode_groups),
    }
