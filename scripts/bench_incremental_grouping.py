#!/usr/bin/env python3
"""Synthetic incremental vs full grouping and batched vs unbatched embedding timing."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from framekeep.config import ConfigStore  # noqa: E402
from framekeep.db import ProfileDatabase  # noqa: E402
from framekeep.grouping import _emb_to_bytes  # noqa: E402
from framekeep.incremental_grouping import incremental_group_saved_faces  # noqa: E402


def _unit_rows(n: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(n, dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
    return mat


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="gframekeep-bench-inc-") as tmp_str:
        _run(Path(tmp_str))


def _run(tmp: Path) -> None:
    db = ProfileDatabase("default", tmp / "bench.db", encrypted=False)
    cfg = ConfigStore(tmp / "cfg")
    cfg.update_ai(enable_incremental_grouping=True)
    n = 5000
    embs = _unit_rows(n, 128, 7)
    now = time.time()
    with db.tx() as conn:
        sid = conn.execute(
            "INSERT INTO sources (path, name, status, created_at) VALUES ('/bench', 'bench', 'online', ?)",
            (now,),
        ).lastrowid
        for i in range(n):
            aid = conn.execute(
                "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL, 0, 0, 'scan', ?, ?)",
                (now, now),
            ).lastrowid
            vid = conn.execute(
                """
                INSERT INTO videos (source_id, path, filename, ext, title, size_bytes, mtime_ns, quick_hash,
                    duration, probe_status, is_missing, added_at, updated_at, primary_actress_id)
                VALUES (?, ?, ?, '.mp4', ?, 10, 1, 'q', 200, 'ok', 0, ?, ?, ?)
                """,
                (sid, f"/bench/{i}.mp4", f"{i}.mp4", str(i), now, now, aid),
            ).lastrowid
            conn.execute(
                """
                INSERT INTO face_observations (
                    video_id, actress_id, source_kind, source_ref, frame_key, crop_asset_rel, bbox_json,
                    det_score, sharpness, pose_yaw, pose_pitch, embedding, detector_kind, eligible_cross_video, created_at
                ) VALUES (?, ?, 'frame', '1.0s', ?, ?, '[0,0,80,80]', 0.9, 30, 0, 0, ?, 'scrfd', 1, ?)
                """,
                (vid, aid, f"v{vid}:f1", f"c{i}.jpg", _emb_to_bytes(embs[i]), now),
            )
    t0 = time.perf_counter()
    inc = incremental_group_saved_faces(db=db, config_store=cfg, profile="default", full_regroup=False)
    inc_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    full = incremental_group_saved_faces(db=db, config_store=cfg, profile="default", full_regroup=True)
    full_s = time.perf_counter() - t1

    gallery = _unit_rows(2048, 512, 11)
    queries = _unit_rows(256, 512, 12)
    t2 = time.perf_counter()
    for q in queries:
        _ = gallery @ q
    unbatched = time.perf_counter() - t2
    t3 = time.perf_counter()
    _ = queries @ gallery.T
    batched = time.perf_counter() - t3
    out = {
        "observations": n,
        "incremental_sec": round(inc_s, 4),
        "full_sec": round(full_s, 4),
        "incremental_merged": inc.get("groups_merged"),
        "full_merged": full.get("groups_merged"),
        "unbatched_embed_proxy_sec": round(unbatched, 6),
        "batched_embed_proxy_sec": round(batched, 6),
        "index_backend": inc.get("index_backend"),
    }
    print(json.dumps(out, indent=2))
    db.close()


if __name__ == "__main__":
    main()
