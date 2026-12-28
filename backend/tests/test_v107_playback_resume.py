"""Persistent watch-progress resume for PC and iOS playback."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime


def _seed_video(rt: FramekeepRuntime, src_dir: Path, vpath: Path, *, duration: float = 120.0) -> int:
    db = rt.db_for("default")
    now = time.time()
    vpath.parent.mkdir(parents=True, exist_ok=True)
    vpath.write_bytes(b"fake-mp4")
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO sources(path, name, status, created_at) VALUES (?, 'src', 'online', ?)",
            (str(src_dir), now),
        )
        sid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.execute(
            """
            INSERT INTO videos(
                source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                duration, width, height, bitrate, video_codec, audio_codec,
                probe_status, is_missing, res_bucket, added_at, updated_at
            ) VALUES (?, ?, ?, ?, 'mp4', ?, 1, 'qhash1', ?, 1280, 720, 2600000, 'h264', 'aac', 'ok', 0, '720p', ?, ?)
            """,
            (sid, str(vpath), vpath.name, vpath.stem, vpath.stat().st_size, duration, now, now),
        )
        return int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])


def test_playback_progress_persists_across_runtime_restart(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    src_dir = tmp_path / "lib"
    video_path = src_dir / "clip.mp4"
    rt = FramekeepRuntime(data_dir=data_dir)
    try:
        vid = _seed_video(rt, src_dir, video_path, duration=120.0)
        client = TestClient(rt.app)
        listed = client.get("/api/videos").json()["items"][0]
        assert listed["playback_position_sec"] == 0

        saved = client.put(f"/api/videos/{vid}/playback", json={"position_sec": 42.5, "duration_sec": 120.0})
        assert saved.status_code == 200
        assert saved.json()["playback_position_sec"] == 42.5
        detail = client.get(f"/api/videos/{vid}").json()["video"]
        assert detail["playback_position_sec"] == 42.5
        assert detail["playback_updated_at"]
    finally:
        rt.shutdown()

    rt2 = FramekeepRuntime(data_dir=data_dir)
    try:
        client = TestClient(rt2.app)
        detail = client.get(f"/api/videos/{vid}").json()["video"]
        assert detail["playback_position_sec"] == 42.5

        early = client.put(f"/api/videos/{vid}/playback", json={"position_sec": 2.0, "duration_sec": 120.0})
        assert early.json()["playback_position_sec"] == 0.0

        client.put(f"/api/videos/{vid}/playback", json={"position_sec": 50.0, "duration_sec": 120.0})
        near_end = client.put(f"/api/videos/{vid}/playback", json={"position_sec": 116.0, "duration_sec": 120.0})
        assert near_end.json()["playback_position_sec"] == 0.0
    finally:
        rt2.shutdown()
