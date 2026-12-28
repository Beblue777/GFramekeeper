"""PC HLS fallback, Continue Watching order, and locked-safe thumbnail refresh."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime
from framekeep.streaming import HLSStreamCache


def _seed_video(
    rt: FramekeepRuntime,
    src_dir: Path,
    vpath: Path,
    *,
    duration: float = 180.0,
    video_codec: str = "h264",
    title: str | None = None,
    thumbnail_rel: str | None = None,
    thumbnail_locked: int = 0,
    actress_id: int | None = None,
    source_id: int | None = None,
) -> int:
    db = rt.db_for("default")
    now = time.time()
    vpath.parent.mkdir(parents=True, exist_ok=True)
    if not vpath.exists():
        vpath.write_bytes(b"fake-mp4")
    with db.tx() as conn:
        if source_id is None:
            conn.execute(
                "INSERT INTO sources(path, name, status, created_at) VALUES (?, 'Library', 'online', ?)",
                (str(src_dir), now),
            )
            source_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        conn.execute(
            """
            INSERT INTO videos(
                source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                duration, width, height, bitrate, video_codec, audio_codec,
                probe_status, is_missing, res_bucket, thumbnail_rel, thumbnail_locked,
                primary_actress_id, added_at, updated_at
            ) VALUES (?, ?, ?, ?, 'mp4', ?, 1, ?, ?, 1280, 720, 2600000, ?, 'aac', 'ok', 0, '720p', ?, ?, ?, ?, ?)
            """,
            (
                source_id,
                str(vpath),
                vpath.name,
                title or vpath.stem,
                vpath.stat().st_size,
                f"q-{vpath.name}",
                duration,
                video_codec,
                thumbnail_rel,
                thumbnail_locked,
                actress_id,
                now,
                now,
            ),
        )
        return int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])


def test_force_hls_is_h264_without_direct_play(tmp_path: Path) -> None:
    cache = HLSStreamCache(cache_root=tmp_path / "hls")
    negotiated = cache.negotiate_stream_profile(
        requested_codec="auto",
        supported_codecs=["h264", "hevc", "av1"],
        requested_container="fmp4",
        src_video_codec="hevc",
        src_audio_codec="aac",
        src_ext="mp4",
        quality="native",
        force_hls=True,
    )
    assert negotiated["codec"] == "h264"
    assert negotiated["container"] == "fmp4"
    assert negotiated["direct_play"] is False

    direct = cache.negotiate_stream_profile(
        requested_codec="auto",
        supported_codecs=["h264", "hevc", "av1"],
        requested_container="fmp4",
        src_video_codec="hevc",
        src_audio_codec="aac",
        src_ext="mp4",
        quality="native",
        force_hls=False,
    )
    assert direct["direct_play"] is True
    assert direct["codec"] in ("h264", "hevc", "av1")


def test_stream_url_force_hls_for_hevc_source(tmp_path: Path) -> None:
    src = tmp_path / "lib"
    clip = src / "hevc.mp4"
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        vid = _seed_video(rt, src, clip, video_codec="hevc", title="HEVC Clip")
        client = TestClient(rt.app)
        res = client.post(
            f"/api/videos/{vid}/stream-url",
            json={
                "quality": "auto",
                "codec": "h264",
                "supported_codecs": ["h264"],
                "container": "fmp4",
                "force_hls": True,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["direct_play"] is False
        assert body["direct_play_url"] is None
        assert body["force_hls"] is True
        assert body["codec"] == "h264"
        assert body["container"] == "fmp4"
        assert body["master_m3u8_url"].endswith("/master.m3u8")
        master = client.get(f"/api/stream/{body['stream_token']}/master.m3u8")
        assert master.status_code == 200
        assert "avc1" in master.text
        assert "hvc1" not in master.text
    finally:
        rt.shutdown()


def test_continue_watching_filters_and_orders_by_recent_progress(tmp_path: Path) -> None:
    src = tmp_path / "lib"
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        older = _seed_video(rt, src, src / "older.mp4", title="Older", duration=200)
        with rt.db_for("default").read() as conn:
            source_id = int(conn.execute("SELECT source_id FROM videos WHERE id = ?", (older,)).fetchone()[0])
        newer = _seed_video(rt, src, src / "newer.mp4", title="Newer", duration=200, source_id=source_id)
        finished = _seed_video(rt, src, src / "finished.mp4", title="Finished", duration=200, source_id=source_id)
        early = _seed_video(rt, src, src / "early.mp4", title="Early", duration=200, source_id=source_id)
        client = TestClient(rt.app)

        assert client.put(f"/api/videos/{older}/playback", json={"position_sec": 40, "duration_sec": 200}).json()["playback_position_sec"] == 40
        time.sleep(0.02)
        assert client.put(f"/api/videos/{newer}/playback", json={"position_sec": 80, "duration_sec": 200}).json()["playback_position_sec"] == 80
        near = client.put(f"/api/videos/{finished}/playback", json={"position_sec": 190, "duration_sec": 200})
        assert near.json()["playback_position_sec"] == 0
        early_saved = client.put(f"/api/videos/{early}/playback", json={"position_sec": 3, "duration_sec": 200})
        assert early_saved.json()["playback_position_sec"] == 0

        listed = client.get("/api/videos", params={"continue_watching": "true", "sort_by": "continue_watching", "sort_dir": "desc"})
        assert listed.status_code == 200
        titles = [item["title"] for item in listed.json()["items"]]
        assert titles == ["Newer", "Older"]

        ascending = client.get("/api/videos", params={"sort_by": "continue_watching", "sort_dir": "asc"})
        assert [item["title"] for item in ascending.json()["items"]] == ["Older", "Newer"]
    finally:
        rt.shutdown()


def test_thumbnail_refresh_preserves_locked_main_and_reports_counts(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "lib"
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    calls: list[int] = []

    def _fake_generate(**kwargs):
        row = kwargs["video_row"]
        db = kwargs["db"]
        calls.append(int(row["id"]))
        with db.tx() as conn:
            conn.execute(
                "UPDATE videos SET thumbnail_rel = 'replaced.jpg', thumbnail_timestamp = 9, thumbnail_locked = 0, updated_at = ? WHERE id = ?",
                (time.time(), int(row["id"])),
            )
        return {
            "video_id": int(row["id"]),
            "added_candidates": 2,
            "preserved_manual_thumbnail": bool(int(row.get("thumbnail_locked") or 0)),
        }

    monkeypatch.setattr("framekeep.thumbnails.generate_thumbnails_for_video", _fake_generate)
    try:
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            conn.execute(
                "INSERT INTO actresses(name, is_named, created_at, updated_at) VALUES ('Jane', 1, ?, ?)",
                (now, now),
            )
            actress_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        locked = _seed_video(
            rt, src, src / "locked.mp4", title="Locked", thumbnail_rel="locked.jpg", thumbnail_locked=1, actress_id=actress_id,
        )
        with db.read() as conn:
            source_id = int(conn.execute("SELECT source_id FROM videos WHERE id = ?", (locked,)).fetchone()[0])
        open_video = _seed_video(
            rt, src, src / "open.mp4", title="Open", thumbnail_rel="open.jpg", actress_id=actress_id, source_id=source_id,
        )
        missing = _seed_video(
            rt, src, src / "missing.mp4", title="Missing", actress_id=actress_id, source_id=source_id,
        )
        (src / "missing.mp4").unlink()
        other = _seed_video(rt, src, src / "other.mp4", title="Other", source_id=source_id)

        client = TestClient(rt.app)
        missing_scope = client.post("/api/thumbnails/refresh", json={"blocking": True})
        assert missing_scope.status_code == 400

        res = client.post("/api/thumbnails/refresh", json={"actress_id": actress_id, "blocking": True})
        assert res.status_code == 200
        job = res.json()["job"]
        assert job["job_type"] == "thumbnail_refresh"
        assert job["status"] == "completed"
        summary = job["summary"]
        assert summary["refreshed"] == 1
        assert summary["skipped_locked"] == 1
        assert summary["failed"] == 1
        assert summary["total"] == 3
        assert other not in calls
        assert locked in calls and open_video in calls and missing not in calls

        with db.read() as conn:
            locked_row = conn.execute("SELECT thumbnail_rel, thumbnail_locked FROM videos WHERE id = ?", (locked,)).fetchone()
            open_row = conn.execute("SELECT thumbnail_rel, thumbnail_locked FROM videos WHERE id = ?", (open_video,)).fetchone()
        assert locked_row["thumbnail_rel"] == "locked.jpg"
        assert int(locked_row["thumbnail_locked"]) == 1
        assert open_row["thumbnail_rel"] == "replaced.jpg"
        assert int(open_row["thumbnail_locked"]) == 0

        folder = client.post("/api/thumbnails/refresh", json={"source_id": source_id, "blocking": True})
        assert folder.status_code == 200
        folder_summary = folder.json()["job"]["summary"]
        assert folder_summary["total"] == 4
        assert folder_summary["refreshed"] == 2
        assert folder_summary["skipped_locked"] == 1
        assert folder_summary["failed"] == 1
    finally:
        rt.shutdown()
