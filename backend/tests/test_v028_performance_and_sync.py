"""0.28.0 verification: SQLite v8 covering indexes & changelog triggers, large-catalogue
query speed (2,000 videos + 1,500 actresses + 4,000 tags + 1,000 aliases), ETag/304
conditional caching across API & assets, GZip compression, and incremental delta sync
with strict Default vs Super User profile isolation.
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime


def _seed_large_catalogue(rt: FramekeepRuntime, profile: str = "default", n_videos: int = 2000, n_actresses: int = 1500) -> int:
    db = rt.db_for(profile)
    now = time.time()
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO sources (path, name, status, created_at) VALUES (?, ?, 'online', ?)",
            (f"C:\\LargeLib_{profile}", "LargeLib", now),
        )
        src_id = int(conn.execute("SELECT id FROM sources LIMIT 1").fetchone()["id"])

        act_rows = [
            (f"Performer {i:04d}", 1 if i < 600 else 0, 1 if i % 50 == 0 else 0, None, None, 0, None, None, None, now, now)
            for i in range(n_actresses)
        ]
        conn.executemany(
            """
            INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, reference_asset_rel, reference_embedding, notes, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            act_rows,
        )
        act_ids = [int(r["id"]) for r in conn.execute("SELECT id FROM actresses ORDER BY id").fetchall()]

        alias_rows = [(act_ids[i], f"Alias{i:04d}") for i in range(min(1000, len(act_ids)))]
        conn.executemany("INSERT OR IGNORE INTO actress_aliases (actress_id, alias) VALUES (?, ?)", alias_rows)

        vid_rows = []
        for i in range(n_videos):
            aid = act_ids[i % len(act_ids)] if i % 5 != 0 else None
            ext = "mp4" if i % 3 else ("mkv" if i % 2 else "mov")
            res_b = "1080p" if i % 2 == 0 else "4k"
            vid_rows.append((
                src_id, f"C:\\LargeLib_{profile}\\video_{i:05d}.{ext}", f"video_{i:05d}.{ext}",
                f"Scene Title {i:05d}", ext, 100_000_000 + i * 1000, i, f"qh{i}",
                "ok", 300.0 + (i % 1200), 1920, 1080, 30.0, 5_000_000, "h264", "aac", res_b,
                0, 1 if i % 7 == 0 else 0, "Best" if i % 10 == 0 else None, aid, 0,
                f"media/thumbnails/v{i}.jpg", 0, None, now - i, now - i,
            ))
        conn.executemany(
            """
            INSERT INTO videos (
                source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                probe_status, duration, width, height, fps, bitrate, video_codec, audio_codec, res_bucket,
                is_missing, watched, rating, primary_actress_id, primary_actress_locked,
                thumbnail_rel, thumbnail_locked, still_path, added_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            vid_rows,
        )
        vid_ids = [int(r["id"]) for r in conn.execute("SELECT id FROM videos ORDER BY id").fetchall()]

        tag_rows = []
        for i, vid_id in enumerate(vid_ids):
            tag_rows.append((vid_id, "POV" if i % 2 == 0 else "Solo", "metadata", "applied", 1.0, None, now, now))
            tag_rows.append((vid_id, f"Tag{i % 20}", "visual", "applied", 0.9, "clip-vit-b32", now, now))
        conn.executemany(
            """
            INSERT OR IGNORE INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            tag_rows,
        )
        return src_id


def test_v8_migration_large_catalogue_speed_etag_304_and_gzip(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_perf")
    client = TestClient(rt.app)
    db = rt.db_for("default")
    assert db.schema_version >= 8

    # Seed 2,000 videos, 1,500 actresses, 4,000 tags, 1,000 aliases
    _seed_large_catalogue(rt, "default", n_videos=2000, n_actresses=1500)

    # First Videos page=1, page_size=200
    t0 = time.perf_counter()
    r_v1 = client.get("/api/videos?page=1&page_size=200", headers={"Accept-Encoding": "gzip"})
    dt_v1 = (time.perf_counter() - t0) * 1000.0
    assert r_v1.status_code == 200
    assert r_v1.headers.get("content-encoding") == "gzip"
    v_etag = r_v1.headers.get("etag")
    assert v_etag
    v_body = r_v1.json()
    assert v_body["total"] == 2000
    assert len(v_body["items"]) == 200
    assert len(v_body["items"][0]["tags"]) == 2
    assert dt_v1 < 1200.0, f"Videos page_size=200 took {dt_v1:.1f}ms"

    # Second identical request with If-None-Match -> 304 Not Modified in milliseconds!
    t1 = time.perf_counter()
    r_v2 = client.get("/api/videos?page=1&page_size=200", headers={"If-None-Match": v_etag})
    dt_v2 = (time.perf_counter() - t1) * 1000.0
    assert r_v2.status_code == 304
    assert r_v2.content == b""
    assert dt_v2 < 200.0, f"Videos ETag 304 took {dt_v2:.1f}ms"

    # Actresses page=1, page_size=200 (CTE + batched aliases, zero N+1!)
    t2 = time.perf_counter()
    r_a1 = client.get("/api/actresses?page=1&page_size=200", headers={"Accept-Encoding": "gzip"})
    dt_a1 = (time.perf_counter() - t2) * 1000.0
    assert r_a1.status_code == 200
    a_etag = r_a1.headers.get("etag")
    assert a_etag
    a_body = r_a1.json()
    assert a_body["total"] == 1338  # 1500 minus unnamed/non-fav actresses with 0 assigned videos (i>=600, i%5==0, i%50!=0)
    assert len(a_body["items"]) == 200
    assert dt_a1 < 1200.0, f"Actresses page_size=200 took {dt_a1:.1f}ms"

    r_a2 = client.get("/api/actresses?page=1&page_size=200", headers={"If-None-Match": a_etag})
    assert r_a2.status_code == 304

    # Default asset serves Cache-Control: private, max-age=86400 + ETag 304
    thumb_dir = rt.config_store.profile_media_dir("default", "thumbnails")
    thumb_file = thumb_dir / "sample_v028.jpg"
    thumb_file.write_bytes(b"\xff\xd8\xff\xe0SAMPLE_DEFAULT_THUMB")
    rel_thumb = thumb_file.relative_to(rt.config_store.profile_dir("default")).as_posix()
    ra1 = client.get(f"/api/assets/default/{rel_thumb}")
    assert ra1.status_code == 200
    assert "max-age=86400" in ra1.headers.get("cache-control", "")
    asset_etag = ra1.headers.get("etag")
    assert asset_etag
    ra2 = client.get(f"/api/assets/default/{rel_thumb}", headers={"If-None-Match": asset_etag})
    assert ra2.status_code == 304
    assert ra2.content == b""

    print(f"[v0.28.0 bench] videos(200/2000)={dt_v1:.1f}ms 304={dt_v2:.1f}ms | actresses(200/1500)={dt_a1:.1f}ms")


def test_delta_sync_initial_up_to_date_incremental_and_profile_isolation(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_delta")
    client = TestClient(rt.app)

    src_id = _seed_large_catalogue(rt, "default", n_videos=120, n_actresses=40)

    # 1. Initial chunked snapshot (limit=50 across videos then actresses)
    videos_seen: dict[int, dict] = {}
    actresses_seen: dict[int, dict] = {}
    sync_epoch = ""
    cursor_type = "videos"
    cursor_id = 0
    chunks = 0
    last_rev = 0
    while True:
        chunks += 1
        assert chunks < 20
        r = client.get(
            f"/api/sync/delta?since_rev=0&sync_epoch={sync_epoch}&cursor_type={cursor_type}&cursor_id={cursor_id}&limit=50"
        )
        assert r.status_code == 200
        d = r.json()
        sync_epoch = d["sync_epoch"]
        for v in d["videos_upserted"]:
            videos_seen[v["id"]] = v
        for a in d["actresses_upserted"]:
            actresses_seen[a["id"]] = a
        if not d["has_more"]:
            last_rev = d["next_rev"]
            assert d["sources"] is not None and len(d["sources"]) == 1
            assert d["facets"] is not None
            break
        cursor_type = d["next_cursor_type"]
        cursor_id = d["next_cursor_id"]

    assert len(videos_seen) == 120
    assert len(actresses_seen) == 40
    assert chunks >= 4
    assert last_rev > 0

    # 2. Reconnect with ZERO changes -> up_to_date=True with empty arrays!
    r_idle = client.get(f"/api/sync/delta?since_rev={last_rev}&sync_epoch={sync_epoch}")
    assert r_idle.status_code == 200
    d_idle = r_idle.json()
    assert d_idle["up_to_date"] is True
    assert d_idle["videos_upserted"] == []
    assert d_idle["videos_deleted"] == []
    assert d_idle["actresses_upserted"] == []
    assert d_idle["actresses_deleted"] == []

    # 3. Mutate 1 video (watched+rating), rename 1 actress, delete 1 video, add 1 video!
    sorted_vids = sorted(videos_seen.keys())
    vid_patch = sorted_vids[0]
    vid_delete = sorted_vids[1]
    act_rename = sorted(actresses_seen.keys())[0]

    assert client.patch(f"/api/videos/{vid_patch}", json={"watched": True, "rating": "Best"}).status_code == 200
    assert client.patch(f"/api/actresses/{act_rename}", json={"name": "Renamed Star"}).status_code == 200
    assert client.post("/api/files/delete-video", json={"video_id": vid_delete, "delete_original_file": False, "confirmed": True}).status_code == 200

    with rt.db_for("default").tx() as conn:
        now = time.time()
        conn.execute(
            """
            INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, probe_status, is_missing, primary_actress_id, added_at, updated_at)
            VALUES (?, 'C:\\LargeLib_default\\brand_new.mp4', 'brand_new.mp4', 'Brand New Video', 'mp4', 9999, 'ok', 0, ?, ?, ?)
            """,
            (src_id, act_rename, now, now),
        )
        new_vid_id = int(conn.execute("SELECT id FROM videos WHERE filename = 'brand_new.mp4'").fetchone()["id"])

    # 4. Incremental delta returns ONLY the changed entities!
    r_delta = client.get(f"/api/sync/delta?since_rev={last_rev}&sync_epoch={sync_epoch}")
    assert r_delta.status_code == 200
    dd = r_delta.json()
    assert dd["up_to_date"] is False
    assert dd["reset_required"] is False
    up_vid_ids = {v["id"] for v in dd["videos_upserted"]}
    assert vid_patch in up_vid_ids
    assert new_vid_id in up_vid_ids
    assert len(up_vid_ids) == 2
    assert vid_delete in dd["videos_deleted"]
    up_act_map = {a["id"]: a for a in dd["actresses_upserted"]}
    assert act_rename in up_act_map
    assert up_act_map[act_rename]["name"] == "Renamed Star"

    # 5. Super User isolation: Super User delta sync has its own separate sync_epoch & 0 Default videos
    assert client.post("/api/profiles/superuser/setup", json={"password": "StrongPassword!1", "confirm_password": "StrongPassword!1"}).status_code == 200
    r_su = client.get("/api/sync/delta?since_rev=0")
    assert r_su.status_code == 200
    su_d = r_su.json()
    assert su_d["sync_epoch"] != sync_epoch
    assert su_d["videos_upserted"] == []
