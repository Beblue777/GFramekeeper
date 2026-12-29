"""GFramekeep 1.0.2 whole-app integration, security, concurrency & efficiency audit tests."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from framekeep import APP_VERSION, SCHEMA_VERSION
from framekeep.api import FramekeepRuntime
from framekeep.config import ConfigStore
from framekeep.crypto import derive_superuser_keys
from framekeep.db import ProfileDatabase
from framekeep.grouping import _recompute_primary_actresses
from framekeep.jobs import JobManager, JobRecord
from framekeep.media import ProbeResult
from framekeep.models_registry import ModelRegistry
from framekeep.scanner import scan_sources
from framekeep.streaming import HLSStreamCache


def _make_app_and_client(tmp_path: Path) -> tuple[FramekeepRuntime, TestClient]:
    rt = FramekeepRuntime(data_dir=tmp_path)
    return rt, TestClient(rt.app)


def test_v102_version_schema_indexes_and_actress_rename_changelog(tmp_path: Path) -> None:
    assert APP_VERSION == "1.0.8"
    assert SCHEMA_VERSION == 14

    db = ProfileDatabase("default", tmp_path / "default" / "catalogue.db", encrypted=False)
    try:
        with db.read() as conn:
            ver = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
            assert ver == 14

            indexes = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
            }
            for expected in (
                "idx_videos_thumbnail_rel",
                "idx_videos_still_path",
                "idx_thumb_cand_asset_rel",
                "idx_face_obs_crop_asset_rel",
                "idx_actresses_cover_asset_rel",
                "idx_actresses_ref_asset_rel",
            ):
                assert expected in indexes, f"Missing migration v10 index: {expected}"

        now = time.time()
        with db.tx() as conn:
            src_id = conn.execute(
                "INSERT INTO sources(path, name, created_at) VALUES (?, ?, ?)",
                (str(tmp_path), "Root", now),
            ).lastrowid
            act_id = conn.execute(
                "INSERT INTO actresses(name, created_at, updated_at) VALUES (?, ?, ?)",
                ("Old Name", now, now),
            ).lastrowid
            vid_id = conn.execute(
                """
                INSERT INTO videos(source_id, path, filename, title, ext, size_bytes, mtime_ns,
                                   duration, primary_actress_id, added_at, updated_at)
                VALUES (?, ?, ?, ?, 'mp4', 1000, 1, 200.0, ?, ?, ?)
                """,
                (src_id, str(tmp_path / "a.mp4"), "a.mp4", "Clip A", act_id, now, now),
            ).lastrowid
            conn.execute("DELETE FROM sync_changelog")

        # Renaming the actress must enqueue a ('video', vid_id, 'upsert') row so companion delta sync updates video credits.
        with db.tx() as conn:
            conn.execute("UPDATE actresses SET name = 'New Name', updated_at = ? WHERE id = ?", (now + 1, act_id))

        with db.read() as conn:
            rows = conn.execute(
                "SELECT entity_type, entity_id, action FROM sync_changelog"
            ).fetchall()
            assert any(r[0] == "video" and r[1] == vid_id and r[2] == "upsert" for r in rows)
    finally:
        db.close()


def test_v102_ipc_secret_cors_and_asset_confinement(tmp_path: Path) -> None:
    secret = "a" * 64
    prev = os.environ.get("FRAMEKEEP_IPC_SECRET")
    os.environ["FRAMEKEEP_IPC_SECRET"] = secret
    rt, client = _make_app_and_client(tmp_path)
    try:
        # /api/health succeeds without IPC token so launcher can probe version/readiness.
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["version"] == "1.0.8"

        # Protected loopback API rejects missing or wrong IPC secret.
        assert client.get("/api/videos").status_code == 401
        assert client.get("/api/videos", headers={"X-Framekeep-IPC-Token": "wrong"}).status_code == 401

        ok = client.get("/api/videos", headers={"X-Framekeep-IPC-Token": secret})
        assert ok.status_code == 200

        # Asset confinement blocks database/vault files and traversal outside cache/.
        prof_dir = rt.config_store.profile_dir("default")
        (prof_dir / "cache").mkdir(parents=True, exist_ok=True)
        (prof_dir / "secrets.vault").write_bytes(b"top-secret")
        (prof_dir / "cache" / "ok.jpg").write_bytes(b"\xff\xd8\xff\xd9")

        r_ok = client.get(f"/api/assets/default/cache/ok.jpg?ipc_token={secret}")
        assert r_ok.status_code == 200

        for forbidden in ("catalogue.db", "secrets.vault", "../secrets.vault", "../../default/catalogue.db"):
            resp = client.get(f"/api/assets/default/{forbidden}?ipc_token={secret}")
            assert resp.status_code in (403, 404), f"Expected block for {forbidden}, got {resp.status_code}"

        # CORS strictly rejects unknown origins and allows Tauri origin.
        bad_cors = client.get("/api/health", headers={"Origin": "https://evil.example"})
        assert bad_cors.headers.get("access-control-allow-origin") is None

        good_cors = client.get("/api/health", headers={"Origin": "http://tauri.localhost"})
        assert good_cors.headers.get("access-control-allow-origin") == "http://tauri.localhost"
    finally:
        if prev is None:
            os.environ.pop("FRAMEKEEP_IPC_SECRET", None)
        else:
            os.environ["FRAMEKEEP_IPC_SECRET"] = prev
        rt.shutdown()


def test_v102_db_manager_superuser_key_guard_above_cache(tmp_path: Path) -> None:
    rt = FramekeepRuntime(data_dir=tmp_path)
    try:
        keys = derive_superuser_keys("StrongPass!123", b"0123456789abcdef")
        su_db = rt.db_manager.get("superuser", superuser_keys=keys)
        assert su_db is not None

        # Even while cached in _dbs, missing keys MUST raise PermissionError.
        with pytest.raises(PermissionError):
            rt.db_manager.get("superuser", superuser_keys=None)
    finally:
        rt.shutdown()


def test_v102_job_manager_close_subscribers_and_pruning() -> None:
    jm = JobManager()
    sub_su = jm.subscribe("superuser", source="pc", epoch=1)
    sub_def = jm.subscribe("default", source="pc", epoch=1)

    closed = jm.close_subscribers(profile="superuser")
    assert closed == 1
    assert sub_su.closed.is_set()
    assert sub_su.queue.get_nowait() is None
    assert not sub_def.closed.is_set()

    # Finished job history prunes cleanly to MAX_FINISHED_JOBS.
    with jm._lock:
        for i in range(jm.MAX_FINISHED_JOBS + 45):
            jid = f"done-{i}"
            jm._jobs[jid] = JobRecord(
                id=jid,
                profile="default",
                job_type="test",
                status="completed",
                started_at=float(i),
                finished_at=float(i + 1),
            )
        jm._prune_finished_locked()
        assert len(jm._jobs) <= jm.MAX_FINISHED_JOBS


def test_v102_reconnect_rewrites_still_sheet_and_sidecar_paths(tmp_path: Path) -> None:
    rt, client = _make_app_and_client(tmp_path)
    try:
        old_root = tmp_path / "old_drive"
        new_root = tmp_path / "new_drive"
        new_root.mkdir(parents=True)
        (new_root / "clip.mp4").write_bytes(b"video-bytes")
        (new_root / "clip.jpg").write_bytes(b"cover-bytes")
        (new_root / "clip_sheet.jpg").write_bytes(b"sheet-bytes")

        now = time.time()
        db = rt.db_manager.get("default")
        with db.tx() as conn:
            sid = conn.execute(
                "INSERT INTO sources(path, name, status, created_at) VALUES (?, 'Old', 'offline', ?)",
                (str(old_root), now),
            ).lastrowid
            vid = conn.execute(
                """
                INSERT INTO videos(source_id, path, filename, title, ext, size_bytes, mtime_ns,
                                   duration, still_path, sheet_path, added_at, updated_at)
                VALUES (?, ?, 'clip.mp4', 'Clip', 'mp4', 11, 1, 180.0, ?, ?, ?, ?)
                """,
                (
                    sid,
                    str(old_root / "clip.mp4"),
                    str(old_root / "clip.jpg"),
                    str(old_root / "clip_sheet.jpg"),
                    now,
                    now,
                ),
            ).lastrowid
            conn.execute(
                "INSERT INTO video_sidecars(video_id, path, kind, size_bytes, mtime_ns, discovered_at) VALUES (?, ?, 'cover', 11, 1, ?)",
                (vid, str(old_root / "clip.jpg"), now),
            )

        resp = client.post(f"/api/sources/{sid}/reconnect", json={"new_path": str(new_root)})
        assert resp.status_code == 200

        with db.read() as conn:
            v = conn.execute("SELECT path, still_path, sheet_path FROM videos WHERE id = ?", (vid,)).fetchone()
            sc = conn.execute("SELECT path FROM video_sidecars WHERE video_id = ?", (vid,)).fetchone()
            assert v[0] == str(new_root / "clip.mp4")
            assert v[1] == str(new_root / "clip.jpg")
            assert v[2] == str(new_root / "clip_sheet.jpg")
            assert sc[0] == str(new_root / "clip.jpg")
    finally:
        rt.shutdown()


def test_v102_scanner_clears_visual_tags_and_preserves_manual(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    vid_file = media_dir / "movie.mp4"
    vid_file.write_bytes(b"v1-contents")

    cfg = ConfigStore(tmp_path / "cfg")
    db = ProfileDatabase("default", cfg.profile_dir("default") / "catalogue.db", encrypted=False)
    try:
        now = time.time()
        with db.tx() as conn:
            sid = conn.execute(
                "INSERT INTO sources(path, name, status, created_at) VALUES (?, 'Media', 'online', ?)",
                (str(media_dir), now),
            ).lastrowid
            vid = conn.execute(
                """
                INSERT INTO videos(source_id, path, filename, title, ext, size_bytes, mtime_ns,
                                   quick_hash, duration, added_at, updated_at)
                VALUES (?, ?, 'movie.mp4', 'Movie', 'mp4', ?, 1, 'old-hash', 200.0, ?, ?)
                """,
                (sid, str(vid_file), vid_file.stat().st_size, now, now),
            ).lastrowid
            conn.execute(
                "INSERT INTO video_tags(video_id, tag, source, status, confidence, created_at, updated_at) VALUES (?, 'old-visual', 'visual', 'applied', 0.9, ?, ?)",
                (vid, now, now),
            )
            conn.execute(
                "INSERT INTO video_tags(video_id, tag, source, status, confidence, created_at, updated_at) VALUES (?, 'keep-manual', 'manual', 'applied', 1.0, ?, ?)",
                (vid, now, now),
            )

        # Change file content so incremental scan invalidates stale AI/visual tags.
        vid_file.write_bytes(b"v2-updated-contents")
        import framekeep.scanner as scanner_mod

        monkeypatch.setattr(
            scanner_mod,
            "probe_video",
            lambda _p: ProbeResult(
                status="ok",
                duration=210.0,
                width=1280,
                height=720,
                fps=30.0,
                bitrate=1_000_000,
                video_codec="h264",
                audio_codec="aac",
            ),
        )
        scan_sources(
            db=db,
            config_store=cfg,
            face_engine=None,
            profile="default",
            preview_key=None,
            mode="incremental",
            generate_thumbs=False,
        )

        with db.read() as conn:
            tags = {
                row[0]: row[1]
                for row in conn.execute("SELECT tag, source FROM video_tags WHERE video_id = ?", (vid,)).fetchall()
            }
            assert "old-visual" not in tags
            assert tags.get("keep-manual") == "manual"
    finally:
        db.close()


def test_v102_recompute_primary_skips_unchanged_female_prob_churn(tmp_path: Path) -> None:
    db = ProfileDatabase("default", tmp_path / "default" / "catalogue.db", encrypted=False)
    try:
        now = time.time()
        with db.tx() as conn:
            act_id = conn.execute(
                "INSERT INTO actresses(name, female_prob, created_at, updated_at) VALUES (?, ?, ?, ?)",
                ("Stable Actress", 0.91, now, now),
            ).lastrowid
            src_id = conn.execute(
                "INSERT INTO sources(path, name, created_at) VALUES (?, 'Root', ?)",
                (str(tmp_path), now),
            ).lastrowid
            vid_id = conn.execute(
                """
                INSERT INTO videos(source_id, path, filename, title, ext, size_bytes, mtime_ns,
                                   duration, primary_actress_id, primary_actress_locked, added_at, updated_at)
                VALUES (?, ?, 'v.mp4', 'V', 'mp4', 1000, 1, 180.0, ?, 1, ?, ?)
                """,
                (src_id, str(tmp_path / "v.mp4"), act_id, now, now),
            ).lastrowid
            conn.execute(
                """
                INSERT INTO face_observations(video_id, actress_id, source_kind, embedding,
                                              female_prob, sharpness, det_score, created_at)
                VALUES (?, ?, 'frame', ?, 0.91, 10.0, 0.95, ?)
                """,
                (vid_id, act_id, b"\x00" * 16, now),
            )
            conn.execute("DELETE FROM sync_changelog")

        with db.tx() as conn:
            _recompute_primary_actresses(conn)

        with db.read() as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM sync_changelog WHERE entity_type='actress' AND entity_id=?",
                (act_id,),
            ).fetchone()[0]
            assert cnt == 0
    finally:
        db.close()


def test_v102_hls_generation_guard_and_orphan_safe_prune(tmp_path: Path) -> None:
    cache = HLSStreamCache(tmp_path / "hls", max_cache_mb=1)
    cache.max_cache_bytes = 200
    g0 = cache._current_gen("superuser")
    cache.clear_profile("superuser")
    assert cache._current_gen("superuser") == g0 + 1

    # Create an active segment dir with init.mp4 + sibling .m4s and an orphaned dir with only init.mp4.
    active_dir = cache.cache_root / "default" / "active"
    active_dir.mkdir(parents=True)
    active_init = active_dir / "init.mp4"
    active_seg = active_dir / "seg_00001.m4s"
    active_init.write_bytes(b"I" * 120)
    active_seg.write_bytes(b"S" * 120)

    orphan_dir = cache.cache_root / "default" / "orphan"
    orphan_dir.mkdir(parents=True)
    orphan_init = orphan_dir / "init.mp4"
    orphan_init.write_bytes(b"O" * 120)
    os.utime(orphan_init, (1000, 1000))

    cache._prune_cache_if_needed(protected_dir=active_dir, force=True)
    assert active_init.exists()
    assert active_seg.exists()
    assert not orphan_init.exists()


def test_v102_models_registry_atomic_write_concurrency(tmp_path: Path) -> None:
    cfg = ConfigStore(tmp_path / "cfg")
    reg = ModelRegistry(cfg)
    errors: list[Exception] = []

    def writer(idx: int) -> None:
        try:
            for j in range(15):
                reg.save_manifest({"worker": idx, "step": j})
        except Exception as exc:
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(30):
                data = reg.load_manifest()
                if data:
                    assert "worker" in data and "step" in data
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    threads.append(threading.Thread(target=reader))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    leftovers = list(reg.manifest_path().parent.glob("*.tmp"))
    assert leftovers == []
    final = json.loads(reg.manifest_path().read_text(encoding="utf-8"))
    assert "worker" in final and "step" in final
