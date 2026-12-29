"""Round-2 regression tests for scan relink, metadata tags, face-scan grouping, and tagging."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from framekeep.api import FramekeepRuntime
from framekeep.grouping import run_face_scan_job
from framekeep.media import find_ffmpeg_binary
from framekeep.scanner import scan_sources
from framekeep.vision_ai import MultiModelVisionReviewer, _evenly_spaced_frames
from framekeep.vocabulary import extract_metadata_tags


def _make_mp4(path: Path, dur: float = 122.0) -> None:
    ffmpeg = find_ffmpeg_binary("ffmpeg")
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=2:duration={dur}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
        timeout=60,
    )


def _add_source(db: Any, path: Path, name: str) -> int:
    now = time.time()
    with db.tx() as conn:
        return int(
            conn.execute(
                "INSERT INTO sources (path, name, status, created_at) VALUES (?, ?, 'online', ?)",
                (str(path), name, now),
            ).lastrowid
        )


def test_metadata_ignores_generic_filename_tokens() -> None:
    cases = {
        r"D:\Lib\pro_res_clip.mp4": set(),
        r"D:\Lib\cam_001.mp4": set(),
        r"D:\Lib\mix_001.mp4": set(),
        r"D:\Lib\finish_clip.mp4": set(),
        r"D:\Lib\toy_review.mp4": set(),
        r"D:\Lib\wet_paint.mp4": set(),
        r"D:\Lib\pair_skating.mp4": set(),
        r"D:\Lib\feet_01.mp4": set(),
        r"D:\Lib\leather_jacket.mp4": set(),
        r"D:\Lib\shower_scene.mp4": {"Shower / Bath"},
        r"D:\Lib\Studio\clip.mp4": {"Professional"},
    }
    for path, expected in cases.items():
        tags = {item["tag"] for item in extract_metadata_tags(path, r"D:\Lib")}
        assert tags == expected, (path, tags)


def test_analyze_prunes_stale_metadata_and_keeps_filename_provenance(tmp_path: Path, monkeypatch: Any) -> None:
    video = tmp_path / "shower_scene.mp4"
    _make_mp4(video)
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        sid = _add_source(db, tmp_path, "lib")
        scan_sources(
            db=db, config_store=rt.config_store, face_engine=rt.face_engine,
            profile="default", preview_key=None, mode="incremental",
            source_id=sid, generate_thumbs=False,
        )
        with db.read() as conn:
            vid = int(conn.execute("SELECT id FROM videos").fetchone()[0])
        now = time.time()
        with db.tx() as conn:
            conn.execute(
                "INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at) VALUES (?, 'Hardcore', 'metadata', 'applied', 0.92, 'metadata', ?, ?)",
                (vid, now, now),
            )
        rt.config_store.update_ai(selected_tagger="clip-vit-b32")
        monkeypatch.setattr(
            rt.analyzer,
            "_run_active_model_on_frames",
            lambda _frames, *, readiness=None, clip_readiness=None: (
                [
                    {"tag": "Shower / Bath", "confidence": 0.8, "source": "visual", "model_used": "clip-vit-b32"},
                    {"tag": "Indoor", "confidence": 0.7, "source": "visual", "model_used": "clip-vit-b32"},
                ],
                ["CLIP ViT-B/32"],
                0,
            ),
        )
        monkeypatch.setattr("framekeep.vision_ai._sample_video_frames", lambda *_a, **_k: [np.zeros((16, 16, 3), dtype=np.uint8)])
        rt.analyzer.analyze_video(db, vid, is_reanalyze=False)
        with db.read() as conn:
            tags = {r["tag"]: dict(r) for r in conn.execute("SELECT tag, source FROM video_tags WHERE video_id = ?", (vid,)).fetchall()}
        assert "Hardcore" not in tags
        assert tags["Shower / Bath"]["source"] == "metadata"
        assert tags["Indoor"]["source"] == "visual"
    finally:
        rt.shutdown()


def test_scan_relinks_move_across_sources_and_duplicate_survivor(tmp_path: Path) -> None:
    src_a = tmp_path / "srcA"
    src_b = tmp_path / "srcB"
    moved = src_a / "cross.mp4"
    _make_mp4(moved)
    src_b.mkdir()
    rt = FramekeepRuntime(data_dir=tmp_path / "data_cross")
    try:
        db = rt.db_for("default")
        _add_source(db, src_a, "A")
        sid_b = _add_source(db, src_b, "B")
        scan_sources(
            db=db, config_store=rt.config_store, face_engine=rt.face_engine,
            profile="default", preview_key=None, mode="incremental", generate_thumbs=False,
        )
        with db.read() as conn:
            original_id = int(conn.execute("SELECT id FROM videos").fetchone()[0])
        moved.rename(src_b / "cross.mp4")
        summary = scan_sources(
            db=db, config_store=rt.config_store, face_engine=rt.face_engine,
            profile="default", preview_key=None, mode="incremental", generate_thumbs=False,
        )
        with db.read() as conn:
            rows = [dict(r) for r in conn.execute("SELECT id, source_id, path, is_missing FROM videos").fetchall()]
        assert summary["relinked"] == 1
        assert len(rows) == 1
        assert rows[0]["id"] == original_id
        assert int(rows[0]["source_id"]) == sid_b
        assert int(rows[0]["is_missing"]) == 0
    finally:
        rt.shutdown()

    lib = tmp_path / "dups"
    first = lib / "dup_a.mp4"
    _make_mp4(first)
    second = lib / "dup_b.mp4"
    shutil.copy2(first, second)
    rt = FramekeepRuntime(data_dir=tmp_path / "data_dups")
    try:
        db = rt.db_for("default")
        sid = _add_source(db, lib, "dups")
        scan_sources(
            db=db, config_store=rt.config_store, face_engine=rt.face_engine,
            profile="default", preview_key=None, mode="incremental",
            source_id=sid, generate_thumbs=False,
        )
        with db.read() as conn:
            ids = {r["filename"]: int(r["id"]) for r in conn.execute("SELECT id, filename FROM videos").fetchall()}
        first.unlink()
        second.rename(lib / "dup_renamed.mp4")
        summary = scan_sources(
            db=db, config_store=rt.config_store, face_engine=rt.face_engine,
            profile="default", preview_key=None, mode="incremental",
            source_id=sid, generate_thumbs=False,
        )
        with db.read() as conn:
            rows = [dict(r) for r in conn.execute("SELECT id, filename, is_missing FROM videos ORDER BY id").fetchall()]
        present = [r for r in rows if int(r["is_missing"]) == 0]
        assert summary["relinked"] == 1
        assert summary["added"] == 0
        assert len(present) == 1
        assert present[0]["filename"] == "dup_renamed.mp4"
        assert present[0]["id"] in {ids["dup_a.mp4"], ids["dup_b.mp4"]}
    finally:
        rt.shutdown()


def test_face_scan_skips_grouping_when_no_video_was_scanned(tmp_path: Path, monkeypatch: Any) -> None:
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 's', 'online', ?)", (str(tmp_path), now)).lastrowid)
            vid = int(conn.execute(
                "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, is_missing, added_at, updated_at) VALUES (?, ?, 'a.mp4', 'a', 'mp4', 100, 1, 'q', 'ok', 150, 0, ?, ?)",
                (sid, str(tmp_path / "a.mp4"), now, now),
            ).lastrowid)
            aid = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)", (now, now)).lastrowid)
            conn.execute(
                "INSERT INTO face_observations (video_id, actress_id, source_kind, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'frame', ?, 0.9, 50, 1, ?)",
                (vid, aid, np.ones(128, dtype=np.float32).tobytes(), now),
            )
        import framekeep.grouping as gmod
        monkeypatch.setattr(gmod, "scan_video_faces", lambda **_kw: {"skipped": True, "face_detections": 0})
        grouped = {"called": False}

        def _should_not_group(**_kw: Any) -> dict[str, Any]:
            grouped["called"] = True
            raise AssertionError("grouping should be skipped")

        monkeypatch.setattr(gmod, "auto_group_saved_faces", _should_not_group)
        res = run_face_scan_job(
            db=db, config_store=rt.config_store, face_engine=rt.face_engine,
            profile="default", preview_key=None, scope="new",
        )
        assert res["videos_scanned"] == 0
        assert res["grouping_skipped"] is True
        assert grouped["called"] is False
    finally:
        rt.shutdown()


def test_vlm_tagging_uses_evenly_spaced_frames(tmp_path: Path) -> None:
    from framekeep.config import ConfigStore
    from framekeep.models_registry import ModelRegistry

    cs = ConfigStore(tmp_path / "cfg")
    reviewer = MultiModelVisionReviewer(ModelRegistry(cs))
    reviewer._require_ready_files = lambda _mode: {"f": "p"}  # type: ignore[method-assign]
    seen: list[int] = []

    def _encode(frame: np.ndarray, max_side: int = 768) -> str:
        seen.append(int(frame[0, 0, 0]))
        return "img"

    def _stage(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {"tags": [{"tag": "Indoor", "confidence": 0.9}], "uncertain": False, "confidence": 0.9}

    import framekeep.vision_ai as vai
    orig = vai._encode_bgr_to_jpeg_b64
    vai._encode_bgr_to_jpeg_b64 = _encode  # type: ignore[assignment]
    reviewer._call_stage = _stage  # type: ignore[method-assign]
    try:
        frames = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(12)]
        reviewer.review_video_tags(frames, review_mode="qwen_only", allowed_vocab=["Indoor"])
    finally:
        vai._encode_bgr_to_jpeg_b64 = orig  # type: ignore[assignment]
    expected = [int(f[0, 0, 0]) for f in _evenly_spaced_frames(frames, 4)]
    assert seen == expected
    assert seen[0] == 0
    assert seen[-1] == 11


def test_metadata_matches_hyphenated_phrases_without_overlap() -> None:
    cases = {
        r"D:\Lib\non-explicit.mp4": {"General"},
        r"D:\Lib\self-shot.mp4": {"Amateur"},
        r"D:\Lib\how-to.mp4": {"Tutorial / Documentary"},
        r"D:\Lib\reverse_cowgirl.mp4": {"Reverse Cowgirl"},
        r"D:\Lib\clip_69.mp4": set(),
        r"D:\Lib\sixty-nine.mp4": {"69"},
    }
    for path, expected in cases.items():
        tags = {item["tag"] for item in extract_metadata_tags(path, r"D:\Lib")}
        assert tags == expected, (path, tags)


def test_scan_does_not_relink_from_offline_source(tmp_path: Path) -> None:
    src_a = tmp_path / "srcA"
    src_b = tmp_path / "srcB"
    video = src_a / "clip.mp4"
    _make_mp4(video)
    src_b.mkdir()
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        sid_a = _add_source(db, src_a, "A")
        sid_b = _add_source(db, src_b, "B")
        kwargs = dict(db=db, config_store=rt.config_store, face_engine=rt.face_engine,
                      profile="default", preview_key=None, mode="incremental", generate_thumbs=False)
        scan_sources(**kwargs)
        shutil.copy2(video, src_b / "clip.mp4")
        src_a.rename(tmp_path / "unplugged")
        summary = scan_sources(**kwargs, source_id=sid_b)
        assert summary["relinked"] == 0
        assert summary["added"] == 1
        with db.read() as conn:
            owners = [int(r[0]) for r in conn.execute("SELECT source_id FROM videos ORDER BY id")]
        assert owners == [sid_a, sid_b]
    finally:
        rt.shutdown()


def test_face_scan_resumes_grouping_after_cancelled_face_job(tmp_path: Path, monkeypatch: Any) -> None:
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        with db.tx() as conn:
            conn.execute(
                "INSERT INTO job_history (id, job_type, status, stage, progress, summary_json, error, started_at, finished_at) "
                "VALUES ('j1', 'face_scan_new', 'cancelled', 'Cancelled', 1, '{}', NULL, 1, 2)"
            )
        import framekeep.grouping as gmod
        calls: list[int] = []
        orig = gmod.auto_group_saved_faces

        def _spy(**kw: Any) -> dict[str, Any]:
            calls.append(1)
            return orig(**kw)

        monkeypatch.setattr(gmod, "auto_group_saved_faces", _spy)
        res = run_face_scan_job(
            db=db, config_store=rt.config_store, face_engine=rt.face_engine,
            profile="default", preview_key=None, scope="new",
        )
        assert calls == [1]
        assert res["grouping_skipped"] is False
    finally:
        rt.shutdown()


def test_vlm_tagging_normalizes_confidence(tmp_path: Path) -> None:
    from framekeep.config import ConfigStore
    from framekeep.models_registry import ModelRegistry

    reviewer = MultiModelVisionReviewer(ModelRegistry(ConfigStore(tmp_path / "cfg")))
    reviewer._require_ready_files = lambda _mode: {"f": "p"}  # type: ignore[method-assign]
    reviewer._call_stage = lambda *_a, **_k: {  # type: ignore[method-assign]
        "tags": [{"tag": "Indoor", "confidence": "90%"}, {"tag": "Outdoor", "confidence": "high"}],
        "uncertain": False,
        "confidence": 95,
    }
    out = reviewer.review_video_tags([np.zeros((8, 8, 3), dtype=np.uint8)], review_mode="selective", allowed_vocab=["Indoor"])
    confs = {t["tag"]: t["confidence"] for t in out["tags"]}
    assert confs == {"Indoor": 0.9, "Outdoor": 0.85}
    assert out["vision_calls"] == 1
