"""Regression tests for the 1.0.5 folder scan, face scan, grouping, and tagging audit."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime
from framekeep.grouping import run_face_scan_job
from framekeep.media import find_ffmpeg_binary
from framekeep.scanner import scan_sources
from framekeep.vision_ai import (
    MultiModelVisionReviewer,
    StandardOnnxClassifier,
    _evenly_spaced_frames,
    _extract_vision_message_text,
)
from framekeep.vocabulary import canonicalize_tag, extract_metadata_tags

import subprocess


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


def test_canonical_tag_names_win_over_later_synonyms() -> None:
    assert canonicalize_tag("Explicit") == "Explicit"
    assert canonicalize_tag("explicit") == "Explicit"
    assert canonicalize_tag("xxx") == "Explicit"
    assert canonicalize_tag("softcore") == "Suggestive"
    assert canonicalize_tag("dance") == "Dance"
    assert canonicalize_tag("tease") == "Suggestive"
    assert canonicalize_tag("shower") == "Shower / Bath"
    assert canonicalize_tag("Hardcore") == "Hardcore"
    assert canonicalize_tag("General") == "General"


def test_metadata_tags_ignore_source_root_and_keep_relative_folders() -> None:
    root_tags = {
        item["tag"]
        for item in extract_metadata_tags(
            r"C:\Libraries\Adult Videos\Studio\General\clip_001.mp4",
            r"C:\Libraries\Adult Videos\Studio\General",
        )
    }
    assert root_tags == set()

    nested = {
        item["tag"]
        for item in extract_metadata_tags(
            r"C:\Libraries\Adult Videos\Studio\clip_001.mp4",
            r"C:\Libraries\Adult Videos",
        )
    }
    assert "Professional" in nested
    assert "Explicit" not in nested
    assert "General" not in nested

    shower = {item["tag"] for item in extract_metadata_tags(r"D:\Library\shower_scene.mp4", r"D:\Library")}
    assert "Shower / Bath" in shower
    assert "Indoor" not in shower


def test_scan_relinks_renamed_file_and_refreshes_metadata(tmp_path: Path) -> None:
    src = tmp_path / "Adult Videos" / "Studio" / "General"
    video = src / "clip_001.mp4"
    _make_mp4(video)
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            sid = int(
                conn.execute(
                    "INSERT INTO sources (path, name, status, created_at) VALUES (?, 'lib', 'online', ?)",
                    (str(src), now),
                ).lastrowid
            )
        first = scan_sources(
            db=db,
            config_store=rt.config_store,
            face_engine=rt.face_engine,
            profile="default",
            preview_key=None,
            mode="incremental",
            source_id=sid,
            generate_thumbs=False,
        )
        assert first["added"] == 1
        with db.read() as conn:
            row = dict(conn.execute("SELECT id, path FROM videos").fetchone())
            tags = {r["tag"] for r in conn.execute("SELECT tag FROM video_tags WHERE video_id = ?", (row["id"],)).fetchall()}
        assert tags == set()
        original_id = int(row["id"])

        renamed = src / "clip_001_renamed.mp4"
        video.rename(renamed)
        second = scan_sources(
            db=db,
            config_store=rt.config_store,
            face_engine=rt.face_engine,
            profile="default",
            preview_key=None,
            mode="incremental",
            source_id=sid,
            generate_thumbs=False,
        )
        assert second["relinked"] == 1
        assert second["added"] == 0
        assert second["confirmed_missing"] == 0
        with db.read() as conn:
            rows = [dict(r) for r in conn.execute("SELECT id, path, filename, is_missing FROM videos").fetchall()]
        assert len(rows) == 1
        assert rows[0]["id"] == original_id
        assert rows[0]["filename"] == "clip_001_renamed.mp4"
        assert int(rows[0]["is_missing"]) == 0
    finally:
        rt.shutdown()


def test_face_scan_reports_this_run_detections_when_nothing_new(tmp_path: Path, monkeypatch: Any) -> None:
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
        res = run_face_scan_job(
            db=db,
            config_store=rt.config_store,
            face_engine=rt.face_engine,
            profile="default",
            preview_key=None,
            scope="new",
        )
        assert res["videos_skipped"] == 1
        assert res["face_detections"] == 0
        assert res["grouping_skipped"] is True
    finally:
        rt.shutdown()


def test_vision_message_falls_back_to_reasoning_json() -> None:
    payload = {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "",
                "reasoning_content": 'Thinking...\n{"verdict": "match", "confidence": 0.91, "reason": "same face"}',
            }
        }]
    }
    text = _extract_vision_message_text(payload)
    assert '"verdict": "match"' in text


def test_evenly_spaced_frames_cover_the_clip() -> None:
    frames = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(12)]
    picked = _evenly_spaced_frames(frames, 5)
    assert len(picked) == 5
    assert int(picked[0][0, 0, 0]) == 0
    assert int(picked[-1][0, 0, 0]) == 11


def test_batch_vision_failures_are_reported(tmp_path: Path) -> None:
    from framekeep.config import ConfigStore
    from framekeep.models_registry import ModelRegistry

    cs = ConfigStore(tmp_path / "cfg")
    reviewer = MultiModelVisionReviewer(ModelRegistry(cs))
    reviewer._require_ready_files = lambda _mode: {"f": "p"}  # type: ignore[method-assign]

    def _boom(*_a: Any, **_k: Any) -> dict[str, Any]:
        raise RuntimeError("llama-server returned an empty response")

    reviewer._call_stage = _boom  # type: ignore[method-assign]
    crop = np.zeros((32, 32, 3), dtype=np.uint8)
    out = reviewer.review_face_pairs_batch(
        [
            {"crop_a_bgr": crop, "crop_b_bgr": crop, "sface_cosine": 0.5},
            {"crop_a_bgr": crop, "crop_b_bgr": crop, "sface_cosine": 0.5},
            {"crop_a_bgr": crop, "crop_b_bgr": crop, "sface_cosine": 0.5},
        ],
        review_mode="qwen_only",
    )
    assert reviewer.last_batch_all_failed is True
    assert "empty response" in str(reviewer.last_batch_warning)
    assert all(item["vision_calls"] == 0 for item in out)
    assert all(item["verdict"] == "uncertain" for item in out)


def test_lightweight_classifier_does_not_default_unmapped_classes_to_indoor() -> None:
    class _Sess:
        def get_inputs(self):
            return [type("I", (), {"name": "input"})()]

        def run(self, *_a: Any, **_k: Any):
            logits = np.zeros((1, 1000), dtype=np.float32)
            logits[0, 10] = 8.0
            return [logits]

    clf = StandardOnnxClassifier("mobilenet-v2", "unused.onnx")
    clf._sess = _Sess()  # type: ignore[assignment]
    tags = clf.tag_frames([np.zeros((32, 32, 3), dtype=np.uint8)])
    assert tags == []


def test_tagger_switch_replaces_stale_visual_tags(tmp_path: Path, monkeypatch: Any) -> None:
    video = tmp_path / "clip.mp4"
    _make_mp4(video)
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 's', 'online', ?)", (str(tmp_path), now)).lastrowid)
            vid = int(conn.execute(
                """
                INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, is_missing, analyzed_model_id, added_at, updated_at)
                VALUES (?, ?, 'clip.mp4', 'clip', 'mp4', 100, 1, 'q', 'ok', 122, 0, 'adult-content-vit', ?, ?)
                """,
                (sid, str(video), now, now),
            ).lastrowid)
            conn.execute(
                "INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at) VALUES (?, 'Indoor', 'visual', 'applied', 0.8, 'clip-vit-b32', ?, ?)",
                (vid, now, now),
            )
            conn.execute(
                "INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at) VALUES (?, 'KeepMe', 'manual', 'applied', 1.0, 'manual', ?, ?)",
                (vid, now, now),
            )
        rt.config_store.update_ai(selected_tagger="clip-vit-b32")
        monkeypatch.setattr(
            rt.analyzer, "_run_active_model_on_frames",
            lambda _frames, *, readiness=None, clip_readiness=None: (
                [{"tag": "Outdoor", "confidence": 0.8, "source": "visual", "model_used": "clip-vit-b32"}],
                ["CLIP ViT-B/32"], 0,
            ),
        )
        monkeypatch.setattr("framekeep.vision_ai._sample_video_frames", lambda *_a, **_k: [np.zeros((16, 16, 3), dtype=np.uint8)])
        rt.analyzer.analyze_video(db, vid, is_reanalyze=False)
        with db.read() as conn:
            tags = {r["tag"]: dict(r) for r in conn.execute("SELECT tag, source FROM video_tags WHERE video_id = ?", (vid,)).fetchall()}
        assert "Indoor" not in tags
        assert tags["Outdoor"]["source"] == "visual"
        assert tags["KeepMe"]["source"] == "manual"
    finally:
        rt.shutdown()


def test_settings_recommend_vision_only_when_pack_runtime_and_vram_allow(tmp_path: Path) -> None:
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        client = TestClient(rt.app)
        hw = client.get("/api/ai/settings").json()["hardware"]
        assert "recommended_use_vision_for_faces" in hw
        assert hw["recommended_pack"] == "clip-vit-b32"
        if not hw["recommended_use_vision_for_faces"]:
            assert hw["recommended_use_vision_for_faces"] is False
    finally:
        rt.shutdown()


def test_grouping_warns_when_vision_review_pack_is_not_ready(tmp_path: Path) -> None:
    from framekeep.grouping import auto_group_saved_faces

    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    try:
        rt.config_store.update_ai(use_vision_for_faces=True)
        summary = auto_group_saved_faces(
            db=rt.db_for("default"),
            config_store=rt.config_store,
            profile="default",
            preview_key=None,
            vision_reviewer=rt.vision_reviewer,
        )
        assert summary["used_vision_review"] is False
        assert summary.get("vision_warning")
    finally:
        rt.shutdown()
