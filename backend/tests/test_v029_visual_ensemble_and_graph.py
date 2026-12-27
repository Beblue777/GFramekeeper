"""Tests for GFramekeep 0.29.1:
- Real ONNX inference on bundled SCRFD-10GF, ArcFace WebFace600K R50 (Flip-TTA),
  Face Occluder (FIQA), and Age-Free Performer Role filter (strictly NO age output).
- AdaFace IR-101 registered as separate downloadable pack (not bundled).
- Unified update check covering BOTH included and downloadable packs + override update into model_dir.
- DB Migration v9 columns & backward compatibility.
- Female actress vs male co-star primary_actress_id prioritization + hide_male_costar_groups.
- AS-Norm hub suppression, constrained graph barbell-cut anti-chaining, and 512-D ensemble retrieval.
- 2x2 multi-pose VLM montage generation & review_face_pair.
- Rotated face detection transform math + temporal micro-burst tracklet linking.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from fastapi.testclient import TestClient

from framekeep import APP_VERSION, SCHEMA_VERSION
from framekeep.api import FramekeepRuntime
from framekeep.grouping import (
    GroupProfile,
    _assign_within_video_groups,
    _audit_and_separate_misgrouped_videos,
    _bbox_iou,
    _emb_to_bytes,
    _is_clean_saved_obs,
    _l2_normalize,
    _pool_dual_sim,
    _recompute_primary_actresses,
    _retrieve_candidates_0153,
    cluster_face_groups_0153,
)
from framekeep.models_registry import PACKS_BY_ID
from framekeep.thumbnails import (
    FaceEngine,
    _rotate_image_expanded,
    _map_points_affine,
    align_face_5pt,
    select_ort_providers,
)
from framekeep.vision_ai import MultiModelVisionReviewer, build_face_montage_bgr


def _rand_unit(rng: np.random.Generator, dim: int = 128) -> np.ndarray:
    v = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
    return v / (float(np.linalg.norm(v)) + 1e-8)


def _perturb(base: np.ndarray, rng: np.random.Generator, target_cos: float) -> np.ndarray:
    noise = _rand_unit(rng, len(base))
    noise = noise - float(np.dot(noise, base)) * base
    noise = noise / (float(np.linalg.norm(noise)) + 1e-8)
    s = float(np.sqrt(max(0.0, 1.0 - target_cos * target_cos)))
    return _l2_normalize(target_cos * base + s * noise)


def test_029_version_bundled_packs_and_real_onnx_inference(tmp_path: Path):
    assert APP_VERSION == "1.0.4"
    assert SCHEMA_VERSION == 11

    rt = FramekeepRuntime(data_dir=tmp_path / "d029")
    try:
        client = TestClient(rt.app)
        ai = client.get("/api/ai/settings").json()
        packs_by_id = {p["id"]: p for p in ai["packs"]}

        # All 4 new bundled ensemble packs MUST be ready out of the box!
        for pid in ("yunet-sface", "scrfd-10g", "arcface-w600k", "face-occluder", "performer-role-face", "clip-vit-b32"):
            assert packs_by_id[pid]["ready"] is True, f"{pid} should be bundled & ready"
            assert packs_by_id[pid]["is_included"] is True
            assert packs_by_id[pid]["source_location"] == "bundled"

        # AdaFace IR-101 MUST be separate downloadable pack (NOT bundled!)
        ada = packs_by_id["adaface-ir101"]
        assert ada["bundled_eligible"] is False
        assert ada["is_included"] is False
        assert ada["ready"] is False
        assert "adaface_ir101.onnx" in PACKS_BY_ID["adaface-ir101"].files[0].url
        # Pin the ONNX file digest, not the Hugging Face Xet hash.
        assert PACKS_BY_ID["adaface-ir101"].files[0].sha256 == "6168ed3961838a871e706e8e5ebbf963de2821ecb3f64da9d5c3fd373cc80c65"
        assert PACKS_BY_ID["adaface-ir101"].files[0].sha256 != "e423af001c6387227e3c3f1831e2d63753444fa063ecf3ce8c16eb31e2afcc49"

        stack = ai["face_ensemble_stack"]
        assert stack["scrfd_ready"] is True
        assert stack["w600k_ready"] is True
        assert stack["occluder_ready"] is True
        assert stack["role_filter_ready"] is True
        assert stack["active_provider"] in select_ort_providers(prefer_gpu=True)

        # Smoke real ONNX inference on a synthetic 112x112 BGR crop
        crop = np.full((112, 112, 3), 140, dtype=np.uint8)
        cv2.circle(crop, (56, 56), 34, (190, 175, 160), -1)
        cv2.circle(crop, (42, 46), 5, (30, 30, 30), -1)
        cv2.circle(crop, (70, 46), 5, (30, 30, 30), -1)
        cv2.line(crop, (44, 80), (68, 80), (90, 40, 40), 2)

        ens = rt.face_engine.embed_ensemble_from_crop(crop, det_score=0.92, sharpness=65.0)
        assert ens["w600k"] is not None and ens["w600k"].shape == (512,)
        assert abs(float(np.linalg.norm(ens["w600k"])) - 1.0) < 1e-3
        assert ens["occlusion_score"] is not None and 0.0 <= ens["occlusion_score"] <= 1.0
        assert ens["female_prob"] is not None and 0.0 <= ens["female_prob"] <= 1.0
        assert ens["fiqa_quality"] > 0.0
        # Strictly NO age field anywhere in ensemble result!
        assert "age" not in ens
        assert all("age" not in k.lower() for k in ens.keys())

        # Verify rotated affine round-trip + alignment helper
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        rot, inv_m = _rotate_image_expanded(img, 40.0)
        assert rot.shape[0] > 240 and rot.shape[1] > 320
        pts = np.array([[100.0, 80.0], [160.0, 80.0]], dtype=np.float32)
        mapped = _map_points_affine(pts, inv_m)
        assert mapped.shape == (2, 2)
        aligned = align_face_5pt(crop, [(38, 52), (73, 52), (56, 72), (42, 92), (71, 92)])
        assert aligned.shape == (112, 112, 3)

        # Verify IoU helper & temporal tracklet linking across disjoint frames
        assert _bbox_iou([10, 10, 50, 50], [15, 15, 50, 50]) > 0.60
        rng = np.random.default_rng(290)
        base_id = _rand_unit(rng, 128)
        far_pose = _perturb(base_id, rng, 0.30)  # Below static threshold, bridged by tracklet_id!
        obs_trk = [
            {"source_kind": "frame", "source_ref": "10.0s", "frame_key": "v1:f0", "embedding": base_id, "det_score": 0.92, "sharpness": 80.0, "tracklet_id": "v1:trk1"},
            {"source_kind": "frame", "source_ref": "10.35s", "frame_key": "v1:f0_b1", "embedding": far_pose, "det_score": 0.88, "sharpness": 70.0, "tracklet_id": "v1:trk1"},
        ]
        assigned, _ = _assign_within_video_groups(obs_trk)
        assert assigned[0]["local_group"] == assigned[1]["local_group"]
    finally:
        rt.shutdown()


def test_029_unified_update_check_all_included_and_downloadable_and_override(tmp_path: Path):
    bundled_role = PACKS_BY_ID["performer-role-face"]
    role_url = bundled_role.files[0].url
    ada_spec = PACKS_BY_ID["adaface-ir101"]
    ada_url = ada_spec.files[0].url

    override_bytes = b"OVERRIDE_WEIGHTS_" + b"\x01" * (bundled_role.files[0].size_bytes + 512)
    override_sha = hashlib.sha256(override_bytes).hexdigest()

    seen_urls: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(f"{req.method}:{req.url}")
        if req.method == "HEAD":
            if str(req.url) == role_url:
                return httpx.Response(200, headers={"ETag": f'"{override_sha}"', "Content-Length": str(len(override_bytes))})
            if str(req.url) == ada_url:
                return httpx.Response(200, headers={"ETag": f'"{ada_spec.files[0].sha256}"', "Content-Length": str(ada_spec.files[0].size_bytes)})
            return httpx.Response(200, headers={"ETag": '"same"', "Content-Length": "1024"})
        if req.method == "GET" and str(req.url) == role_url:
            return httpx.Response(200, content=override_bytes, headers={"ETag": f'"{override_sha}"', "Content-Length": str(len(override_bytes))})
        return httpx.Response(404)

    rt = FramekeepRuntime(data_dir=tmp_path / "upd029", download_transport=httpx.MockTransport(_handler))
    try:
        client = TestClient(rt.app)
        # Check ALL models (both included & downloadable)
        chk_all = client.post("/api/ai/models/check-updates", json={"scope": "all"}).json()
        assert chk_all["included_checked"] >= 5
        assert chk_all["downloadable_checked"] >= 5
        assert "performer-role-face" in chk_all["updated_pack_ids"]
        packs_map = {p["id"]: p for p in chk_all["packs"]}
        # Uninstalled downloadable AdaFace reports remote_status == 'available' (not falsely counted as update!)
        assert packs_map["adaface-ir101"]["remote_status"] == "available"
        assert packs_map["adaface-ir101"]["remote_available"] is True
        assert packs_map["adaface-ir101"]["update_available"] is False

        # Scope-filtered checks
        chk_inc = client.post("/api/ai/models/check-updates", json={"scope": "included"}).json()
        assert chk_inc["downloadable_checked"] == 0 and chk_inc["included_checked"] >= 5
        chk_dl = client.post("/api/ai/models/check-updates", json={"scope": "downloadable"}).json()
        assert chk_dl["included_checked"] == 0 and chk_dl["downloadable_checked"] >= 5

        # Apply update to an INCLUDED pack -> writes safe override in model_dir without mutating models_bundled/
        dl = client.post("/api/ai/models/performer-role-face/download?blocking=true").json()["download"]
        assert dl["state"] == "Ready"
        after = client.get("/api/ai/settings").json()
        role_after = next(p for p in after["packs"] if p["id"] == "performer-role-face")
        assert role_after["source_location"] == "override"
        assert role_after["is_included"] is True
        assert role_after["update_available"] is False
    finally:
        rt.shutdown()


def test_029_male_costar_priority_and_hide_toggle(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "role029")
    try:
        client = TestClient(rt.app)
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES ('C:\\\\Media', 'Media', 'online', ?)", (now,)).lastrowid)
            # Male co-star has MORE detections (3 frames) than female actress (2 frames),
            # but female_prob clearly identifies the female performer for primary_actress_id!
            male_id = int(conn.execute("INSERT INTO actresses (name, is_named, female_prob, created_at, updated_at) VALUES (NULL, 0, 0.08, ?, ?)", (now, now)).lastrowid)
            fem_id = int(conn.execute("INSERT INTO actresses (name, is_named, female_prob, created_at, updated_at) VALUES (NULL, 0, 0.94, ?, ?)", (now, now)).lastrowid)
            vid = int(conn.execute(
                "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, added_at, updated_at) VALUES (?, 'C:\\\\Media\\\\duo.mp4', 'duo.mp4', 'Duo', 'mp4', 1000, 1, 'h', 'ok', 200.0, ?, ?)",
                (sid, now, now),
            ).lastrowid)
            emb = _emb_to_bytes(np.ones(128, dtype=np.float32))
            for i in range(3):
                conn.execute(
                    "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, female_prob, created_at) VALUES (?, ?, 'frame', ?, ?, 0.92, 60.0, 0.08, ?)",
                    (vid, male_id, f"m{i}", emb, now),
                )
            for i in range(2):
                conn.execute(
                    "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, female_prob, created_at) VALUES (?, ?, 'frame', ?, ?, 0.92, 60.0, 0.94, ?)",
                    (vid, fem_id, f"f{i}", emb, now),
                )
            _recompute_primary_actresses(conn, filter_male_costars=True)
            chosen = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (vid,)).fetchone()[0]
            assert int(chosen) == fem_id

        # With hide_male_costar_groups=True, unnamed 0-video male co-star card is hidden when include_secondary=true
        client.put("/api/ai/settings", json={"hide_male_costar_groups": True})
        hidden = client.get("/api/actresses?include_secondary=true").json()["items"]
        assert all(a["id"] != male_id for a in hidden)
        assert any(a["id"] == fem_id for a in hidden)
        shown = client.get("/api/actresses?include_secondary=true&include_costars=true").json()["items"]
        assert any(a["id"] == male_id for a in shown)
    finally:
        rt.shutdown()


def test_029_512d_ensemble_clustering_and_vlm_2x2_montage(tmp_path: Path):
    rng = np.random.default_rng(291)
    # Two videos of the SAME actress where SFace (128-D) is borderline (0.40) due to makeup/lighting,
    # while BOTH 512-D backbones (AdaFace + ArcFace W600K) agree strongly!
    sf_base = _rand_unit(rng, 128)
    w_base = _rand_unit(rng, 512)
    a_base = _rand_unit(rng, 512)
    g1 = GroupProfile(
        1,
        np.stack([sf_base]),
        np.array([1.0], dtype=np.float32),
        w600k_embeddings=np.stack([w_base]),
        adaface_embeddings=np.stack([a_base]),
    )
    g2 = GroupProfile(
        2,
        np.stack([_perturb(sf_base, rng, 0.40)]),
        np.array([1.0], dtype=np.float32),
        w600k_embeddings=np.stack([_perturb(w_base, rng, 0.62)]),
        adaface_embeddings=np.stack([_perturb(a_base, rng, 0.60)]),
    )
    # A third lookalike where SFace says 0.63 (borderline match) but 512-D AdaFace strongly vetoes!
    g3 = GroupProfile(
        3,
        np.stack([_perturb(sf_base, rng, 0.63)]),
        np.array([1.0], dtype=np.float32),
        w600k_embeddings=np.stack([_perturb(w_base, rng, 0.14)]),
        adaface_embeddings=np.stack([_perturb(a_base, rng, 0.12)]),
    )
    res = cluster_face_groups_0153([g1, g2, g3], enable_asnorm=False)
    clusters = list(res["final_clusters"].values())
    assert any({1, 2}.issubset(set(c)) for c in clusters), "512-D ensemble should recover true match g1+g2"
    assert not any({1, 3}.issubset(set(c)) for c in clusters), "512-D ensemble must veto lookalike g3"

    # 2x2 Multi-Pose VLM Montage verification
    crops = [np.full((112, 112, 3), i * 50, dtype=np.uint8) for i in range(1, 5)]
    montage = build_face_montage_bgr(crops, tile_size=128)
    assert montage.shape == (262, 262, 3)  # 2x2 tiles (128px) + 2px outer/inner borders

    captured: dict[str, Any] = {}

    class _FakeBackend:
        def query_vision(self, *, model_name: str, model_path: str, mmproj_path: str, prompt: str, images_b64: list[str]) -> dict[str, Any]:
            captured["prompt"] = prompt
            captured["count"] = len(images_b64)
            return {"verdict": "match", "confidence": 0.91, "reason": "matching nose bridge and eye spacing"}

    rt = FramekeepRuntime(data_dir=tmp_path / "vlm029", vision_backend=_FakeBackend())
    try:
        mm_dir = rt.config_store.model_dir() / "multi-model-vision"
        mm_dir.mkdir(parents=True, exist_ok=True)
        for fn in (
            "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            "mmproj-Qwen2.5-VL-7B-Instruct-F16.gguf",
            "MiniCPM-V-4_5-Q4_K_M.gguf",
            "mmproj-MiniCPM-V-4_5-F16.gguf",
            "Qwen3.5-9B-Instruct-Q4_K_M.gguf",
            "mmproj-Qwen3.5-9B-F16.gguf",
        ):
            (mm_dir / fn).write_bytes(b"GGUF" + b"\x00" * 2048)
        reviewer = MultiModelVisionReviewer(rt.registry, backend=_FakeBackend())
        out = reviewer.review_face_pair(crops[0], crops[1], sface_cosine=0.49, review_mode="qwen_only", crops_a=crops, crops_b=crops[:2])
        assert out["verdict"] == "match"
        assert "2x2 montage" in captured["prompt"]
        assert "craniofacial" in captured["prompt"]
        assert captured["count"] == 2
    finally:
        rt.shutdown()


def test_0291_scrfd_closeup_zoom_out_and_session_caching(tmp_path: Path):
    """Verify SCRFD detects tight close-up Olivetti faces, FaceEngine caches OpenCV objects, and invalidate_cache resets them."""
    from sklearn.datasets import fetch_olivetti_faces
    import sys as _sys

    root = Path(__file__).resolve().parents[2]
    _sys.path.insert(0, str(root / "scripts"))
    from run_real_olivetti_benchmark import _olivetti_to_bgr

    data = fetch_olivetti_faces(data_home=str(root / ".toolchains" / "olivetti_cache"), shuffle=False)
    bgr = _olivetti_to_bgr(data.images[0])

    rt = FramekeepRuntime(data_dir=tmp_path / "cache0291")
    try:
        faces = rt.face_engine.detect_faces(bgr, score_threshold=0.45)
        assert faces, "Expected face detection on Olivetti sample"
        assert faces[0].detector_kind.startswith("scrfd"), f"Expected SCRFD close-up detection, got {faces[0].detector_kind}"
        # Off-center rectangular 16:9 test catches any X/Y anchor center transpose bug in SCRFD!
        wide = np.full((480, 960, 3), 80, dtype=np.uint8)
        wide[80:400, 580:900] = bgr[0:320, 0:320]
        wfaces = rt.face_engine.detect_faces(wide, score_threshold=0.45)
        assert wfaces and wfaces[0].detector_kind.startswith("scrfd")
        assert 580.0 <= wfaces[0].x <= 700.0 and 40.0 <= wfaces[0].y <= 150.0, f"Misplaced SCRFD box: {wfaces[0].x}, {wfaces[0].y}"
        rt.face_engine.align_and_embed(bgr, faces[0])
        assert rt.face_engine._sface_ort_sess is not None or rt.face_engine._sface_rec is not None
        sess_id = id(rt.face_engine._sface_ort_sess or rt.face_engine._sface_rec)
        rt.face_engine.align_and_embed(bgr, faces[0])
        assert id(rt.face_engine._sface_ort_sess or rt.face_engine._sface_rec) == sess_id, "SFace recognizer should be cached across faces"

        rt.face_engine.invalidate_cache()
        assert rt.face_engine._sface_ort_sess is None
        assert rt.face_engine._sface_rec is None
        assert rt.face_engine._scrfd is None
        assert rt.face_engine._pack_path_cache == {}
    finally:
        rt.shutdown()


def test_0291_clean_saved_obs_preserves_scrfd_and_rejects_heavy_occlusion():
    base = {
        "det_score": 0.64,
        "sharpness": 45.0,
        "pose_yaw": 0.1,
        "pose_pitch": 0.1,
        "bbox_json": "[10, 10, 80, 80]",
    }
    assert _is_clean_saved_obs({**base, "detector_kind": "scrfd", "occlusion_score": 0.80}) is True
    assert _is_clean_saved_obs({**base, "detector_kind": "yunet", "occlusion_score": 0.80}) is False
    assert _is_clean_saved_obs({**base, "detector_kind": "scrfd", "occlusion_score": 0.20}) is False


def test_0291_w600k_wired_through_within_video_audit_and_rival_comember(tmp_path: Path):
    rng = np.random.default_rng(2911)
    sf_a = _rand_unit(rng, 128)
    w_a = _rand_unit(rng, 512)
    w_other = _perturb(w_a, rng, 0.10)

    # 1. _pool_dual_sim honors arcface-w600k veto & boost
    m1 = {"embedding": sf_a, "aux_embedding": w_a, "aux_model_id": "arcface-w600k", "w600k": w_a}
    obs_match = {"embedding": _perturb(sf_a, rng, 0.42), "aux_embedding": _perturb(w_a, rng, 0.62), "aux_model_id": "arcface-w600k", "w600k": _perturb(w_a, rng, 0.62)}
    obs_veto = {"embedding": _perturb(sf_a, rng, 0.63), "aux_embedding": w_other, "aux_model_id": "arcface-w600k", "w600k": w_other}
    assert _pool_dual_sim(obs_match, [m1], (sf_a, w_a, "arcface-w600k")) >= 0.50
    assert _pool_dual_sim(obs_veto, [m1], (sf_a, w_a, "arcface-w600k")) <= 0.25

    # 2. Rival co-member non-rival check: g1, g2, g3 are all the SAME actress via W600K (SFace borderline ~0.44)
    # Place g2 & g3 in a genuine same-actress W600K neighborhood (dot(g2, g3) >= 0.52) so they act as co-members, not rivals.
    w_mid = _perturb(w_a, rng, 0.76)
    sf_mid = _perturb(sf_a, rng, 0.52)
    g1 = GroupProfile(1, np.stack([sf_a]), np.array([1.0], dtype=np.float32), w600k_embeddings=np.stack([w_a]))
    g2 = GroupProfile(2, np.stack([_perturb(sf_mid, rng, 0.85)]), np.array([1.0], dtype=np.float32), w600k_embeddings=np.stack([_perturb(w_mid, rng, 0.82)]))
    g3 = GroupProfile(3, np.stack([_perturb(sf_mid, rng, 0.85)]), np.array([1.0], dtype=np.float32), w600k_embeddings=np.stack([_perturb(w_mid, rng, 0.82)]))
    res = cluster_face_groups_0153([g1, g2, g3], enable_asnorm=False)
    assert len(res["final_clusters"]) == 1, "Unmerged W600K co-members must not block each other as rivals"

    # 3. _audit_and_separate_misgrouped_videos Step C uses W600K to eject outlier & retain true match
    rt = FramekeepRuntime(data_dir=tmp_path / "audit0291")
    try:
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES ('C:\\\\Media', 'Media', 'online', ?)", (now,)).lastrowid)
            aid = int(conn.execute(
                "INSERT INTO actresses (name, is_named, is_favorite, reference_embedding, ref_emb_w600k, female_prob, created_at, updated_at) VALUES ('Alice', 1, 0, ?, ?, 0.91, ?, ?)",
                (_emb_to_bytes(sf_a), _emb_to_bytes(w_a), now, now),
            ).lastrowid)
            v_keep = int(conn.execute(
                "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, 'C:\\\\Media\\\\keep.mp4', 'keep.mp4', 'Keep', 'mp4', 1000, 1, 'h1', 'ok', 200.0, ?, ?, ?)",
                (sid, aid, now, now),
            ).lastrowid)
            v_eject = int(conn.execute(
                "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, 'C:\\\\Media\\\\eject.mp4', 'eject.mp4', 'Eject', 'mp4', 1000, 1, 'h2', 'ok', 200.0, ?, ?, ?)",
                (sid, aid, now, now),
            ).lastrowid)
            # v_keep: borderline SFace 0.42 but strong W600K 0.62 -> MUST STAY with Alice
            conn.execute(
                "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, emb_w600k, aux_embedding, aux_model_id, det_score, sharpness, female_prob, detector_kind, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 'vk:t', ?, ?, ?, 'arcface-w600k', 0.68, 60.0, 0.92, 'scrfd', 1, ?)",
                (v_keep, aid, _emb_to_bytes(_perturb(sf_a, rng, 0.42)), _emb_to_bytes(_perturb(w_a, rng, 0.62)), _emb_to_bytes(_perturb(w_a, rng, 0.62)), now),
            )
            # v_eject: borderline SFace 0.63 but W600K contradicts (0.10) -> MUST BE EJECTED with female_prob preserved!
            conn.execute(
                "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, emb_w600k, aux_embedding, aux_model_id, det_score, sharpness, female_prob, detector_kind, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 've:t', ?, ?, ?, 'arcface-w600k', 0.70, 60.0, 0.87, 'scrfd', 1, ?)",
                (v_eject, aid, _emb_to_bytes(_perturb(sf_a, rng, 0.63)), _emb_to_bytes(w_other), _emb_to_bytes(w_other), now),
            )
            audit = _audit_and_separate_misgrouped_videos(conn)
            assert audit["named_ejected"] == 1
            keep_aid = int(conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v_keep,)).fetchone()[0])
            eject_aid = int(conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v_eject,)).fetchone()[0])
            assert keep_aid == aid
            assert eject_aid != aid
            eject_fprob = conn.execute("SELECT female_prob FROM actresses WHERE id = ?", (eject_aid,)).fetchone()[0]
            assert eject_fprob is not None and abs(float(eject_fprob) - 0.87) < 1e-3
    finally:
        rt.shutdown()


def test_0291_512d_ivf_retrieval_above_8000_exemplars():
    """Verify 512-D alternate-pose retrieval stays active above 8,000 exemplars via spherical IVF multi-probe."""
    rng = np.random.default_rng(2912)
    n_groups = 2010  # 2010 * 4 = 8040 > 8000 exemplars!
    sf_all = rng.normal(0.0, 1.0, size=(n_groups, 4, 128)).astype(np.float32)
    sf_all /= np.linalg.norm(sf_all, axis=2, keepdims=True) + 1e-8
    w_all = rng.normal(0.0, 1.0, size=(n_groups, 4, 512)).astype(np.float32)
    w_all /= np.linalg.norm(w_all, axis=2, keepdims=True) + 1e-8

    # Plant a single shared alternate pose between group 0 and group 1500 in 512-D W600K ONLY
    planted = _rand_unit(rng, 512)
    w_all[0, 3] = planted
    w_all[1500, 3] = _perturb(planted, rng, 0.96)
    groups = [
        GroupProfile(
            i + 1,
            sf_all[i],
            np.ones(4, dtype=np.float32),
            w600k_embeddings=w_all[i],
        )
        for i in range(n_groups)
    ]
    cands = _retrieve_candidates_0153(groups, cand_floor=0.42)
    assert 1500 in cands.get(0, {}), "IVF multi-probe must retrieve planted 512-D alternate-pose pair above 8,000 exemplars"


def test_0291_actress_serialization_includes_female_prob_and_merge_respects_role_filter(tmp_path: Path):
    rt = FramekeepRuntime(data_dir=tmp_path / "ser0291")
    try:
        client = TestClient(rt.app)
        db = rt.db_for("default")
        now = time.time()
        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES ('C:\\\\Media', 'Media', 'online', ?)", (now,)).lastrowid)
            male_id = int(conn.execute("INSERT INTO actresses (name, is_named, female_prob, created_at, updated_at) VALUES (NULL, 0, 0.09, ?, ?)", (now, now)).lastrowid)
            fem_id = int(conn.execute("INSERT INTO actresses (name, is_named, female_prob, created_at, updated_at) VALUES (NULL, 0, 0.93, ?, ?)", (now, now)).lastrowid)
            extra_id = int(conn.execute("INSERT INTO actresses (name, is_named, female_prob, created_at, updated_at) VALUES (NULL, 0, 0.92, ?, ?)", (now, now)).lastrowid)
            vid = int(conn.execute(
                "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, added_at, updated_at) VALUES (?, 'C:\\\\Media\\\\pair.mp4', 'pair.mp4', 'Pair', 'mp4', 1000, 1, 'hp', 'ok', 200.0, ?, ?)",
                (sid, now, now),
            ).lastrowid)
            emb = _emb_to_bytes(np.ones(128, dtype=np.float32))
            for i in range(3):
                conn.execute(
                    "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, female_prob, created_at) VALUES (?, ?, 'frame', ?, ?, 0.92, 60.0, 0.09, ?)",
                    (vid, male_id, f"pm{i}", emb, now),
                )
            for i in range(2):
                conn.execute(
                    "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, female_prob, created_at) VALUES (?, ?, 'frame', ?, ?, 0.92, 60.0, 0.93, ?)",
                    (vid, fem_id, f"pf{i}", emb, now),
                )
            _recompute_primary_actresses(conn, filter_male_costars=True)

        # Merge unrelated extra_id into fem_id via API -> recompute MUST preserve fem_id over male_id!
        mres = client.post("/api/actresses/merge", json={"winner_id": fem_id, "absorbed_id": extra_id})
        assert mres.status_code == 200
        with db.read() as conn:
            chosen = int(conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (vid,)).fetchone()[0])
            assert chosen == fem_id

        acts = client.get("/api/actresses?include_secondary=true&include_costars=true").json()["items"]
        by_id = {a["id"]: a for a in acts}
        assert by_id[fem_id]["female_prob"] is not None and by_id[fem_id]["female_prob"] > 0.85
        assert by_id[male_id]["female_prob"] is not None and by_id[male_id]["female_prob"] < 0.15

        delta = client.get("/api/sync/delta").json()
        # Drain delta/snapshot until actresses appear if paginated, or check directly on /api/sync/delta
        all_delta_acts = list(delta.get("actresses_upserted", []))
        if delta.get("has_more"):
            d2 = client.get(
                "/api/sync/delta",
                params={"cursor_type": delta["next_cursor_type"], "cursor_id": delta["next_cursor_id"]},
            ).json()
            all_delta_acts.extend(d2.get("actresses_upserted", []))
        d_by_id = {a["id"]: a for a in all_delta_acts}
        assert d_by_id[fem_id]["female_prob"] is not None and d_by_id[fem_id]["female_prob"] > 0.85
    finally:
        rt.shutdown()


def test_0292_clip_update_check_does_not_corrupt_vocab_npz(tmp_path: Path):
    """Ensure CLIP ViT-B/32 online update check ignores local .npz vocab and preserves it on visual update."""
    from framekeep.vision_ai import ClipViTB32Tagger

    clip_spec = PACKS_BY_ID["clip-vit-b32"]
    vis_spec = next(f for f in clip_spec.files if f.filename == "clip-vit-b32-visual.onnx")
    voc_spec = next(f for f in clip_spec.files if f.filename == "clip-vit-b32-vocab-embeddings.npz")
    assert voc_spec.url == "", "Local generated CLIP vocab .npz must not point at text_model_quantized.onnx"

    # Phase 1: Remote visual ETag matches bundled SHA -> up_to_date (NOT false update!)
    mode = {"updated": False}
    bundled_vis = Path(__file__).resolve().parents[2] / "models_bundled" / "clip-vit-b32" / vis_spec.filename
    vis_bytes = bundled_vis.read_bytes()
    vis_sha = hashlib.sha256(vis_bytes).hexdigest()

    def _handler(req: httpx.Request) -> httpx.Response:
        if str(req.url) == vis_spec.url:
            if not mode["updated"]:
                if req.method == "HEAD":
                    return httpx.Response(200, headers={"ETag": f'"{vis_sha}"', "Content-Length": str(len(vis_bytes))})
            else:
                # Simulated updated visual ONNX (still valid real ONNX bytes with a different ETag)
                fake_new_etag = "a" * 64
                if req.method == "HEAD":
                    return httpx.Response(200, headers={"ETag": f'"{fake_new_etag}"', "Content-Length": str(len(vis_bytes))})
                if req.method == "GET":
                    return httpx.Response(200, content=vis_bytes, headers={"ETag": f'"{fake_new_etag}"', "Content-Length": str(len(vis_bytes))})
        return httpx.Response(200, headers={"ETag": '"same"', "Content-Length": "1024"})

    rt = FramekeepRuntime(data_dir=tmp_path / "clip0292", download_transport=httpx.MockTransport(_handler))
    try:
        client = TestClient(rt.app)
        chk1 = client.post("/api/ai/models/check-updates", json={"pack_ids": ["clip-vit-b32"]}).json()
        p1 = next(p for p in chk1["packs"] if p["id"] == "clip-vit-b32")
        assert p1["update_available"] is False
        assert p1["remote_status"] == "up_to_date"

        # Phase 2: Simulated upstream visual update -> download preserves valid .npz vocab file!
        mode["updated"] = True
        chk2 = client.post("/api/ai/models/check-updates", json={"pack_ids": ["clip-vit-b32"]}).json()
        p2 = next(p for p in chk2["packs"] if p["id"] == "clip-vit-b32")
        assert p2["update_available"] is True

        dl = client.post("/api/ai/models/clip-vit-b32/download?blocking=true").json()["download"]
        assert dl["state"] == "Ready"

        out_voc = rt.config_store.model_dir() / "clip-vit-b32" / voc_spec.filename
        out_vis = rt.config_store.model_dir() / "clip-vit-b32" / vis_spec.filename
        assert out_voc.is_file() and out_voc.stat().st_size == voc_spec.size_bytes
        loaded = np.load(str(out_voc), allow_pickle=True)
        assert "labels" in loaded and "embeddings" in loaded
        loaded.close()

        tagger = ClipViTB32Tagger(str(out_vis), str(out_voc), prefer_gpu=False)
        frame = np.full((224, 224, 3), 120, dtype=np.uint8)
        tags = tagger.tag_frames([frame], top_k=3)
        assert isinstance(tags, list)
    finally:
        rt.shutdown()


def test_0292_scan_new_invalidates_legacy_0290_face_sig_and_skips_unchanged_sheet_read(tmp_path: Path, monkeypatch):
    """Legacy 0.29.0 face_scanned_sig without :det0292 must auto-rescan; unchanged sheet skips read_bytes()."""
    from framekeep.grouping import FACE_DETECTOR_SCAN_REV, scan_video_faces

    rt = FramekeepRuntime(data_dir=tmp_path / "sig0292")
    try:
        db = rt.db_for("default")
        now = time.time()
        sheet_file = tmp_path / "fake_sheet.jpg"
        blank = np.full((120, 180, 3), 90, dtype=np.uint8)
        ok, jpg = cv2.imencode(".jpg", blank)
        assert ok
        sheet_file.write_bytes(jpg.tobytes())
        st = sheet_file.stat()
        sheet_sig = f"{st.st_size}:{st.st_mtime_ns}:{hashlib.sha256(jpg.tobytes()).hexdigest()[:24]}"

        with db.tx() as conn:
            sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'Src', 'online', ?)", (str(tmp_path), now)).lastrowid)
            legacy_sig = "1000:1:abc123"
            vid = int(conn.execute(
                """
                INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash,
                                    probe_status, duration, sheet_path, face_scanned_sig, face_scanned_review_mode,
                                    added_at, updated_at)
                VALUES (?, ?, 'missing_vid.mp4', 'Missing', 'mp4', 1000, 1, 'abc123',
                        'ok', 200.0, ?, ?, 'vision', ?, ?)
                """,
                (sid, str(tmp_path / "missing_vid.mp4"), str(sheet_file), legacy_sig, now, now),
            ).lastrowid)
            conn.execute(
                "INSERT OR REPLACE INTO sheet_scan_cache (video_id, sheet_path, sheet_sig, status, face_count, scanned_at) VALUES (?, ?, ?, 'ok', 0, ?)",
                (vid, str(sheet_file), sheet_sig, now),
            )
            vrow = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())

        # First incremental scan MUST re-scan because legacy_sig lacks ':det0292'
        r1 = scan_video_faces(
            db=db, config_store=rt.config_store, face_engine=rt.face_engine,
            profile="default", preview_key=None, video_row=vrow, force=False,
        )
        assert r1["skipped"] is False
        with db.read() as conn:
            vrow2 = dict(conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchone())
        assert str(vrow2["face_scanned_sig"]).endswith(f":{FACE_DETECTOR_SCAN_REV}")

        # Second incremental scan MUST skip AND avoid calling read_bytes() on unchanged sheet!
        orig_read_bytes = Path.read_bytes
        sheet_reads = 0

        def _counting_read_bytes(self_p: Path) -> bytes:
            nonlocal sheet_reads
            if self_p.resolve() == sheet_file.resolve():
                sheet_reads += 1
            return orig_read_bytes(self_p)

        monkeypatch.setattr(Path, "read_bytes", _counting_read_bytes)
        r2 = scan_video_faces(
            db=db, config_store=rt.config_store, face_engine=rt.face_engine,
            profile="default", preview_key=None, video_row=vrow2, force=False,
        )
        assert r2["skipped"] is True
        assert sheet_reads == 0
    finally:
        rt.shutdown()


def test_0292_directml_provider_and_analyzer_cache_invalidation(tmp_path: Path):
    import os
    import onnxruntime as ort
    from framekeep.thumbnails import create_ort_session

    if os.name == "nt":
        assert "DmlExecutionProvider" in ort.get_available_providers()
    assert "CPUExecutionProvider" in select_ort_providers(prefer_gpu=False)
    assert select_ort_providers(prefer_gpu=False) == ["CPUExecutionProvider"]

    rt = FramekeepRuntime(data_dir=tmp_path / "dml0292")
    try:
        client = TestClient(rt.app)
        # Verify prefer_gpu=False creates CPU-only session
        w_path = rt.face_engine._pack_file_path("arcface-w600k", "w600k_r50.onnx")
        assert w_path
        cpu_sess = create_ort_session(w_path, prefer_gpu=False)
        assert cpu_sess.get_providers()[0] == "CPUExecutionProvider"

        # Seed analyzer cache and verify PUT /api/ai/settings invalidates it
        rt.analyzer._clip_cache["dummy"] = object()  # type: ignore[assignment]
        rt.analyzer._onnx_cache["dummy"] = object()  # type: ignore[assignment]
        resp = client.put("/api/ai/settings", json={"prefer_gpu": False})
        assert resp.status_code == 200
        assert rt.analyzer._clip_cache == {}
        assert rt.analyzer._onnx_cache == {}
        assert resp.json()["face_ensemble_stack"]["active_provider"] == "CPUExecutionProvider"
    finally:
        rt.shutdown()
