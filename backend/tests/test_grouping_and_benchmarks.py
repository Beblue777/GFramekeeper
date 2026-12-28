"""Section 9.5 & 9.6 verification: 0.15.3 Actress Grouping Engine, sheet-aware anchoring,
hard exclusions, offline saved-face grouping, and grouping quality & 15,024-group scale benchmarks.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from framekeep.api import FramekeepRuntime
from framekeep.grouping import (
    GroupProfile,
    _assign_within_video_groups,
    _emb_to_bytes,
    _l2_normalize,
    auto_group_saved_faces,
    cluster_face_groups_0153,
    compute_filename_pair_clue,
    deduplicate_distinct_views,
    merge_actress_records,
)


def _rand_unit(rng: np.random.Generator, dim: int = 128) -> np.ndarray:
    v = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def _perturb(base: np.ndarray, rng: np.random.Generator, target_cos: float) -> np.ndarray:
    """Create a unit vector at exact cosine similarity `target_cos` from `base`."""
    noise = _rand_unit(rng, len(base))
    # Orthogonalize noise against base
    noise = noise - float(np.dot(noise, base)) * base
    noise = noise / (np.linalg.norm(noise) + 1e-8)
    sin_val = float(np.sqrt(max(0.0, 1.0 - target_cos * target_cos)))
    out = target_cos * base + sin_val * noise
    return _l2_normalize(out)


def test_within_video_sheet_anchoring_rejects_unrelated_costar_and_deduplicates_copies():
    rng = np.random.default_rng(101)
    primary_id = _rand_unit(rng)
    costar_id = _rand_unit(rng)

    # Video has core frames of primary actress + repeated copy + sheet tiles containing BOTH primary & unrelated costar
    obs = [
        {"source_kind": "thumbnail", "source_ref": "thumb", "frame_key": "f0", "embedding": _perturb(primary_id, rng, 0.90), "det_score": 0.95, "sharpness": 120.0},
        {"source_kind": "frame", "source_ref": "30s", "frame_key": "f1", "embedding": _perturb(primary_id, rng, 0.86), "det_score": 0.92, "sharpness": 100.0},
        {"source_kind": "sheet_tile", "source_ref": "tile_0", "frame_key": "s0", "embedding": _perturb(primary_id, rng, 0.80), "det_score": 0.90, "sharpness": 95.0},
        # Unrelated co-star on the screenshot sheet!
        {"source_kind": "sheet_tile", "source_ref": "tile_1", "frame_key": "s1", "embedding": _perturb(costar_id, rng, 0.92), "det_score": 0.91, "sharpness": 110.0},
        # Co-appearing person in same frame as primary
        {"source_kind": "frame", "source_ref": "30s", "frame_key": "f1", "embedding": _perturb(costar_id, rng, 0.88), "det_score": 0.88, "sharpness": 90.0},
    ]

    assigned, same_frame = _assign_within_video_groups(obs)
    primary_lg = assigned[0]["local_group"]
    sheet_primary = assigned[2]
    sheet_costar = assigned[3]
    coappear = assigned[4]

    assert sheet_primary["local_group"] == primary_lg
    assert sheet_primary["eligible_cross_video"] is True
    # Unrelated costar on sheet MUST NOT enter primary's group!
    assert sheet_costar["local_group"] != primary_lg
    # Same-frame exclusion recorded between primary and co-appearing person!
    assert tuple(sorted((primary_lg, coappear["local_group"]))) in same_frame

    # Repeated copies of the exact same shot count as ONE view
    e_dup = np.stack([primary_id, _perturb(primary_id, rng, 0.985), _perturb(primary_id, rng, 0.99)], axis=0)
    dedup_e, _, _ = deduplicate_distinct_views(e_dup, np.array([10.0, 9.0, 8.0], dtype=np.float32), ["frame", "frame", "frame"])
    assert len(dedup_e) == 1


def test_hard_exclusions_anti_chaining_offline_grouping_and_manual_protections(tmp_path: Path):
    rng = np.random.default_rng(202)
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_grp")
    client = TestClient(rt.app)
    db = rt.db_for("default")

    # Seed offline source (folder doesn't exist on disk!) + 5 videos with saved face observations
    id_alice = _rand_unit(rng)
    id_bob = _rand_unit(rng)
    id_named_1 = _rand_unit(rng)
    # Anti-chaining test: A matches B weakly, B matches C weakly, A and C are unrelated!
    vec_a = _rand_unit(rng)
    vec_b = _perturb(vec_a, rng, 0.50)
    vec_c = _perturb(vec_b, rng, 0.50)
    # Push vec_c orthogonal to vec_a so dot(vec_a, vec_c) is tiny
    vec_c = _l2_normalize(vec_c - float(np.dot(vec_c, vec_a)) * vec_a + 0.50 * vec_b)

    now = time.time()
    with db.tx() as conn:
        sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES ('Z:\\\\OfflineDrive', 'OfflineDrive', 'offline', ?)", (now,)).lastrowid)
        # Create 6 actress groups
        a1 = int(conn.execute("INSERT INTO actresses (name, is_named, is_favorite, created_at, updated_at) VALUES ('Alice', 1, 1, ?, ?)", (now, now)).lastrowid)
        a2 = int(conn.execute("INSERT INTO actresses (name, is_named, is_favorite, created_at, updated_at) VALUES (NULL, 0, 0, ?, ?)", (now, now)).lastrowid)
        # Two distinct named identities with similar embeddings -> MUST NEVER auto-merge!
        n1 = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES ('Clara', 1, ?, ?)", (now, now)).lastrowid)
        n2 = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES ('Diane', 1, ?, ?)", (now, now)).lastrowid)
        # Two groups with same_frame exclusion -> MUST NEVER auto-merge!
        sf1 = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)", (now, now)).lastrowid)
        sf2 = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)", (now, now)).lastrowid)
        conn.execute("INSERT INTO actress_exclusions (actress_a, actress_b, reason, created_at) VALUES (?, ?, 'same_frame', ?)", (min(sf1, sf2), max(sf1, sf2), now))

        def _add_vid(fname: str, aid: int, emb: np.ndarray, src_kind: str = "frame"):
            vid = int(conn.execute(
                "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, ?, ?, ?, 'mp4', 1000, 1, 'q', 'ok', 200.0, ?, ?, ?)",
                (sid, f"Z:\\OfflineDrive\\{fname}", fname, fname, aid, now, now),
            ).lastrowid)
            conn.execute(
                "INSERT INTO face_observations (video_id, actress_id, source_kind, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, ?, ?, 0.95, 100.0, 1, ?)",
                (vid, aid, src_kind, _emb_to_bytes(emb), now),
            )
            return vid

        # Alice (named) & a2 (unnamed) have strong multi-view agreement -> MUST merge into Alice!
        v1 = _add_vid("alice_1.mp4", a1, _perturb(id_alice, rng, 0.92), "thumbnail")
        v2 = _add_vid("alice_2.mp4", a2, _perturb(id_alice, rng, 0.90), "sheet_tile")
        conn.execute("INSERT INTO face_observations (video_id, actress_id, source_kind, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'frame', ?, 0.91, 95.0, 1, ?)", (v1, a1, _emb_to_bytes(_perturb(id_alice, rng, 0.85)), now))
        conn.execute("INSERT INTO face_observations (video_id, actress_id, source_kind, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'frame', ?, 0.91, 95.0, 1, ?)", (v2, a2, _emb_to_bytes(_perturb(id_alice, rng, 0.84)), now))

        # Clara & Diane are separately named even though close -> MUST NOT merge!
        _add_vid("clara.mp4", n1, id_named_1)
        _add_vid("diane.mp4", n2, _perturb(id_named_1, rng, 0.88))

        # sf1 & sf2 have same_frame exclusion even though identical embedding -> MUST NOT merge!
        _add_vid("sf1.mp4", sf1, id_bob)
        _add_vid("sf2.mp4", sf2, _perturb(id_bob, rng, 0.95))

    # Run offline auto-group saved faces (drive Z:\OfflineDrive does not exist!)
    res = auto_group_saved_faces(db=db, config_store=rt.config_store, profile="default", preview_key=None)
    assert res["groups_merged"] == 1
    assert res["videos_displayed"] == 6

    with db.read() as conn:
        # a2 merged into Alice (preserving Alice's name & favorite!)
        alice_row = conn.execute("SELECT * FROM actresses WHERE id = ?", (a1,)).fetchone()
        assert alice_row["name"] == "Alice" and alice_row["is_favorite"] == 1
        assert conn.execute("SELECT * FROM actresses WHERE id = ?", (a2,)).fetchone() is None
        # Clara & Diane remain separate!
        assert conn.execute("SELECT COUNT(*) FROM actresses WHERE id IN (?, ?)", (n1, n2)).fetchone()[0] == 2
        # Same-frame excluded sf1 & sf2 remain separate!
        assert conn.execute("SELECT COUNT(*) FROM actresses WHERE id IN (?, ?)", (sf1, sf2)).fetchone()[0] == 2
        # Exclusive primary actress ownership: every video has at most one primary_actress_id
        assert conn.execute("SELECT COUNT(*) FROM videos WHERE primary_actress_id = ?", (a1,)).fetchone()[0] == 2

    # Test anti-chaining on pure A-B-C weak bridge
    g_a = GroupProfile(1, np.stack([vec_a]), np.array([1.0], dtype=np.float32))
    g_b = GroupProfile(2, np.stack([vec_b]), np.array([1.0], dtype=np.float32))
    g_c = GroupProfile(3, np.stack([vec_c]), np.array([1.0], dtype=np.float32))
    chain_res = cluster_face_groups_0153([g_a, g_b, g_c])
    # A and C must NOT end up in the same cluster!
    for members in chain_res["final_clusters"].values():
        assert not (1 in members and 3 in members)
    rt.shutdown()


def test_benchmark_160_videos_sheet_lift_and_400_face_multi_pose_and_15024_scale():
    """Section 9.6 Benchmarks:
    1. 400-face (40 identities x 10 poses) labeled multi-pose fixture: baseline single-anchor vs 0.15.3.
    2. 160-video (40 identities x 4 videos = 240 true same-person pairs) sheet-lift fixture.
    3. 15,024-group synthetic scale fixture with 4,000 planted pairs (measuring recovery, false merges, time, RAM).
    """
    rng = np.random.default_rng(153)

    # --- Benchmark A: 400 labeled face groups (40 people x 10 poses = 1,800 true pairs) ---
    # Each identity has a canonical base + 2 pose sub-modes (frontal & 3/4 profile);
    # 0.15.3 multi-pose alternate-view retrieval + anti-chaining recovers far more pairs than single-anchor!
    n_ids = 40
    per_id = 10
    true_labels_400: dict[int, int] = {}
    groups_400_baseline: list[GroupProfile] = []
    groups_400_0153: list[GroupProfile] = []

    gid = 1
    for person in range(n_ids):
        frontal = _rand_unit(rng)
        profile_pose = _perturb(frontal, rng, 0.66)
        for sample_idx in range(per_id):
            true_labels_400[gid] = person
            # Realistic SFace intra-person similarity (~0.78-0.90 to pose mode -> 0.61-0.81 pairwise)
            if sample_idx < 6:
                v_main = _perturb(frontal, rng, float(rng.uniform(0.78, 0.90)))
                v_alt = _perturb(profile_pose, rng, float(rng.uniform(0.75, 0.87)))
            else:
                v_main = _perturb(profile_pose, rng, float(rng.uniform(0.78, 0.90)))
                v_alt = _perturb(frontal, rng, float(rng.uniform(0.75, 0.87)))

            groups_400_baseline.append(GroupProfile(gid, np.stack([v_main]), np.array([1.0], dtype=np.float32), ("frame",)))
            groups_400_0153.append(GroupProfile(gid, np.stack([v_main, v_alt]), np.array([1.2, 1.0], dtype=np.float32), ("thumbnail", "sheet_tile")))
            gid += 1

    def _eval_pairs(clusters: dict[int, list[int]], truth: dict[int, int]) -> tuple[int, int]:
        tp = 0
        fp = 0
        for members in clusters.values():
            k = len(members)
            for i in range(k):
                for j in range(i + 1, k):
                    if truth[members[i]] == truth[members[j]]:
                        tp += 1
                    else:
                        fp += 1
        return tp, fp

    base_400 = cluster_face_groups_0153(groups_400_baseline, max_passes=1, strong_single_cos=0.66, multi_pose_best=0.66, multi_pose_second=0.64)
    res_400 = cluster_face_groups_0153(groups_400_0153)
    tp_base_400, fp_base_400 = _eval_pairs(base_400["final_clusters"], true_labels_400)
    tp_0153_400, fp_0153_400 = _eval_pairs(res_400["final_clusters"], true_labels_400)
    assert fp_0153_400 == 0, f"Expected 0 false pairs in 400-face fixture, got {fp_0153_400}"
    assert tp_0153_400 > tp_base_400
    assert tp_0153_400 >= 1650  # out of 1,800 true pairs

    # --- Benchmark B: 160-video fixture (40 people x 4 videos = 240 true pairs): without vs with sheets ---
    truth_160: dict[int, int] = {}
    groups_no_sheet: list[GroupProfile] = []
    groups_with_sheet: list[GroupProfile] = []
    gid = 1
    for person in range(40):
        base = _rand_unit(rng)
        pose2 = _perturb(base, rng, 0.64)
        for v_idx in range(4):
            truth_160[gid] = person
            # 1 in 4 videos has an off-angle thumbnail only, while its screenshot sheet captures frontal pose!
            if v_idx == 3:
                v_thumb = _perturb(pose2, rng, 0.80)
                v_sheet = _perturb(base, rng, 0.84)
                groups_no_sheet.append(GroupProfile(gid, np.stack([v_thumb]), np.array([1.0], dtype=np.float32), ("thumbnail",)))
                groups_with_sheet.append(GroupProfile(gid, np.stack([v_thumb, v_sheet]), np.array([1.0, 1.1], dtype=np.float32), ("thumbnail", "sheet_tile")))
            else:
                v_thumb = _perturb(base, rng, 0.86)
                v_frame = _perturb(base, rng, 0.83)
                groups_no_sheet.append(GroupProfile(gid, np.stack([v_thumb, v_frame]), np.array([1.1, 1.0], dtype=np.float32), ("thumbnail", "frame")))
                groups_with_sheet.append(GroupProfile(gid, np.stack([v_thumb, v_frame]), np.array([1.1, 1.0], dtype=np.float32), ("thumbnail", "frame")))
            gid += 1

    tp_no_sheet, fp_no_sheet = _eval_pairs(cluster_face_groups_0153(groups_no_sheet)["final_clusters"], truth_160)
    tp_with_sheet, fp_with_sheet = _eval_pairs(cluster_face_groups_0153(groups_with_sheet)["final_clusters"], truth_160)
    assert fp_with_sheet == 0
    assert tp_with_sheet > tp_no_sheet
    assert tp_with_sheet >= 230  # out of 240 true pairs

    # --- Benchmark C: 15,024-group scale fixture with 4,000 planted pairs ---
    # 4,000 planted pairs = 8,000 groups + 7,024 distinct singleton distractor groups = 15,024 total groups!
    t0 = time.perf_counter()
    tracemalloc.start()
    n_pairs = 4000
    n_singletons = 15024 - (2 * n_pairs)
    truth_15k: dict[int, int] = {}
    groups_15k: list[GroupProfile] = []

    # Generate normalized random embeddings fast in vectorized NumPy
    pair_bases = rng.normal(0.0, 1.0, size=(n_pairs, 128)).astype(np.float32)
    pair_bases /= np.linalg.norm(pair_bases, axis=1, keepdims=True) + 1e-8
    noise1 = rng.normal(0.0, 1.0, size=(n_pairs, 128)).astype(np.float32)
    noise1 -= np.sum(noise1 * pair_bases, axis=1, keepdims=True) * pair_bases
    noise1 /= np.linalg.norm(noise1, axis=1, keepdims=True) + 1e-8
    noise2 = rng.normal(0.0, 1.0, size=(n_pairs, 128)).astype(np.float32)
    noise2 -= np.sum(noise2 * pair_bases, axis=1, keepdims=True) * pair_bases
    noise2 /= np.linalg.norm(noise2, axis=1, keepdims=True) + 1e-8

    # Cosine between partner A and partner B is ~0.72 (strong real same-person similarity)
    c_val = 0.85
    s_val = float(np.sqrt(1.0 - c_val * c_val))
    partner_a = c_val * pair_bases + s_val * noise1
    partner_b = c_val * pair_bases + s_val * noise2
    partner_a /= np.linalg.norm(partner_a, axis=1, keepdims=True) + 1e-8
    partner_b /= np.linalg.norm(partner_b, axis=1, keepdims=True) + 1e-8

    gid = 1
    for i in range(n_pairs):
        truth_15k[gid] = i
        groups_15k.append(GroupProfile(gid, partner_a[i : i + 1], np.array([1.0], dtype=np.float32), ("thumbnail",)))
        gid += 1
        truth_15k[gid] = i
        groups_15k.append(GroupProfile(gid, partner_b[i : i + 1], np.array([1.0], dtype=np.float32), ("sheet_tile",)))
        gid += 1

    singletons = rng.normal(0.0, 1.0, size=(n_singletons, 128)).astype(np.float32)
    singletons /= np.linalg.norm(singletons, axis=1, keepdims=True) + 1e-8
    for j in range(n_singletons):
        truth_15k[gid] = n_pairs + j
        groups_15k.append(GroupProfile(gid, singletons[j : j + 1], np.array([1.0], dtype=np.float32), ("frame",)))
        gid += 1

    assert len(groups_15k) == 15024
    res_15k = cluster_face_groups_0153(groups_15k, max_passes=3)
    elapsed_15k = time.perf_counter() - t0
    _cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tp_15k, fp_15k = _eval_pairs(res_15k["final_clusters"], truth_15k)
    assert fp_15k == 0, f"Expected 0 false pairs in 15,024-group fixture, got {fp_15k}"
    assert tp_15k == 4000, f"Expected all 4,000 planted pairs recovered, got {tp_15k}"

    # Persist real measured benchmark report for release documentation!
    report = {
        "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "benchmark_400_labeled_multi_pose": {
            "total_true_pairs": 1800,
            "baseline_single_anchor_recovered": tp_base_400,
            "baseline_false_pairs": fp_base_400,
            "v0153_recovered": tp_0153_400,
            "v0153_false_pairs": fp_0153_400,
        },
        "benchmark_160_videos_sheet_lift": {
            "total_true_pairs": 240,
            "without_sheets_recovered": tp_no_sheet,
            "without_sheets_false_pairs": fp_no_sheet,
            "with_sheets_0153_recovered": tp_with_sheet,
            "with_sheets_0153_false_pairs": fp_with_sheet,
        },
        "benchmark_15024_groups_scale": {
            "total_groups": 15024,
            "planted_pairs": 4000,
            "recovered_pairs": tp_15k,
            "false_pairs": fp_15k,
            "elapsed_seconds": round(elapsed_15k, 3),
            "peak_traced_mb": round(peak_mem / (1024 * 1024), 2),
        },
    }
    out_path = Path(__file__).resolve().parents[2] / "docs" / "BENCHMARK_RESULTS.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def test_face_scan_gracefully_handles_missing_llama_runtime_and_pairing_autostarts_lan(tmp_path: Path, monkeypatch):
    import socket
    from framekeep.vision_ai import LlamaServerBackend

    # Simulate a borderline pair when llama-server runtime is unavailable;
    # grouping and folder face scan must succeed via SFace without crashing.
    monkeypatch.setattr(LlamaServerBackend, "is_runtime_available", lambda self, model_dir=None: False)

    rt = FramekeepRuntime(data_dir=tmp_path / "fk_resilient")
    rt.config_store.update_ai(use_vision_for_faces=True, review_mode="selective")

    rng = np.random.default_rng(707)
    base = _rand_unit(rng)
    now = time.time()
    db = rt.db_for("default")
    with db.tx() as conn:
        sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'Offline', 'offline', ?)", (str(tmp_path / "missing_dir"), now)).lastrowid)
        a1 = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)", (now, now)).lastrowid)
        a2 = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)", (now, now)).lastrowid)
        for idx, (aid, emb) in enumerate([(a1, base), (a2, _perturb(base, rng, 0.56))]):
            vid = int(conn.execute(
                "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, ?, ?, ?, 'mp4', 1000, 1, 'q', 'ok', 200.0, ?, ?, ?)",
                (sid, str(tmp_path / f"v_{idx}.mp4"), f"v_{idx}.mp4", f"v_{idx}", aid, now, now),
            ).lastrowid)
            conn.execute(
                "INSERT INTO face_observations (video_id, actress_id, source_kind, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', ?, 0.94, 95.0, 1, ?)",
                (vid, aid, _emb_to_bytes(emb), now),
            )

    summary = auto_group_saved_faces(
        db=db,
        config_store=rt.config_store,
        profile="default",
        preview_key=None,
        vision_reviewer=rt.vision_reviewer,
    )
    assert "groups_examined" in summary
    assert summary.get("vision_calls", 0) == 0

    client = TestClient(rt.app)
    scan_res = client.post("/api/faces/scan-folder", json={"blocking": True})
    assert scan_res.status_code == 200
    scan_payload = scan_res.json()
    job_doc = scan_payload.get("job", scan_payload)
    assert job_doc.get("status") in {"completed", "ok", "queued"}
    # Notice: auto_group_saved_faces records vision_warning when runtime unavailable
    assert summary.get("vision_warning") or summary.get("vision_disabled") is True

    # Ensure LAN pairing auto-starts the stopped LAN listener on a free port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = int(s.getsockname()[1])
    rt.config_store.update_remote(bind_host="127.0.0.1", adapter_name="all", port=free_port)
    rt.lan_server.stop()
    pair_res = client.post("/api/companion/pair/start", json={})
    if pair_res.status_code == 400:
        cred_res = client.post("/api/companion/credentials", json={"username": "iphone", "password": "test-password-1234"})
        assert cred_res.status_code == 200
        pair_res = client.post("/api/companion/pair/start", json={})
    assert pair_res.status_code == 200
    pair_payload = pair_res.json()
    pairing = pair_payload.get("pairing", pair_payload)
    assert pairing.get("pairing_link", "").startswith("gframekeep://pair?")
    assert rt.config_store.config.remote.enabled is True
    assert rt.lan_server.status()["running"] is True
    rt.lan_server.stop()


def test_realistic_sface_multi_video_grouping_and_no_actress_explosion(tmp_path: Path):
    """0.18.0 regression test:
    1. 3 performers across 18 videos with realistic SFace cosines (0.48-0.55) merge cleanly into
       3 primary groups without multi-video self-rivalry blocking.
    2. Zombie unanchored single-observation sheet noise rows (0 primary videos, eligible_cross_video=0)
       are pruned automatically on auto_group_saved_faces.
    3. GET /api/actresses excludes 0-video secondary co-stars by default while retaining them in video cast_matches.
    """
    rng = np.random.default_rng(180)
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_018_sface")
    db = rt.db_for("default")
    now = time.time()

    identities = [_rand_unit(rng), _rand_unit(rng), _rand_unit(rng)]
    # Orthogonalize identities weakly so unrelated people don't accidentally match
    for idx in range(1, 3):
        identities[idx] = _l2_normalize(identities[idx] - sum(float(np.dot(identities[idx], identities[j])) * identities[j] for j in range(idx)))

    created_primary_ids: list[int] = []
    with db.tx() as conn:
        sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'Offline', 'offline', ?)", (str(tmp_path / "vids"), now)).lastrowid)
        vid_ids_by_person: dict[int, list[int]] = defaultdict(list)

        # 6 videos per performer (18 total), each starting in its own separate group with realistic SFace variation
        for pid, base in enumerate(identities):
            pose_alt = _perturb(base, rng, 0.56)
            for v_num in range(6):
                aid = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)", (now, now)).lastrowid)
                created_primary_ids.append(aid)
                vid = int(conn.execute(
                    "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, ?, ?, ?, 'mp4', 1000, 1, 'q', 'ok', 200.0, ?, ?, ?)",
                    (sid, f"Z:\\v_{pid}_{v_num}.mp4", f"v_{pid}_{v_num}.mp4", f"v_{pid}_{v_num}", aid, now, now),
                ).lastrowid)
                vid_ids_by_person[pid].append(vid)
                # Multi-view embeddings around realistic SFace Intra-ID similarity (~0.70-0.76 to mode => 0.48-0.56 pairwise)
                e1 = _perturb(base, rng, float(rng.uniform(0.71, 0.77)))
                e2 = _perturb(pose_alt, rng, float(rng.uniform(0.70, 0.76)))
                e3 = _perturb(base, rng, float(rng.uniform(0.71, 0.76)))
                conn.execute(
                    "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', ?, 0.94, 95.0, 1, ?)",
                    (vid, aid, _emb_to_bytes(e1), now),
                )
                conn.execute(
                    "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'frame', 'f1', ?, 0.91, 90.0, 1, ?)",
                    (vid, aid, _emb_to_bytes(e2), now),
                )
                conn.execute(
                    "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'sheet_tile', 's1', ?, 0.90, 88.0, 1, ?)",
                    (vid, aid, _emb_to_bytes(e3), now),
                )

        # Inject 25 zombie 0-primary-video unanchored sheet noise actresses (must be pruned!)
        for z_idx in range(25):
            zaid = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)", (now, now)).lastrowid)
            conn.execute(
                "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'sheet_tile', 'z', ?, 0.70, 20.0, 0, ?)",
                (vid_ids_by_person[0][0], zaid, _emb_to_bytes(_rand_unit(rng)), now),
            )

        # Inject 1 legitimate 0-primary-video secondary co-star with eligible_cross_video=1 (kept internally, hidden by default gallery!)
        sec_aid = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)", (now, now)).lastrowid)
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'frame', 'sec0', ?, 0.92, 95.0, 1, ?)",
            (vid_ids_by_person[0][0], sec_aid, _emb_to_bytes(_rand_unit(rng)), now),
        )
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'frame', 'sec1', ?, 0.90, 92.0, 1, ?)",
            (vid_ids_by_person[0][1], sec_aid, _emb_to_bytes(_rand_unit(rng)), now),
        )

    summary = auto_group_saved_faces(
        db=db,
        config_store=rt.config_store,
        profile="default",
        preview_key=None,
    )
    assert summary["groups_pruned"] >= 25
    assert summary["videos_displayed"] == 18

    with db.read() as conn:
        primary_groups = int(conn.execute("SELECT COUNT(DISTINCT primary_actress_id) FROM videos WHERE probe_status = 'ok' AND is_missing = 0").fetchone()[0])
        assert primary_groups <= 3, f"Expected 18 videos to consolidate to 3 performers, got {primary_groups}"
        # Every video still has exclusive ownership and total actresses dropped dramatically
        total_actresses = int(conn.execute("SELECT COUNT(*) FROM actresses").fetchone()[0])
        assert total_actresses <= 5

    client = TestClient(rt.app)
    gal_default = client.get("/api/actresses").json()
    assert gal_default["total"] == primary_groups
    assert all(item["video_count"] > 0 for item in gal_default["items"])
    # Secondary co-star appears when include_secondary=true
    gal_all = client.get("/api/actresses?include_secondary=true").json()
    assert gal_all["total"] >= gal_default["total"]
    rt.shutdown()


def test_dual_model_arcface_recovery_veto_and_unified_video_crop_backfill(tmp_path: Path):
    """0.20.0 verification:
    1) Dual-model (SFace + ArcFace ResNet-100) recovers borderline cross-pose match AND vetoes lookalike mismatch.
    2) Unified per-video fusion consolidates scan + screenshot sheet observations and backfills bundled CLIP
       secondary embeddings on existing saved face crops during auto_group_saved_faces.
    """
    import cv2

    rng = np.random.default_rng(2020)

    # Pure dual-model test: two groups of the SAME person have borderline SFace similarity (0.43)
    # that alone would stay below STRONG_SINGLE_MERGE_COS (0.58), PLUS strong ArcFace similarity (0.62) -> MUST merge!
    # Meanwhile, a lookalike has borderline SFace (0.47) but contradictory ArcFace (0.14) -> MUST VETO!
    sf_base = _rand_unit(rng, 128)
    arc_base = _rand_unit(rng, 512)
    arc_other = _rand_unit(rng, 512)

    g1 = GroupProfile(
        group_id=10,
        embeddings=np.stack([_perturb(sf_base, rng, 0.72), _perturb(sf_base, rng, 0.70)]),
        qualities=np.array([1.2, 1.0], dtype=np.float32),
        sources=("thumbnail", "sheet_tile"),
        aux_embeddings=np.stack([_perturb(arc_base, rng, 0.80), _perturb(arc_base, rng, 0.78)]),
        aux_model_id="arcface-r100",
    )
    g2 = GroupProfile(
        group_id=20,
        embeddings=np.stack([_perturb(sf_base, rng, 0.65), _perturb(sf_base, rng, 0.63)]),
        qualities=np.array([1.1, 1.0], dtype=np.float32),
        sources=("thumbnail", "sheet_tile"),
        aux_embeddings=np.stack([_perturb(arc_base, rng, 0.79), _perturb(arc_base, rng, 0.77)]),
        aux_model_id="arcface-r100",
    )
    g_lookalike = GroupProfile(
        group_id=30,
        embeddings=np.stack([_perturb(sf_base, rng, 0.69), _perturb(sf_base, rng, 0.68)]),
        qualities=np.array([1.1, 1.0], dtype=np.float32),
        sources=("thumbnail", "sheet_tile"),
        aux_embeddings=np.stack([_perturb(arc_other, rng, 0.90), _perturb(arc_other, rng, 0.88)]),
        aux_model_id="arcface-r100",
    )

    dual_res = cluster_face_groups_0153([g1, g2, g_lookalike])
    merged_clusters = [sorted(v) for v in dual_res["final_clusters"].values()]
    assert [10, 20] in merged_clusters
    assert [30] in merged_clusters

    # Full DB test: verify Schema v7 columns + unified video+sheet promotion + CLIP crop backfill!
    rt = FramekeepRuntime(data_dir=tmp_path / "dual_db")
    db = rt.db_for("default")
    crop_dir = rt.config_store.profile_media_dir("default", "face_crops")
    crop_dir.mkdir(parents=True, exist_ok=True)
    # Create a distinct synthetic 112x112 face-like crop image so real bundled CLIP ViT-B/32 runs on it!
    crop_img = np.full((112, 112, 3), 185, dtype=np.uint8)
    cv2.circle(crop_img, (40, 42), 7, (40, 30, 30), -1)
    cv2.circle(crop_img, (72, 42), 7, (40, 30, 30), -1)
    cv2.ellipse(crop_img, (56, 75), (16, 7), 0, 0, 180, (60, 45, 90), 2)
    ok, buf = cv2.imencode(".jpg", crop_img)
    assert ok
    (crop_dir / "crop_test_a.jpg").write_bytes(buf.tobytes())
    (crop_dir / "crop_test_b.jpg").write_bytes(buf.tobytes())
    rel_a = (crop_dir / "crop_test_a.jpg").relative_to(rt.config_store.profile_dir("default")).as_posix()
    rel_b = (crop_dir / "crop_test_b.jpg").relative_to(rt.config_store.profile_dir("default")).as_posix()

    now = time.time()
    sface_id = _rand_unit(rng, 128)
    sface_sheet = _perturb(sface_id, rng, 0.52)

    with db.tx() as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(face_observations)").fetchall()}
        assert {"aux_embedding", "aux_model_id"} <= cols
        sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES ('Z:\\Dual', 'Dual', 'offline', ?)", (now,)).lastrowid)
        a_main = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES ('Unified Performer', 1, ?, ?)", (now, now)).lastrowid)
        a_noise = int(conn.execute("INSERT INTO actresses (name, is_named, created_at, updated_at) VALUES (NULL, 0, ?, ?)", (now, now)).lastrowid)
        vid = int(conn.execute(
            "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, 'Z:\\Dual\\u.mp4', 'u.mp4', 'u', 'mp4', 1000, 1, 'q', 'ok', 200.0, ?, ?, ?)",
            (sid, a_main, now, now),
        ).lastrowid)
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, crop_asset_rel, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't0', ?, ?, 0.95, 100.0, 1, ?)",
            (vid, a_main, rel_a, _emb_to_bytes(sface_id), now),
        )
        # Previously unanchored sheet tile belonging to the same video performer -> unified consolidation promotes it!
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, crop_asset_rel, embedding, det_score, sharpness, eligible_cross_video, created_at) VALUES (?, ?, 'sheet_tile', 's0', ?, ?, 0.90, 90.0, 0, ?)",
            (vid, a_noise, rel_b, _emb_to_bytes(sface_sheet), now),
        )

    summary = auto_group_saved_faces(
        db=db,
        config_store=rt.config_store,
        profile="default",
        preview_key=None,
        face_engine=rt.face_engine,
    )
    assert summary["secondary_face_model"] == "arcface-w600k"
    assert summary["aux_backfilled"] >= 2
    assert summary["w600k_backfilled"] >= 2

    with db.read() as conn:
        promoted = conn.execute(
            "SELECT COUNT(*) FROM face_observations WHERE video_id = ? AND actress_id = ? AND eligible_cross_video = 1 AND emb_w600k IS NOT NULL",
            (vid, a_main),
        ).fetchone()[0]
        assert promoted == 2
    # Native 512-D rows intentionally have no legacy aux copy. A second run
    # must not reopen crops or count them as new backfills.
    repeat = auto_group_saved_faces(
        db=db, config_store=rt.config_store, profile="default", preview_key=None, face_engine=rt.face_engine,
    )
    assert repeat["aux_backfilled"] == repeat["w600k_backfilled"] == 0
    rt.shutdown()


def test_precision_blocks_lookalikes_clip_false_boost_multipass_snowball_and_splits_impure_groups(tmp_path: Path):
    """0.23.0 precision regression test:
    a) Borderline SFace lookalikes (0.45-0.52) with high CLIP cosine (0.91-0.94) MUST NOT merge.
    b) Multi-pass snowball trap (two 3-video clusters of different actresses linked only by one noisy
       0.56 bridge frame while constituent anchors sit at 0.25-0.35) MUST NOT merge across any pass.
    c) Within-video 2-actress scene (different frames, SFace ~0.41) MUST stay 2 separate tracks.
    d) Previously corrupted unnamed multi-video DB group (mixed videos from 2 actresses) MUST split
       and re-group into 2 pure actresses on auto_group_saved_faces while leaving named groups untouched.
    """
    rng = np.random.default_rng(230)

    # (a) Lookalike pair with borderline SFace (0.49) and artificially high CLIP (0.93) -> 0 false merges
    id_a = _rand_unit(rng, 128)
    id_b = _perturb(id_a, rng, 0.49)
    clip_shared = _rand_unit(rng, 512)
    g_look_a = GroupProfile(
        group_id=101,
        embeddings=np.stack([_perturb(id_a, rng, 0.92), _perturb(id_a, rng, 0.90)]),
        qualities=np.array([1.2, 1.1], dtype=np.float32),
        sources=("thumbnail", "sheet_tile"),
        aux_embeddings=np.stack([_perturb(clip_shared, rng, 0.95), _perturb(clip_shared, rng, 0.93)]),
        aux_model_id="clip-vit-b32",
    )
    g_look_b = GroupProfile(
        group_id=102,
        embeddings=np.stack([_perturb(id_b, rng, 0.91), _perturb(id_b, rng, 0.90)]),
        qualities=np.array([1.2, 1.1], dtype=np.float32),
        sources=("thumbnail", "sheet_tile"),
        aux_embeddings=np.stack([_perturb(clip_shared, rng, 0.94), _perturb(clip_shared, rng, 0.92)]),
        aux_model_id="clip-vit-b32",
    )
    look_res = cluster_face_groups_0153([g_look_a, g_look_b])
    assert look_res["groups_merged"] == 0
    assert len(look_res["final_clusters"]) == 2

    # (b) Multi-pass snowball trap: 3 videos of Person X (201..203) + 3 videos of Person Y (204..206)
    #     where X's v203 has one noisy exemplar close to Y's v204 (~0.56), while X and Y anchors sit at ~0.28.
    px = _rand_unit(rng, 128)
    py = _l2_normalize(_perturb(px, rng, 0.28))
    bridge_vec = _l2_normalize(0.56 * py + 0.56 * px)
    snowball_groups = [
        GroupProfile(201, np.stack([_perturb(px, rng, 0.93), _perturb(px, rng, 0.91)]), np.array([1.2, 1.0], np.float32), ("thumbnail", "frame")),
        GroupProfile(202, np.stack([_perturb(px, rng, 0.92), _perturb(px, rng, 0.90)]), np.array([1.2, 1.0], np.float32), ("thumbnail", "frame")),
        GroupProfile(203, np.stack([_perturb(px, rng, 0.90), _perturb(px, rng, 0.88), bridge_vec]), np.array([1.2, 1.0, 0.6], np.float32), ("thumbnail", "frame", "frame")),
        GroupProfile(204, np.stack([_perturb(py, rng, 0.93), _perturb(py, rng, 0.91)]), np.array([1.2, 1.0], np.float32), ("thumbnail", "frame")),
        GroupProfile(205, np.stack([_perturb(py, rng, 0.92), _perturb(py, rng, 0.90)]), np.array([1.2, 1.0], np.float32), ("thumbnail", "frame")),
        GroupProfile(206, np.stack([_perturb(py, rng, 0.91), _perturb(py, rng, 0.89)]), np.array([1.2, 1.0], np.float32), ("thumbnail", "frame")),
    ]
    snow_res = cluster_face_groups_0153(snowball_groups, max_passes=6)
    for members in snow_res["final_clusters"].values():
        has_x = any(m in (201, 202, 203) for m in members)
        has_y = any(m in (204, 205, 206) for m in members)
        assert not (has_x and has_y), f"Snowball false merge across identities X and Y: {members}"

    # (c) Within-video 2-actress scene (different frames, SFace ~0.41) stays 2 distinct tracks!
    obs_two = [
        {"source_kind": "thumbnail", "source_ref": "thumb", "frame_key": "f0", "embedding": _perturb(px, rng, 0.92), "det_score": 0.95, "sharpness": 110.0},
        {"source_kind": "frame", "source_ref": "15s", "frame_key": "f1", "embedding": _perturb(px, rng, 0.88), "det_score": 0.92, "sharpness": 95.0},
        {"source_kind": "frame", "source_ref": "45s", "frame_key": "f2", "embedding": _perturb(_perturb(px, rng, 0.41), rng, 0.94), "det_score": 0.92, "sharpness": 95.0},
        {"source_kind": "sheet_tile", "source_ref": "tile_1", "frame_key": "s1", "embedding": _perturb(_perturb(px, rng, 0.41), rng, 0.90), "det_score": 0.90, "sharpness": 90.0},
    ]
    assigned_two, _ = _assign_within_video_groups(obs_two)
    assert assigned_two[0]["local_group"] != assigned_two[2]["local_group"]

    # (d) 0.24.0 Self-healing separation, recheck & regrouping:
    #     - Impure unnamed mega-group containing 2x p1 + 2x p2 + 1x borderline lookalike (0.50 SFace + 0.93 CLIP)
    #       separates & re-groups cleanly into 3 pure unnamed actresses!
    #     - Named actress ('Named Star', cover on p1) with an unlocked wrongly merged p2 video (`v_b_wrong`)
    #       AND a manually locked video (`v_manual_lock`) ejects `v_b_wrong` cleanly and re-groups it with p2,
    #       while preserving both the cover video and the manually locked video on 'Named Star'!
    #     - Within-video contaminated co-star observations (0.38 SFace across different frames) are cleaned up.
    #     - Manual merge (`is_manual=True`) locks constituent videos so future auto-group runs preserve it.
    rt = FramekeepRuntime(data_dir=tmp_path / "fk_split_impure_024")
    db = rt.db_for("default")
    now = time.time()
    p1 = _rand_unit(rng, 128)
    p2 = _l2_normalize(_perturb(p1, rng, 0.12))
    p_lookalike = _perturb(p1, rng, 0.50)

    with db.tx() as conn:
        sid = int(conn.execute("INSERT INTO sources (path, name, status, created_at) VALUES (?, 'Offline', 'offline', ?)", (str(tmp_path / "s"), now)).lastrowid)
        # Impure unnamed mega-group holding 2x p1 + 2x p2 + 1x lookalike (0.50 SFace + 0.93 CLIP)
        impure_aid = int(conn.execute("INSERT INTO actresses (name, is_named, is_favorite, created_at, updated_at) VALUES (NULL, 0, 0, ?, ?)", (now, now)).lastrowid)
        named_aid = int(conn.execute("INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, created_at, updated_at) VALUES ('Named Star', 1, 0, 'crops/named_star.jpg', ?, ?)", (now, now)).lastrowid)

        p1_vids: list[int] = []
        p2_vids: list[int] = []
        for idx in range(2):
            v1 = int(conn.execute(
                "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, ?, ?, ?, 'mp4', 1000, 1, 'q', 'ok', 200.0, ?, ?, ?)",
                (sid, f"Z:\\p1_{idx}.mp4", f"p1_{idx}.mp4", f"p1_{idx}", impure_aid, now, now),
            ).lastrowid)
            p1_vids.append(v1)
            conn.execute(
                "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, aux_embedding, aux_model_id, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', ?, ?, 'clip-vit-b32', 0.94, 90.0, 0.05, 0.05, 1, ?)",
                (v1, impure_aid, _emb_to_bytes(_perturb(p1, rng, 0.92)), _emb_to_bytes(_perturb(clip_shared, rng, 0.93)), now),
            )
            conn.execute(
                "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, aux_embedding, aux_model_id, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'frame', 'f', ?, ?, 'clip-vit-b32', 0.91, 88.0, 0.08, 0.06, 1, ?)",
                (v1, impure_aid, _emb_to_bytes(_perturb(p1, rng, 0.90)), _emb_to_bytes(_perturb(clip_shared, rng, 0.92)), now),
            )

        # Inject contaminated unrelated co-star observations (0.25 SFace across 2 frames) into p1_vids[0]!
        costar_v = _perturb(p1, rng, 0.25)
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'frame', 'costar_f1', ?, 0.90, 85.0, 0.05, 0.05, 1, ?)",
            (p1_vids[0], impure_aid, _emb_to_bytes(_perturb(costar_v, rng, 0.90)), now),
        )
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'frame', 'costar_f2', ?, 0.89, 84.0, 0.06, 0.05, 1, ?)",
            (p1_vids[0], impure_aid, _emb_to_bytes(_perturb(costar_v, rng, 0.89)), now),
        )

        for idx in range(2):
            v2 = int(conn.execute(
                "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, ?, ?, ?, 'mp4', 1000, 1, 'q', 'ok', 200.0, ?, ?, ?)",
                (sid, f"Z:\\p2_{idx}.mp4", f"p2_{idx}.mp4", f"p2_{idx}", impure_aid, now, now),
            ).lastrowid)
            p2_vids.append(v2)
            conn.execute(
                "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, aux_embedding, aux_model_id, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', ?, ?, 'clip-vit-b32', 0.94, 90.0, 0.05, 0.05, 1, ?)",
                (v2, impure_aid, _emb_to_bytes(_perturb(p2, rng, 0.92)), _emb_to_bytes(_perturb(clip_shared, rng, 0.93)), now),
            )
            conn.execute(
                "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, aux_embedding, aux_model_id, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'frame', 'f', ?, ?, 'clip-vit-b32', 0.91, 88.0, 0.08, 0.06, 1, ?)",
                (v2, impure_aid, _emb_to_bytes(_perturb(p2, rng, 0.90)), _emb_to_bytes(_perturb(clip_shared, rng, 0.92)), now),
            )

        v_look = int(conn.execute(
            "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, 'Z:\\lookalike.mp4', 'lookalike.mp4', 'lookalike', 'mp4', 1000, 1, 'q', 'ok', 200.0, ?, ?, ?)",
            (sid, impure_aid, now, now),
        ).lastrowid)
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, aux_embedding, aux_model_id, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', ?, ?, 'clip-vit-b32', 0.94, 90.0, 0.05, 0.05, 1, ?)",
            (v_look, impure_aid, _emb_to_bytes(_perturb(p_lookalike, rng, 0.92)), _emb_to_bytes(_perturb(clip_shared, rng, 0.94)), now),
        )
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, aux_embedding, aux_model_id, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'frame', 'f', ?, ?, 'clip-vit-b32', 0.91, 88.0, 0.08, 0.06, 1, ?)",
            (v_look, impure_aid, _emb_to_bytes(_perturb(p_lookalike, rng, 0.91)), _emb_to_bytes(_perturb(clip_shared, rng, 0.93)), now),
        )

        # Named Star: cover video v_named_true (p1) + unlocked wrongly merged v_b_wrong (p2) + manually locked v_manual_lock (p_lookalike)!
        v_named_true = int(conn.execute(
            "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, primary_actress_locked, added_at, updated_at) VALUES (?, 'Z:\\ns_true.mp4', 'ns_true.mp4', 'ns_true', 'mp4', 1000, 1, 'q', 'ok', 200.0, ?, 0, ?, ?)",
            (sid, named_aid, now, now),
        ).lastrowid)
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, crop_asset_rel, embedding, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', 'crops/named_star.jpg', ?, 0.95, 95.0, 0.05, 0.05, 1, ?)",
            (v_named_true, named_aid, _emb_to_bytes(_perturb(p1, rng, 0.92)), now),
        )

        v_b_wrong = int(conn.execute(
            "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, primary_actress_locked, added_at, updated_at) VALUES (?, 'Z:\\ns_wrong.mp4', 'ns_wrong.mp4', 'ns_wrong', 'mp4', 1000, 1, 'q', 'ok', 200.0, ?, 0, ?, ?)",
            (sid, named_aid, now, now),
        ).lastrowid)
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', ?, 0.93, 90.0, 0.05, 0.05, 1, ?)",
            (v_b_wrong, named_aid, _emb_to_bytes(_perturb(p2, rng, 0.92)), now),
        )
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'frame', 'f', ?, 0.91, 88.0, 0.08, 0.06, 1, ?)",
            (v_b_wrong, named_aid, _emb_to_bytes(_perturb(p2, rng, 0.90)), now),
        )

        v_manual_lock = int(conn.execute(
            "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, primary_actress_locked, added_at, updated_at) VALUES (?, 'Z:\\ns_locked.mp4', 'ns_locked.mp4', 'ns_locked', 'mp4', 1000, 1, 'q', 'ok', 200.0, ?, 1, ?, ?)",
            (sid, named_aid, now, now),
        ).lastrowid)
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', ?, 0.93, 90.0, 0.05, 0.05, 1, ?)",
            (v_manual_lock, named_aid, _emb_to_bytes(_perturb(p_lookalike, rng, 0.91)), now),
        )

    summary = auto_group_saved_faces(db=db, config_store=rt.config_store, profile="default", preview_key=None)
    assert summary["groups_split"] >= 5
    assert summary["named_outliers_ejected"] >= 1
    assert summary["videos_reassigned"] >= 3

    with db.read() as conn:
        a_p1 = {conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v,)).fetchone()[0] for v in p1_vids}
        a_p2 = {conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v,)).fetchone()[0] for v in p2_vids}
        a_look = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v_look,)).fetchone()[0]
        a_wrong_re = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v_b_wrong,)).fetchone()[0]

        assert len(a_p1) == 1
        assert len(a_p2) == 1
        assert a_p1 != a_p2
        assert a_look not in a_p1 and a_look not in a_p2
        # Unlocked wrong p2 video was ejected from Named Star AND re-grouped into p2's true group!
        assert a_wrong_re != named_aid
        assert a_wrong_re in a_p2
        # Named Star kept both its true cover video & manually locked video (until manual merge locks further)
        # Note: since Named Star also got p1_vids merged in OR kept its own p1 video, check locked stayed!
        assert conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v_manual_lock,)).fetchone()[0] == named_aid
        # Within-video co-star on p1_vids[0] was separated from primary actress!
        obs_aids_v0 = {r[0] for r in conn.execute("SELECT actress_id FROM face_observations WHERE video_id = ?", (p1_vids[0],)).fetchall()}
        assert len(obs_aids_v0) == 2

    # Verify manual merge locks its videos and survives another auto_group_saved_faces rerun!
    p1_aid = next(iter(a_p1))
    p2_aid = next(iter(a_p2))
    if p1_aid != p2_aid:
        with db.tx() as conn:
            merge_actress_records(conn, p1_aid, p2_aid, is_manual=True)
        summary2 = auto_group_saved_faces(db=db, config_store=rt.config_store, profile="default", preview_key=None)
        with db.read() as conn:
            merged_back = {conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v,)).fetchone()[0] for v in (p1_vids + p2_vids)}
            assert merged_back == {p1_aid}
    rt.shutdown()


def test_filename_sequence_clue_matching_and_generic_exclusions():
    """Verify 0.25.0 same-folder sequence clues catch real multi-part/episode filenames and ignore generic/distinct releases."""
    rng = np.random.default_rng(2501)
    dummy = _rand_unit(rng)[None, :]
    q1 = np.array([1.0], dtype=np.float32)

    def _g(gid: int, norm_dir: str, fn: str, *, is_named: bool = False, name: str | None = None, aliases: tuple[str, ...] = ()) -> GroupProfile:
        return GroupProfile(
            group_id=gid,
            embeddings=dummy,
            qualities=q1,
            is_named=is_named,
            canonical_name=name,
            video_entries=((norm_dir, fn),) if fn else (),
            aliases=aliases,
        )

    folder_a = r"d:\library\pack_a"
    folder_b = r"d:\library\pack_b"

    # 1. Exact studio multi-part release
    c_mp = compute_filename_pair_clue(_g(1, folder_a, "SSIS-456-CD1.mp4"), _g(2, folder_a, "SSIS-456-CD2.mp4"))
    assert c_mp["seq_score"] == 1.0 and c_mp["kind"] == "exact_multipart"

    c_fc2 = compute_filename_pair_clue(
        _g(30, folder_a, "hhd800.com@FC2-PPV-1234567.mp4"),
        _g(31, folder_a, "hhd800.com@FC2-PPV-1234567_7.mp4"),
    )
    assert c_fc2["seq_score"] == 1.0 and c_fc2["kind"] == "exact_multipart"
    c_fc2_parts = compute_filename_pair_clue(
        _g(32, folder_a, "FC2-PPV-1234567_6.mp4"),
        _g(33, folder_a, "FC2-PPV-1234567_7.mp4"),
    )
    assert c_fc2_parts["seq_score"] == 1.0 and c_fc2_parts["kind"] == "exact_multipart"

    # 2. Same-folder exact sequence (ASCII + CJK)
    c_seq = compute_filename_pair_clue(_g(3, folder_a, "Jane_Doe_Beach_01.mp4"), _g(4, folder_a, "Jane_Doe_Beach_02.mp4"))
    assert c_seq["seq_score"] == 1.0 and c_seq["kind"] == "exact_sequence"

    c_cjk = compute_filename_pair_clue(_g(5, folder_a, "三上悠亜_温泉_Part1.mp4"), _g(6, folder_a, "三上悠亜_温泉_Part2.mp4"))
    assert c_cjk["seq_score"] == 1.0

    # 3. Same-folder similar stem
    c_sim = compute_filename_pair_clue(_g(7, folder_a, "Mia_Malkova_Pool_Tease.mp4"), _g(8, folder_a, "Mia_Malkova_Pool_Finale.mp4"))
    assert 0.85 <= c_sim["seq_score"] < 0.95 and c_sim["kind"] == "similar_stem"

    # 4. Negative cases MUST produce seq_score == 0.0
    neg_pairs = [
        (_g(10, folder_a, "Jane_Doe_Beach_01.mp4"), _g(11, folder_b, "Jane_Doe_Beach_02.mp4")),  # different folders
        (_g(12, folder_a, "SSIS-456.mp4"), _g(13, folder_a, "SSIS-457.mp4")),                    # distinct catalog IDs
        (_g(14, folder_a, "FC2-PPV-1234567.mp4"), _g(15, folder_a, "FC2-PPV-1234568.mp4")),      # distinct FC2 IDs
        (_g(28, folder_a, "hhd800.com@FC2-PPV-1234567_1.mp4"), _g(29, folder_a, "hhd800.com@FC2-PPV-1234568_1.mp4")),  # distinct FC2 parts with downloader prefix
        (_g(16, folder_a, "VID_0001.mp4"), _g(17, folder_a, "VID_0002.mp4")),                    # generic camera
        (_g(18, folder_a, "IMG_01.mp4"), _g(19, folder_a, "IMG_02.mp4")),                        # generic camera
        (_g(20, folder_a, "001.mp4"), _g(21, folder_a, "002.mp4")),                              # numeric only
        (_g(22, folder_a, "2024-01-01.mp4"), _g(23, folder_a, "2024-01-02.mp4")),                # dates only
        (_g(24, folder_a, "Brazzers_01.mp4"), _g(25, folder_a, "Brazzers_02.mp4")),              # generic studio only
        (_g(26, folder_a, "clip_1.mp4"), _g(27, folder_a, "clip_2.mp4")),                        # generic word
    ]
    for g1, g2 in neg_pairs:
        res_neg = compute_filename_pair_clue(g1, g2)
        assert res_neg["seq_score"] == 0.0, f"Expected 0 clue for {g1.video_entries} vs {g2.video_entries}, got {res_neg}"


def test_same_folder_sequence_corroborated_grouping_and_safety():
    """Corroborated same-folder sequences recover borderline ~0.44 matches while blocking wrong faces, exclusions, ArcFace vetoes & generic names."""
    rng = np.random.default_rng(2502)
    base_jane = _rand_unit(rng)
    base_other = _rand_unit(rng)
    arc_jane = _rand_unit(rng, dim=512)
    arc_other = _rand_unit(rng, dim=512)
    q = np.array([1.0], dtype=np.float32)
    folder = r"d:\scenes\summer"

    # Three parts of Jane in same folder with mutually borderline (~0.45) SFace similarities
    e1 = _perturb(base_jane, rng, 0.67)
    e2 = _perturb(base_jane, rng, 0.67)
    e3 = _perturb(base_jane, rng, 0.67)
    groups = [
        GroupProfile(group_id=1, embeddings=e1[None, :], qualities=q, video_entries=((folder, "Jane_Summer_Scene_01.mp4"),)),
        GroupProfile(group_id=2, embeddings=e2[None, :], qualities=q, video_entries=((folder, "Jane_Summer_Scene_02.mp4"),)),
        GroupProfile(group_id=3, embeddings=e3[None, :], qualities=q, video_entries=((folder, "Jane_Summer_Scene_03.mp4"),)),
        # Wrong actress with identical sequence stem -> ~0.16 SFace MUST NOT merge!
        GroupProfile(group_id=4, embeddings=base_other[None, :], qualities=q, video_entries=((folder, "Jane_Summer_Scene_04.mp4"),)),
        # Co-appearing exclusion blocked even with ~0.46 SFace
        GroupProfile(group_id=5, embeddings=_perturb(base_jane, rng, 0.67)[None, :], qualities=q, video_entries=((folder, "Jane_Summer_Scene_05.mp4"),)),
        # Generic filenames with ~0.44 SFace MUST NOT merge!
        GroupProfile(group_id=6, embeddings=_perturb(base_other, rng, 0.90)[None, :], qualities=q, video_entries=((folder, "VID_0001.mp4"),)),
        GroupProfile(group_id=7, embeddings=_perturb(base_other, rng, 0.44)[None, :], qualities=q, video_entries=((folder, "VID_0002.mp4"),)),
    ]
    res = cluster_face_groups_0153(groups, exclusions={(1, 5), (2, 5), (3, 5)})
    c_of = {m: cid for cid, mems in res["final_clusters"].items() for m in mems}

    assert c_of[1] == c_of[2] == c_of[3]
    assert res["filename_assisted_merges"] >= 2
    assert c_of[4] != c_of[1]
    assert c_of[5] != c_of[1]
    assert c_of[6] != c_of[7] and c_of[6] != c_of[1]

    # ArcFace contradiction veto MUST still block same-folder sequence even at SFace ~0.48
    g_arc_a = GroupProfile(
        group_id=10,
        embeddings=base_jane[None, :],
        qualities=q,
        aux_embeddings=arc_jane[None, :],
        aux_model_id="arcface-r100",
        video_entries=((folder, "TwinTest_Part1.mp4"),),
    )
    g_arc_b = GroupProfile(
        group_id=11,
        embeddings=_perturb(base_jane, rng, 0.48)[None, :],
        qualities=q,
        aux_embeddings=_perturb(arc_other, rng, 0.14)[None, :],
        aux_model_id="arcface-r100",
        video_entries=((folder, "TwinTest_Part2.mp4"),),
    )
    res_veto = cluster_face_groups_0153([g_arc_a, g_arc_b])
    assert len(res_veto["final_clusters"]) == 2


def test_named_actress_alias_filename_corroboration_end_to_end(tmp_path: Path):
    """DB-backed test: named actress/alias filename corroborates borderline ~0.45 video and survives Step C re-audit."""
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    db = rt.db_for("default")
    now = time.time()
    rng = np.random.default_rng(2503)
    p_elena = _rand_unit(rng)
    p_fake = _rand_unit(rng)

    with db.tx() as conn:
        sid = int(conn.execute(
            "INSERT INTO sources (name, path, status, created_at) VALUES ('Clips', 'D:\\\\Clips', 'online', ?)",
            (now,),
        ).lastrowid)
        elena_aid = int(conn.execute(
            "INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, cover_locked, created_at, updated_at) VALUES ('Elena Rostova', 1, 0, 'crops/elena_ref.jpg', 'manual', 1, ?, ?)",
            (now, now),
        ).lastrowid)
        conn.execute(
            "INSERT INTO actress_aliases (actress_id, alias) VALUES (?, 'E.Rostova')",
            (elena_aid,),
        )
        # Seed video for Elena
        v_seed = int(conn.execute(
            "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, 'D:\\\\Clips\\\\Seed.mp4', 'Seed.mp4', 'Seed', 'mp4', 1000, 1, 'q1', 'ok', 200.0, ?, ?, ?)",
            (sid, elena_aid, now, now),
        ).lastrowid)
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, crop_asset_rel, embedding, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', 'crops/elena_ref.jpg', ?, 0.95, 95.0, 0.05, 0.05, 1, ?)",
            (v_seed, elena_aid, _emb_to_bytes(p_elena), now),
        )

        # Unnamed borderline video whose filename matches Elena Rostova (~0.45 SFace -> too low without name clue)
        aid_match = int(conn.execute(
            "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL, 0, 0, 'scan', ?, ?)",
            (now, now),
        ).lastrowid)
        v_match = int(conn.execute(
            "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, 'D:\\\\Clips\\\\Elena_Rostova_Part2.mp4', 'Elena_Rostova_Part2.mp4', 'Elena Rostova Part 2', 'mp4', 1000, 1, 'q2', 'ok', 200.0, ?, ?, ?)",
            (sid, aid_match, now, now),
        ).lastrowid)
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', ?, 0.92, 85.0, 0.06, 0.05, 1, ?)",
            (v_match, aid_match, _emb_to_bytes(_perturb(p_elena, rng, 0.45)), now),
        )

        # Misleadingly named video with completely different face (~0.15 SFace) MUST stay separate!
        aid_fake = int(conn.execute(
            "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL, 0, 0, 'scan', ?, ?)",
            (now, now),
        ).lastrowid)
        v_fake = int(conn.execute(
            "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, 'D:\\\\Clips\\\\Elena_Rostova_Wrong.mp4', 'Elena_Rostova_Wrong.mp4', 'Wrong', 'mp4', 1000, 1, 'q3', 'ok', 200.0, ?, ?, ?)",
            (sid, aid_fake, now, now),
        ).lastrowid)
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', ?, 0.92, 85.0, 0.06, 0.05, 1, ?)",
            (v_fake, aid_fake, _emb_to_bytes(p_fake), now),
        )

    s1 = auto_group_saved_faces(db=db, config_store=rt.config_store, profile="default", preview_key=None)
    assert s1["filename_assisted_merges"] >= 1
    with db.read() as conn:
        assert conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v_match,)).fetchone()[0] == elena_aid
        assert conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v_fake,)).fetchone()[0] != elena_aid

    # Second run exercises Step C audit: matched filename video must NOT be ejected!
    s2 = auto_group_saved_faces(db=db, config_store=rt.config_store, profile="default", preview_key=None)
    assert s2["named_outliers_ejected"] == 0
    with db.read() as conn:
        assert conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v_match,)).fetchone()[0] == elena_aid
    rt.shutdown()


def test_centroid_mnn_recovers_borderline_multiview_without_false_merges():
    """Verify is_centroid_mnn merges true mutual multi-view matches (~0.52 max, ~0.56 anchor) while rejecting lookalikes."""
    rng = np.random.default_rng(2504)
    p1 = _rand_unit(rng)
    p2 = _rand_unit(rng)
    q2 = np.array([1.0, 1.0], dtype=np.float32)

    # Create two multi-view clusters of p1 whose cross-pairwise max is ~0.522, second_disjoint ~0.51,
    # anchor_sim >= 0.56 (below is_multipose's 0.53 best, so ONLY is_centroid_mnn catches it!).
    u_vecs = np.stack([_perturb(p1, rng, 0.72), _perturb(p1, rng, 0.72)], axis=0)
    # Build v_vecs orthogonal noise aligned carefully so cross similarities sit near ~0.518..0.525
    # Verify exact pairwise evidence satisfies the centroid-MNN band cleanly:
    for attempt in range(50):
        v_vecs = np.stack([_perturb(p1, rng, 0.72), _perturb(p1, rng, 0.72)], axis=0)
        from framekeep.grouping import _pairwise_view_evidence
        ev_uv = _pairwise_view_evidence(
            GroupProfile(1, u_vecs, q2),
            GroupProfile(2, v_vecs, q2),
        )
        if 0.515 <= ev_uv["max_sim"] < 0.53 and ev_uv["second_disjoint"] >= 0.495 and ev_uv["anchor_sim"] >= 0.55 and ev_uv["sym_mean"] >= 0.50:
            break
        u_vecs = np.stack([_perturb(p1, rng, 0.72), _perturb(p1, rng, 0.72)], axis=0)

    assert 0.515 <= ev_uv["max_sim"] < 0.53 and ev_uv["anchor_sim"] >= 0.55

    # Adversarial lookalike of p1 with max_sim ~0.57 but low anchor_sim (~0.44) & second_disjoint (~0.35)
    l_vecs = np.stack([_perturb(u_vecs[0], rng, 0.57), _perturb(p2, rng, 0.90)], axis=0)
    g1 = GroupProfile(1, u_vecs, q2)
    g2 = GroupProfile(2, v_vecs, q2)
    g3 = GroupProfile(3, l_vecs, q2)

    res = cluster_face_groups_0153([g1, g2, g3])
    c_of = {m: cid for cid, mems in res["final_clusters"].items() for m in mems}
    assert c_of[1] == c_of[2]
    assert c_of[3] != c_of[1]


def test_folder_structure_nested_performer_and_mixed_folder_homogeneity():
    """Nested performer folders help group borderline same-actress videos while generic/mixed folders fail homogeneity."""
    rng = np.random.default_rng(2601)
    p_jane = _rand_unit(rng)
    p_other = _rand_unit(rng)
    p_mix = [_rand_unit(rng) for _ in range(5)]
    q = np.array([1.0], dtype=np.float32)
    src_roots = {r"d:\lib"}

    # Performer folder Jane Doe across nested date/subfolders with different studio filenames
    j1 = _perturb(p_jane, rng, 0.67)
    j2 = _perturb(p_jane, rng, 0.67)
    j3 = _perturb(p_jane, rng, 0.67)
    groups: list[GroupProfile] = [
        GroupProfile(1, j1[None, :], q, video_entries=((r"d:\lib\actresses\jane doe\2024-05", "SSIS-123.mp4"),)),
        GroupProfile(2, j2[None, :], q, video_entries=((r"d:\lib\actresses\jane doe\2024-06", "SSIS-456.mp4"),)),
        GroupProfile(3, j3[None, :], q, video_entries=((r"d:\lib\actresses\jane doe", "clip_a.mp4"),)),
        # Misplaced video of different actress inside Jane Doe folder -> MUST stay separate!
        GroupProfile(4, p_other[None, :], q, video_entries=((r"d:\lib\actresses\jane doe", "wrong_actress.mp4"),)),
        # Generic folders (source root / Downloads) -> MUST NOT merge borderline (~0.45) pair!
        GroupProfile(5, _perturb(p_other, rng, 0.90)[None, :], q, video_entries=((r"d:\lib", "alpha_sunset.mp4"),)),
        GroupProfile(6, _perturb(p_other, rng, 0.45)[None, :], q, video_entries=((r"d:\lib", "beta_mountain.mp4"),)),
        GroupProfile(7, _perturb(p_other, rng, 0.90)[None, :], q, video_entries=((r"d:\lib\downloads", "gamma_ocean.mp4"),)),
        GroupProfile(8, _perturb(p_other, rng, 0.45)[None, :], q, video_entries=((r"d:\lib\downloads", "delta_forest.mp4"),)),
    ]

    # Mixed dump folder D:\Lib\Stash2026 containing 6 distinct faces including two borderline (~0.45) lookalikes
    mix_base = p_mix[0]
    mix_vecs = [mix_base, _perturb(mix_base, rng, 0.45)] + p_mix[1:]  # 7 distinct faces
    for idx_m, mv in enumerate(mix_vecs):
        groups.append(
            GroupProfile(100 + idx_m, mv[None, :], q, video_entries=((r"d:\lib\stash2026", f"item_{idx_m}.mp4"),))
        )

    res = cluster_face_groups_0153(groups, source_roots=src_roots)
    c_of = {m: cid for cid, mems in res["final_clusters"].items() for m in mems}

    assert c_of[1] == c_of[2] == c_of[3]
    assert res["folder_assisted_merges"] >= 2
    assert c_of[4] != c_of[1]
    assert c_of[5] != c_of[6]
    assert c_of[7] != c_of[8]
    # Empirical homogeneity rejected mixed Stash2026 folder -> borderline pair (100, 101) did NOT merge!
    assert c_of[100] != c_of[101]


def test_structured_filename_patterns_camelcase_and_unknown_studio_homogeneity():
    """Structured filename patterns ([Performer], Studio - Performer, CamelCase, 01 - Performer) merge borderline faces while unknown mixed studios stay blocked."""
    rng = np.random.default_rng(2602)
    p_eva = _rand_unit(rng)
    p_eva2 = _rand_unit(rng)
    p_idx = _rand_unit(rng)
    q = np.array([1.0], dtype=np.float32)

    groups: list[GroupProfile] = [
        # 1. Studio - Performer - Title in same folder
        GroupProfile(1, _perturb(p_eva, rng, 0.68)[None, :], q, video_entries=((r"d:\inbox", "Brazzers - Eva Elfie - Kitchen Morning.mp4"),)),
        GroupProfile(2, _perturb(p_eva, rng, 0.68)[None, :], q, video_entries=((r"d:\inbox", "Brazzers - Eva Elfie - Poolside Night.mp4"),)),
        # 2. [Performer] Title across two distinct folders (~0.48 borderline)
        GroupProfile(3, _perturb(p_eva2, rng, 0.70)[None, :], q, video_entries=((r"d:\sort_a", "[Nora Reed] Morning Vlog.mp4"),)),
        GroupProfile(4, _perturb(p_eva2, rng, 0.70)[None, :], q, video_entries=((r"d:\sort_b", "[Nora Reed] Night Stream.mp4"),)),
        # 3. CamelCase sequence + leading-index performer pattern
        GroupProfile(5, _perturb(p_idx, rng, 0.70)[None, :], q, video_entries=((r"d:\camel", "ClaireHartBeach01.mp4"),)),
        GroupProfile(6, _perturb(p_idx, rng, 0.70)[None, :], q, video_entries=((r"d:\camel", "ClaireHartBeach02.mp4"),)),
        GroupProfile(7, _perturb(p_idx, rng, 0.70)[None, :], q, video_entries=((r"d:\numbered", "01 - Claire Hart - Intro.mp4"),)),
        GroupProfile(8, _perturb(p_idx, rng, 0.70)[None, :], q, video_entries=((r"d:\numbered", "02 - Claire Hart - Finale.mp4"),)),
    ]

    # 4. Unknown studio prefix NicheStudioX across 6 distinct faces including two ~0.45 lookalikes
    st_base = _rand_unit(rng)
    st_vecs = [st_base, _perturb(st_base, rng, 0.45)] + [_rand_unit(rng) for _ in range(5)]
    for i, sv in enumerate(st_vecs):
        groups.append(
            GroupProfile(200 + i, sv[None, :], q, video_entries=((f"d:\\studio\\f{i}", f"NicheStudioX - Video {chr(65 + i)}.mp4"),))
        )

    res = cluster_face_groups_0153(groups, source_roots={"d:\\"})
    c_of = {m: cid for cid, mems in res["final_clusters"].items() for m in mems}

    assert c_of[1] == c_of[2]
    assert c_of[3] == c_of[4]
    assert c_of[5] == c_of[6]
    assert c_of[7] == c_of[8]
    # Empirical slot homogeneity rejected unknown mixed studio NicheStudioX -> lookalikes did NOT merge!
    assert c_of[200] != c_of[201]


def test_cross_folder_performer_folder_to_filename_matching_and_step_c_end_to_end(tmp_path: Path):
    """DB-backed: nested performer folder + cross-folder Inbox filename merge cleanly and survive Step C protection."""
    rt = FramekeepRuntime(data_dir=tmp_path / "data")
    db = rt.db_for("default")
    now = time.time()
    rng = np.random.default_rng(2603)
    p_lana = _rand_unit(rng)
    p_wrong = _rand_unit(rng)

    with db.tx() as conn:
        sid = int(conn.execute(
            "INSERT INTO sources (name, path, status, created_at) VALUES ('Media', 'D:\\\\Media', 'online', ?)",
            (now,),
        ).lastrowid)

        vids_valid = []
        paths_valid = [
            (r"D:\Media\Performers\Lana Vance\2024-01\clip_1.mp4", "clip_1.mp4"),
            (r"D:\Media\Performers\Lana Vance\2024-02\clip_2.mp4", "clip_2.mp4"),
            (r"D:\Media\Inbox\Lana.Vance.New.1080p.mp4", "Lana.Vance.New.1080p.mp4"),
        ]
        for idx, (vp, fn) in enumerate(paths_valid):
            aid = int(conn.execute(
                "INSERT INTO actresses (name, is_named, is_favorite, cover_asset_rel, cover_source, created_at, updated_at) VALUES (NULL, 0, 0, ?, 'scan', ?, ?)",
                (f"crops/lana_{idx}.jpg", now, now),
            ).lastrowid)
            vid = int(conn.execute(
                "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, ?, ?, ?, 'mp4', 1000, 1, ?, 'ok', 200.0, ?, ?, ?)",
                (sid, vp, fn, fn, f"q{idx}", aid, now, now),
            ).lastrowid)
            conn.execute(
                "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, crop_asset_rel, embedding, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', ?, ?, 0.94, 92.0, 0.05, 0.05, 1, ?)",
                (vid, aid, f"crops/lana_{idx}.jpg", _emb_to_bytes(_perturb(p_lana, rng, 0.70)), now),
            )
            vids_valid.append(vid)

        aid_w = int(conn.execute(
            "INSERT INTO actresses (name, is_named, is_favorite, cover_source, created_at, updated_at) VALUES (NULL, 0, 0, 'scan', ?, ?)",
            (now, now),
        ).lastrowid)
        vid_w = int(conn.execute(
            "INSERT INTO videos (source_id, path, filename, title, ext, size_bytes, mtime_ns, quick_hash, probe_status, duration, primary_actress_id, added_at, updated_at) VALUES (?, 'D:\\\\Media\\\\Inbox\\\\Lana.Vance.Wrong.mp4', 'Lana.Vance.Wrong.mp4', 'Wrong', 'mp4', 1000, 1, 'qw', 'ok', 200.0, ?, ?, ?)",
            (sid, aid_w, now, now),
        ).lastrowid)
        conn.execute(
            "INSERT INTO face_observations (video_id, actress_id, source_kind, frame_key, embedding, det_score, sharpness, pose_yaw, pose_pitch, eligible_cross_video, created_at) VALUES (?, ?, 'thumbnail', 't', ?, 0.92, 85.0, 0.05, 0.05, 1, ?)",
            (vid_w, aid_w, _emb_to_bytes(p_wrong), now),
        )

    s1 = auto_group_saved_faces(db=db, config_store=rt.config_store, profile="default", preview_key=None)
    assert s1["folder_assisted_merges"] >= 1
    assert s1["filename_assisted_merges"] >= 2

    with db.read() as conn:
        merged_aids = {conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v,)).fetchone()[0] for v in vids_valid}
        wrong_aid = conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (vid_w,)).fetchone()[0]
    assert len(merged_aids) == 1
    lana_aid = next(iter(merged_aids))
    assert wrong_aid != lana_aid

    # Mark as favorite (protected identity for Step C audit) and re-run: all 3 valid videos MUST stay together!
    with db.tx() as conn:
        conn.execute("UPDATE actresses SET is_favorite = 1, updated_at = ? WHERE id = ?", (now, lana_aid))

    s2 = auto_group_saved_faces(db=db, config_store=rt.config_store, profile="default", preview_key=None)
    assert s2["named_outliers_ejected"] == 0
    with db.read() as conn:
        kept_aids = {conn.execute("SELECT primary_actress_id FROM videos WHERE id = ?", (v,)).fetchone()[0] for v in vids_valid}
    assert kept_aids == {lana_aid}
    rt.shutdown()



