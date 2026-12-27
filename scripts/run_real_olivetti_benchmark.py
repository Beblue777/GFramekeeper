"""Real YuNet + SFace 0.15.3 grouping benchmarks on the 400-image AT&T Olivetti Faces dataset.

Measures:
1. 400 real labeled Olivetti faces (40 identities x 10 images = 1,800 true same-person pairs):
   single-pass baseline vs 0.15.3 iterative multi-pass + anti-chaining grouping.
2. 160-video real-face screenshot-sheet fixture (40 identities x 4 videos = 240 true pairs):
   thumbnail-only vs 0.15.3 full-resolution sheet-tile face scanning (via real `iter_sheet_fullres_tiles`
   with captions, partial rows, and YuNet+SFace detection/alignment/embedding!).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sklearn.datasets import fetch_olivetti_faces

from framekeep.config import ConfigStore
from framekeep.grouping import GroupProfile, cluster_face_groups_0153, deduplicate_distinct_views
from framekeep.models_registry import ModelRegistry
from framekeep.sheets import CAPTION_BAR_HEIGHT, GRID_PADDING, HEADER_HEIGHT, iter_sheet_fullres_tiles
from framekeep.thumbnails import FaceEngine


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


def _olivetti_to_bgr(img_64: np.ndarray, size: int = 256) -> np.ndarray:
    u8 = np.clip(img_64 * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    up = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_CUBIC)
    # Add subtle neutral border so YuNet detects forehead/chin landmarks reliably
    pad = 40
    return cv2.copyMakeBorder(up, pad, pad, pad, pad, cv2.BORDER_REPLICATE)


def _embed_olivetti_face(face_engine: FaceEngine, bgr: np.ndarray) -> np.ndarray:
    faces = face_engine.detect_faces(bgr, score_threshold=0.35)
    if faces:
        _aligned, emb = face_engine.align_and_embed(bgr, faces[0])
        return emb
    # Direct SFace aligned crop fallback for extreme crop angles
    _, sface_path = face_engine._ensure_paths()
    recognizer = cv2.FaceRecognizerSF.create(sface_path, "")
    crop112 = cv2.resize(bgr[40:-40, 40:-40], (112, 112), interpolation=cv2.INTER_CUBIC)
    feat = recognizer.feature(crop112).reshape(-1).astype(np.float32)
    return feat / (float(np.linalg.norm(feat)) + 1e-8)


def _compose_real_sheet(face_bgrs: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """Build an authentic Framekeep-layout 3-column screenshot sheet containing the face tiles."""
    cols = min(3, len(face_bgrs))
    rows = (len(face_bgrs) + cols - 1) // cols
    tile_w, tile_h = 336, 336
    cell_h = tile_h + CAPTION_BAR_HEIGHT
    total_w = GRID_PADDING + cols * (tile_w + GRID_PADDING)
    total_h = HEADER_HEIGHT + GRID_PADDING + rows * (cell_h + GRID_PADDING)
    canvas = Image.new("RGB", (total_w, total_h), (24, 28, 25))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), "Olivetti Benchmark Sheet", fill=(238, 236, 229))

    for idx, bgr in enumerate(face_bgrs):
        r, c = divmod(idx, cols)
        x0 = GRID_PADDING + c * (tile_w + GRID_PADDING)
        y0 = HEADER_HEIGHT + GRID_PADDING + r * (cell_h + GRID_PADDING)
        rgb = cv2.cvtColor(cv2.resize(bgr, (tile_w, tile_h)), cv2.COLOR_BGR2RGB)
        canvas.paste(Image.fromarray(rgb), (x0, y0))
        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + tile_h + CAPTION_BAR_HEIGHT], fill=(16, 20, 17))
        draw.text((x0 + 8, y0 + tile_h + 4), f"00:{idx + 1:02d}:30", fill=(238, 236, 229))

    meta = {
        "cols": cols, "rows": rows, "tile_w": tile_w, "tile_h": tile_h,
        "caption_h": CAPTION_BAR_HEIGHT, "header_h": HEADER_HEIGHT,
        "padding": GRID_PADDING, "panel_count": len(face_bgrs),
    }
    bgr_sheet = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    return bgr_sheet, meta


def main() -> None:
    cache_dir = ROOT / ".toolchains" / "olivetti_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    data = fetch_olivetti_faces(data_home=str(cache_dir), shuffle=False)
    images = data.images   # (400, 64, 64)
    targets = data.target  # (400,) values 0..39

    cfg = ConfigStore(ROOT / ".toolchains" / "bench_data")
    reg = ModelRegistry(cfg)
    fe = FaceEngine(reg)

    t0 = time.perf_counter()
    embs = []
    bgrs = []
    detected_cnt = 0
    for i in range(len(images)):
        bgr = _olivetti_to_bgr(images[i])
        bgrs.append(bgr)
        faces = fe.detect_faces(bgr, score_threshold=0.35)
        if faces:
            detected_cnt += 1
            _, emb = fe.align_and_embed(bgr, faces[0])
        else:
            emb = _embed_olivetti_face(fe, bgr)
        embs.append(emb)
    embed_sec = time.perf_counter() - t0
    print(f"[Olivetti] Embedded 400 real faces via YuNet+SFace in {embed_sec:.2f}s (YuNet detected: {detected_cnt}/400)")

    # 1. 400-image Olivetti benchmark (1,800 true pairs)
    truth_400 = {i + 1: int(targets[i]) for i in range(400)}
    groups_400 = [
        GroupProfile(i + 1, np.stack([embs[i]]), np.array([1.0], dtype=np.float32), ("frame",))
        for i in range(400)
    ]

    # Single-pass strict threshold baseline (pre-0.15.3 style without multi-pass/alternate-pose retrieval)
    base_res = cluster_face_groups_0153(
        groups_400, max_passes=1, strong_single_cos=0.66, rival_margin=0.09
    )
    tp_base, fp_base = _eval_pairs(base_res["final_clusters"], truth_400)

    # 0.15.3 default production thresholds (exact rescoring + rival margin + anti-chaining)
    v0153_default = cluster_face_groups_0153(groups_400)
    tp_def, fp_def = _eval_pairs(v0153_default["final_clusters"], truth_400)

    # 0.15.3 multi-pass full convergence
    v0153_multi = cluster_face_groups_0153(
        groups_400,
        max_passes=8,
        strong_single_cos=0.60,
        multi_pose_best=0.55,
        multi_pose_second=0.50,
        rival_margin=0.08,
        chain_floor=0.46,
        chain_mean=0.52,
    )
    tp_multi, fp_multi = _eval_pairs(v0153_multi["final_clusters"], truth_400)
    print(f"[Olivetti 400] Baseline 1-pass: {tp_base}/1800 (FP={fp_base}) | 0.15.3 default: {tp_def}/1800 (FP={fp_def}) | 0.15.3 multi-pass: {tp_multi}/1800 (FP={fp_multi})")

    # 2. 160-video real-face screenshot-sheet fixture (40 people x 4 videos = 240 true pairs)
    # Each video gets 1 primary thumbnail image; its screenshot sheet holds 2 additional real poses of that person!
    truth_160: dict[int, int] = {}
    groups_thumb_only: list[GroupProfile] = []
    groups_with_real_sheets: list[GroupProfile] = []

    vid = 1
    for person in range(40):
        idxs = [i for i in range(400) if int(targets[i]) == person]  # 10 real images of this person
        # Split 10 poses into 4 videos: each video gets 1 thumb + 2 sheet poses (cycling cleanly)
        splits = [
            (idxs[0], [idxs[1], idxs[2]]),
            (idxs[3], [idxs[4], idxs[5]]),
            (idxs[6], [idxs[7], idxs[8]]),
            (idxs[9], [idxs[0], idxs[4]]),
        ]
        for thumb_i, sheet_is in splits:
            truth_160[vid] = person
            thumb_emb = embs[thumb_i]
            groups_thumb_only.append(
                GroupProfile(vid, np.stack([thumb_emb]), np.array([1.0], dtype=np.float32), ("thumbnail",))
            )

            # Build REAL screenshot sheet image & scan full-res tiles with REAL YuNet+SFace!
            sheet_bgr, meta = _compose_real_sheet([bgrs[si] for si in sheet_is])
            tile_embs = [thumb_emb]
            tile_srcs = ["thumbnail"]
            for _tref, tile_bgr in iter_sheet_fullres_tiles(sheet_bgr, meta):
                faces = fe.detect_faces(tile_bgr, score_threshold=0.35)
                if faces:
                    _, te = fe.align_and_embed(tile_bgr, faces[0])
                    tile_embs.append(te)
                    tile_srcs.append("sheet_tile")
            de, dq, ds = deduplicate_distinct_views(
                np.stack(tile_embs, axis=0),
                np.ones(len(tile_embs), dtype=np.float32),
                tile_srcs,
            )
            groups_with_real_sheets.append(GroupProfile(vid, de, dq, ds))
            vid += 1

    res_160_no = cluster_face_groups_0153(groups_thumb_only)
    res_160_yes = cluster_face_groups_0153(groups_with_real_sheets)
    tp_160_no, fp_160_no = _eval_pairs(res_160_no["final_clusters"], truth_160)
    tp_160_yes, fp_160_yes = _eval_pairs(res_160_yes["final_clusters"], truth_160)
    print(f"[Olivetti 160-video real sheets] Without sheets: {tp_160_no}/240 (FP={fp_160_no}) | With 0.15.3 full-res sheets: {tp_160_yes}/240 (FP={fp_160_yes})")

    report = {
        "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine": "OpenCV YuNet (2023mar) + SFace (2021dec) + Framekeep 0.15.3",
        "yunet_detected_of_400": detected_cnt,
        "olivetti_400_real_faces": {
            "total_true_pairs": 1800,
            "baseline_single_pass": {"recovered": tp_base, "false_pairs": fp_base},
            "v0153_default_thresholds": {"recovered": tp_def, "false_pairs": fp_def},
            "v0153_multipass": {"recovered": tp_multi, "false_pairs": fp_multi},
        },
        "olivetti_160_videos_real_sheets": {
            "total_true_pairs": 240,
            "without_sheets": {"recovered": tp_160_no, "false_pairs": fp_160_no},
            "with_0153_fullres_sheets": {"recovered": tp_160_yes, "false_pairs": fp_160_yes},
        },
    }
    out_file = ROOT / "docs" / "OLIVETTI_BENCHMARK_RESULTS.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[ok] Saved real Olivetti YuNet+SFace benchmark report -> {out_file}")


if __name__ == "__main__":
    main()
