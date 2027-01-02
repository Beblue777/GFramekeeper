"""Local AI model pack registry, runtime hardware detection, and single-source readiness validator.

Covers:
- YuNet + SFace (bundled baseline face detection, alignment, and 128-D embeddings)
- CLIP ViT-B/32 (visual descriptions & controlled-vocabulary tagging; bundled where licensing allows)
- Adult-content ViT (coarse content classification)
- ResNet-18, MobileNet V2, SqueezeNet (progressively lighter local object/scene tagging)
- Multi-model vision review stack: Qwen2.5-VL 7B -> MiniCPM-V 4.5 -> Qwen3.5-9B
  using sequential quantized GGUF weights + matching vision projectors (mmproj).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import psutil

from .config import ConfigStore, get_bundled_models_dir


@dataclass(frozen=True)
class ModelFileSpec:
    filename: str
    url: str
    size_bytes: int
    sha256: str           # Lowercase hex SHA-256; empty string only when user brings custom local weight matching min_size
    role: str = "weights"  # weights | projector | metadata | vocab
    min_size_bytes: int = 1024


@dataclass(frozen=True)
class ModelPackSpec:
    id: str
    name: str
    version: str
    family: str                    # face | tagger | vision_review
    tasks: tuple[str, ...]         # face_detection, face_embedding, visual_tagging, content_classification, object_tagging, vision_review
    purpose: str
    best_use_case: str
    license_name: str
    license_url: str
    bundled_eligible: bool
    approx_disk_mb: int
    approx_vram_mb: int
    approx_ram_mb: int
    files: tuple[ModelFileSpec, ...]
    component_models: tuple[str, ...] = ()
    tagger_category: str = ""  # general | adult | lightweight | "" (face)
    deprecated: bool = False


# Official upstream download sources & verified metadata
MODEL_PACKS: tuple[ModelPackSpec, ...] = (
    ModelPackSpec(
        id="yunet-sface",
        name="YuNet + SFace",
        version="2023mar-2021dec",
        family="face",
        tasks=("face_detection", "face_alignment", "face_embedding"),
        purpose="Baseline face detection, 5-point landmark alignment, and 128-D face identity embeddings.",
        best_use_case="Required core face engine for thumbnails, sheet tile scanning, and actress grouping.",
        license_name="MIT / Apache-2.0 (OpenCV Zoo)",
        license_url="https://github.com/opencv/opencv_zoo/blob/main/LICENSE",
        bundled_eligible=True,
        approx_disk_mb=39,
        approx_vram_mb=256,
        approx_ram_mb=512,
        files=(
            ModelFileSpec(
                filename="face_detection_yunet_2023mar.onnx",
                url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                size_bytes=232589,
                sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
                role="weights",
            ),
            ModelFileSpec(
                filename="face_recognition_sface_2021dec.onnx",
                url="https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
                size_bytes=38696353,
                sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
                role="weights",
            ),
        ),
    ),
    ModelPackSpec(
        id="scrfd-10g",
        name="SCRFD-10GF Face Detector",
        version="buffalo-l-det10g",
        family="face",
        tasks=("face_detection", "face_alignment"),
        purpose="High-accuracy multi-scale face detector with tight 5-point landmarks for angled and tilted faces.",
        best_use_case="Included primary face detector; automatically falls back to YuNet if unavailable.",
        license_name="MIT (InsightFace SCRFD)",
        license_url="https://github.com/deepinsight/insightface/blob/master/LICENSE",
        bundled_eligible=True,
        approx_disk_mb=17,
        approx_vram_mb=220,
        approx_ram_mb=350,
        files=(
            ModelFileSpec(
                filename="det_10g.onnx",
                url="https://huggingface.co/lithiumice/insightface/resolve/main/models/buffalo_l/det_10g.onnx",
                size_bytes=16923827,
                sha256="5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
                role="weights",
                min_size_bytes=10_000_000,
            ),
        ),
    ),
    ModelPackSpec(
        id="arcface-w600k",
        name="ArcFace WebFace600K R50 (512-D Face AI)",
        version="buffalo-l-w600k-r50",
        family="face",
        tasks=("face_embedding", "secondary_face_verification"),
        purpose="Modern 512-D ResNet-50 ArcFace identity encoder trained on WebFace600K with horizontal-flip TTA.",
        best_use_case="Included primary 512-D recognition backbone for accurate cross-pose, cross-video actress grouping.",
        license_name="MIT (InsightFace / WebFace600K)",
        license_url="https://github.com/deepinsight/insightface/blob/master/LICENSE",
        bundled_eligible=True,
        approx_disk_mb=166,
        approx_vram_mb=550,
        approx_ram_mb=900,
        files=(
            ModelFileSpec(
                filename="w600k_r50.onnx",
                url="https://huggingface.co/lithiumice/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
                size_bytes=174383860,
                sha256="4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
                role="weights",
                min_size_bytes=100_000_000,
            ),
        ),
    ),
    ModelPackSpec(
        id="adaface-ir101",
        name="AdaFace IR-101 WebFace12M (512-D Adaptive Face AI)",
        version="cvlface-ir101-wf12m",
        family="face",
        tasks=("face_embedding", "secondary_face_verification"),
        purpose="Quality-adaptive angular-margin 512-D IR-101 backbone trained on WebFace12M for heavy makeup, lighting shifts, blur, and steep angles.",
        best_use_case="Optional downloadable flagship upgrade ensembled with ArcFace WebFace600K + SFace for maximum grouping accuracy.",
        license_name="MIT (CVLFace / AdaFace)",
        license_url="https://github.com/mk-minchul/AdaFace/blob/master/LICENSE",
        bundled_eligible=False,
        approx_disk_mb=249,
        approx_vram_mb=700,
        approx_ram_mb=1200,
        files=(
            ModelFileSpec(
                filename="adaface_ir101.onnx",
                url="https://huggingface.co/Evn9172/cvlface_adaface_ir101_webface12m_onnx/resolve/main/adaface_ir101.onnx",
                size_bytes=260701576,
                # File SHA-256 (HF LFS oid). Do not pin the Hub xetHash; it is not the ONNX digest.
                sha256="6168ed3961838a871e706e8e5ebbf963de2821ecb3f64da9d5c3fd373cc80c65",
                role="weights",
                min_size_bytes=200_000_000,
            ),
        ),
    ),
    ModelPackSpec(
        id="face-occluder",
        name="Face Occlusion & Quality Estimator",
        version="face-occluder-256-v1",
        family="face",
        tasks=("face_quality", "occlusion_scoring"),
        purpose="Scores visible unoccluded face coverage so hands, hair, or props covering a face cannot poison actress group centroids.",
        best_use_case="Included quality weighting stage for both face scanning and saved-face auto-grouping.",
        license_name="MIT (FaceFusion / Open Source)",
        license_url="https://github.com/facefusion/facefusion/blob/master/LICENSE.md",
        bundled_eligible=True,
        approx_disk_mb=67,
        approx_vram_mb=260,
        approx_ram_mb=420,
        files=(
            ModelFileSpec(
                filename="face_occluder.onnx",
                url="https://huggingface.co/datvtn/face_occluder/resolve/main/face_occluder.onnx",
                size_bytes=70324403,
                sha256="ad9bfb90510790711a429935f846eaba2dcf2935d9afc2bda7349f5bfb92a104",
                role="weights",
                min_size_bytes=10_000_000,
            ),
        ),
    ),
    ModelPackSpec(
        id="performer-role-face",
        name="Performer Role Presentation Filter (Age-Free)",
        version="antelopev2-role-v1",
        family="face",
        tasks=("performer_role_filter",),
        purpose="Binary female/male face presentation prior used strictly to keep male co-stars from displacing primary actresses. Age output is never read, stored, or displayed.",
        best_use_case="Included optional filter preventing male co-stars in duo/POV videos from becoming the primary actress card.",
        license_name="MIT (InsightFace)",
        license_url="https://github.com/deepinsight/insightface/blob/master/LICENSE",
        bundled_eligible=True,
        approx_disk_mb=2,
        approx_vram_mb=80,
        approx_ram_mb=150,
        files=(
            ModelFileSpec(
                filename="genderage.onnx",
                url="https://huggingface.co/rupeshs/antelopev2/resolve/main/genderage.onnx",
                size_bytes=1322532,
                sha256="4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb",
                role="weights",
                min_size_bytes=500_000,
            ),
        ),
    ),
    ModelPackSpec(
        id="arcface-r100",
        name="ArcFace ResNet-100 (Secondary Face AI)",
        version="onnx-zoo-r100-opset8",
        family="face",
        tasks=("face_embedding", "secondary_face_verification"),
        purpose="Legacy 512-D LResNet100E-IR ArcFace fallback superseded by bundled ArcFace WebFace600K R50 and optional AdaFace IR-101. A Glint360K / ArcFace R100 flagship pack is a future option only; this repo does not add a new download until a reliable offline source and license fit are confirmed.",
        best_use_case="Kept only for backward compatibility with older installs; use AdaFace IR-101 for upgrading face accuracy.",
        license_name="Apache-2.0 / MIT (ONNX Model Zoo / InsightFace LResNet100E-IR)",
        license_url="https://github.com/onnx/models/blob/main/LICENSE",
        bundled_eligible=False,
        deprecated=True,
        approx_disk_mb=249,
        approx_vram_mb=650,
        approx_ram_mb=1100,
        files=(
            ModelFileSpec(
                filename="arcfaceresnet100-8.onnx",
                url="https://huggingface.co/onnxmodelzoo/arcfaceresnet100-8/resolve/main/arcfaceresnet100-8.onnx",
                size_bytes=261036388,
                sha256="",
                role="weights",
                min_size_bytes=200_000_000,
            ),
        ),
    ),
    ModelPackSpec(
        id="clip-vit-b32",
        name="CLIP ViT-B/32",
        version="openai-vit-b32-q8",
        family="tagger",
        tasks=("visual_tagging", "zero_shot_descriptions"),
        purpose="Zero-shot visual description and controlled-vocabulary tagging across scenes, attire, and settings.",
        best_use_case="Default fast local visual tagger with broad vocabulary support and low GPU/CPU overhead.",
        license_name="MIT (OpenAI CLIP / OpenCLIP)",
        license_url="https://github.com/openai/CLIP/blob/main/LICENSE",
        bundled_eligible=True,
        tagger_category="general",
        approx_disk_mb=89,
        approx_vram_mb=550,
        approx_ram_mb=900,
        files=(
            ModelFileSpec(
                filename="clip-vit-b32-visual.onnx",
                url="https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx",
                size_bytes=89117001,
                sha256="583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
                role="weights",
                min_size_bytes=50_000_000,
            ),
            ModelFileSpec(
                filename="clip-vit-b32-vocab-embeddings.npz",
                url="",
                size_bytes=50460,
                sha256="2de4a85c252e647166f2c017f3f3074b9d9ad408e248ad6224a223e8256f971f",
                role="vocab",
                min_size_bytes=4096,
            ),
        ),
    ),
    ModelPackSpec(
        id="stashtag-adult-onnx",
        name="StashTag Adult Video Tagger (ONNX)",
        version="stashtag-v1-28class",
        family="tagger",
        tagger_category="adult",
        tasks=("adult_video_tagging", "visual_tagging"),
        purpose=(
            "Dedicated live-action adult-movie multi-label ONNX auto-tagger covering 28 explicit "
            "acts and positions (Blow Job, Anal, Cowgirl, Doggy Style, Missionary, Reverse Cowgirl, "
            "Cumshot, Hand Job, Pussy Licking, Double Penetration, Fingering, 69, etc.)."
        ),
        best_use_case=(
            "Recommended adult/porn-movie auto-tagger; pairs cleanly with bundled CLIP ViT-B/32 "
            "for scene/attire/production tags on GPU/DirectML."
        ),
        license_name="Open Source / Community ONNX (StashTag / cc1234)",
        license_url="https://huggingface.co/spaces/cc1234/stashtag_onnx",
        bundled_eligible=False,
        approx_disk_mb=336,
        approx_vram_mb=900,
        approx_ram_mb=1200,
        files=(
            ModelFileSpec(
                filename="stashtag_model.onnx",
                url="https://huggingface.co/spaces/cc1234/stashtag_onnx/resolve/main/stashtag_model.onnx",
                size_bytes=351548136,
                # File SHA-256 (HF LFS oid). Do not pin the Hub xetHash; it is not the ONNX digest.
                sha256="816b51e331bb734aedc117b2e6e485843a6656e64469d7432552c5ba53fa1c08",
                role="weights",
                min_size_bytes=200_000_000,
            ),
            ModelFileSpec(
                filename="model_vocab.json",
                url="https://huggingface.co/spaces/cc1234/stashtag_onnx/resolve/main/model_vocab.json",
                size_bytes=529,
                sha256="d75ecd7d35db90c483f38260cd623c2a0e371bb0fa9d9f23c7f1b860a8461f66",
                role="vocab",
                min_size_bytes=100,
            ),
        ),
    ),
    ModelPackSpec(
        id="adult-content-vit",
        name="Adult-content ViT",
        version="nsfw-vit-base-224-v2",
        family="tagger",
        tagger_category="adult",
        tasks=("content_classification",),
        purpose="Adult-content classification tagging videos as Explicit, Suggestive, or General using multi-frame peak scoring.",
        best_use_case="Quickly separating explicit adult, suggestive, and general scenes without running heavy multimodal LLMs.",
        license_name="Apache-2.0 (Falconsai / onnx-community ViT)",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
        bundled_eligible=False,
        approx_disk_mb=328,
        approx_vram_mb=900,
        approx_ram_mb=1200,
        files=(
            ModelFileSpec(
                filename="adult_content_vit_base.onnx",
                url="https://huggingface.co/onnx-community/nsfw_image_detection-ONNX/resolve/main/onnx/model.onnx",
                size_bytes=343401688,
                sha256="",
                role="weights",
                min_size_bytes=50_000_000,
            ),
        ),
    ),
    ModelPackSpec(
        id="resnet18",
        name="ResNet-18",
        version="opset12-v1",
        family="tagger",
        tagger_category="lightweight",
        tasks=("object_tagging",),
        purpose="Lightweight convolutional image classifier for everyday objects, props, and indoor/outdoor settings.",
        best_use_case="Fast CPU-friendly object tagging when GPU resources are constrained.",
        license_name="Apache-2.0 (ONNX Model Zoo)",
        license_url="https://github.com/onnx/models/blob/main/LICENSE",
        bundled_eligible=False,
        approx_disk_mb=45,
        approx_vram_mb=300,
        approx_ram_mb=450,
        files=(
            ModelFileSpec(
                filename="resnet18-v2-7.onnx",
                url="https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet18-v2-7.onnx",
                size_bytes=46806737,
                sha256="",
                role="weights",
                min_size_bytes=40_000_000,
            ),
        ),
    ),
    ModelPackSpec(
        id="mobilenet-v2",
        name="MobileNet V2",
        version="opset12-v1",
        family="tagger",
        tagger_category="lightweight",
        tasks=("object_tagging",),
        purpose="Very light depthwise-separable CNN for rapid CPU object and scene tagging.",
        best_use_case="Bulk tagging large folders quickly on laptops or CPU-only PCs.",
        license_name="Apache-2.0 (ONNX Model Zoo)",
        license_url="https://github.com/onnx/models/blob/main/LICENSE",
        bundled_eligible=False,
        approx_disk_mb=14,
        approx_vram_mb=180,
        approx_ram_mb=300,
        files=(
            ModelFileSpec(
                filename="mobilenetv2-12.onnx",
                url="https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx",
                size_bytes=13964571,
                sha256="",
                role="weights",
                min_size_bytes=10_000_000,
            ),
        ),
    ),
    ModelPackSpec(
        id="squeezenet",
        name="SqueezeNet 1.1",
        version="opset12-v1",
        family="tagger",
        tagger_category="lightweight",
        tasks=("object_tagging",),
        purpose="Ultra-compact 5 MB neural network for minimal-footprint local object tagging.",
        best_use_case="Low-memory PCs or near-instant baseline tagging with minimal disk usage.",
        license_name="BSD-3-Clause (ONNX Model Zoo)",
        license_url="https://github.com/onnx/models/blob/main/LICENSE",
        bundled_eligible=False,
        approx_disk_mb=5,
        approx_vram_mb=120,
        approx_ram_mb=200,
        files=(
            ModelFileSpec(
                filename="squeezenet1.1-7.onnx",
                url="https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx",
                size_bytes=4956208,
                sha256="",
                role="weights",
                min_size_bytes=4_000_000,
            ),
        ),
    ),
    ModelPackSpec(
        id="multi-model-vision",
        name="Multi-model Vision Review (Qwen2.5-VL 7B → MiniCPM-V 4.5 → Qwen3.5-9B)",
        version="0.15.3-gguf-q4km",
        family="vision_review",
        tagger_category="review",
        tasks=("visual_tagging", "vision_review", "face_verification"),
        purpose=(
            "Optional sequential 3-stage vision review for borderline actress-grouping pairs: "
            "Qwen2.5-VL 7B evaluates first, MiniCPM-V 4.5 reviews uncertainty, and Qwen3.5-9B resolves disagreements. "
            "Not recommended as the bulk video tagger."
        ),
        best_use_case=(
            "Use Selective review on 20–32 GB GPUs as a second opinion for Auto Grouping. "
            "For catalogue tagging, use CLIP ViT-B/32 or StashTag plus CLIP instead."
        ),
        license_name="Apache-2.0 (Qwen2.5-VL / MiniCPM-V / Qwen3.5)",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
        bundled_eligible=False,
        approx_disk_mb=17400,
        approx_vram_mb=10500,  # Sequential peak VRAM (one model + projector loaded at a time)
        approx_ram_mb=16384,
        component_models=("Qwen2.5-VL 7B", "MiniCPM-V 4.5", "Qwen3.5-9B"),
        files=(
            ModelFileSpec(
                filename="Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
                url="https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
                size_bytes=4683072384,
                sha256="",
                role="weights",
                min_size_bytes=1024,
            ),
            ModelFileSpec(
                filename="mmproj-Qwen2.5-VL-7B-Instruct-F16.gguf",
                url="https://huggingface.co/unsloth/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/mmproj-F16.gguf",
                size_bytes=1354163040,
                sha256="",
                role="projector",
                min_size_bytes=1024,
            ),
            ModelFileSpec(
                filename="MiniCPM-V-4_5-Q4_K_M.gguf",
                url="https://huggingface.co/openbmb/MiniCPM-V-4_5-gguf/resolve/main/MiniCPM-V-4_5-Q4_K_M.gguf",
                size_bytes=5026714304,
                sha256="",
                role="weights",
                min_size_bytes=1024,
            ),
            ModelFileSpec(
                filename="mmproj-MiniCPM-V-4_5-F16.gguf",
                url="https://huggingface.co/openbmb/MiniCPM-V-4_5-gguf/resolve/main/mmproj-model-f16.gguf",
                size_bytes=1095113184,
                sha256="",
                role="projector",
                min_size_bytes=1024,
            ),
            ModelFileSpec(
                filename="Qwen3.5-9B-Instruct-Q4_K_M.gguf",
                url="https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-Q4_K_M.gguf",
                size_bytes=5680522464,
                sha256="",
                role="weights",
                min_size_bytes=1024,
            ),
            ModelFileSpec(
                filename="mmproj-Qwen3.5-9B-F16.gguf",
                url="https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/mmproj-F16.gguf",
                size_bytes=918166080,
                sha256="",
                role="projector",
                min_size_bytes=1024,
            ),
        ),
    ),
)

PACKS_BY_ID: dict[str, ModelPackSpec] = {p.id: p for p in MODEL_PACKS}


_GPU_CACHE_TTL_SEC = 30.0
_gpu_cache_lock = threading.Lock()
_gpu_cache_at: float = 0.0
_gpu_cache_val: Optional[list[dict[str, Any]]] = None


def _detect_gpus_cached() -> list[dict[str, Any]]:
    global _gpu_cache_at, _gpu_cache_val
    now = time.monotonic()
    with _gpu_cache_lock:
        if _gpu_cache_val is not None and (now - _gpu_cache_at) < _GPU_CACHE_TTL_SEC:
            return list(_gpu_cache_val)
    gpus: list[dict[str, Any]] = []
    try:
        kw: dict[str, Any] = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "timeout": 5}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            **kw,
        )
        if proc.returncode == 0:
            for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    gpus.append({
                        "name": parts[0],
                        "vram_total_mb": int(float(parts[1])),
                        "vram_free_mb": int(float(parts[2])),
                    })
    except Exception:
        pass
    with _gpu_cache_lock:
        _gpu_cache_at = now
        _gpu_cache_val = list(gpus)
    return gpus


def _safe_disk_free_mb(model_dir: Path) -> int:
    probe = model_dir
    for _ in range(16):
        try:
            if probe.exists():
                return int(shutil.disk_usage(str(probe)).free // (1024 * 1024))
        except OSError:
            pass
        if probe.parent == probe:
            break
        probe = probe.parent
    try:
        return int(shutil.disk_usage(str(Path.cwd())).free // (1024 * 1024))
    except OSError:
        return 0


_MODEL_BYTES_TTL_SEC = 30.0
_model_bytes_lock = threading.Lock()
_model_bytes_cache: dict[str, tuple[float, int]] = {}


def compute_installed_models_bytes(model_dir: Path) -> int:
    """Return total bytes stored inside the custom/local model directory (excluding staging/backup)."""
    total = 0
    try:
        if not model_dir.is_dir():
            return 0
        for root, dirs, files in os.walk(model_dir):
            dirs[:] = [d for d in dirs if d != ".staging" and not d.startswith(".backup_")]
            for fn in files:
                try:
                    total += (Path(root) / fn).stat().st_size
                except OSError:
                    pass
    except OSError:
        return 0
    return total


def compute_installed_models_bytes_cached(model_dir: Path) -> int:
    """Reuse a recent model-folder size so AI Settings opens without walking the tree every time."""
    key = str(model_dir.resolve()) if model_dir.exists() else str(model_dir)
    now = time.monotonic()
    with _model_bytes_lock:
        hit = _model_bytes_cache.get(key)
        if hit is not None and (now - hit[0]) < _MODEL_BYTES_TTL_SEC:
            return hit[1]
    total = compute_installed_models_bytes(model_dir)
    with _model_bytes_lock:
        _model_bytes_cache[key] = (time.monotonic(), total)
    return total


def invalidate_installed_models_bytes_cache() -> None:
    with _model_bytes_lock:
        _model_bytes_cache.clear()


def detect_hardware(model_dir: Path) -> dict[str, Any]:
    """Detect GPU, VRAM, system RAM, and free disk space at runtime."""
    vm = psutil.virtual_memory()
    free_disk_mb = _safe_disk_free_mb(model_dir)
    gpus = _detect_gpus_cached()

    max_vram_mb = max((g["vram_total_mb"] for g in gpus), default=0)
    total_ram_mb = int(vm.total // (1024 * 1024))

    if max_vram_mb >= 20000:
        recommended_mode = "selective"
        recommended_pack = "clip-vit-b32"
        recommendation_note = (
            "RTX-class 20+ GB VRAM detected: tag with CLIP ViT-B/32, or StashTag plus CLIP for adult acts. "
            "Keep Multi-model Vision Review in Selective mode for borderline Auto Grouping pairs only."
        )
    elif max_vram_mb >= 10000:
        recommended_mode = "qwen_only"
        recommended_pack = "clip-vit-b32"
        recommendation_note = (
            "10–19 GB VRAM detected: tag with CLIP ViT-B/32 or StashTag plus CLIP. "
            "If grouping review is enabled, Qwen-only mode keeps disk and memory lower than the full 3-step pack."
        )
    else:
        recommended_mode = "qwen_only"
        recommended_pack = "clip-vit-b32"
        recommendation_note = (
            "Limited GPU VRAM detected (<10 GB): tag with bundled CLIP ViT-B/32. "
            "MobileNet V2 / SqueezeNet remain optional lightweight classifiers and should not be treated as scene-accurate taggers."
        )

    return {
        "gpus": gpus,
        "max_vram_mb": max_vram_mb,
        "system_ram_total_mb": total_ram_mb,
        "system_ram_available_mb": int(vm.available // (1024 * 1024)),
        "model_disk_free_mb": free_disk_mb,
        "recommended_pack": recommended_pack,
        "recommended_review_mode": recommended_mode,
        "recommendation_note": recommendation_note,
        "setup_profiles": [
            {
                "id": "selective",
                "label": "Selective grouping review (Recommended on RTX 5090; tagging stays on CLIP or StashTag)",
                "disk_gb": 17.4,
                "peak_vram_gb": 10.5,
                "ram_gb": 16,
                "fits": max_vram_mb >= 12000 and free_disk_mb >= 18000,
            },
            {
                "id": "qwen_only",
                "label": "Qwen2.5-VL 7B only (Smaller single-VLM setup)",
                "disk_gb": 6.0,
                "peak_vram_gb": 8.0,
                "ram_gb": 12,
                "fits": max_vram_mb >= 8000 and free_disk_mb >= 6500,
            },
            {
                "id": "full_review",
                "label": "Multi-model Full review (All 3 models sequentially on every item)",
                "disk_gb": 17.4,
                "peak_vram_gb": 10.5,
                "ram_gb": 16,
                "fits": max_vram_mb >= 12000 and free_disk_mb >= 18000,
            },
            {
                "id": "lightweight_clip",
                "label": "Lightweight CLIP ViT-B/32 + YuNet/SFace (Low resource / CPU friendly)",
                "disk_gb": 0.22,
                "peak_vram_gb": 1.0,
                "ram_gb": 2,
                "fits": True,
            },
        ],
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    """Single source of truth for locating, verifying, and checking readiness of AI packs.

    Used identically by:
    - AI Settings panel
    - Preview analysis endpoint
    - Catalogue analysis & per-video re-analyze execution
    - Folder face scans & saved-face grouping
    """

    def __init__(self, config_store: ConfigStore):
        self.config_store = config_store
        self._manifest_lock = threading.RLock()
        self._sha_cache: dict[tuple[str, int, int], str] = {}

    def _sha256_cached(self, path: Path, sz: int, mtime_ns: int) -> str:
        key = (str(path.resolve()), int(sz), int(mtime_ns))
        with self._manifest_lock:
            cached = self._sha_cache.get(key)
        if cached:
            return cached
        digest = _sha256_file(path)
        with self._manifest_lock:
            if len(self._sha_cache) > 512:
                self._sha_cache.clear()
            self._sha_cache[key] = digest
        return digest

    def search_dirs(self) -> list[Path]:
        custom = self.config_store.model_dir()
        bundled = get_bundled_models_dir()
        dirs = [custom]
        if bundled != custom and bundled.exists():
            dirs.append(bundled)
        return dirs

    def manifest_path(self) -> Path:
        return self.config_store.model_dir() / "installed_packs.json"

    @staticmethod
    def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, sort_keys=True).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            for attempt in range(6):
                try:
                    os.replace(tmp_name, path)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(0.015 * (attempt + 1))
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def load_manifest(self) -> dict[str, Any]:
        with self._manifest_lock:
            p = self.manifest_path()
            if not p.exists():
                return {}
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return {}

    def save_manifest(self, manifest: dict[str, Any]) -> None:
        with self._manifest_lock:
            self._atomic_write_json(self.manifest_path(), manifest)

    def update_manifest(self, mutator: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        """Atomically load, mutate, and persist installed_packs.json under _manifest_lock."""
        with self._manifest_lock:
            p = self.manifest_path()
            if p.exists():
                try:
                    manifest = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    manifest = {}
            else:
                manifest = {}
            if mutator(manifest):
                self._atomic_write_json(p, manifest)
            return manifest

    def update_cache_path(self) -> Path:
        return self.config_store.model_dir() / "model_updates.json"

    def load_update_cache(self) -> dict[str, Any]:
        with self._manifest_lock:
            p = self.update_cache_path()
            if not p.exists():
                return {}
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return {}

    def save_update_cache(self, cache: dict[str, Any]) -> None:
        with self._manifest_lock:
            self._atomic_write_json(self.update_cache_path(), cache)

    def clear_pack_update_flag(self, pack_id: str) -> None:
        with self._manifest_lock:
            cache = self.load_update_cache()
            if pack_id in cache:
                cache[pack_id]["update_available"] = False
                cache[pack_id]["update_reason"] = None
                cache[pack_id]["remote_status"] = "up_to_date"
                cache[pack_id]["remote_checked_at"] = time.time()
                self.save_update_cache(cache)

    @staticmethod
    def _clean_etag(raw: Optional[str]) -> str:
        val = (raw or "").strip()
        if val.startswith("W/"):
            val = val[2:].strip()
        return val.strip('"').strip()

    def _required_files_for_mode(self, pack: ModelPackSpec, review_mode: str = "selective") -> tuple[ModelFileSpec, ...]:
        if pack.id == "multi-model-vision" and review_mode == "qwen_only":
            return tuple(f for f in pack.files if "Qwen2.5-VL" in f.filename)
        return pack.files

    def find_file_in_dirs(self, filename: str, pack_id: str) -> Optional[Path]:
        """Recognize existing weights in the user's custom folder, pack subfolder, or bundled dir."""
        for base in self.search_dirs():
            candidates = [
                base / pack_id / filename,
                base / filename,
            ]
            for cand in candidates:
                if cand.is_file() and cand.stat().st_size > 0:
                    return cand
        return None

    def inspect_pack(
        self,
        pack_id: str,
        *,
        review_mode: str = "selective",
        verify_hash: bool = False,
    ) -> dict[str, Any]:
        pack = PACKS_BY_ID.get(pack_id)
        if not pack:
            return {
                "id": pack_id,
                "ready": False,
                "state": "Failed",
                "error": f"Unknown model pack '{pack_id}'",
            }

        manifest = self.load_manifest()
        installed_entry = manifest.get(pack_id) or {}
        req_files = self._required_files_for_mode(pack, review_mode)

        resolved_files: dict[str, dict[str, Any]] = {}
        missing_files: list[str] = []
        corrupt_files: list[str] = []
        source_location = "custom"
        has_custom_override = False
        has_bundled_file = False

        for fspec in req_files:
            found = self.find_file_in_dirs(fspec.filename, pack.id)
            if not found:
                missing_files.append(fspec.filename)
                continue

            st_found = found.stat()
            sz = st_found.st_size
            mtime_ns = int(st_found.st_mtime_ns)
            bundled_dir = get_bundled_models_dir()
            try:
                found.resolve().relative_to(bundled_dir.resolve())
                file_loc = "bundled"
                has_bundled_file = True
            except ValueError:
                file_loc = "custom"
                if pack.bundled_eligible:
                    has_custom_override = True

            # Verify size against exact spec if sha256 is pinned, otherwise min_size_bytes
            valid = True
            actual_sha: Optional[str] = None
            manifest_file = (installed_entry.get("files") or {}).get(fspec.filename) or {}

            if fspec.sha256:
                is_override_entry = (
                    file_loc == "custom"
                    and bool(manifest_file.get("upstream_override"))
                    and manifest_file.get("size") == sz
                    and bool(manifest_file.get("sha256"))
                    and sz >= fspec.min_size_bytes
                )
                if sz != fspec.size_bytes:
                    # Allow verified override downloaded via update manager when recorded in manifest
                    if is_override_entry:
                        expected_sha = str(manifest_file["sha256"]).lower()
                        actual_sha = _sha256_file(found).lower() if verify_hash else self._sha256_cached(found, sz, mtime_ns).lower()
                        if actual_sha != expected_sha:
                            valid = False
                    else:
                        valid = False
                elif verify_hash or str(manifest_file.get("sha256") or "").lower() != fspec.sha256.lower() or manifest_file.get("size") != sz:
                    actual_sha = (_sha256_file(found) if verify_hash else self._sha256_cached(found, sz, mtime_ns)).lower()
                    if is_override_entry:
                        if actual_sha != str(manifest_file["sha256"]).lower():
                            valid = False
                    elif actual_sha != fspec.sha256.lower():
                        valid = False
            else:
                if sz < fspec.min_size_bytes:
                    valid = False
                elif verify_hash:
                    actual_sha = _sha256_file(found)

            if not valid:
                corrupt_files.append(fspec.filename)
            else:
                resolved_files[fspec.filename] = {
                    "path": str(found.resolve()),
                    "size_bytes": sz,
                    "role": fspec.role,
                    "location": file_loc,
                    "sha256": actual_sha or fspec.sha256 or manifest_file.get("sha256", ""),
                }

        if has_custom_override:
            source_location = "override"
        elif has_bundled_file:
            source_location = "bundled"
        else:
            source_location = "custom"

        ready = (len(missing_files) == 0) and (len(corrupt_files) == 0)
        installed_version = installed_entry.get("version") or (pack.version if ready else None)
        update_cache = self.load_update_cache()
        cached_upd = update_cache.get(pack_id) or {}
        manifest_update_available = bool(ready and installed_version and installed_version != pack.version)
        remote_update_available = bool(ready and cached_upd.get("update_available", False))
        update_available = bool(manifest_update_available or remote_update_available)
        update_reason: Optional[str] = None
        if manifest_update_available:
            update_reason = f"Pack version {pack.version} available (installed {installed_version})"
        elif remote_update_available:
            update_reason = str(cached_upd.get("update_reason") or "Updated upstream weights available")

        if ready:
            state = "Ready"
        elif corrupt_files:
            state = "Failed"
        else:
            state = "Not Installed"

        # Auto-record verified existing/bundled pack into manifest so YuNet+SFace reaches Ready cleanly
        # without ever re-triggering downloads in a loop.
        if ready and installed_entry.get("version") != pack.version and not update_available:
            pack_record = {
                "version": pack.version,
                "files": {
                    fn: {"size": info["size_bytes"], "sha256": info["sha256"], "path": info["path"]}
                    for fn, info in resolved_files.items()
                },
            }
            def _auto_record(m: dict[str, Any]) -> bool:
                if (m.get(pack.id) or {}).get("version") == pack.version:
                    return False
                m[pack.id] = pack_record
                return True
            try:
                self.update_manifest(_auto_record)
            except OSError:
                pass

        return {
            "id": pack.id,
            "name": pack.name,
            "version": pack.version,
            "installed_version": installed_version,
            "family": pack.family,
            "tagger_category": pack.tagger_category,
            "tasks": list(pack.tasks),
            "purpose": pack.purpose,
            "best_use_case": pack.best_use_case,
            "license_name": pack.license_name,
            "license_url": pack.license_url,
            "bundled_eligible": pack.bundled_eligible,
            "is_included": bool(pack.bundled_eligible or has_bundled_file),
            "approx_disk_mb": pack.approx_disk_mb,
            "approx_vram_mb": pack.approx_vram_mb,
            "approx_ram_mb": pack.approx_ram_mb,
            "component_models": list(pack.component_models),
            "ready": ready,
            "state": state,
            "source_location": source_location if ready else None,
            "deprecated": bool(pack.deprecated),
            "installed_bytes": sum(int(f.get("size_bytes") or 0) for f in resolved_files.values()),
            "can_uninstall": bool(ready and (not pack.bundled_eligible or source_location == "override")),
            "update_available": update_available,
            "update_reason": update_reason,
            "remote_available": cached_upd.get("remote_available"),
            "remote_status": cached_upd.get("remote_status"),
            "remote_checked_at": cached_upd.get("remote_checked_at"),
            "remote_size_bytes": cached_upd.get("remote_size_bytes"),
            "files": resolved_files,
            "missing_files": missing_files,
            "corrupt_files": corrupt_files,
            "required_file_count": len(req_files),
            "total_download_bytes": sum(f.size_bytes for f in req_files),
        }

    def check_for_updates(
        self,
        *,
        pack_ids: Optional[list[str]] = None,
        scope: str = "all",
        http_transport: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Check included and downloadable packs against remote HEAD metadata and manifest versions."""
        import httpx

        now = time.time()
        mode = self.config_store.config.ai.review_mode
        manifest = self.load_manifest()
        cache = self.load_update_cache()
        scope_norm = (scope or "all").strip().lower()
        target_ids = set(pack_ids) if pack_ids else {p.id for p in MODEL_PACKS}
        errors: dict[str, str] = {}
        updated_pack_ids: list[str] = []
        included_checked = 0
        downloadable_checked = 0
        checked_count = 0

        client_kw: dict[str, Any] = {"follow_redirects": True, "timeout": 15.0}
        if http_transport is not None:
            client_kw["transport"] = http_transport

        with httpx.Client(**client_kw) as client:
            for pack in MODEL_PACKS:
                if pack.id not in target_ids:
                    continue
                info = self.inspect_pack(pack.id, review_mode=mode, verify_hash=False)
                is_included = bool(info.get("is_included"))
                is_ready = bool(info.get("ready"))

                if not pack_ids:
                    if scope_norm == "included" and not is_included:
                        continue
                    if scope_norm == "downloadable" and is_included:
                        continue
                    if scope_norm == "installed" and not is_ready:
                        continue

                checked_count += 1
                if is_included:
                    included_checked += 1
                else:
                    downloadable_checked += 1

                installed_entry = manifest.get(pack.id) or {}
                installed_version = info.get("installed_version")
                pack_update = bool(is_ready and installed_version and installed_version != pack.version)
                reason: Optional[str] = (
                    f"Pack version {pack.version} available (installed {installed_version})"
                    if pack_update
                    else None
                )
                total_remote_size = 0
                last_etag = ""
                remote_available: Optional[bool] = None
                had_error = False
                seen_etags: dict[str, str] = {}

                req_files = self._required_files_for_mode(pack, mode)
                for fspec in req_files:
                    if not fspec.url:
                        continue
                    try:
                        resp = client.head(fspec.url)
                        if resp.status_code == 405:
                            remote_available = True
                            continue
                        if resp.status_code >= 400:
                            errors[pack.id] = f"HTTP {resp.status_code} checking {fspec.filename}"
                            remote_available = False
                            had_error = True
                            break
                        remote_available = True
                    except httpx.HTTPError as exc:
                        errors[pack.id] = str(exc)
                        remote_available = False
                        had_error = True
                        break

                    remote_etag = self._clean_etag(
                        resp.headers.get("X-Linked-ETag") or resp.headers.get("ETag")
                    )
                    if remote_etag:
                        last_etag = remote_etag
                        seen_etags[fspec.filename] = remote_etag
                    len_hdr = resp.headers.get("Content-Length")
                    remote_size = int(len_hdr) if (len_hdr and len_hdr.isdigit()) else None
                    if remote_size:
                        total_remote_size += remote_size

                    if not is_ready:
                        continue

                    manifest_file = (installed_entry.get("files") or {}).get(fspec.filename) or {}
                    local_etag = self._clean_etag(manifest_file.get("etag"))
                    file_info = (info.get("files") or {}).get(fspec.filename) or {}
                    local_size = int(file_info.get("size_bytes") or 0)

                    if not pack_update:
                        # Hugging Face now returns Xet hashes as 64-hex ETags. Those tokens are
                        # revision IDs, not file SHA-256 digests, so compare stored ETags and sizes.
                        if local_etag and remote_etag and remote_etag != local_etag:
                            pack_update = True
                            reason = f"Updated upstream weights detected for {fspec.filename}"
                        elif (
                            remote_size is not None
                            and remote_size > 0
                            and local_size > 0
                            and remote_size != local_size
                        ):
                            pack_update = True
                            reason = f"Updated file size for {fspec.filename} ({local_size} -> {remote_size} B)"

                if had_error:
                    remote_status = "unreachable"
                elif pack_update:
                    remote_status = "update_available"
                elif is_ready:
                    remote_status = "up_to_date"
                else:
                    remote_status = "available"

                cache[pack.id] = {
                    "update_available": pack_update,
                    "update_reason": reason,
                    "remote_available": remote_available,
                    "remote_status": remote_status,
                    "remote_checked_at": now,
                    "remote_size_bytes": total_remote_size or None,
                    "remote_etag": last_etag or None,
                }
                if pack_update:
                    updated_pack_ids.append(pack.id)
                elif is_ready and seen_etags:
                    # Remember the current remote revision token so later checks can
                    # detect same-size updates without treating Xet hashes as SHA-256.
                    def _record_etags(m: dict[str, Any]) -> bool:
                        entry = dict(m.get(pack.id) or {})
                        files_meta = dict(entry.get("files") or {})
                        changed = False
                        for filename, etag in seen_etags.items():
                            meta = dict(files_meta.get(filename) or {})
                            if not self._clean_etag(meta.get("etag")):
                                meta["etag"] = etag
                                files_meta[filename] = meta
                                changed = True
                        if changed:
                            entry["files"] = files_meta
                            if not entry.get("version"):
                                entry["version"] = pack.version
                            m[pack.id] = entry
                        return changed
                    self.update_manifest(_record_etags)

        self.save_update_cache(cache)
        self.config_store.update_ai(last_model_update_check_at=now)
        packs = self.list_packs(review_mode=mode)
        return {
            "scope": scope_norm,
            "checked_at": now,
            "checked_count": checked_count,
            "included_checked": included_checked,
            "downloadable_checked": downloadable_checked,
            "updates_available_count": sum(1 for p in packs if p.get("update_available")),
            "updated_pack_ids": updated_pack_ids,
            "errors": errors,
            "packs": packs,
        }

    def uninstall_pack(self, pack_id: str) -> dict[str, Any]:
        """Remove downloaded weights for `pack_id` from the PC model folder (never touches bundled models)."""
        pack = PACKS_BY_ID.get(pack_id)
        if not pack:
            raise ValueError(f"Unknown model pack: {pack_id}")

        model_dir = self.config_store.model_dir().resolve()
        bundled_dir = get_bundled_models_dir().resolve()
        freed_bytes = 0

        def _is_under_dir(p: Path, root: Path) -> bool:
            try:
                p.resolve().relative_to(root)
                return True
            except ValueError:
                return False

        # Remove pack subfolder under model_dir
        pack_dir = (model_dir / pack_id).resolve()
        if _is_under_dir(pack_dir, model_dir) and not _is_under_dir(pack_dir, bundled_dir) and pack_dir.exists():
            for child in pack_dir.rglob("*"):
                if child.is_file():
                    try:
                        freed_bytes += child.stat().st_size
                    except OSError:
                        pass
            shutil.rmtree(pack_dir, ignore_errors=True)

        # Also remove any loose matching files placed directly inside model_dir root (never bundled_dir)
        for fspec in pack.files:
            loose = (model_dir / fspec.filename).resolve()
            if _is_under_dir(loose, model_dir) and not _is_under_dir(loose, bundled_dir) and loose.is_file():
                try:
                    freed_bytes += loose.stat().st_size
                    loose.unlink()
                except OSError:
                    pass

        # Clean staging directory if any
        stage_dir = (model_dir / ".staging" / pack_id).resolve()
        if _is_under_dir(stage_dir, model_dir) and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

        def _remove_entry(m: dict[str, Any]) -> bool:
            if pack_id in m:
                m.pop(pack_id, None)
                return True
            return False
        self.update_manifest(_remove_entry)
        self.clear_pack_update_flag(pack_id)

        updated_info = self.inspect_pack(pack_id)
        action = "reverted_to_bundled" if (pack.bundled_eligible and updated_info.get("ready")) else "uninstalled"
        return {
            "pack_id": pack_id,
            "action": action,
            "freed_bytes": freed_bytes,
            "pack": updated_info,
        }

    def list_packs(self, *, review_mode: Optional[str] = None) -> list[dict[str, Any]]:
        mode = review_mode or self.config_store.config.ai.review_mode
        return [self.inspect_pack(p.id, review_mode=mode) for p in MODEL_PACKS]

    def check_active_readiness(
        self,
        *,
        model_id: Optional[str] = None,
        review_mode: Optional[str] = None,
        vision_runtime_available: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Unified readiness check shared across AI Settings, Preview, and Execution.

        NEVER silently substitutes another model.
        """
        ai_cfg = self.config_store.config.ai
        active_id = model_id or ai_cfg.selected_tagger
        mode = review_mode or ai_cfg.review_mode
        info = self.inspect_pack(active_id, review_mode=mode, verify_hash=False)
        reasons: list[str] = []
        ready = bool(info.get("ready"))
        state = info.get("state", "Not Installed")
        if not ready:
            if info.get("missing_files"):
                reasons.append(f"Missing required files: {', '.join(info['missing_files'])}")
            if info.get("corrupt_files"):
                reasons.append(f"Corrupt or size-mismatched files: {', '.join(info['corrupt_files'])}")
            if info.get("error"):
                reasons.append(str(info["error"]))
        if active_id == "multi-model-vision" and vision_runtime_available is False:
            ready = False
            state = "Runtime Missing"
            reasons.append("Multi-model GGUF runtime (llama-server) is not installed on this PC")

        return {
            "model_id": active_id,
            "model_name": info.get("name", active_id),
            "review_mode": mode if active_id == "multi-model-vision" else "single",
            "ready": ready,
            "state": state,
            "reasons": reasons,
            "files": info.get("files", {}),
            "model_folder": str(self.config_store.model_dir()),
            "component_models": info.get("component_models", []),
        }
