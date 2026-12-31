"""Local AI inference engine: CLIP ViT-B/32, Adult-content ViT, ResNet/MobileNet/SqueezeNet,
and Sequential Multi-Model Vision Review (Qwen2.5-VL 7B -> MiniCPM-V 4.5 -> Qwen3.5-9B).

Strict guarantees:
- Settings, Preview, and Execution share `ModelRegistry.check_active_readiness()`.
- NEVER silently substitutes another model if the active model is unavailable or incomplete.
- Multi-model loads ONE model + matching mmproj projector sequentially at a time.
- Supports Selective review (default on RTX 5090), Qwen-only, and Full review.
- Preserves manual tags (`source='manual'`) and explicit rejections (`status='rejected'`).
- Auto-applies detected keywords on first analysis; supports per-video Re-analyze tags and
  bulk application of eligible detected keywords (including older pending tags).
- Keeps age, ethnicity, orientation, and consent strictly outside visual inference.
"""

from __future__ import annotations

import base64
from collections import deque
import inspect
import io
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import httpx
import numpy as np
import onnxruntime as ort
from PIL import Image

from .config import ConfigStore
from .db import ProfileDatabase
from .models_registry import ModelRegistry, PACKS_BY_ID
from .thumbnails import create_ort_session, extract_frame_at
from .vocabulary import canonicalize_tag, extract_metadata_tags, is_allowed_visual_tag


def _parse_face_verdict(raw_dict: Any) -> tuple[str, float]:
    """Safely normalize a VLM face-review JSON response to (verdict, confidence in [0, 1])."""
    if not isinstance(raw_dict, dict):
        return ("uncertain", 0.5)
    raw_v = str(raw_dict.get("verdict", "uncertain") or "uncertain").strip().lower()
    raw_v = raw_v.replace("-", "_").replace(" ", "_")
    if raw_v in ("match", "same", "same_person", "yes", "true"):
        verdict = "match"
    elif raw_v in ("no_match", "nomatch", "mismatch", "not_match", "non_match", "different", "different_person", "no", "false"):
        verdict = "no_match"
    else:
        verdict = "uncertain"

    return (verdict, _parse_confidence(raw_dict.get("confidence", 0.5), 0.5))


def _parse_confidence(raw_c: Any, default: float) -> float:
    """Normalize a VLM confidence value (fraction, percentage, or word) into [0, 1]."""
    conf = default
    if isinstance(raw_c, bool):
        conf = default
    elif isinstance(raw_c, (int, float)):
        conf = float(raw_c)
    elif isinstance(raw_c, str):
        s = raw_c.strip().lower()
        if s.endswith("%"):
            try:
                conf = float(s[:-1].strip()) / 100.0
            except ValueError:
                conf = default
        elif s in ("high", "very_high", "very high"):
            conf = 0.85
        elif s in ("medium", "moderate"):
            conf = 0.65
        elif s in ("low", "very_low", "very low"):
            conf = 0.35
        else:
            try:
                conf = float(s)
            except ValueError:
                conf = default
    if not np.isfinite(conf):
        conf = default
    if 1.0 < conf <= 100.0:
        conf = conf / 100.0
    return float(max(0.0, min(1.0, conf)))


def _vlm_tag_items(out: dict[str, Any]) -> list[dict[str, Any]]:
    items = out.get("tags")
    if not isinstance(items, list):
        return []
    return [x for x in items if isinstance(x, dict) and x.get("tag")]


def _decide_face_verdict(verdicts: list[tuple[str, float]], *, has_stage3: bool = False) -> tuple[str, float]:
    """Combine sequential VLM stage verdicts into a final (verdict, confidence)."""
    if not verdicts:
        return ("uncertain", 0.5)
    # Stage-3 strong veto against weak earlier votes
    if has_stage3 and len(verdicts) >= 3:
        v3, c3 = verdicts[2]
        earlier_max = max(float(verdicts[0][1]), float(verdicts[1][1]))
        if v3 == "no_match" and c3 >= 0.85 and earlier_max < 0.80:
            return ("no_match", float(c3))
    match_votes = [c for v, c in verdicts if v == "match"]
    no_votes = [c for v, c in verdicts if v == "no_match"]
    if len(match_votes) > len(verdicts) / 2.0:
        return ("match", sum(match_votes) / len(match_votes))
    if len(no_votes) > len(verdicts) / 2.0:
        return ("no_match", sum(no_votes) / len(no_votes))
    return ("uncertain", sum(c for _, c in verdicts) / float(len(verdicts)))


def build_face_montage_bgr(
    crops: list[np.ndarray],
    *,
    tile_size: int = 144,
    label: str = "",
) -> np.ndarray:
    """Compose up to 4 distinct sharp face crops into a clean 2x2 multi-pose comparison montage.

    Uses crisp 2px borders between tiles and an optional header label bar.
    Avoids aggressively upscaling a single small (e.g. 112x112) crop to 384px.
    """
    gap = 2
    bar_h = 22 if label else 0
    valid = [c for c in crops if c is not None and getattr(c, "size", 0) > 0][:4]
    if not valid:
        h = tile_size * 2 + gap * 3 + bar_h
        w = tile_size * 2 + gap * 3
        canvas = np.full((h, w, 3), 24, dtype=np.uint8)
        if label:
            cv2.putText(canvas, label, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        return canvas

    if len(valid) == 1:
        c = valid[0]
        ch, cw = c.shape[:2]
        # Keep near-native scale for small crops rather than blurring up to 384px
        target = min(tile_size * 2, max(tile_size, max(ch, cw))) if max(ch, cw) > tile_size else max(ch, cw)
        if max(ch, cw) != target:
            interp = cv2.INTER_AREA if max(ch, cw) > target else cv2.INTER_CUBIC
            scale = target / float(max(ch, cw))
            c = cv2.resize(c, (max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))), interpolation=interp)
        rh, rw = c.shape[:2]
        out_w = max(rw + gap * 2, tile_size if label else 0)
        out_h = rh + gap * 2 + bar_h
        canvas = np.full((out_h, out_w, 3), 24, dtype=np.uint8)
        x_off = (out_w - rw) // 2
        canvas[bar_h + gap:bar_h + gap + rh, x_off:x_off + rw] = c
        if label:
            cv2.putText(canvas, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
        return canvas

    grid_w = tile_size * 2 + gap * 3
    grid_h = tile_size * 2 + gap * 3
    canvas = np.full((grid_h + bar_h, grid_w, 3), 24, dtype=np.uint8)
    if label:
        cv2.putText(canvas, label, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    positions = [
        (gap, bar_h + gap),
        (gap * 2 + tile_size, bar_h + gap),
        (gap, bar_h + gap * 2 + tile_size),
        (gap * 2 + tile_size, bar_h + gap * 2 + tile_size),
    ]
    for idx, c in enumerate(valid):
        x0, y0 = positions[idx]
        ch, cw = c.shape[:2]
        interp = cv2.INTER_AREA if max(ch, cw) > tile_size else cv2.INTER_CUBIC
        # Aspect-preserving letterbox fit so portrait/wide face crops are never squashed.
        scale = float(tile_size) / float(max(1, max(ch, cw)))
        nw = max(1, min(tile_size, int(round(cw * scale))))
        nh = max(1, min(tile_size, int(round(ch * scale))))
        resized = cv2.resize(c, (nw, nh), interpolation=interp)
        ox = x0 + (tile_size - nw) // 2
        oy = y0 + (tile_size - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def _encode_bgr_to_jpeg_b64(bgr: np.ndarray, max_side: int = 768) -> str:
    h, w = bgr.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        bgr = cv2.resize(bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode image for vision review")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _sample_video_frames(video_path: Path, duration: float, count: int = 5) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    if not video_path.is_file():
        return frames
    dur = max(10.0, float(duration or 120.0))
    fracs = np.linspace(0.12, 0.88, num=count)
    cap = cv2.VideoCapture(str(video_path))
    try:
        for frac in fracs:
            ts = float(dur * frac)
            frame = None
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
                ok, f = cap.read()
                if ok and f is not None and f.size > 0:
                    frame = f
            if frame is None:
                frame = extract_frame_at(video_path, ts)
            if frame is not None:
                frames.append(frame)
    finally:
        cap.release()
    return frames


# ---- ONNX Classifiers ----

class ClipViTB32Tagger:
    """Zero-shot controlled-vocabulary visual tagger using real CLIP ViT-B/32 ONNX."""

    MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    def __init__(self, visual_onnx: str, vocab_npz: str, *, prefer_gpu: bool = True):
        self.visual_onnx = visual_onnx
        self.vocab_npz = vocab_npz
        self.prefer_gpu = prefer_gpu
        self._sess: Optional[ort.InferenceSession] = None
        self._labels: list[str] = []
        self._text_embs: Optional[np.ndarray] = None
        self._baseline: Optional[np.ndarray] = None

    def _load(self) -> None:
        if self._sess is not None:
            return
        self._sess = create_ort_session(self.visual_onnx, prefer_gpu=self.prefer_gpu)
        data = np.load(self.vocab_npz, allow_pickle=True)
        self._labels = [str(x) for x in data["labels"].tolist()]
        self._text_embs = data["embeddings"].astype(np.float32)
        self._baseline = data["baseline"].astype(np.float32)

    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = 224.0 / float(min(h, w))
        nh, nw = max(224, int(round(h * scale))), max(224, int(round(w * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
        y0 = (nh - 224) // 2
        x0 = (nw - 224) // 2
        crop = resized[y0 : y0 + 224, x0 : x0 + 224].astype(np.float32) / 255.0
        norm = (crop - self.MEAN) / self.STD
        return np.transpose(norm, (2, 0, 1))[None, :, :, :].astype(np.float32)

    def tag_frames(self, frames: list[np.ndarray], top_k: int = 5) -> list[dict[str, Any]]:
        self._load()
        assert self._sess is not None and self._text_embs is not None
        if not frames:
            return []
        in_name = self._sess.get_inputs()[0].name
        out_names = [o.name for o in self._sess.get_outputs()]

        best_by_tag: dict[str, float] = {}
        for frame in frames:
            inp = self._preprocess(frame)
            outputs = self._sess.run(None, {in_name: inp})
            emb = None
            for name, arr in zip(out_names, outputs):
                if "embed" in name.lower() or (arr.ndim == 2 and arr.shape[1] == 512):
                    emb = arr[0]
                    break
            if emb is None:
                emb = outputs[0][0]
            emb = emb.astype(np.float32)
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            sims = (self._text_embs @ emb).astype(np.float32)
            base_sim = float(np.max(self._baseline @ emb)) if self._baseline is not None else 0.18
            for idx, score in enumerate(sims):
                label = canonicalize_tag(self._labels[int(idx)])
                if not label or not is_allowed_visual_tag(label):
                    continue
                # Require reasonable visual cosine alignment above neutral baseline
                if float(score) >= max(0.205, base_sim + 0.015):
                    prev = best_by_tag.get(label)
                    if prev is None or float(score) > prev:
                        best_by_tag[label] = float(score)

        ranked = sorted(best_by_tag.items(), key=lambda kv: kv[1], reverse=True)[:max(0, top_k)]
        results: list[dict[str, Any]] = []
        for label, score in ranked:
            conf = round(min(0.99, max(0.50, (score - 0.16) * 4.2)), 3)
            results.append({"tag": label, "confidence": conf, "source": "visual", "model_used": "clip-vit-b32"})
        return results


def _extract_vision_message_text(payload: dict[str, Any]) -> str:
    """Prefer assistant content, then reasoning text when thinking models exhaust max_tokens."""
    try:
        message = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("llama-server response missing vision content") from exc
    if not isinstance(message, dict):
        raise RuntimeError("llama-server response missing vision content")
    for key in ("content", "reasoning_content", "reasoning"):
        text = str(message.get(key) or "").strip()
        if text:
            return text
    return ""


def _evenly_spaced_frames(frames: list[np.ndarray], count: int) -> list[np.ndarray]:
    if count <= 0 or not frames:
        return []
    if len(frames) <= count:
        return list(frames)
    if count == 1:
        return [frames[len(frames) // 2]]
    last = len(frames) - 1
    idxs = [int(round(i * last / float(count - 1))) for i in range(count)]
    seen: set[int] = set()
    picked: list[np.ndarray] = []
    for idx in idxs:
        if idx not in seen:
            seen.add(idx)
            picked.append(frames[idx])
    return picked


def _parse_vlm_json(text: str) -> dict[str, Any]:
    """Parse JSON returned by local VLMs using balanced raw_decode, tolerating fences and trailing braces."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    pos = 0
    while True:
        start = cleaned.find("{", pos)
        if start == -1:
            break
        try:
            obj, _end = dec.raw_decode(cleaned, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        pos = start + 1
    raise ValueError(f"Vision model did not return valid JSON object: {cleaned[:200]}")


class StashTagOnnxTagger:
    """Multi-label live-action adult video act/position ONNX tagger (28 classes, batch=1 DirectML-safe)."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, onnx_path: str, vocab_json_path: str, *, prefer_gpu: bool = True, threshold: float = 0.42):
        self.onnx_path = onnx_path
        self.vocab_json_path = vocab_json_path
        self.prefer_gpu = prefer_gpu
        self.threshold = float(threshold)
        self._sess: Optional[ort.InferenceSession] = None
        self._classes: list[str] = []

    def _load(self) -> None:
        if self._sess is not None:
            return
        self._sess = create_ort_session(self.onnx_path, prefer_gpu=self.prefer_gpu)
        vocab = json.loads(Path(self.vocab_json_path).read_text(encoding="utf-8"))
        self._classes = [str(c) for c in (vocab.get("classes") or [])]

    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        norm = (arr - self.MEAN) / self.STD
        return np.transpose(norm, (2, 0, 1))[None, :, :, :].astype(np.float32)

    def tag_frames(self, frames: list[np.ndarray], max_tags: int = 10) -> list[dict[str, Any]]:
        self._load()
        assert self._sess is not None
        if not frames or not self._classes:
            return []
        in_name = self._sess.get_inputs()[0].name
        max_probs: Optional[np.ndarray] = None
        for frame in frames:
            inp = self._preprocess(frame)
            logits = np.asarray(self._sess.run(None, {in_name: inp})[0][0], dtype=np.float32)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
            max_probs = probs if max_probs is None else np.maximum(max_probs, probs)
        if max_probs is None:
            return []

        best_by_tag: dict[str, float] = {}
        n_cls = min(len(self._classes), int(max_probs.shape[0]))
        for idx in range(n_cls):
            prob = float(max_probs[idx])
            if prob < self.threshold:
                continue
            raw_label = self._classes[idx].replace("_", " ").strip()
            label = canonicalize_tag(raw_label)
            if not label or not is_allowed_visual_tag(label):
                continue
            prev = best_by_tag.get(label)
            if prev is None or prob > prev:
                best_by_tag[label] = prob

        ranked = sorted(best_by_tag.items(), key=lambda kv: kv[1], reverse=True)[:max_tags]
        return [
            {"tag": tag, "confidence": round(min(0.99, prob), 3), "source": "visual", "model_used": "stashtag-adult-onnx"}
            for tag, prob in ranked
        ]


class StandardOnnxClassifier:
    """Generic ImageNet / Adult-ViT ONNX visual classifier."""

    IMAGENET_COARSE_MAP = {
        "outdoor": ("Outdoor",),
        "indoor": ("Indoor",),
        "swimwear": ("Swimwear",),
        "lingerie": ("Lingerie",),
        "dance": ("Dance",),
        "fitness": ("Fitness",),
        "music": ("Music",),
        "bath": ("Shower / Bath",),
    }

    def __init__(self, pack_id: str, onnx_path: str, *, prefer_gpu: bool = True):
        self.pack_id = pack_id
        self.onnx_path = onnx_path
        self.prefer_gpu = prefer_gpu
        self._sess: Optional[ort.InferenceSession] = None

    def _load(self) -> None:
        if self._sess is None:
            self._sess = create_ort_session(self.onnx_path, prefer_gpu=self.prefer_gpu)

    def tag_frames(self, frames: list[np.ndarray]) -> list[dict[str, Any]]:
        self._load()
        assert self._sess is not None
        if not frames:
            return []
        inp_meta = self._sess.get_inputs()[0]
        in_name = inp_meta.name
        if self.pack_id == "adult-content-vit":
            # Falconsai/onnx-community nsfw_image_detection ViT expects mean=0.5, std=0.5
            mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        else:
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        logits_list = []
        for frame in frames:
            rgb = cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            arr = np.transpose((rgb - mean) / std, (2, 0, 1))[None, :, :, :].astype(np.float32)
            out = self._sess.run(None, {in_name: arr})[0][0]
            logits_list.append(out.astype(np.float32))

        mean_logits = np.mean(np.stack(logits_list, axis=0), axis=0)
        exps = np.exp(mean_logits - np.max(mean_logits))
        probs = exps / (np.sum(exps) + 1e-8)

        results: list[dict[str, Any]] = []
        if self.pack_id == "adult-content-vit":
            # Evaluate per-frame softmax so an explicit scene mid-video is not washed out by intro/outro frames.
            adult_probs = []
            for logits in logits_list:
                if len(logits) < 2:
                    continue
                ex = np.exp(logits - np.max(logits))
                p = ex / (np.sum(ex) + 1e-8)
                adult_probs.append(float(p[1]))
            if adult_probs:
                mean_adult = float(np.mean(adult_probs))
                max_adult = float(np.max(adult_probs))
                score = max(mean_adult, 0.75 * max_adult)
                if score >= 0.65:
                    results.append({"tag": "Explicit", "confidence": round(min(0.99, score), 3), "source": "visual", "model_used": self.pack_id})
                elif score >= 0.35:
                    results.append({"tag": "Suggestive", "confidence": round(min(0.99, score), 3), "source": "visual", "model_used": self.pack_id})
                else:
                    results.append({"tag": "General", "confidence": round(min(0.99, max(0.50, 1.0 - score)), 3), "source": "visual", "model_used": self.pack_id})
        else:
            # Coarse ImageNet bucket mapping for ResNet-18 / MobileNet V2 / SqueezeNet.
            # Unmapped classes emit no tag; defaulting everything to Indoor is not reliable.
            top_idx = int(np.argmax(probs))
            top_prob = float(probs[top_idx])
            if top_prob >= 0.15:
                tag = ""
                if 430 <= top_idx <= 460:
                    tag = "Swimwear"
                elif 700 <= top_idx <= 799:
                    tag = "Indoor"
                elif 970 <= top_idx <= 999:
                    tag = "Outdoor"
                elif 400 <= top_idx <= 429:
                    tag = "Music"
                if tag and is_allowed_visual_tag(tag):
                    results.append({"tag": tag, "confidence": round(min(0.95, max(0.55, top_prob)), 3), "source": "visual", "model_used": self.pack_id})
        return results


# ---- Sequential Multi-Model Vision Review (Qwen2.5-VL 7B -> MiniCPM-V 4.5 -> Qwen3.5-9B) ----

@dataclass
class VLMStageResult:
    model_name: str
    tags: list[dict[str, Any]]
    verdict: str         # "confident" | "uncertain" | "match" | "no_match"
    confidence: float
    rationale: str = ""


class LlamaServerBackend:
    """Sequential llama.cpp (`llama-server`) multimodal GGUF + mmproj runner.

    Loads ONE quantized model and its matching vision projector (`--mmproj`) at a time,
    queries its local OpenAI-compatible `/v1/chat/completions` endpoint, and shuts it
    down cleanly before loading the next stage model so peak VRAM stays bounded.
    """

    def __init__(self, *, gpu_layers: int = 99):
        self.gpu_layers = gpu_layers
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._loaded_key: Optional[tuple[str, str, int]] = None
        self._port: int = 0
        self._http_client: Optional[httpx.Client] = None

    def _get_http_client(self) -> httpx.Client:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.Client(
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
            )
        return self._http_client

    def find_llama_server(self, model_dir: Optional[Path] = None) -> Optional[str]:
        env_bin = os.environ.get("VHOTPOT_LLAMA_SERVER_PATH") or os.environ.get("FRAMEKEEP_LLAMA_SERVER_PATH")
        if env_bin and Path(env_bin).is_file():
            return env_bin
        here = Path(__file__).resolve().parent
        app_dir = Path(os.environ.get("VHOTPOT_APP_DIR") or os.environ.get("FRAMEKEEP_APP_DIR") or str(here.parent.parent))
        exe = "llama-server.exe" if os.name == "nt" else "llama-server"
        candidates: list[Path] = [
            app_dir / "runtime" / "llama" / exe,
            app_dir / "llama" / exe,
            here.parent.parent / "packaging" / "runtime" / "llama" / exe,
        ]
        if model_dir is not None:
            candidates.extend([model_dir / "llama" / exe, model_dir / exe])
        which_hit = shutil.which(exe)
        if which_hit:
            candidates.append(Path(which_hit))
        for cand in candidates:
            if cand.is_file():
                return str(cand.resolve())
        return None

    def is_runtime_available(self, model_dir: Optional[Path] = None) -> bool:
        return self.find_llama_server(model_dir=model_dir) is not None

    def _free_port(self) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _unload_unlocked(self, timeout: float = 2.5) -> None:
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:
                pass
            self._http_client = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=timeout)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
                try:
                    self._proc.wait(timeout=3.0)
                except Exception:
                    pass
            try:
                stderr_pipe = getattr(self._proc, "stderr", None)
                if stderr_pipe is not None:
                    stderr_pipe.close()
            except Exception:
                pass
            self._proc = None
            self._loaded_key = None

    def unload(self, timeout: float = 2.5) -> None:
        with self._lock:
            self._unload_unlocked(timeout=timeout)

    def unload_if_idle(self, idle_seconds: float = 180.0) -> bool:
        with self._lock:
            last_used = getattr(self, "_last_used_at", 0.0)
            if self._proc is not None and last_used > 0.0 and (time.monotonic() - last_used) >= idle_seconds:
                self._unload_unlocked(timeout=2.5)
                return True
            return False

    def _start_stderr_drain(self, pipe: Any) -> deque[str]:
        ring: deque[str] = deque(maxlen=64)

        def _drain() -> None:
            try:
                for line in iter(pipe.readline, b""):
                    text = line.decode("utf-8", errors="replace").rstrip()
                    if text:
                        ring.append(text)
            except Exception:
                pass

        threading.Thread(target=_drain, name="llama-stderr-drain", daemon=True).start()
        return ring

    def _ensure_loaded(
        self,
        model_path: str,
        mmproj_path: str,
        *,
        model_dir: Optional[Path] = None,
        prefer_gpu: bool = True,
    ) -> str:
        ngl = self.gpu_layers if prefer_gpu else 0
        key = (model_path, mmproj_path, ngl)
        if self._proc is not None and self._proc.poll() is None and self._loaded_key == key:
            self._last_used_at = time.monotonic()
            return f"http://127.0.0.1:{self._port}"

        self._unload_unlocked(timeout=2.5)
        binary = self.find_llama_server(model_dir=model_dir)
        if not binary:
            raise RuntimeError(
                "Multi-model GGUF runtime (llama-server) is not installed on this PC. "
                "Install llama.cpp CUDA runtime into runtime/llama/ or configure VHOTPOT_LLAMA_SERVER_PATH."
            )

        self._port = self._free_port()
        cmd = [
            binary,
            "-m", model_path,
            "--mmproj", mmproj_path,
            "--host", "127.0.0.1",
            "--port", str(self._port),
            "-ngl", str(ngl),
            "-c", "4096",
        ]
        kw: dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "cwd": str(Path(binary).parent),
        }
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        self._proc = subprocess.Popen(cmd, **kw)
        self._loaded_key = key
        self._last_used_at = time.monotonic()
        stderr_pipe = getattr(self._proc, "stderr", None)
        stderr_ring = self._start_stderr_drain(stderr_pipe) if stderr_pipe is not None else deque()

        base_url = f"http://127.0.0.1:{self._port}"
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                time.sleep(0.05)
                stderr_text = "\n".join(stderr_ring)
                try:
                    if stderr_pipe is not None:
                        stderr_pipe.close()
                except Exception:
                    pass
                raise RuntimeError(f"llama-server failed to start for {Path(model_path).name}: {stderr_text[:400]}")
            try:
                r = self._get_http_client().get(f"{base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    self._last_used_at = time.monotonic()
                    return base_url
            except Exception:
                pass
            time.sleep(0.1)
        self._unload_unlocked(timeout=2.5)
        raise TimeoutError(f"Timed out waiting for llama-server ({Path(model_path).name})")

    def query_vision(
        self,
        *,
        model_name: str,
        model_path: str,
        mmproj_path: str,
        prompt: str,
        images_b64: list[str],
        model_dir: Optional[Path] = None,
        prefer_gpu: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            base_url = self._ensure_loaded(model_path, mmproj_path, model_dir=model_dir, prefer_gpu=prefer_gpu)
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for b64 in images_b64:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            body: dict[str, Any] = {
                "model": model_name,
                "temperature": 0.1,
                "max_tokens": 1024,
                "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": content}],
            }
            resp = self._get_http_client().post(
                f"{base_url}/v1/chat/completions",
                json=body,
                timeout=120.0,
            )
            if resp.status_code >= 400:
                body.pop("chat_template_kwargs", None)
                resp = self._get_http_client().post(
                    f"{base_url}/v1/chat/completions",
                    json=body,
                    timeout=120.0,
                )
            self._last_used_at = time.monotonic()
            resp.raise_for_status()
            raw_body = resp.content or b""
            if not raw_body.strip():
                raise RuntimeError("llama-server returned an empty response")
            try:
                payload = resp.json()
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"llama-server returned non-JSON: {raw_body[:160]!r}") from exc
            text = _extract_vision_message_text(payload)
            if not text:
                raise RuntimeError("Vision model returned empty content")
            return _parse_vlm_json(text)


class MultiModelVisionReviewer:
    """Sequential Qwen2.5-VL 7B -> MiniCPM-V 4.5 -> Qwen3.5-9B review orchestrator.

    Modes:
    - `selective` (default on RTX 5090): Qwen2.5-VL goes first; MiniCPM-V reviews uncertainty
      or borderline matches; Qwen3.5-9B resolves disagreements or remaining uncertainty.
    - `qwen_only`: Runs Qwen2.5-VL 7B only.
    - `full_review`: Runs all three models sequentially and synthesizes majority consensus.
    """

    STAGE_SPECS = (
        ("Qwen2.5-VL 7B", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", "mmproj-Qwen2.5-VL-7B-Instruct-F16.gguf"),
        ("MiniCPM-V 4.5", "MiniCPM-V-4_5-Q4_K_M.gguf", "mmproj-MiniCPM-V-4_5-F16.gguf"),
        ("Qwen3.5-9B", "Qwen3.5-9B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3.5-9B-F16.gguf"),
    )

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        backend: Optional[Any] = None,
    ):
        self.registry = registry
        self.backend = backend or LlamaServerBackend()
        self.invocation_log: deque[dict[str, Any]] = deque(maxlen=500)
        self.last_batch_warning: Optional[str] = None
        self.last_batch_all_failed = False

    def is_runtime_available(self) -> bool:
        fn = getattr(self.backend, "is_runtime_available", None)
        if callable(fn):
            return bool(fn(self.registry.config_store.model_dir()))
        return True

    def _require_ready_files(self, review_mode: str) -> dict[str, str]:
        readiness = self.registry.check_active_readiness(model_id="multi-model-vision", review_mode=review_mode)
        if not readiness["ready"]:
            raise RuntimeError(
                f"Multi-model Vision Review ({review_mode}) is not ready: {'; '.join(readiness['reasons'])}"
            )
        if not self.is_runtime_available():
            raise RuntimeError(
                "Multi-model GGUF runtime (llama-server) is not installed on this PC. "
                "Reinstall vHotpot or configure VHOTPOT_LLAMA_SERVER_PATH."
            )
        return {fn: info["path"] for fn, info in readiness["files"].items()}

    def _call_stage(
        self,
        stage_idx: int,
        files_map: dict[str, str],
        prompt: str,
        images_b64: list[str],
        task_kind: str,
    ) -> dict[str, Any]:
        model_name, w_fn, p_fn = self.STAGE_SPECS[stage_idx]
        model_path = files_map[w_fn]
        mmproj_path = files_map[p_fn]
        self.invocation_log.append({
            "timestamp": time.time(),
            "model_name": model_name,
            "weights": Path(model_path).name,
            "projector": Path(mmproj_path).name,
            "task": task_kind,
        })
        call_kwargs: dict[str, Any] = {
            "model_name": model_name,
            "model_path": model_path,
            "mmproj_path": mmproj_path,
            "prompt": prompt,
            "images_b64": images_b64,
        }
        try:
            sig = inspect.signature(self.backend.query_vision)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if "model_dir" in sig.parameters or has_var_kw:
                call_kwargs["model_dir"] = self.registry.config_store.model_dir()
            if "prefer_gpu" in sig.parameters or has_var_kw:
                call_kwargs["prefer_gpu"] = bool(getattr(self.registry.config_store.config.ai, "prefer_gpu", True))
        except (TypeError, ValueError):
            pass
        return self.backend.query_vision(**call_kwargs)

    def review_video_tags(
        self,
        frames: list[np.ndarray],
        *,
        review_mode: str = "selective",
        allowed_vocab: list[str],
    ) -> dict[str, Any]:
        files_map = self._require_ready_files(review_mode)
        images_b64 = [_encode_bgr_to_jpeg_b64(f) for f in _evenly_spaced_frames(frames, 4)]
        prompt = (
            "Return strict JSON: {\"tags\": [{\"tag\": str, \"confidence\": float}], "
            "\"uncertain\": bool, \"confidence\": float}. "
            f"Choose only applicable visual tags from: {', '.join(allowed_vocab)}. "
            "Do NOT infer age, ethnicity, sexual orientation, or consent."
        )

        models_used: list[str] = []
        stage_outputs: list[dict[str, Any]] = []

        # Stage 1: Qwen2.5-VL 7B always goes first
        r1 = self._call_stage(0, files_map, prompt, images_b64, "video_tags")
        models_used.append(self.STAGE_SPECS[0][0])
        stage_outputs.append(r1)

        need_stage2 = False
        if review_mode == "full_review":
            need_stage2 = True
        elif review_mode == "selective":
            if bool(r1.get("uncertain")) or _parse_confidence(r1.get("confidence", 0.0), 0.0) < 0.78:
                need_stage2 = True

        r2: Optional[dict[str, Any]] = None
        if need_stage2 and review_mode != "qwen_only":
            r2 = self._call_stage(1, files_map, prompt, images_b64, "video_tags")
            models_used.append(self.STAGE_SPECS[1][0])
            stage_outputs.append(r2)

        need_stage3 = False
        if review_mode == "full_review":
            need_stage3 = True
        elif review_mode == "selective" and r2 is not None:
            t1 = {canonicalize_tag(str(x["tag"])) for x in _vlm_tag_items(r1)}
            t2 = {canonicalize_tag(str(x["tag"])) for x in _vlm_tag_items(r2)}
            disagree = t1 != t2
            if disagree or bool(r2.get("uncertain")) or _parse_confidence(r2.get("confidence", 0.0), 0.0) < 0.78:
                need_stage3 = True

        if need_stage3 and review_mode != "qwen_only":
            r3 = self._call_stage(2, files_map, prompt, images_b64, "video_tags")
            models_used.append(self.STAGE_SPECS[2][0])
            stage_outputs.append(r3)

        # Merge tags across invoked stages (majority vote when 3 stages ran, weighted average otherwise)
        tag_votes: dict[str, list[float]] = {}
        for out in stage_outputs:
            stage_seen: set[str] = set()
            for item in _vlm_tag_items(out):
                t = canonicalize_tag(str(item.get("tag", "")))
                if not t or t in stage_seen or not is_allowed_visual_tag(t):
                    continue
                stage_seen.add(t)
                conf = _parse_confidence(item.get("confidence", 0.75), 0.75)
                tag_votes.setdefault(t, []).append(conf)

        final_tags: list[dict[str, Any]] = []
        min_votes = 2 if len(stage_outputs) == 3 else 1
        for tag, confs in tag_votes.items():
            if len(confs) >= min_votes or (len(stage_outputs) == 2 and max(confs) >= 0.80):
                final_tags.append({
                    "tag": tag,
                    "confidence": round(float(sum(confs) / len(confs)), 3),
                    "source": "visual",
                    "model_used": " -> ".join(models_used),
                })

        final_tags.sort(key=lambda x: x["confidence"], reverse=True)
        return {
            "tags": final_tags,
            "models_used": models_used,
            "review_mode": review_mode,
            "vision_calls": len(models_used),
        }

    @staticmethod
    def _build_face_review_inputs(
        crop_a_bgr: np.ndarray,
        crop_b_bgr: np.ndarray,
        *,
        crops_a: Optional[list[np.ndarray]] = None,
        crops_b: Optional[list[np.ndarray]] = None,
    ) -> tuple[str, list[str]]:
        list_a = crops_a if (crops_a and len(crops_a) >= 2) else [crop_a_bgr]
        list_b = crops_b if (crops_b and len(crops_b) >= 2) else [crop_b_bgr]
        panel_a = build_face_montage_bgr(list_a, tile_size=144, label="Person A")
        panel_b = build_face_montage_bgr(list_b, tile_size=144, label="Person B")
        is_montage = bool((crops_a and len(crops_a) >= 2) or (crops_b and len(crops_b) >= 2))
        images_b64 = [
            _encode_bgr_to_jpeg_b64(panel_a, max_side=384),
            _encode_bgr_to_jpeg_b64(panel_b, max_side=384),
        ]
        lead_desc = (
            "Each image shows up to 4 views (2x2 montage) of one performer (Person A vs Person B)."
            if is_montage
            else "Compare these two aligned face portraits (Person A vs Person B)."
        )
        prompt = (
            f"{lead_desc} Focus on permanent craniofacial structure: eye spacing and shape, "
            "nose bridge/tip, philtrum length, cheekbones, and any persistent moles/beauty marks. "
            "Ignore hair color/style, makeup, lighting, expression, and camera angle. "
            "Return strict JSON: "
            "{\"verdict\": \"match\"|\"no_match\"|\"uncertain\", \"confidence\": float, \"reason\": str}. "
            "If angle, lighting, or occlusion makes identity unclear, return \"uncertain\"."
        )
        return prompt, images_b64

    def review_face_pair(
        self,
        crop_a_bgr: np.ndarray,
        crop_b_bgr: np.ndarray,
        *,
        sface_cosine: float,
        review_mode: str = "selective",
        crops_a: Optional[list[np.ndarray]] = None,
        crops_b: Optional[list[np.ndarray]] = None,
    ) -> dict[str, Any]:
        """Review a borderline identity candidate pair using sequential vision models.

        Accepts optional `crops_a` / `crops_b` (up to 4 distinct views each) to build
        2x2 multi-pose comparison montages focusing on permanent craniofacial geometry.
        Models may return `match`, `no_match`, or `uncertain`.
        """
        files_map = self._require_ready_files(review_mode)
        prompt, images_b64 = self._build_face_review_inputs(
            crop_a_bgr,
            crop_b_bgr,
            crops_a=crops_a,
            crops_b=crops_b,
        )

        models_used: list[str] = []
        verdicts: list[tuple[str, float]] = []

        r1 = self._call_stage(0, files_map, prompt, images_b64, "face_review")
        v1, c1 = _parse_face_verdict(r1)
        models_used.append(self.STAGE_SPECS[0][0])
        verdicts.append((v1, c1))

        # Escalate to MiniCPM-V on uncertainty, low Stage-1 confidence, or borderline SFace cosine with moderate confidence
        borderline = (sface_cosine <= 0.56)
        need_s2 = (
            review_mode == "full_review"
            or (review_mode == "selective" and (v1 == "uncertain" or c1 < 0.80 or (borderline and c1 < 0.88)))
        )
        v2 = ""
        c2 = 0.0
        if need_s2 and review_mode != "qwen_only":
            r2 = self._call_stage(1, files_map, prompt, images_b64, "face_review")
            v2, c2 = _parse_face_verdict(r2)
            models_used.append(self.STAGE_SPECS[1][0])
            verdicts.append((v2, c2))

        need_s3 = (
            review_mode == "full_review"
            or (review_mode == "selective" and bool(v2) and (v2 != v1 or v2 == "uncertain" or c2 < 0.80))
        )
        ran_s3 = False
        if need_s3 and review_mode != "qwen_only":
            r3 = self._call_stage(2, files_map, prompt, images_b64, "face_review")
            v3, c3 = _parse_face_verdict(r3)
            models_used.append(self.STAGE_SPECS[2][0])
            verdicts.append((v3, c3))
            ran_s3 = True

        final_verdict, final_conf = _decide_face_verdict(verdicts, has_stage3=ran_s3)
        return {
            "verdict": final_verdict,
            "confidence": round(float(final_conf), 3),
            "models_used": models_used,
            "vision_calls": len(models_used),
        }

    def review_face_pairs_batch(
        self,
        pairs: list[dict[str, Any]],
        *,
        review_mode: str = "selective",
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> list[dict[str, Any]]:
        """Breadth-first multi-model face review so each GGUF model loads at most once per batch.

        Runs Stage 1 on all pairs, then Stage 2 on escalated pairs, then Stage 3 on remaining
        disagreements/uncertainties, and unloads the backend when finished.
        """
        if not pairs:
            return []
        files_map = self._require_ready_files(review_mode)
        n = len(pairs)
        prepared: list[tuple[str, list[str], float]] = []
        for item in pairs:
            prompt, images_b64 = self._build_face_review_inputs(
                item["crop_a_bgr"],
                item["crop_b_bgr"],
                crops_a=item.get("crops_a"),
                crops_b=item.get("crops_b"),
            )
            prepared.append((prompt, images_b64, float(item.get("sface_cosine", 0.0))))

        models_used_list: list[list[str]] = [[] for _ in range(n)]
        verdicts_list: list[list[tuple[str, float]]] = [[] for _ in range(n)]
        ran_s3 = [False] * n
        self.last_batch_warning = None
        self.last_batch_all_failed = False
        consecutive_failures = 0
        successful_calls = 0
        attempted_calls = 0
        last_error = ""
        aborted = False

        def _cancelled() -> bool:
            return bool(cancel_check and cancel_check())

        def _run_stage(stage_idx: int, idx: int) -> tuple[str, float, bool]:
            nonlocal consecutive_failures, successful_calls, attempted_calls, last_error, aborted
            if aborted or _cancelled():
                aborted = True
                return ("uncertain", 0.0, False)
            prompt, images_b64, _ = prepared[idx]
            attempted_calls += 1
            try:
                raw = self._call_stage(stage_idx, files_map, prompt, images_b64, "face_review")
                verdict, conf = _parse_face_verdict(raw)
                consecutive_failures = 0
                successful_calls += 1
                models_used_list[idx].append(self.STAGE_SPECS[stage_idx][0])
                return (verdict, conf, True)
            except Exception as exc:
                consecutive_failures += 1
                last_error = str(exc)[:240]
                if consecutive_failures >= 3:
                    aborted = True
                return ("uncertain", 0.0, False)

        try:
            # Stage 1 across all pairs
            s2_indices: list[int] = []
            for idx in range(n):
                _prompt, _images_b64, sf_cos = prepared[idx]
                v1, c1, ok1 = _run_stage(0, idx)
                if ok1:
                    verdicts_list[idx].append((v1, c1))
                else:
                    verdicts_list[idx].append(("uncertain", 0.0))
                if aborted:
                    continue
                borderline = (sf_cos <= 0.56)
                if ok1 and review_mode != "qwen_only" and (
                    review_mode == "full_review"
                    or (review_mode == "selective" and (v1 == "uncertain" or c1 < 0.80 or (borderline and c1 < 0.88)))
                ):
                    s2_indices.append(idx)

            # Stage 2 across escalated pairs
            s3_indices: list[int] = []
            for idx in s2_indices:
                if aborted:
                    # Escalated pair could not be verified by Stage 2 -> record uncertainty so low-confidence
                    # Stage-1 "match" (0.75) is never promoted as a verified match!
                    verdicts_list[idx].append(("uncertain", 0.0))
                    continue
                v1, _ = verdicts_list[idx][0]
                v2, c2, ok2 = _run_stage(1, idx)
                if ok2:
                    verdicts_list[idx].append((v2, c2))
                else:
                    verdicts_list[idx].append(("uncertain", 0.0))
                if (
                    ok2
                    and (
                        review_mode == "full_review"
                        or (review_mode == "selective" and (v2 != v1 or v2 == "uncertain" or c2 < 0.80))
                    )
                ):
                    s3_indices.append(idx)

            # Stage 3 across disagreements / remaining uncertainty
            for idx in s3_indices:
                if aborted:
                    verdicts_list[idx].append(("uncertain", 0.0))
                    continue
                v3, c3, ok3 = _run_stage(2, idx)
                if ok3:
                    verdicts_list[idx].append((v3, c3))
                    ran_s3[idx] = True
                else:
                    verdicts_list[idx].append(("uncertain", 0.0))
        finally:
            unload_fn = getattr(self.backend, "unload", None)
            if callable(unload_fn):
                try:
                    unload_fn()
                except Exception:
                    pass

        if attempted_calls and successful_calls == 0:
            self.last_batch_all_failed = True
            self.last_batch_warning = last_error or "Vision Review returned no usable results."
        elif last_error:
            self.last_batch_warning = last_error
        elif aborted and _cancelled():
            self.last_batch_warning = "Vision Review cancelled before every pair was checked."

        results: list[dict[str, Any]] = []
        for idx in range(n):
            final_verdict, final_conf = _decide_face_verdict(verdicts_list[idx], has_stage3=ran_s3[idx])
            results.append({
                "verdict": final_verdict,
                "confidence": round(float(final_conf), 3),
                "models_used": models_used_list[idx],
                "vision_calls": len(models_used_list[idx]),
            })
        return results


class LocalAIAnalyzer:
    """Unified coordinator for catalogue analysis preview, execution, and per-video re-tagging."""

    def __init__(
        self,
        config_store: ConfigStore,
        registry: ModelRegistry,
        *,
        vision_reviewer: Optional[MultiModelVisionReviewer] = None,
    ):
        self.config_store = config_store
        self.registry = registry
        self.vision_reviewer = vision_reviewer or MultiModelVisionReviewer(registry)
        self._infer_lock = threading.RLock()
        self._clip_cache: dict[str, ClipViTB32Tagger] = {}
        self._stashtag_cache: dict[str, StashTagOnnxTagger] = {}
        self._onnx_cache: dict[str, StandardOnnxClassifier] = {}

    def invalidate_cache(self) -> None:
        """Clear cached ONNX tagger sessions so GPU preference or updated model files take effect immediately."""
        with self._infer_lock:
            self._clip_cache.clear()
            self._stashtag_cache.clear()
            self._onnx_cache.clear()

    def preview_analysis(
        self,
        db: ProfileDatabase,
        *,
        scope: str = "all",         # "all" | "source" | "selection"
        source_id: Optional[int] = None,
        video_ids: Optional[list[int]] = None,
        include_previously_analyzed: bool = False,
    ) -> dict[str, Any]:
        ai = self.config_store.config.ai
        readiness = self.registry.check_active_readiness(
            model_id=ai.selected_tagger,
            review_mode=ai.review_mode,
            vision_runtime_available=self.vision_reviewer.is_runtime_available(),
        )
        if scope not in ("all", "source", "selection"):
            raise ValueError("Choose all videos, a source folder, or a video selection.")
        if scope == "source" and source_id is None:
            raise ValueError("Select a source folder when scope is 'source'.")
        where = ["probe_status = 'ok'", "is_missing = 0"]
        scope_where = ["probe_status = 'ok'", "is_missing = 0"]
        params: list[Any] = []
        scope_params: list[Any] = []
        if scope == "source" and source_id is not None:
            where.append("source_id = ?")
            params.append(source_id)
            scope_where.append("source_id = ?")
            scope_params.append(source_id)
        elif scope == "selection":
            if not video_ids:
                return {
                    "scope": scope,
                    "source_id": source_id,
                    "include_previously_analyzed": include_previously_analyzed,
                    "model_id": ai.selected_tagger,
                    "model_name": readiness["model_name"],
                    "review_mode": readiness["review_mode"],
                    "video_count": 0,
                    "previously_analyzed_count": 0,
                    "ready": False,
                    "reasons": ["No videos selected for analysis."],
                    "status": "blocked",
                    "missing_files": readiness.get("missing_files", []),
                }
            placeholders = ",".join("?" for _ in video_ids)
            where.append(f"id IN ({placeholders})")
            params.extend(video_ids)
            scope_where.append(f"id IN ({placeholders})")
            scope_params.extend(video_ids)

        if not include_previously_analyzed:
            where.append("(analyzed_model_id IS NULL OR analyzed_model_id != ?)")
            params.append(ai.selected_tagger)

        with db.read() as conn:
            total_eligible = int(
                conn.execute(f"SELECT COUNT(*) FROM videos WHERE {' AND '.join(where)}", params).fetchone()[0]
            )
            previously_analyzed_count = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM videos WHERE {' AND '.join(scope_where)} AND analyzed_model_id = ?",
                    [*scope_params, ai.selected_tagger],
                ).fetchone()[0]
            )

        return {
            "scope": scope,
            "source_id": source_id,
            "video_count": total_eligible,
            "previously_analyzed_count": previously_analyzed_count,
            "include_previously_analyzed": include_previously_analyzed,
            "model_id": readiness["model_id"],
            "model_name": readiness["model_name"],
            "review_mode": readiness["review_mode"],
            "ready": readiness["ready"],
            "state": readiness["state"],
            "reasons": readiness["reasons"],
            "model_folder": readiness["model_folder"],
            "component_models": readiness["component_models"],
        }

    def _run_active_model_on_frames(
        self,
        frames: list[np.ndarray],
        *,
        readiness: Optional[dict[str, Any]] = None,
        clip_readiness: Optional[dict[str, Any]] = None,
    ) -> tuple[list[dict[str, Any]], list[str], int]:
        """Run the exact active local model. NEVER silently substitutes another model!"""
        ai = self.config_store.config.ai
        model_id = ai.selected_tagger
        review_mode = ai.review_mode
        if readiness is None:
            readiness = self.registry.check_active_readiness(
                model_id=model_id,
                review_mode=review_mode,
                vision_runtime_available=self.vision_reviewer.is_runtime_available(),
            )
        if not readiness["ready"]:
            raise RuntimeError(
                f"Active model '{readiness['model_name']}' is not ready ({'; '.join(readiness['reasons'])}). "
                "No fallback model was substituted."
            )

        files = readiness["files"]
        if model_id == "multi-model-vision":
            from .vocabulary import visual_vocabulary_entries
            allowed = [e.canonical for e in visual_vocabulary_entries(include_adult_acts=True)]
            res = self.vision_reviewer.review_video_tags(frames, review_mode=review_mode, allowed_vocab=allowed)
            return res["tags"], res["models_used"], int(res["vision_calls"])

        prefer_gpu = bool(getattr(ai, "prefer_gpu", True))
        with self._infer_lock:
            if model_id == "clip-vit-b32":
                vis_path = files["clip-vit-b32-visual.onnx"]["path"]
                voc_path = files["clip-vit-b32-vocab-embeddings.npz"]["path"]
                key = f"{vis_path}|{voc_path}|{prefer_gpu}"
                tagger = self._clip_cache.get(key)
                if tagger is None:
                    tagger = ClipViTB32Tagger(vis_path, voc_path, prefer_gpu=prefer_gpu)
                    self._clip_cache[key] = tagger
                tags = tagger.tag_frames(frames)
                return tags, ["CLIP ViT-B/32"], 0

            if model_id == "stashtag-adult-onnx":
                onnx_path = files["stashtag_model.onnx"]["path"]
                vocab_path = files["model_vocab.json"]["path"]
                key = f"{onnx_path}|{vocab_path}|{prefer_gpu}"
                st_tagger = self._stashtag_cache.get(key)
                if st_tagger is None:
                    st_tagger = StashTagOnnxTagger(onnx_path, vocab_path, prefer_gpu=prefer_gpu)
                    self._stashtag_cache[key] = st_tagger
                tags = st_tagger.tag_frames(frames)
                models_used = ["StashTag Adult Video Tagger (ONNX)"]
            else:
                # Adult-content ViT / ResNet-18 / MobileNet V2 / SqueezeNet
                first_file = next(iter(files.values()))["path"]
                cache_key = f"{first_file}|{prefer_gpu}"
                clf = self._onnx_cache.get(cache_key)
                if clf is None:
                    clf = StandardOnnxClassifier(model_id, first_file, prefer_gpu=prefer_gpu)
                    self._onnx_cache[cache_key] = clf
                tags = clf.tag_frames(frames)
                pack_name = PACKS_BY_ID[model_id].name if model_id in PACKS_BY_ID else model_id
                models_used = [pack_name]

            # Optional transparent pairing with bundled CLIP ViT-B/32 for scene/attire/production tags
            if model_id in ("stashtag-adult-onnx", "adult-content-vit") and bool(getattr(ai, "combine_adult_with_clip", True)):
                clip_check = clip_readiness if clip_readiness is not None else self.registry.check_active_readiness(model_id="clip-vit-b32")
                if clip_check.get("ready"):
                    cfiles = clip_check["files"]
                    vis_path = cfiles["clip-vit-b32-visual.onnx"]["path"]
                    voc_path = cfiles["clip-vit-b32-vocab-embeddings.npz"]["path"]
                    ckey = f"{vis_path}|{voc_path}|{prefer_gpu}"
                    clip_tagger = self._clip_cache.get(ckey)
                    if clip_tagger is None:
                        clip_tagger = ClipViTB32Tagger(vis_path, voc_path, prefer_gpu=prefer_gpu)
                        self._clip_cache[ckey] = clip_tagger
                    clip_tags = clip_tagger.tag_frames(_evenly_spaced_frames(frames, 5))
                    merged: dict[str, dict[str, Any]] = {str(t["tag"]): dict(t) for t in tags}
                    for ct in clip_tags:
                        cname = str(ct["tag"])
                        if cname not in merged:
                            merged[cname] = dict(ct)
                    tags = list(merged.values())
                    models_used.append("CLIP ViT-B/32")

            return tags, models_used, 0

    def analyze_video(
        self,
        db: ProfileDatabase,
        video_id: int,
        *,
        is_reanalyze: bool = False,
        readiness: Optional[dict[str, Any]] = None,
        clip_readiness: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Analyze or re-analyze a single video using the active model at click time.

        - Preserves manual tags (`source='manual'`) and explicit user rejections (`status='rejected'`).
        - Auto-applies detected keywords cleanly.
        """
        ai = self.config_store.config.ai
        if readiness is None:
            readiness = self.registry.check_active_readiness(
                model_id=ai.selected_tagger,
                review_mode=ai.review_mode,
                vision_runtime_available=self.vision_reviewer.is_runtime_available(),
            )
        if not readiness["ready"]:
            raise RuntimeError(
                f"Active model '{readiness['model_name']}' is not ready: {'; '.join(readiness['reasons'])}"
            )

        with db.read() as conn:
            row = conn.execute(
                "SELECT v.*, s.path AS source_root FROM videos v JOIN sources s ON s.id = v.source_id WHERE v.id = ?",
                (video_id,),
            ).fetchone()
            if not row:
                raise KeyError(f"Video {video_id} not found")
            video = dict(row)

        vp = Path(video["path"])
        if not vp.is_file():
            raise FileNotFoundError(f"Original video drive is offline or file unavailable: {vp}")

        sample_count = 12 if ai.selected_tagger == "stashtag-adult-onnx" else 5
        frames = _sample_video_frames(vp, float(video.get("duration") or 120.0), count=sample_count)
        if not frames:
            raise RuntimeError(f"Could not decode any video frames from {vp}")
        visual_tags, models_used, vision_calls = self._run_active_model_on_frames(
            frames,
            readiness=readiness,
            clip_readiness=clip_readiness,
        )
        meta_tags = [
            {**item, "model_used": "metadata"}
            for item in extract_metadata_tags(video["path"], video.get("source_root") or "")
        ]
        wanted_meta = {canonicalize_tag(str(item["tag"])) for item in meta_tags}

        now = time.time()
        pack_ver = PACKS_BY_ID[ai.selected_tagger].version if ai.selected_tagger in PACKS_BY_ID else "custom"
        applied_tags: list[str] = []
        skipped_rejected: list[str] = []
        previous_model = str(video.get("analyzed_model_id") or "")
        replace_visual = bool(is_reanalyze or (previous_model and previous_model != ai.selected_tagger))

        with db.tx() as conn:
            # Remove prior visual tags on re-analyze or tagger switch so stale model results do not linger.
            if replace_visual:
                conn.execute(
                    "DELETE FROM video_tags WHERE video_id = ? AND source = 'visual' AND status != 'rejected'",
                    (video_id,),
                )
            stale_meta = conn.execute(
                "SELECT tag, status FROM video_tags WHERE video_id = ? AND source = 'metadata'",
                (video_id,),
            ).fetchall()
            for row in stale_meta:
                if row["status"] == "rejected":
                    continue
                if str(row["tag"]) not in wanted_meta:
                    conn.execute(
                        "DELETE FROM video_tags WHERE video_id = ? AND tag = ? AND source = 'metadata' AND status != 'rejected'",
                        (video_id, row["tag"]),
                    )

            for item in (*meta_tags, *visual_tags):
                tag = canonicalize_tag(str(item["tag"]))
                if not tag:
                    continue
                if item["source"] == "visual" and not is_allowed_visual_tag(tag):
                    continue
                existing = conn.execute(
                    "SELECT id, source, status FROM video_tags WHERE video_id = ? AND tag = ?",
                    (video_id, tag),
                ).fetchone()
                if existing:
                    if existing["source"] == "manual":
                        continue  # Always preserve manual user tags!
                    if existing["status"] == "rejected":
                        skipped_rejected.append(tag)
                        continue  # Always preserve explicit rejections!
                    if existing["source"] == "metadata" and item["source"] == "visual":
                        applied_tags.append(tag)
                        continue  # Keep filename/folder provenance when the visual model agrees.
                    conn.execute(
                        """
                        UPDATE video_tags
                        SET source = ?, status = 'applied', confidence = ?, model_used = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (item["source"], float(item.get("confidence", 0.8)), item.get("model_used", ai.selected_tagger), now, existing["id"]),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO video_tags (video_id, tag, source, status, confidence, model_used, created_at, updated_at)
                        VALUES (?, ?, ?, 'applied', ?, ?, ?, ?)
                        """,
                        (
                            video_id,
                            tag,
                            item["source"],
                            float(item.get("confidence", 0.8)),
                            item.get("model_used", ai.selected_tagger),
                            now,
                            now,
                        ),
                    )
                applied_tags.append(tag)

            conn.execute(
                """
                UPDATE videos
                SET analyzed_model_id = ?, analyzed_model_rev = ?, analyzed_models_used_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (ai.selected_tagger, pack_ver, json.dumps(models_used), now, video_id),
            )

        return {
            "video_id": video_id,
            "model_id": ai.selected_tagger,
            "review_mode": ai.review_mode if ai.selected_tagger == "multi-model-vision" else "single",
            "models_used": models_used,
            "vision_calls": vision_calls,
            "applied_tags": sorted(set(applied_tags)),
            "preserved_rejections": sorted(set(skipped_rejected)),
        }

    def analyze_catalogue(
        self,
        db: ProfileDatabase,
        *,
        scope: str = "all",
        source_id: Optional[int] = None,
        video_ids: Optional[list[int]] = None,
        include_previously_analyzed: bool = False,
        progress_cb: Optional[Callable[[str, float, dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        if scope == "selection" and not video_ids:
            raise ValueError("Selection scope requires at least one video_id.")
        preview = self.preview_analysis(
            db,
            scope=scope,
            source_id=source_id,
            video_ids=video_ids,
            include_previously_analyzed=include_previously_analyzed,
        )
        if not preview["ready"]:
            raise RuntimeError(
                f"Cannot run catalogue analysis: {preview['model_name']} is not ready ({'; '.join(preview['reasons'])})"
            )

        ai = self.config_store.config.ai
        where = ["probe_status = 'ok'", "is_missing = 0"]
        params: list[Any] = []
        if scope == "source" and source_id is not None:
            where.append("source_id = ?")
            params.append(source_id)
        elif scope == "selection":
            if not video_ids:
                raise ValueError("Selection scope requires at least one video_id.")
            placeholders = ",".join("?" for _ in video_ids)
            where.append(f"id IN ({placeholders})")
            params.extend(video_ids)
        if not include_previously_analyzed:
            where.append("(analyzed_model_id IS NULL OR analyzed_model_id != ?)")
            params.append(ai.selected_tagger)

        with db.read() as conn:
            ids = [int(r["id"]) for r in conn.execute(f"SELECT id FROM videos WHERE {' AND '.join(where)} ORDER BY id", params).fetchall()]

        summary: dict[str, Any] = {
            "model_id": ai.selected_tagger,
            "model_name": preview["model_name"],
            "review_mode": preview["review_mode"],
            "total": len(ids),
            "analyzed": 0,
            "failed": 0,
            "vision_calls": 0,
            "models_used": [],
            "errors": [],
        }
        models_seen: list[str] = []
        cached_readiness = self.registry.check_active_readiness(
            model_id=ai.selected_tagger,
            review_mode=ai.review_mode,
            vision_runtime_available=self.vision_reviewer.is_runtime_available(),
        )
        cached_clip_readiness = (
            self.registry.check_active_readiness(model_id="clip-vit-b32")
            if ai.selected_tagger in ("stashtag-adult-onnx", "adult-content-vit") and bool(getattr(ai, "combine_adult_with_clip", True))
            else None
        )
        used_vlm = ai.selected_tagger == "multi-model-vision"

        try:
            for idx, vid in enumerate(ids):
                if cancel_check and cancel_check():
                    break
                try:
                    res = self.analyze_video(
                        db,
                        vid,
                        is_reanalyze=include_previously_analyzed,
                        readiness=cached_readiness,
                        clip_readiness=cached_clip_readiness,
                    )
                    summary["analyzed"] += 1
                    summary["vision_calls"] += res["vision_calls"]
                    for m in res["models_used"]:
                        if m not in models_seen:
                            models_seen.append(m)
                    summary["models_used"] = list(models_seen)
                except Exception as exc:
                    summary["failed"] += 1
                    summary["errors"].append({"video_id": vid, "error": str(exc)})
                if progress_cb:
                    progress_cb(
                        f"Analyzed {idx + 1}/{len(ids)} videos with {preview['model_name']}",
                        (idx + 1) / float(max(1, len(ids))),
                        summary,
                    )
        finally:
            if used_vlm and hasattr(self.vision_reviewer, "backend") and hasattr(self.vision_reviewer.backend, "unload"):
                try:
                    self.vision_reviewer.backend.unload()
                except Exception:
                    pass
        return summary

    def bulk_apply_pending_tags(
        self,
        db: ProfileDatabase,
        *,
        video_ids: Optional[list[int]] = None,
        min_confidence: float = 0.5,
    ) -> dict[str, Any]:
        """Bulk-apply eligible detected keywords (including older `pending` tags), preserving rejections."""
        now = time.time()
        with db.tx() as conn:
            if video_ids:
                placeholders = ",".join("?" for _ in video_ids)
                cur = conn.execute(
                    f"""
                    UPDATE video_tags
                    SET status = 'applied', updated_at = ?
                    WHERE status = 'pending' AND confidence >= ? AND video_id IN ({placeholders})
                    """,
                    [now, min_confidence, *video_ids],
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE video_tags
                    SET status = 'applied', updated_at = ?
                    WHERE status = 'pending' AND confidence >= ?
                    """,
                    (now, min_confidence),
                )
            applied_count = int(cur.rowcount)
        return {"applied_count": applied_count, "min_confidence": min_confidence}
