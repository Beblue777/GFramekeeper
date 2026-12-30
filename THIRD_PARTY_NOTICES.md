# Third-Party Licenses & Notices — vHotpot 1.0.9

vHotpot bundles or integrates the following open-source runtimes, libraries, fonts, and AI models. Full upstream license texts are preserved in `licenses/` and the corresponding runtime directories.

## Desktop Shell & UI
- **Tauri v2** (`tauri`, `wry`, `tao`, `tauri-winres`) — Apache-2.0 / MIT — https://tauri.app
- **React 18** (`react`, `react-dom`) — MIT — https://react.dev
- **Lucide Icons** (`lucide-react`) — ISC — https://lucide.dev
- **Motion** (`motion`) — MIT — https://motion.dev
- **NumberFlow** (`@number-flow/react`) — MIT — https://number-flow.barvian.me
- **DM Sans** (Google Fonts) — SIL Open Font License 1.1 (OFL-1.1) — https://fonts.google.com/specimen/DM+Sans
- **Instrument Serif** (Google Fonts) — SIL Open Font License 1.1 (OFL-1.1) — https://fonts.google.com/specimen/Instrument+Serif
- **Microsoft Edge WebView2** (Windows system runtime / loader) — Microsoft Software License Terms

## Python Core Runtime & Libraries
- **CPython 3.12 (`python-build-standalone`)** — PSF License Version 2 — https://www.python.org/psf/license/
- **SQLCipher (`sqlcipher3-wheels`, SQLCipher 4 Community)** — BSD-3-Clause — https://www.zetetic.net/sqlcipher/license/
- **OpenCV (`opencv-python-headless`)** — Apache-2.0 — https://opencv.org/license/
- **ONNX Runtime / ONNX Runtime DirectML (`onnxruntime-directml` on Windows)** — MIT — https://github.com/microsoft/onnxruntime/blob/main/LICENSE
- **FastAPI / Starlette / Pydantic / Uvicorn / HTTPX** — MIT / BSD-3-Clause
- **Argon2 (`argon2-cffi`)** — MIT / CC0 — https://github.com/hynek/argon2-cffi
- **Cryptography (`cryptography`)** — Apache-2.0 / BSD-3-Clause
- **NumPy / SciPy / Pillow / Zeroconf / psutil / qrcode** — BSD / HPND / LGPL / MIT

## Media Processing
- **FFmpeg & FFprobe (Windows x64 GPL Shared Build)** — GNU General Public License v3.0 (GPL-3.0).
  - Full license text bundled in `licenses/FFMPEG-LICENSE.txt` and `runtime/ffmpeg/LICENSE.txt`.
  - Upstream source code: https://github.com/FFmpeg/FFmpeg (build scripts: https://github.com/BtbN/FFmpeg-Builds).

## Bundled Baseline & Ensemble AI Models
- **OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`)** — MIT — https://github.com/opencv/opencv_zoo/blob/main/LICENSE
- **OpenCV Zoo SFace (`face_recognition_sface_2021dec.onnx`)** — Apache-2.0 — https://github.com/opencv/opencv_zoo/blob/main/LICENSE
- **InsightFace SCRFD-10GF (`det_10g.onnx`)** — MIT — https://github.com/deepinsight/insightface/blob/master/LICENSE
- **InsightFace ArcFace WebFace600K R50 (`w600k_r50.onnx`)** — MIT — https://github.com/deepinsight/insightface/blob/master/LICENSE
- **Face Occluder (`face_occluder.onnx`, FaceFusion)** — MIT — https://github.com/facefusion/facefusion/blob/master/LICENSE.md
- **InsightFace Performer Role Filter (`genderage.onnx`, binary gender logits only; age output never read/stored)** — MIT — https://github.com/deepinsight/insightface/blob/master/LICENSE
- **CLIP ViT-B/32 (`clip-vit-b32-visual.onnx`, Xenova/OpenAI CLIP)** — MIT — https://github.com/openai/CLIP/blob/main/LICENSE

## Optional Downloadable AI Models (Downloaded on User Demand in AI Settings)
- **AdaFace IR-101 WebFace12M (`adaface_ir101.onnx`, CVLFace / AdaFace)** — MIT — https://github.com/mk-minchul/AdaFace/blob/master/LICENSE
- **StashTag Adult Video Tagger (`stashtag_model.onnx` + `model_vocab.json`, cc1234/stashtag_onnx)** — Community / Open Source ONNX — https://huggingface.co/spaces/cc1234/stashtag_onnx
- **Qwen2.5-VL 7B Instruct (GGUF + mmproj)** — Apache-2.0 — https://huggingface.co/Qwen
- **MiniCPM-V 4.5 (GGUF + mmproj)** — Apache-2.0 — https://huggingface.co/openbmb
- **Qwen3.5-9B Instruct (GGUF + mmproj)** — Apache-2.0 — https://huggingface.co/Qwen
- **Adult-content ViT (`onnx-community/nsfw_image_detection-ONNX` / Falconsai ViT)** — Apache-2.0 — https://huggingface.co/onnx-community/nsfw_image_detection-ONNX
- **ArcFace ResNet-100 (`arcfaceresnet100-8.onnx`, ONNX Model Zoo / InsightFace LResNet100E-IR)** — MIT / Apache-2.0 — https://huggingface.co/onnxmodelzoo/arcfaceresnet100-8
- **ResNet-18 / MobileNet V2 (ONNX Model Zoo)** — Apache-2.0
- **SqueezeNet 1.1 (ONNX Model Zoo)** — BSD-3-Clause

## Local Multimodal GGUF Runtime
- **llama.cpp (`llama-server`, ggml Vulkan/CPU Windows x64 release)** — MIT License — https://github.com/ggml-org/llama.cpp/blob/master/LICENSE
  - License text bundled in `licenses/LLAMA-CPP-LICENSE.txt` and `runtime/llama/LICENSE`.

## Installer Tooling
- **NSIS (Nullsoft Scriptable Install System)** — zlib/libpng License — https://nsis.sourceforge.io
