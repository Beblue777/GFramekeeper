# GFramekeep handoff

Updated 27 December 2026, 22:05 UTC+7. Google Antigravity and OpenAI Codex share this workspace. See [AGENTS.md](AGENTS.md) for handoff rules.

## Start here

**Local baseline** — The first commit on `master` was `82f4d17`, “Initial baseline before multi-agent workflow” (145 files). Git has no configured remote. The baseline includes the catalogue search and model setup fixes described in section 3.

**Release** — The existing Windows installer, patch and companion ZIP are still version **1.0.4** (companion build **1004**, database schema **11**). They predate the search and model setup fixes. No new executable or installer was built during this update.

**Latest changes** — AI Settings download verification now pins the real AdaFace IR-101 and StashTag ONNX SHA-256 digests. Hugging Face currently serves those files with matching sizes, but the previous registry values were Hub Xet hashes, so every completed download failed checksum verification. Update checks no longer treat 64-character Xet ETags as file SHA-256 mismatches. The installed 1.0.4 worker still has the old pins until this source is rebuilt or launched from the repo.

**Other agents** — After the baseline commit, git only contains `1a624f8` “Antigravity: finished auth screen”, which edits `HANDOFF.md` and the empty `HANDDOFF.md`. No authentication source changed relative to `82f4d17`. The four tracked `init*.mp4` files are untouched.

**Next task** — Restart the desktop worker from this source tree, retry AdaFace IR-101 and StashTag downloads, then continue the remaining AI Settings follow-ups in section 4. The auth-screen claim is still unverified.

### Verification on Windows

| Check | Result | When |
| --- | --- | --- |
| Catalogue search and bundled model tests | 9 passed | Previous targeted run |
| Desktop UI | 21 tests passed, TypeScript and Vite production build passed | This update |
| Offline model verification | All 8 files across 6 packs matched the registry | Previous targeted run |
| Full backend suite | 148 passed | This update |
| Native Windows shell | 10 Rust tests passed | This update |
| Live AdaFace / StashTag download | Both packs reached Ready with the corrected file SHA-256 | This update |
| iPhone and iPad | Static checks only. Xcode build and device tests remain open. | Release review |

The Python tests emitted deprecation warnings for pytest-asyncio and Starlette TestClient. The Rust linker reported missing MSVC debug symbols. These checks completed successfully.

---

## 1. Current Architecture

GFramekeep is a Windows-first local video catalogue with a universal iPhone/iPad companion. The Windows PC owns the catalogue database, source files, local AI models, and background jobs; the companion connects over LAN via TLS-pinned, profile-scoped HTTP/HLS.

```text
F:\FramekeeperG\
├── src-tauri\src\                Tauri v2 desktop shell (Rust)
├── frontend\src\                 React 18 + TypeScript + Vite UI
├── backend\framekeep\            Python 3.12 FastAPI worker + AI/grouping engine
├── backend\tests\                Pytest suite (unit, integration, benchmarks)
├── companion\GFramekeep\         Universal SwiftUI iOS/iPadOS Xcode project (17 .swift files)
├── models_bundled\               Verified baseline ONNX models + bundled_manifest.json
├── packaging\staging\            Self-contained clean-PC staging dir (GFramekeep-1.0.4)
├── scripts\                      Build, toolchain, staging, patch, NSIS & benchmark scripts
├── docs\                         BUILD.md, INSTALL_AND_UPDATE.md, benchmark JSONs
├── dist\                         Packaged release artifacts + checksums/manifest
└── .toolchains\ / .venv\         Local Node, NSIS, CPython 3.12, venv (gitignored)
```

### Desktop Shell (`src-tauri/src/`)
- **Files:** `lib.rs`, `main.rs`, `win_native.rs` (3.59 MB release `GFramekeep.exe`, zero new Cargo crates).
- **Responsibilities:**
  - Launches and supervises the bundled Python worker via Win32 `ChildJobObject` with exponential-backoff restart and clean shutdown.
  - Enforces per-launch CSPRNG `FRAMEKEEP_IPC_SECRET` persisted in user-private `runtime_ipc.json` (used for IPC auth and authenticated NSIS upgrade shutdown).
  - System tray server mode (minimize-to-tray for iOS companion availability).
  - Native Windows sheet viewer window resizing (`Fit ↔ 100%` native pixel scale, high-DPI aware).
  - Native Win32 Explorer file selection (handles spaces, Unicode, long paths) and video-extension allowlist.

### Web / Desktop UI (`frontend/src/`)
- **Files:** `App.tsx`, `main.tsx`, `api/client.ts`, `api/cache.ts`, `types/index.ts`, `styles/theme.css`, `test/setup.ts`, `test/ui.test.tsx`.
- **Views (`frontend/src/components/`):** `ActressesView.tsx`, `AISettingsView.tsx`, `CatalogueStatus.tsx`, `CompanionView.tsx`, `DuplicatesView.tsx`, `FoldersView.tsx`, `JobStatusView.tsx`, `Modals.tsx`, `SheetViewerWindow.tsx`, `VideoDetailView.tsx`.
- **Highlights:**
  - Apple HIG calm neutral-luminous Liquid Glass design system (Light/Dark).
  - LRU `ETag` / HTTP `304` response caching, debounced inline live search, smart facets, multi-size Videos & Actresses grids (`Small`, `Medium`, `Large`, `List`), `Video → Actress → Back` snapshot restoration, contextual tagging actions (standalone Tagging tab retired), and live SSE job/download updates.

### Python Backend Worker (`backend/framekeep/` — 22 modules)
- **Core / API / Profiles:** `main.py`, `__init__.py`, `api.py`, `config.py`, `db.py`, `crypto.py`, `sessions.py`, `jobs.py`.
  - Exactly two isolated profiles: passwordless **Default** (opens immediately with zero auto-scans or downloads) and Argon2id + SQLCipher 4 AES-256 + AES-256-GCM **Super User** (encrypts DB and private previews including thumbnails, face crops, and sheets).
  - Bounded SQLite WAL reader pool with shutdown synchronization, strict CORS allowlist + `expose_headers` (`ETag`, `Content-Disposition`), `/api/assets` cache-dir confinement, and `/api/sync/delta` changelog triggers (`snapshot_start_rev` + `reset_required`).
  - **Schema v11 (`db.py`):** Rebuilt `actress_exclusions` with `video_id INTEGER NOT NULL DEFAULT 0` and `PRIMARY KEY(actress_a, actress_b, reason, video_id)` to isolate multi-video `same_frame` exclusions from `manual_separation`; dropped redundant `idx_face_obs_video` and added `idx_appearances_actress`, `idx_exclusions_b`, and `idx_exclusions_reason_video`.
- **Media, Ingestion, Sheets & File Actions:** `scanner.py`, `media.py`, `thumbnails.py`, `sheets.py`, `duplicates.py`, `file_actions.py`.
  - Early FFprobe duration gating (`<120s` excluded, `>=120s` qualifies, unreadable tracked separately for retry).
  - Incremental vs full scans, sidecar detection on unchanged videos, offline drive detection + `Reconnect`, full-hash exact duplicate detection + multi-frame perceptual likely re-encode matching, and safe recoverable deletion.
  - Chronological long JPEG screenshot sheets (`90s` `<40m`, `120s` `>=40m`, ~640px longest side, `<=3` columns); first-frame decode runs before geometry calculation (fixes rotated portrait MP4 squash); stale `sheet_meta_json` / `sheet_sig` / `sheet_tile` rows are cleared when sheets change or are removed.
- **Local AI, Models & Downloads:** `models_registry.py`, `downloads.py`, `vision_ai.py`, `vocabulary.py`, `online_lookup.py`.
  - Bundled baseline ONNX models (`models_bundled/`): `scrfd-10g/det_10g.onnx`, `yunet-sface/face_detection_yunet_2023mar.onnx`, `yunet-sface/face_recognition_sface_2021dec.onnx`, `arcface-w600k/w600k_r50.onnx`, `face-occluder/face_occluder.onnx`, `performer-role-face/genderage.onnx`, `clip-vit-b32/clip-vit-b32-visual.onnx`.
  - SFace runs via **ORT DirectML/CPU primary** (`_ensure_sface_ort`) with OpenCV fallback; `genderage.onnx` runs **CPU-only** (`0 MB` VRAM, fast batched inference); `face_occluder.onnx` uses a cached elliptical oval mask + `1.56×` natural context warp with batched inference (`embed_ensemble_batch`).
  - `embed_clip_scene` uses CLIP ViT-B/32 for AI cover selection (no longer using face encoders on full frames).
  - **Multi-Model Vision Review (`vision_ai.py`):** Sequential `Qwen2.5-VL 7B → MiniCPM-V 4.5 → Qwen3.5-9B` via bundled `llama-server.exe` (`Selective` default on RTX 5090, `qwen_only`, `full_review`). Uses breadth-first `review_face_pairs_batch` (loads each GGUF model at most once per pass), `_parse_face_verdict` safe JSON/percentage parsing, Stage-3 `no_match >= 0.85` veto against weak `<0.80` earlier votes, `tile_size=144` labeled 2×2 montages with 2px borders (no `112→384` single-crop upscaling), and persistent `httpx.Client` with `0.1s` `/health` polling.
  - Resumable SHA-256 download manager, `_sha_cache` in `models_registry.py`, single-source readiness checks (no silent fallback), and opt-in Google Cloud Vision + Wikidata lookup.
- **Actress Grouping Engine (`grouping.py`):**
  - Full-resolution sheet tile scanning with within-video anchoring margin, roll-aligned pose estimation (`_estimate_roll_aligned_pose`), ROI counter-rotation refinement, and pre-downscaled rotated passes (`±40°/±90°/180°`).
  - Sequential `cap.grab()` micro-bursts with FFmpeg fallback, `online_sig` preservation on offline videos, centroid-matched named/favorited/locked rescans, complete `sheet_only` fast path, scan-time `SFace >= 0.96` dedup/cap (`16`/group), `cancel_check` staged-crop cleanup, and batched `IN (...)` crop pruning.
  - `_recompute_primary_actresses` uses `INSTR(fo.frame_key, '_b') > 0` (fixing the SQLite `LIKE '%_b%'` wildcard bug that penalized `thumb` frame keys), scoped `video_ids`/`actress_ids` bulk aggregation, `eligible_cross_video = 0` exclusion when `= 1` exists, and a `weight >= 0.50` floor for `has_female` role tiering.
  - Engineered for 15,000+ groups: cached `GroupProfile` anchors, backwards-compatible 3-tuple/5-tuple `_unpack_centroid_pack`, 16-exemplar self-owner masking in exact & contiguous BLAS-3 GEMM IVF retrieval (5 k-means iters, `nprobe=24`), $O(1)$ `excl_union` checks, connected-component `_is_bucket_coherent` (rejects multi-actress studio folders), single-video unknown-studio `cross_folder_label` guard, `_STUDIO_CODE_RE` date stripping (`>= 3` digits), diverse medoid AS-Norm cohort (`ada_sf` priority + hub exemptions), constrained graph community anti-chaining, vectorized Step B `A @ A.T` outlier-only splitting (with bad-cover core-degree fallback), Step C `clone_manual_seps=False`, single-video-restricted `_consolidate_per_video_saved_evidence` with dynamic exclusions, and `cover_locked` preservation in `merge_actress_records`.
- **Companion LAN & Streaming (`lan_server.py`, `streaming.py`):**
  - Persistent remote-access on/off preference across relaunches/forced kills, 730-day TLS cert auto-renewal preserving SPKI pin, Bonjour TXT `port` advertisement, Windows Firewall helper, single active session per companion device, sliding-window auth rate limiting (`429`).
  - HLS v7 fMP4 continuous-window **AV1 (NVENC)** / **HEVC (`hvc1`)** / **H.264** + zero-transcode **Direct Play** (`mp4`/`m4v`/`mov`), revocable/expiring stream URLs, and full-speed `for_share=true` original-file download/share.

### Universal iPhone/iPad Companion (`companion/GFramekeep/` — strictly 17 `.swift` files)
- **App:** `GFramekeepApp.swift`, `AppState.swift`, `AppLockManager.swift`, `PrivacyOverlay.swift`.
- **Models:** `Models.swift`.
- **Networking:** `APIClient.swift`, `BonjourDiscovery.swift`, `CompanionCacheStore.swift`, `KeychainStore.swift`, `TLSDelegate.swift`.
- **Playback:** `PinnedHLSResourceLoader.swift`, `ShareVideoSheet.swift`, `VideoPlayerView.swift`.
- **Views:** `AdaptiveRootView.swift`, `CatalogueViews.swift`, `ActressAndMediaViews.swift`, `PairingAndAuthViews.swift`.
- **Highlights:** Targets iOS/iPadOS 17+ (optimized for SDK 27.3, iPhone Duo folded/unfolded, iPad Split View), Keychain TLS pinning + persistent session resume, optional App Lock + Face ID/Touch ID quick unlock, unconditional App Switcher privacy masking (`TopWindowOverlayController`), AES-256-GCM persistent delta cache, streaming `LocalPinnedHLSProxy`, and temporary original-file Share sheet cleanup.

---

## 2. Completed & What's Working (`GFramekeep 1.0.4` / Build `1004` / Schema `11`)

All `1.0.4` Face Scanning & Actress Auto-Grouping audit fixes, version bumps, tests, staging, live probe, and release packaging are complete.

### Packaged 1.0.4 verification results
| Suite / Check | Result | Notes |
| --- | --- | --- |
| **Backend pytest** (`backend/tests`) | **138 passed, 1 warning** (`150.59s`) | Includes new 14-test `test_v104_face_scan_and_grouping_audit.py`, `test_patcher.py` vs `1.0.4` patch ZIP, Olivetti 400-face, 160-video sheet, and 15,024-group scalability benchmarks. Zero failed tests. |
| **Frontend Vitest + Vite build** | **18/18 passed** (`4.79s`), build OK (`1.95s`) | `tsc && vite build` produced clean `frontend/dist/`. |
| **Tauri Rust** (`build_tauri.ps1 -RunTests -Release`) | **Passed**, `GFramekeep.exe` **3.59 MB** (`51.40s`) | Zero new Cargo crates. |
| **iOS Companion Static Audit** | **`files=17 ver=['1.0.4'] build=['1004'] issues=0`** | All 4 `project.pbxproj` configs + `CatalogueViews.swift` fallback strings aligned, delimiters balanced. |
| **Clean-PC Staging & Live Probe** | **`CLEAN_PC_RUNTIME_OK`** & **`LIVE_STAGED_PROBE_OK`** | Isolated `packaging\staging\GFramekeep-1.0.4\runtime\python\python.exe` (zero `.venv`) served `/api/health` (`version: "1.0.4"`), `/api/ai/settings` (`200`), and shut down cleanly (`rc=0`). |

### Packaged Release Artifacts (`F:\FramekeeperG\dist\`)
Verified against [`dist/RELEASE_CHECKSUMS.txt`](dist/RELEASE_CHECKSUMS.txt) and [`dist/RELEASE_MANIFEST.json`](dist/RELEASE_MANIFEST.json):

| Artifact | Size | SHA-256 |
| --- | --- | --- |
| `dist/GFramekeep-1.0.4-x64-setup.exe` | `518,368,755` B (494.35 MB) | `b9d3bc66fc4baa9dcc597805d5b779ca0f3df30bba87680e6de98b2d827467fa` |
| `dist/GFramekeep-1.0.4-patch.zip` | `2,059,895` B (24 files) | `23cf4b2bfc31dd9662810c25117ce8732e3cf235cc06a79ef22eb1eec866a12f` |
| `dist/GFramekeepCompanion-1.0.4-Xcode.zip` | `795,608` B | `7f51c5bb0dda107a9db184702b8c6f1cfa38c32c153f9a4b0c4fd08875934aae` |

---

## 3. Changes in the local baseline since the packaged release

### Catalogue search and retry

- `backend/framekeep/db.py` and `backend/framekeep/api.py` use Unicode case folding and NFC normalization across SQLite and SQLCipher. Both lists match literal `_` and `%`, names, aliases and displayed labels such as `Unidentified #3`. Keyword filters use the same normalization. Schema 11 is unchanged.
- `frontend/src/App.tsx`, `frontend/src/components/ActressesView.tsx`, `frontend/src/components/CatalogueStatus.tsx` and `frontend/src/api/cache.ts` distinguish loading, empty results, failures and cached results. Retry retains the current query. Changing searches cancels prior requests and prefetches.
- Regression coverage lives in `backend/tests/test_catalogue_search.py` and `frontend/src/test/ui.test.tsx`.

### Model setup and packaging

- `scripts/download_bundled_models.py` verifies replacements against the backend registry and writes the six-pack manifest atomically. `scripts/package_release.py` validates the bundle before replacing a stage and checks the manifest again when reusing a stage. See `backend/tests/test_bundled_models.py`.
- Git tracks the [model manifest](models_bundled/bundled_manifest.json), CLIP vocabulary NPZ, fonts and licenses. `.gitignore` excludes the seven ONNX weights, staged FFmpeg and llama.cpp runtimes, and generated Python package metadata.
- The isolated Windows runtime returned `CLEAN_PC_RUNTIME_OK`. A temporary restore using local copies of the real weights repaired a partial manifest. A second run reused the cache. Live downloads and fresh CLIP vocabulary generation remain unverified.
- `README.md` and `docs/BUILD.md` describe the current setup. `backend/pyproject.toml` and `frontend/package-lock.json` now match the 1.0.4 version used by the app.

---

## 4. Next steps

1. **Reload the running app from this source.** The live 1.0.4 install still rejects AdaFace and StashTag with the old Xet pins. After restart, download AdaFace IR-101 and confirm Face AI shows AdaFace in the backbone stack. Then download StashTag if adult tagging is needed.
2. **Verify a fresh checkout.** Use [section 1 of the build guide](docs/BUILD.md) in a separate directory. Restore the seven ONNX files with `scripts/download_bundled_models.py --skip-fonts`. Run `--verify-only` and confirm six packs and eight files pass. Check that the runtime scripts restore FFmpeg, FFprobe and llama.cpp. Preserve the original runtime copies for reproducing 1.0.4.
3. **Exercise the desktop changes.** Use a test library in both profiles. Search for `part_1`, `100%`, an accented alias and an unidentified group. Interrupt the test worker, verify the cached-results warning or Retry button, then reconnect and confirm the query is preserved. Check rotated faces, sheet-only rescans and grouping on representative videos.
4. **Test the companion on macOS and devices.** Build the SwiftUI project in Xcode. Check biometric unlock, QR pairing, HLS seeking, Direct Play, sharing and compact and expanded layouts.
5. **Prepare the next release.** Build the frontend before the native executable so Tauri embeds the new UI. Update the release version before packaging. The packaging script replaces output files and removes older packages from `dist/`.

---

## 5. Watchouts

- **Hugging Face Xet hashes:** Pin `ModelFileSpec.sha256` to the LFS/file SHA-256 (`lfs.oid` in the Hub API). Do not copy `xetHash` or the CDN ETag. Those 64-character tokens identify the Xet object, not the downloaded ONNX bytes. AdaFace IR-101 and StashTag previously failed for this reason.
- **DirectML Quantized ViT Crash Rule:** Keep `create_ort_session(onnx_path, *, prefer_gpu=True, is_quantized=True)` defaulting to `ORT_ENABLE_BASIC` on DirectML. Enabling `ORT_ENABLE_ALL` on INT8 quantized ViT graphs (e.g., `clip-vit-b32-visual.onnx`) triggers a native Windows access violation. Pass `is_quantized=False` **only** for the 5 verified FP32 CNN face models (`SCRFD`, `w600k_r50`, `sface`, `adaface`, `face_occluder`).
- **Windows pytest.** Run the full suite with the normal Windows user and temporary directory. Using a sandbox temp folder inside the project caused the file deletion guard to return 403, and Windows DPAPI could not protect a test secret. The latest full run exited with code 0.
- **Strict 17-File Xcode Project:** `companion/GFramekeep/GFramekeep.xcodeproj/project.pbxproj` tracks **strictly 17 `.swift` files**. Do not add loose `.swift` files without updating PBX build phases, and keep `MARKETING_VERSION` / `CURRENT_PROJECT_VERSION` synced across all 4 build configurations plus `CatalogueViews.swift` fallbacks.
- **Windows PowerShell 5.1 & Sandbox Rules:**
  - Shell is PowerShell 5.1 — use `;` + `$LASTEXITCODE`, never `&&` or `||`.
  - Use `F:\FramekeeperG\.venv\Scripts\python.exe` for Python/pytest.
  - Prepend `F:\FramekeeperG\.toolchains\node` to `$env:PATH` and invoke `npm.cmd` for frontend commands.
  - Run `scripts\build_tauri.ps1` via `powershell.exe -ExecutionPolicy Bypass -File ...`.
  - The NSIS packaging step invokes `makensis.exe`. Check the output paths before running it.
  - No 30 MB installer splitting — ship one standalone `GFramekeep-X.Y.Z-x64-setup.exe`.
- **Root files.** Use `HANDOFF.md` for project notes. Ask the user before removing any of the tracked media files.
- **App Naming:** Always use **GFramekeep** (never legacy `Framekeep` in UI, installer, or companion copy; legacy migration logic in NSIS/backend intentionally keeps `Framekeep` path references).

---

## 6. Key Build, Test & Packaging Commands

```powershell
# Offline model and manifest verification
F:\FramekeeperG\.venv\Scripts\python.exe F:\FramekeeperG\scripts\download_bundled_models.py --verify-only

# Backend pytest (full suite incl. patcher & benchmarks)
F:\FramekeeperG\.venv\Scripts\python.exe -m pytest F:\FramekeeperG\backend\tests -v --tb=short

# Frontend tests + production build
$env:PATH = "F:\FramekeeperG\.toolchains\node;$env:PATH"
& F:\FramekeeperG\.toolchains\node\npm.cmd --prefix F:\FramekeeperG\frontend test
& F:\FramekeeperG\.toolchains\node\npm.cmd --prefix F:\FramekeeperG\frontend run build

# Tauri Rust unit tests + release binary (GFramekeep.exe)
powershell.exe -ExecutionPolicy Bypass -File F:\FramekeeperG\scripts\build_tauri.ps1 -RunTests -Release

# Release only. These commands replace staging and packaged outputs.
F:\FramekeeperG\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'scripts'); import package_release; package_release.stage_clean_pc_bundle()"
F:\FramekeeperG\.venv\Scripts\python.exe F:\FramekeeperG\scripts\package_release.py --skip-stage
```
